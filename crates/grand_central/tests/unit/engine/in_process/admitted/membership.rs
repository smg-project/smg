use std::{
    collections::HashMap,
    future::Future,
    io,
    pin::Pin,
    sync::{
        atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering},
        Arc,
    },
    task::{Context, Poll, Waker},
    time::{Duration, Instant},
};

use parking_lot::Mutex;
use serde_json::json;
use smg_worker::{
    identity::{
        basic::{ConnectionMode, RequestCompletionSink, Worker},
        builder::BasicWorkerBuilder,
    },
    load::state::one_rank_load_reqs_only,
    model_card::ModelCard,
    registry::{Generation, WorkerRegistry},
    test_support::{no_health_check, panicking_reads_with, ready_worker, PANIC_ROUTING_STATE},
    worker::{WorkerLoadResponse, WorkerStatus, WorkerType},
};
use tokio::sync::Notify;

use super::{monitor, request, stock, url, Open, MODEL};
use crate::{
    document::spec::{Admission, AppliedSpec, PolicySpec},
    engine::{
        decision_engine::DecisionEngine,
        in_process::{
            lists::{LentList, ModelLists, PublishedList},
            membership::Members as RegistryMembers,
            unplaced::{Turn, Unplaced},
        },
        view::Role,
        InProcess, PairLists, PartnerClasses, PlaceRequest, WorkerLists,
    },
    stages::registry::StageRegistry,
    tracking::lease::{Outcome, Side, TransportClass},
};

#[derive(Debug)]
struct RoleLists {
    single: PublishedList,
    prefill: PublishedList,
    decode: PublishedList,
    all: Arc<[Arc<dyn Worker>]>,
}

impl Generation for RoleLists {
    fn of(members: Arc<[Arc<dyn Worker>]>) -> Self {
        let pick = |kind: WorkerType| -> PublishedList {
            let workers: Arc<[Arc<dyn Worker>]> = members
                .iter()
                .filter(|w| *w.worker_type() == kind)
                .cloned()
                .collect();
            PublishedList::new(workers)
        };
        Self {
            single: pick(WorkerType::Regular),
            prefill: pick(WorkerType::Prefill),
            decode: pick(WorkerType::Decode),
            all: members,
        }
    }

    fn again(&self) -> Self {
        Self::of(Arc::clone(&self.all))
    }

    fn members(&self) -> &Arc<[Arc<dyn Worker>]> {
        &self.all
    }
}

#[derive(Debug)]
struct HostLists {
    registry: Arc<WorkerRegistry<RoleLists>>,
    calls: AtomicUsize,
    hand_empty: AtomicBool,
    empty: PublishedList,
    on_call: Notify,
}

impl HostLists {
    fn new(registry: Arc<WorkerRegistry<RoleLists>>) -> Arc<Self> {
        Arc::new(Self {
            registry,
            calls: AtomicUsize::new(0),
            hand_empty: AtomicBool::new(false),
            empty: PublishedList::new(Arc::from([])),
            on_call: Notify::new(),
        })
    }

    fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
}

impl ModelLists for HostLists {
    fn lists_of(&self, _model: &str, _hand: &mut dyn FnMut(LentList<'_>)) {}

    fn role_lists_of(&self, model: &str, role: Role, hand: &mut dyn FnMut(LentList<'_>)) -> bool {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.on_call.notify_waiters();
        if role != Role::Single {
            return false;
        }
        let gen = self.registry.generation(model);
        if !gen.single.workers().is_empty() {
            hand(gen.single.lent());
        } else if self.hand_empty.load(Ordering::SeqCst) {
            hand(self.empty.lent());
        }
        true
    }
}

#[derive(Debug)]
struct PanickingLists;

impl ModelLists for PanickingLists {
    fn lists_of(&self, _model: &str, _hand: &mut dyn FnMut(LentList<'_>)) {}

    fn role_lists_of(
        &self,
        _model: &str,
        _role: Role,
        _hand: &mut dyn FnMut(LentList<'_>),
    ) -> bool {
        panic!("provider failure during sweep");
    }
}

#[derive(Clone, Default)]
struct Logged(Arc<Mutex<Vec<u8>>>);

impl io::Write for Logged {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.0.lock().extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn logged(run: impl FnOnce()) -> String {
    let lines = Logged::default();
    let writer = lines.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_ansi(false)
        .with_writer(move || writer.clone())
        .finish();
    let beside = tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default());
    tracing::subscriber::with_default(subscriber, run);
    drop(beside);
    let text = lines.0.lock().clone();
    String::from_utf8(text).expect("log lines are UTF-8")
}

fn gauge_for(engine: &InProcess, model: &str, role: &str) -> (String, String) {
    let mut page = String::new();
    engine.render_admissions(&mut page);
    let read = |metric: &str| {
        page.lines()
            .find(|line| {
                line.starts_with(metric)
                    && line.contains(&format!("role=\"{role}\""))
                    && line.contains(&format!("model=\"{model}\""))
            })
            .and_then(|line| line.split_whitespace().last())
            .unwrap_or("<missing>")
            .to_owned()
    };
    (
        read("smg_policy_admission_load_limit_workers{"),
        read("smg_policy_admission_load_limit_use_ratio{"),
    )
}

fn gauge_pair(engine: &InProcess, role: &str) -> (String, String) {
    gauge_for(engine, MODEL, role)
}

fn queued_report(entries: &[(usize, u32)]) -> HashMap<String, WorkerLoadResponse> {
    entries
        .iter()
        .map(|&(at, queued)| (url(at), one_rank_load_reqs_only(queued as i32, 0.0, 0.0)))
        .collect()
}

fn typed_worker(at: usize, model: &str, kind: WorkerType) -> Arc<dyn Worker> {
    let worker = <BasicWorkerBuilder>::new(url(at))
        .worker_type(kind)
        .connection_mode(ConnectionMode::Http)
        .model(ModelCard::new(model))
        .health_config(no_health_check())
        .build();
    worker.set_status(WorkerStatus::Ready);
    Arc::new(worker)
}

fn tiered_worker(at: usize, model: &str, tier: &str) -> Arc<dyn Worker> {
    let worker = <BasicWorkerBuilder>::new(url(at))
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Http)
        .model(ModelCard::new(model))
        .health_config(no_health_check())
        .label("tier", tier)
        .build();
    worker.set_status(WorkerStatus::Ready);
    Arc::new(worker)
}

fn enforced(document: &PolicySpec) -> &'static InProcess {
    let catalog = StageRegistry::builtin().holding_requests().holding_labels();
    let spec = AppliedSpec::validate_in(document, &catalog, &[]).expect("valid enforce spec");
    Box::leak(Box::new(InProcess::new(spec)))
}

fn single_enforce_spec(limit: u32) -> PolicySpec {
    let mut doc = stock("round_robin");
    let admission: Admission = serde_json::from_value(json!({
        "load_limits": {
            "single": [{ "limit": limit, "metrics": [{ "name": "load.queued" }, { "name": "sent.requests" }] }]
        },
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }],
        },
    }))
    .expect("valid admission");
    doc.generation = 1;
    doc.admissions.insert("batch".to_owned(), admission);
    doc.bindings[0].admission = Some("batch".to_owned());
    doc
}

fn sent_only_enforce_spec(limit: u32) -> PolicySpec {
    let mut doc = stock("round_robin");
    let admission: Admission = serde_json::from_value(json!({
        "load_limits": {
            "single": [{ "limit": limit, "metrics": [{ "name": "sent.requests" }] }]
        },
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }],
        },
    }))
    .expect("valid admission");
    doc.generation = 1;
    doc.admissions.insert("batch".to_owned(), admission);
    doc.bindings[0].admission = Some("batch".to_owned());
    doc
}

fn poll_once<F: Future>(fut: Pin<&mut F>) -> Poll<F::Output> {
    let waker = Waker::noop();
    let mut cx = Context::from_waker(waker);
    fut.poll(&mut cx)
}

fn warm_single(engine: &'static InProcess, model: &str, list: &PublishedList) {
    let req = PlaceRequest {
        priority: -100,
        ..PlaceRequest::of(model, WorkerLists::Single(list.lent()))
    };
    drop(engine.place(&req).expect("warm placement succeeds"));
}

#[test]
fn single_leave_keeps_staying_worker_counted_without_warning() {
    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    let w0 = ready_worker(&url(0), MODEL);
    let w1 = ready_worker(&url(1), MODEL);
    registry.register(Arc::clone(&w0)).expect("register w0");
    let id1 = registry.register(Arc::clone(&w1)).expect("register w1");

    let engine = enforced(&single_enforce_spec(4));
    engine.set_lists(HostLists::new(Arc::clone(&registry)));
    let (_feed, loads) = monitor(&queued_report(&[(0, 0), (1, 0)]));
    let snap = Arc::clone(&loads.borrow());
    let now = Instant::now();
    engine.admitted_loads(&snap, now);

    let gen1 = registry.generation(MODEL);
    warm_single(engine, MODEL, &gen1.single);
    assert_eq!(gauge_pair(engine, "single"), ("2".into(), "0".into()));
    drop(gen1);

    registry.remove(&id1).expect("remove w1");
    let out = logged(|| engine.sweep(now + Duration::from_secs(1)));
    assert_eq!(gauge_pair(engine, "single"), ("1".into(), "0".into()));
    assert!(
        !out.contains("counts no worker"),
        "leaving sibling must not emit no-worker warning: {out}"
    );
}

#[test]
fn single_join_counts_new_worker_without_request() {
    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    let w0 = ready_worker(&url(0), MODEL);
    registry.register(Arc::clone(&w0)).expect("register w0");

    let engine = enforced(&single_enforce_spec(4));
    engine.set_lists(HostLists::new(Arc::clone(&registry)));
    let (feed, loads) = monitor(&queued_report(&[(0, 0), (1, 0)]));
    let snap = Arc::clone(&loads.borrow());
    let now = Instant::now();
    engine.admitted_loads(&snap, now);

    let gen1 = registry.generation(MODEL);
    warm_single(engine, MODEL, &gen1.single);
    assert_eq!(gauge_pair(engine, "single"), ("1".into(), "0".into()));
    drop(gen1);

    let w1 = ready_worker(&url(1), MODEL);
    registry.register(Arc::clone(&w1)).expect("register w1");
    let out = logged(|| engine.sweep(now + Duration::from_secs(1)));
    assert_eq!(gauge_pair(engine, "single"), ("2".into(), "0".into()));
    assert!(
        !out.contains("counts no worker"),
        "joining worker must not emit no-worker warning: {out}"
    );
    drop(feed);
}

#[test]
fn single_join_without_report_keeps_staying_worker_counted() {
    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    let w0 = ready_worker(&url(0), MODEL);
    registry.register(Arc::clone(&w0)).expect("register w0");

    let engine = enforced(&single_enforce_spec(4));
    engine.set_lists(HostLists::new(Arc::clone(&registry)));
    let (feed, loads) = monitor(&queued_report(&[(0, 0)]));
    let snap = Arc::clone(&loads.borrow());
    let now = Instant::now();
    engine.admitted_loads(&snap, now);

    let gen1 = registry.generation(MODEL);
    warm_single(engine, MODEL, &gen1.single);
    assert_eq!(gauge_pair(engine, "single"), ("1".into(), "0".into()));
    drop(gen1);

    let w1 = ready_worker(&url(1), MODEL);
    registry.register(Arc::clone(&w1)).expect("register w1");
    let out = logged(|| engine.sweep(now + Duration::from_secs(1)));
    assert_eq!(gauge_pair(engine, "single"), ("1".into(), "0".into()));
    assert!(
        !out.contains("counts no worker"),
        "unreported joiner must keep staying worker counted without warning: {out}"
    );

    feed.publish(&queued_report(&[(0, 0), (1, 0)]));
    engine.admitted_loads(&Arc::clone(&loads.borrow()), now + Duration::from_secs(2));
    assert_eq!(gauge_pair(engine, "single"), ("2".into(), "0".into()));
}

#[test]
fn single_rolling_replacement_keeps_limit_counted() {
    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    let w0 = ready_worker(&url(0), MODEL);
    let id0 = registry.register(Arc::clone(&w0)).expect("register w0");

    let engine = enforced(&single_enforce_spec(4));
    engine.set_lists(HostLists::new(Arc::clone(&registry)));
    let (_feed, loads) = monitor(&queued_report(&[(0, 0), (1, 0)]));
    let snap = Arc::clone(&loads.borrow());
    let now = Instant::now();
    engine.admitted_loads(&snap, now);

    let gen1 = registry.generation(MODEL);
    warm_single(engine, MODEL, &gen1.single);
    assert_eq!(gauge_pair(engine, "single"), ("1".into(), "0".into()));
    drop(gen1);

    let w1 = ready_worker(&url(1), MODEL);
    registry.register(Arc::clone(&w1)).expect("register w1");
    registry.remove(&id0).expect("remove w0");
    let out = logged(|| engine.sweep(now + Duration::from_secs(1)));
    assert_eq!(gauge_pair(engine, "single"), ("1".into(), "0".into()));
    assert!(
        !out.contains("counts no worker"),
        "rolling replacement must keep limit counted without warning: {out}"
    );
}

#[test]
fn single_relabel_losing_required_label_evicts_worker() {
    let mut doc = single_enforce_spec(4);
    doc.view.labels = vec!["tier=gold".to_owned()];
    doc.bindings[0].labels = vec!["tier=gold".to_owned()];

    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    let w0 = tiered_worker(0, MODEL, "gold");
    let w1 = tiered_worker(1, MODEL, "gold");
    registry.register(Arc::clone(&w0)).expect("register w0");
    registry.register(Arc::clone(&w1)).expect("register w1");

    let engine = enforced(&doc);
    engine.set_lists(HostLists::new(Arc::clone(&registry)));
    let (_feed, loads) = monitor(&queued_report(&[(0, 0), (1, 0)]));
    let now = Instant::now();
    engine.admitted_loads(&Arc::clone(&loads.borrow()), now);

    let gen1 = registry.generation(MODEL);
    warm_single(engine, MODEL, &gen1.single);
    assert_eq!(gauge_pair(engine, "single"), ("2".into(), "0".into()));
    drop(gen1);

    let w1_silver = tiered_worker(1, MODEL, "silver");
    registry.register_or_replace(Arc::clone(&w1_silver));
    let out = logged(|| engine.sweep(now + Duration::from_secs(1)));
    assert_eq!(gauge_pair(engine, "single"), ("1".into(), "0".into()));
    assert!(
        !out.contains("counts no worker"),
        "relabel of one gold worker must keep survivor counted without warning: {out}"
    );
}

#[test]
fn single_address_reuse_across_models_drops_old_model_membership() {
    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    let a0 = ready_worker(&url(0), "model-a");
    let a1 = ready_worker(&url(1), "model-a");
    let b0 = ready_worker(&url(2), "model-b");
    registry.register(Arc::clone(&a0)).expect("register a0");
    let id_a1 = registry.register(Arc::clone(&a1)).expect("register a1");
    registry.register(Arc::clone(&b0)).expect("register b0");

    let engine = enforced(&single_enforce_spec(4));
    engine.set_lists(HostLists::new(Arc::clone(&registry)));
    let (_feed, loads) = monitor(&queued_report(&[(0, 0), (1, 0), (2, 0)]));
    let now = Instant::now();
    engine.admitted_loads(&Arc::clone(&loads.borrow()), now);

    let gen_a = registry.generation("model-a");
    let gen_b = registry.generation("model-b");
    warm_single(engine, "model-a", &gen_a.single);
    warm_single(engine, "model-b", &gen_b.single);
    assert_eq!(
        gauge_for(engine, "model-a", "single"),
        ("2".into(), "0".into())
    );
    assert_eq!(
        gauge_for(engine, "model-b", "single"),
        ("1".into(), "0".into())
    );
    drop((gen_a, gen_b));

    registry.remove(&id_a1).expect("remove a1");
    let b1 = ready_worker(&url(1), "model-b");
    registry.register(Arc::clone(&b1)).expect("register b1");

    let out = logged(|| engine.sweep(now + Duration::from_secs(1)));
    assert_eq!(
        gauge_for(engine, "model-a", "single"),
        ("1".into(), "0".into())
    );
    assert_eq!(
        gauge_for(engine, "model-b", "single"),
        ("2".into(), "0".into())
    );
    assert!(
        !out.contains("counts no worker"),
        "batched address reuse must restaff both models without warning: {out}"
    );
}

#[tokio::test(start_paused = true)]
async fn heard_event_restaffs_without_waiting_for_upkeep() {
    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    let w0 = ready_worker(&url(0), MODEL);
    let w1 = ready_worker(&url(1), MODEL);
    registry.register(Arc::clone(&w0)).expect("register w0");
    let id1 = registry.register(Arc::clone(&w1)).expect("register w1");

    let engine = enforced(&single_enforce_spec(4));
    let host = HostLists::new(Arc::clone(&registry));
    engine.set_registry(Arc::clone(&registry) as Arc<dyn RegistryMembers>);
    engine.set_lists(Arc::clone(&host) as Arc<dyn ModelLists>);
    let (_feed, loads) = monitor(&queued_report(&[(0, 0), (1, 0)]));
    engine.set_loads(loads);

    #[expect(
        clippy::disallowed_methods,
        reason = "test holds the task handle and aborts it before returning"
    )]
    let task = tokio::spawn(async move { engine.run().await });
    tokio::task::yield_now().await;

    let gen1 = registry.generation(MODEL);
    warm_single(engine, MODEL, &gen1.single);
    assert_eq!(gauge_pair(engine, "single"), ("2".into(), "0".into()));
    drop(gen1);

    let before_remove = tokio::time::Instant::now();
    let notified = host.on_call.notified();
    registry.remove(&id1).expect("remove w1");
    tokio::time::timeout(Duration::from_millis(500), notified)
        .await
        .expect("heard must restaff before the 1 s upkeep timer fires");
    tokio::task::yield_now().await;

    assert_eq!(
        tokio::time::Instant::now(),
        before_remove,
        "heard must restaff before the 1 s upkeep timer fires"
    );
    assert_eq!(gauge_pair(engine, "single"), ("1".into(), "0".into()));
    assert!(host.calls() >= 1, "heard must call role_lists_of");
    task.abort();
}

#[tokio::test(start_paused = true)]
async fn waiting_tickets_on_full_survivor_stay_held_across_sibling_leave() {
    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    let w0 = ready_worker(&url(0), MODEL);
    let w1 = ready_worker(&url(1), MODEL);
    registry.register(Arc::clone(&w0)).expect("register w0");
    let id1 = registry.register(Arc::clone(&w1)).expect("register w1");

    let engine = enforced(&single_enforce_spec(1));
    engine.set_lists(HostLists::new(Arc::clone(&registry)));
    let (feed, loads) = monitor(&queued_report(&[(0, 1), (1, 1)]));
    let now = tokio::time::Instant::now().into_std();
    engine.admitted_loads(&Arc::clone(&loads.borrow()), now);

    let gen1 = registry.generation(MODEL);
    let req = request(-100, 0, WorkerLists::Single(gen1.single.lent()));
    let Err(Unplaced::Held(t1)) = engine.place(&req) else {
        panic!("first request must wait behind full workers");
    };
    let Err(Unplaced::Held(t2)) = engine.place(&req) else {
        panic!("second request must wait behind full workers");
    };
    let mut fut1 = Box::pin(engine.turn(t1));
    let mut fut2 = Box::pin(engine.turn(t2));
    assert_eq!(poll_once(fut1.as_mut()), Poll::Pending);
    assert_eq!(poll_once(fut2.as_mut()), Poll::Pending);
    drop(gen1);

    registry.remove(&id1).expect("remove w1");
    engine.sweep(now + Duration::from_millis(200));

    assert_eq!(gauge_pair(engine, "single"), ("1".into(), "1".into()));
    assert_eq!(
        poll_once(fut1.as_mut()),
        Poll::Pending,
        "first ticket must stay held while survivor is full"
    );
    assert_eq!(
        poll_once(fut2.as_mut()),
        Poll::Pending,
        "second ticket must stay held while survivor is full"
    );

    tokio::time::advance(Duration::from_millis(1)).await;
    feed.publish(&queued_report(&[(0, 0)]));
    engine.admitted_loads(
        &Arc::clone(&loads.borrow()),
        now + Duration::from_millis(300),
    );
    assert_eq!(
        poll_once(fut1.as_mut()),
        Poll::Ready(Turn::Now),
        "first ticket turns once survivor frees"
    );
    assert_eq!(
        poll_once(fut2.as_mut()),
        Poll::Pending,
        "second ticket stays held for the single slot"
    );
}

#[test]
fn restaff_preserves_parked_sent_requests_booking() {
    use crate::tracking::Placed;

    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    let w0 = ready_worker(&url(0), MODEL);
    let w1 = ready_worker(&url(1), MODEL);
    let arr0: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w0)]);

    let engine = enforced(&sent_only_enforce_spec(1));
    engine.set_lists(HostLists::new(Arc::clone(&registry)));
    let now = Instant::now();

    let booking = {
        let pub0 = PublishedList::new(Arc::clone(&arr0));
        let req0 = PlaceRequest {
            priority: -100,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(pub0.lent()))
        };
        Placed::try_from(engine.place(&req0).expect("first booking passes"))
            .expect("owned booking on w0")
    };
    assert_eq!(gauge_pair(engine, "single"), ("1".into(), "1".into()));

    registry.register(Arc::clone(&w1)).expect("register w1");
    engine.sweep(now + Duration::from_secs(1));
    assert_eq!(gauge_pair(engine, "single"), ("1".into(), "0".into()));

    let booking1 = {
        let gen1 = registry.generation(MODEL);
        let req_w1 = PlaceRequest {
            priority: -100,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(gen1.single.lent()))
        };
        Placed::try_from(engine.place(&req_w1).expect("booking on w1 passes"))
            .expect("owned booking on w1")
    };

    let pub0_again = PublishedList::new(Arc::clone(&arr0));
    let req1 = PlaceRequest {
        priority: -100,
        ..PlaceRequest::of(MODEL, WorkerLists::Single(pub0_again.lent()))
    };
    assert!(
        matches!(engine.place(&req1), Err(Unplaced::Held(_))),
        "returning worker array must resume its parked sent.requests booking"
    );
    drop(booking1);
    drop(booking);
}

#[test]
fn pair_pools_stay_on_main_behavior() {
    let doc: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "p": { "filter": ["healthy"], "pick": "round-robin" },
            "d": { "filter": ["healthy"], "pick": "round-robin" },
        },
        "admissions": {
            "batch": {
                "load_limits": {
                    "prefill": [{ "limit": 4, "metrics": [{ "name": "load.queued" }, { "name": "sent.requests" }] }],
                    "decode": [{ "limit": 4, "metrics": [{ "name": "load.queued" }, { "name": "sent.requests" }] }],
                },
                "scheduler": {
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }],
                },
            }
        },
        "bindings": [{
            "plan": "pd-pair",
            "profile": { "prefill": "p", "decode": "d" },
            "admission": "batch",
        }],
    }))
    .expect("valid pair spec");

    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    let p0 = typed_worker(0, MODEL, WorkerType::Prefill);
    let d0 = typed_worker(1, MODEL, WorkerType::Decode);
    let d1 = typed_worker(2, MODEL, WorkerType::Decode);
    registry.register(Arc::clone(&p0)).expect("register p0");
    registry.register(Arc::clone(&d0)).expect("register d0");
    let id_d1 = registry.register(Arc::clone(&d1)).expect("register d1");

    let engine = enforced(&doc);
    let host = HostLists::new(Arc::clone(&registry));
    engine.set_lists(Arc::clone(&host) as Arc<dyn ModelLists>);
    let (_feed, loads) = monitor(&queued_report(&[(0, 0), (1, 0), (2, 0)]));
    let now = Instant::now();
    engine.admitted_loads(&Arc::clone(&loads.borrow()), now);

    let gen1 = registry.generation(MODEL);
    let classes = PartnerClasses::number(1, [&[0_u32][..]]);
    let lists = PairLists::of(gen1.prefill.lent(), gen1.decode.lent(), &classes, &Open);
    let req = request(-100, 0, WorkerLists::Pair(lists));
    let mut placed = engine.place(&req).expect("warm pair passes");
    placed.sent(Side::Prefill);
    placed.sent(Side::Decode);
    let ended = Outcome::reported(200, TransportClass::Ok);
    placed.ended(Side::Prefill, ended);
    placed.ended(Side::Decode, ended);
    drop(placed);
    engine.sweep(now);
    assert_eq!(gauge_pair(engine, "prefill"), ("1".into(), "0".into()));
    assert_eq!(gauge_pair(engine, "decode"), ("2".into(), "0".into()));
    drop(gen1);

    registry.remove(&id_d1).expect("remove d1");
    let doc_in_force = engine.in_force();
    let admitted = doc_in_force.spec.engine().admitted().expect("admitted");
    assert!(
        admitted.expired_single_pools().is_empty(),
        "pair rooms must stay SinglePool::Mixed and never enter expired_single_pools"
    );
    drop(doc_in_force);

    engine.sweep(now + Duration::from_secs(1));
    assert_eq!(
        host.calls(),
        0,
        "PR 1 must not restaff pair pools; role_lists_of must not be called"
    );
    assert_eq!(
        gauge_pair(engine, "prefill"),
        ("<missing>".into(), "<missing>".into())
    );
    assert_eq!(
        gauge_pair(engine, "decode"),
        ("<missing>".into(), "<missing>".into())
    );
}

#[test]
fn mixed_pool_zero_and_single_phase_prefill_stay_on_main_behavior() {
    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    let p0 = typed_worker(0, "pd-model", WorkerType::Prefill);
    let r0 = ready_worker(&url(1), "mixed-model");
    let p1 = typed_worker(2, "mixed-model", WorkerType::Prefill);
    registry.register(Arc::clone(&p0)).expect("register p0");
    registry.register(Arc::clone(&r0)).expect("register r0");
    registry.register(Arc::clone(&p1)).expect("register p1");

    let engine = enforced(&single_enforce_spec(4));
    let host = HostLists::new(Arc::clone(&registry));
    engine.set_lists(Arc::clone(&host) as Arc<dyn ModelLists>);
    let (_feed, loads) = monitor(&queued_report(&[(0, 0), (1, 0), (2, 0)]));
    let now = Instant::now();
    engine.admitted_loads(&Arc::clone(&loads.borrow()), now);

    let gen_pd = registry.generation("pd-model");
    warm_single(engine, "pd-model", &gen_pd.prefill);
    assert_eq!(
        gauge_for(engine, "pd-model", "single"),
        ("1".into(), "0".into())
    );
    drop(gen_pd);

    let gen_mixed = registry.generation("mixed-model");
    warm_single(engine, "mixed-model", &gen_mixed.single);
    warm_single(engine, "mixed-model", &gen_mixed.prefill);
    assert_eq!(
        gauge_for(engine, "mixed-model", "single"),
        ("2".into(), "0".into())
    );
    drop(gen_mixed);

    let r_extra = ready_worker(&url(3), "pd-model");
    registry.register(r_extra).expect("expire pd-model");
    let gen_pd2 = registry.generation("pd-model");
    warm_single(engine, "pd-model", &gen_pd2.single);
    drop(gen_pd2);
    let r_extra2 = ready_worker(&url(5), "pd-model");
    registry.register(r_extra2).expect("expire pd-model again");
    let m_extra = ready_worker(&url(4), "mixed-model");
    registry.register(m_extra).expect("expire mixed-model");

    engine.sweep(now + Duration::from_secs(1));
    assert_eq!(
        host.calls(),
        0,
        "non-regular and mixed pool 0 must stay on main behavior without restaffing"
    );
    assert_eq!(
        gauge_for(engine, "pd-model", "single"),
        ("<missing>".into(), "<missing>".into())
    );
    assert_eq!(
        gauge_for(engine, "mixed-model", "single"),
        ("<missing>".into(), "<missing>".into())
    );
}

#[test]
fn last_worker_leaving_and_empty_wildcard_stay_on_main_behavior() {
    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    let w0 = ready_worker(&url(0), MODEL);
    let id0 = registry.register(Arc::clone(&w0)).expect("register w0");

    let engine = enforced(&single_enforce_spec(4));
    let host = HostLists::new(Arc::clone(&registry));
    host.hand_empty.store(true, Ordering::SeqCst);
    engine.set_lists(Arc::clone(&host) as Arc<dyn ModelLists>);
    let (_feed, loads) = monitor(&queued_report(&[(0, 0)]));
    let now = Instant::now();
    engine.admitted_loads(&Arc::clone(&loads.borrow()), now);

    let gen1 = registry.generation(MODEL);
    warm_single(engine, MODEL, &gen1.single);
    assert_eq!(gauge_pair(engine, "single"), ("1".into(), "0".into()));
    drop(gen1);

    let empty_list = PublishedList::new(Arc::from([]));
    let empty_req = PlaceRequest {
        priority: -100,
        ..PlaceRequest::of("never-served", WorkerLists::Single(empty_list.lent()))
    };
    assert!(engine.place(&empty_req).is_err());
    drop(empty_list);

    registry.remove(&id0).expect("remove last worker");
    let out = logged(|| engine.sweep(now + Duration::from_secs(1)));
    assert_eq!(
        host.calls(),
        1,
        "only the previously regular model is asked"
    );
    assert!(
        out.contains("counts no worker"),
        "last worker leaving must warn as on main: {out}"
    );
    assert_eq!(
        gauge_pair(engine, "single"),
        ("<missing>".into(), "<missing>".into())
    );
    assert_eq!(
        gauge_for(engine, "never-served", "single"),
        ("<missing>".into(), "<missing>".into())
    );
}

#[tokio::test(start_paused = true)]
async fn panic_during_sweep_restaff_still_runs_admitted_and_ticket_sweeps() {
    #[derive(Debug)]
    struct DropsLoudly(Arc<AtomicBool>);
    impl RequestCompletionSink for DropsLoudly {
        fn request_completed(&self, _worker: &dyn Worker) {}
    }
    impl Drop for DropsLoudly {
        fn drop(&mut self) {
            assert!(
                !self.0.load(Ordering::SeqCst),
                "simulated worker drop panic during restaff"
            );
        }
    }

    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    let armed = Arc::new(AtomicBool::new(false));
    let w_a0 = ready_worker(&url(0), MODEL);
    w_a0.set_completion_sink(Some(Arc::new(DropsLoudly(Arc::clone(&armed)))));
    let id_a0 = registry.register(w_a0).expect("register w_a0");
    let w_a1 = ready_worker(&url(1), MODEL);
    registry.register(Arc::clone(&w_a1)).expect("register w_a1");

    let w_b = ready_worker(&url(2), "model-b");
    w_b.set_status(WorkerStatus::NotReady);
    registry.register(Arc::clone(&w_b)).expect("register w_b");

    let engine = enforced(&single_enforce_spec(4));
    engine.set_lists(HostLists::new(Arc::clone(&registry)));
    let now = Instant::now();
    let (_feed, loads) = monitor(&queued_report(&[(0, 0), (1, 0), (2, 0)]));
    engine.admitted_loads(&Arc::clone(&loads.borrow()), now);

    let gen_a = registry.generation(MODEL);
    warm_single(engine, MODEL, &gen_a.single);
    drop(gen_a);

    let gen_b = registry.generation("model-b");
    let req_b = PlaceRequest {
        priority: -100,
        ..PlaceRequest::of("model-b", WorkerLists::Single(gen_b.single.lent()))
    };
    let Err(Unplaced::Held(t_b)) = engine.place(&req_b) else {
        panic!("model-b must wait while w_b is NotReady");
    };
    let mut fut_b = Box::pin(engine.turn(t_b));
    assert_eq!(poll_once(fut_b.as_mut()), Poll::Pending);

    registry.remove(&id_a0).expect("remove w_a0");
    armed.store(true, Ordering::SeqCst);
    w_b.set_status(WorkerStatus::Ready);

    let before = engine.upkeep_faults();
    engine.sweep(now + Duration::from_secs(1));
    assert!(
        engine.upkeep_faults() > before,
        "caught restaff unwind must increment upkeep_faults"
    );
    assert_eq!(
        poll_once(fut_b.as_mut()),
        Poll::Ready(Turn::Now),
        "restaff panic must not skip admitted.swept and tickets.sweep"
    );
    drop(gen_b);
}

#[test]
fn panicking_provider_in_sweep_increments_faults_without_skipping_sweep() {
    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    let w0 = ready_worker(&url(0), MODEL);
    let id0 = registry.register(Arc::clone(&w0)).expect("register w0");

    let engine = enforced(&single_enforce_spec(4));
    engine.set_lists(Arc::new(PanickingLists));
    let (_feed, loads) = monitor(&queued_report(&[(0, 0)]));
    let now = Instant::now();
    engine.admitted_loads(&Arc::clone(&loads.borrow()), now);

    let gen1 = registry.generation(MODEL);
    warm_single(engine, MODEL, &gen1.single);
    drop(gen1);

    registry.remove(&id0).expect("remove w0");
    let before = engine.upkeep_faults();
    engine.sweep(now + Duration::from_secs(1));
    assert!(engine.upkeep_faults() > before);
    assert_eq!(
        gauge_pair(engine, "single"),
        ("<missing>".into(), "<missing>".into())
    );
}

#[tokio::test(start_paused = true)]
async fn admitted_swept_defers_wake_until_tickets_sweep() {
    let doc: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "s": { "filter": ["healthy"], "pick": "round-robin" },
            "p": { "filter": ["healthy"], "pick": "round-robin" },
            "d": { "filter": ["healthy"], "pick": "round-robin" },
        },
        "admissions": {
            "single_adm": {
                "load_limits": {
                    "single": [{ "limit": 1, "metrics": [{ "name": "load.queued" }, { "name": "sent.requests" }] }]
                },
                "scheduler": {
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }],
                },
            },
            "pair_adm": {
                "load_limits": {
                    "prefill": [{ "limit": 4, "metrics": [{ "name": "load.queued" }, { "name": "sent.requests" }] }],
                    "decode": [{ "limit": 4, "metrics": [{ "name": "load.queued" }, { "name": "sent.requests" }] }],
                },
                "scheduler": {
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }],
                },
            }
        },
        "bindings": [
            { "match": { "model": "model-single" }, "profile": "s", "admission": "single_adm" },
            { "match": { "model": "model-pair" }, "plan": "pd-pair", "profile": { "prefill": "p", "decode": "d" }, "admission": "pair_adm" },
        ],
    }))
    .expect("valid mixed spec");

    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    let s0 = ready_worker(&url(0), "model-single");
    let s1 = ready_worker(&url(1), "model-single");
    registry.register(Arc::clone(&s0)).expect("register s0");
    let id_s1 = registry.register(Arc::clone(&s1)).expect("register s1");

    let p0_inner = typed_worker(2, "model-pair", WorkerType::Prefill);
    let mask = Arc::new(AtomicU8::new(0));
    let mask_drop = Arc::clone(&mask);
    let p0 = panicking_reads_with(
        Arc::clone(&p0_inner),
        Arc::clone(&mask),
        Arc::new(move || mask_drop.store(0, Ordering::SeqCst)),
    );
    let d0 = typed_worker(3, "model-pair", WorkerType::Decode);
    d0.set_status(WorkerStatus::NotReady);
    registry.register(p0).expect("register p0");
    registry.register(Arc::clone(&d0)).expect("register d0");

    let engine = enforced(&doc);
    engine.set_lists(HostLists::new(Arc::clone(&registry)));
    let now = tokio::time::Instant::now().into_std();
    let (_feed, loads) = monitor(&queued_report(&[(0, 0), (1, 0), (2, 3), (3, 3)]));
    engine.admitted_loads(&Arc::clone(&loads.borrow()), now);

    let gen_s = registry.generation("model-single");
    warm_single(engine, "model-single", &gen_s.single);
    drop(gen_s);

    let gen_p = registry.generation("model-pair");
    let classes = PartnerClasses::number(1, [&[0_u32][..]]);
    let pair_lists = PairLists::of(gen_p.prefill.lent(), gen_p.decode.lent(), &classes, &Open);
    let req_p = PlaceRequest {
        priority: -100,
        ..PlaceRequest::of("model-pair", WorkerLists::Pair(pair_lists))
    };
    let Err(Unplaced::Held(ticket)) = engine.place(&req_p) else {
        panic!("not-ready decode must hold pair ticket");
    };
    let mut fut = Box::pin(engine.turn(ticket));
    assert_eq!(poll_once(fut.as_mut()), Poll::Pending);

    registry.remove(&id_s1).expect("remove s1");
    d0.set_status(WorkerStatus::Ready);
    p0_inner.set_status(WorkerStatus::NotReady);
    mask.store(PANIC_ROUTING_STATE, Ordering::SeqCst);

    engine.sweep(now + Duration::from_secs(1));
    assert_eq!(
        mask.load(Ordering::SeqCst),
        0,
        "p0 routing_state panic must fire during restaff and clear before admitted.swept retry"
    );
    assert_eq!(
        poll_once(fut.as_mut()),
        Poll::Pending,
        "admitted_swept must defer wakes until admitted.swept retries p0"
    );

    p0_inner.set_status(WorkerStatus::Ready);
    engine.sweep(now + Duration::from_secs(2));
    assert_eq!(
        poll_once(fut.as_mut()),
        Poll::Ready(Turn::Now),
        "ticket turns once p0 is ready"
    );
    drop(gen_p);
}

#[test]
fn default_role_lists_of_returns_false_and_keeps_main_behavior() {
    #[derive(Debug)]
    struct DefaultOnly;
    impl ModelLists for DefaultOnly {
        fn lists_of(&self, _model: &str, _hand: &mut dyn FnMut(LentList<'_>)) {}
    }

    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    let w0 = ready_worker(&url(0), MODEL);
    let w1 = ready_worker(&url(1), MODEL);
    registry.register(Arc::clone(&w0)).expect("register w0");
    let id1 = registry.register(Arc::clone(&w1)).expect("register w1");

    let provider = DefaultOnly;
    assert!(!provider.role_lists_of(MODEL, Role::Single, &mut |_| {}));

    let engine = enforced(&single_enforce_spec(4));
    engine.set_lists(Arc::new(provider));
    let (_feed, loads) = monitor(&queued_report(&[(0, 0), (1, 0)]));
    let now = Instant::now();
    engine.admitted_loads(&Arc::clone(&loads.borrow()), now);

    let gen1 = registry.generation(MODEL);
    warm_single(engine, MODEL, &gen1.single);
    drop(gen1);

    registry.remove(&id1).expect("remove w1");
    engine.sweep(now + Duration::from_secs(1));
    assert_eq!(
        gauge_pair(engine, "single"),
        ("<missing>".into(), "<missing>".into())
    );
}

#[tokio::test(start_paused = true)]
async fn non_quiescent_room_pruned_by_unrelated_join_recovers_on_restaff() {
    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    let w0 = ready_worker(&url(0), MODEL);
    let w1 = ready_worker(&url(1), MODEL);
    let u0 = ready_worker(&url(2), "other-model");
    registry.register(Arc::clone(&w0)).expect("register w0");
    let id1 = registry.register(Arc::clone(&w1)).expect("register w1");
    registry.register(Arc::clone(&u0)).expect("register u0");

    let engine = enforced(&single_enforce_spec(1));
    engine.set_lists(HostLists::new(Arc::clone(&registry)));
    let now = tokio::time::Instant::now().into_std();
    let (_feed, loads) = monitor(&queued_report(&[(0, 1), (1, 1), (2, 0)]));
    engine.admitted_loads(&Arc::clone(&loads.borrow()), now);

    let gen_m = registry.generation(MODEL);
    let req = request(-100, 0, WorkerLists::Single(gen_m.single.lent()));
    let Err(Unplaced::Held(t1)) = engine.place(&req) else {
        panic!("full model must hold first ticket");
    };
    let Err(Unplaced::Held(t2)) = engine.place(&req) else {
        panic!("full model must hold second ticket");
    };
    let mut fut1 = Box::pin(engine.turn(t1));
    let mut fut2 = Box::pin(engine.turn(t2));
    assert_eq!(poll_once(fut1.as_mut()), Poll::Pending);
    assert_eq!(poll_once(fut2.as_mut()), Poll::Pending);
    drop(gen_m);

    registry.remove(&id1).expect("remove w1");
    let gen_u = registry.generation("other-model");
    warm_single(engine, "other-model", &gen_u.single);
    assert_eq!(gauge_pair(engine, "single"), ("0".into(), "1".into()));

    engine.sweep(now + Duration::from_secs(1));
    assert_eq!(gauge_pair(engine, "single"), ("1".into(), "1".into()));
    assert_eq!(poll_once(fut2.as_mut()), Poll::Pending);
    drop(gen_u);
}
