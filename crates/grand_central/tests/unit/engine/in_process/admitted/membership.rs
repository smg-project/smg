use std::{
    collections::HashMap,
    future::Future,
    io,
    pin::Pin,
    sync::{
        atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering},
        Arc,
    },
    task::{Context, Poll, Wake, Waker},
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
    test_support::{
        count_worker_reads, no_health_check, panicking_reads, panicking_reads_with, ready_worker,
        PANIC_METADATA, PANIC_ROUTING_STATE, PANIC_URL,
    },
    worker::{WorkerLoadResponse, WorkerStatus, WorkerType},
};

use super::{monitor, request, stock, url, Open, MODEL};
use crate::{
    document::spec::{Admission, AppliedSpec, PolicySpec},
    engine::{
        decision_engine::DecisionEngine,
        framework::admission::DeferredDrops,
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
}

impl HostLists {
    fn new(registry: Arc<WorkerRegistry<RoleLists>>) -> Arc<Self> {
        Arc::new(Self {
            registry,
            calls: AtomicUsize::new(0),
            hand_empty: AtomicBool::new(false),
            empty: PublishedList::new(Arc::from([])),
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
async fn heard_event_does_not_wake_paired_ticket_against_panicking_prefill() {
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
                    "queues": [{ "priority": -1, "size": 8, "timeout_ms": 5000 }],
                },
            },
            "pair_adm": {
                "load_limits": {
                    "prefill": [{ "limit": 4, "metrics": [{ "name": "load.queued" }, { "name": "sent.requests" }] }],
                    "decode": [{ "limit": 4, "metrics": [{ "name": "load.queued" }, { "name": "sent.requests" }] }],
                },
                "scheduler": {
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{ "priority": -1, "size": 8, "timeout_ms": 5000 }],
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
    let p0 = panicking_reads(Arc::clone(&p0_inner), Arc::clone(&mask));
    let d0 = typed_worker(3, "model-pair", WorkerType::Decode);
    d0.set_status(WorkerStatus::NotReady);
    registry.register(p0).expect("register p0");
    registry.register(Arc::clone(&d0)).expect("register d0");

    let engine = enforced(&doc);
    let host = HostLists::new(Arc::clone(&registry));
    engine.set_registry(Arc::clone(&registry) as Arc<dyn RegistryMembers>);
    engine.set_lists(Arc::clone(&host) as Arc<dyn ModelLists>);
    let (_feed, loads) = monitor(&queued_report(&[(0, 0), (1, 0), (2, 3), (3, 3)]));
    engine.set_loads(loads);

    #[expect(
        clippy::disallowed_methods,
        reason = "test holds the task handle and aborts it before returning"
    )]
    let task = tokio::spawn(async move { engine.run().await });
    tokio::task::yield_now().await;

    let gen_s = registry.generation("model-single");
    warm_single(engine, "model-single", &gen_s.single);
    assert_eq!(
        gauge_for(engine, "model-single", "single"),
        ("2".into(), "0".into())
    );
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

    d0.set_status(WorkerStatus::Ready);
    p0_inner.set_status(WorkerStatus::NotReady);
    mask.store(PANIC_ROUTING_STATE, Ordering::SeqCst);
    registry.remove(&id_s1).expect("remove s1");
    tokio::time::advance(Duration::from_millis(200)).await;
    tokio::task::yield_now().await;

    assert_eq!(
        poll_once(fut.as_mut()),
        Poll::Pending,
        "heard must not wake paired ticket against panicking prefill"
    );
    assert_eq!(
        host.calls(),
        0,
        "heard must not run event-driven restaff in sweep-only mode"
    );

    mask.store(0, Ordering::SeqCst);
    tokio::time::advance(Duration::from_secs(1)).await;
    tokio::task::yield_now().await;
    assert!(host.calls() >= 1, "upkeep sweep must restaff model-single");
    assert_eq!(
        gauge_for(engine, "model-single", "single"),
        ("1".into(), "0".into())
    );
    assert_eq!(
        poll_once(fut.as_mut()),
        Poll::Pending,
        "sweep must read p0 before waking paired ticket"
    );
    task.abort();
    drop(gen_p);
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
    type Order = Arc<Mutex<Vec<&'static str>>>;
    #[derive(Debug)]
    struct DropsLoudly(Order);
    impl RequestCompletionSink for DropsLoudly {
        fn request_completed(&self, _worker: &dyn Worker) {}
    }
    impl Drop for DropsLoudly {
        fn drop(&mut self) {
            self.0.lock().push("drop");
            panic!("simulated worker drop panic during restaff");
        }
    }
    struct LogsWake(Order);
    impl Wake for LogsWake {
        fn wake(self: Arc<Self>) {
            self.0.lock().push("wake");
        }
    }

    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    let order = Order::default();
    let w_a0 = ready_worker(&url(0), MODEL);
    w_a0.set_completion_sink(Some(Arc::new(DropsLoudly(Arc::clone(&order)))));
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
    let waker = Waker::from(Arc::new(LogsWake(Arc::clone(&order))));
    let polled = fut_b.as_mut().poll(&mut Context::from_waker(&waker));
    assert_eq!(polled, Poll::Pending);

    registry.remove(&id_a0).expect("remove w_a0");
    w_b.set_status(WorkerStatus::Ready);

    let before = engine.upkeep_faults();
    engine.upkeep(now + Duration::from_secs(1));
    assert_eq!(engine.upkeep_faults(), before + 1, "the drop's panic");
    assert_eq!(
        *order.lock(),
        ["wake", "drop"],
        "a restaffed room's workers drop behind the ticket wakes"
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
async fn a_restaff_wakes_no_ticket_before_a_panicked_read_is_retried() {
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

    let mut drops = DeferredDrops::default();
    engine.restaff_unlisted(&engine.in_force(), now, &mut drops);
    assert!(drops.reopened, "d0 opened against the room p0 last had");
    assert_eq!(
        poll_once(fut.as_mut()),
        Poll::Pending,
        "a restaff must leave the wake to the ticket sweep"
    );
    drop(drops);
    assert_eq!(mask.load(Ordering::SeqCst), 0, "p0's read panicked");
    engine.sweep(now + Duration::from_secs(1));
    assert_eq!(
        poll_once(fut.as_mut()),
        Poll::Pending,
        "the sweep retries p0 before it wakes tickets"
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

#[test]
fn a_refused_provider_drops_with_no_engine_lock_held() {
    #[derive(Debug)]
    struct LogsDrop(&'static InProcess, Arc<Mutex<Vec<bool>>>);
    impl ModelLists for LogsDrop {
        fn lists_of(&self, _model: &str, _hand: &mut dyn FnMut(LentList<'_>)) {}
    }
    impl Drop for LogsDrop {
        fn drop(&mut self) {
            self.1.lock().push(self.0.telling.is_locked());
        }
    }

    let engine = enforced(&single_enforce_spec(4));
    let locked = Arc::new(Mutex::new(Vec::new()));
    engine.set_lists(Arc::new(PanickingLists));
    engine.set_lists(Arc::new(LogsDrop(engine, Arc::clone(&locked))));
    assert_eq!(*locked.lock(), [false], "one drop, past `telling`");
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

#[derive(Debug)]
struct DualRegularLists {
    http: PublishedList,
    grpc: PublishedList,
    all: Arc<[Arc<dyn Worker>]>,
}

impl Generation for DualRegularLists {
    fn of(members: Arc<[Arc<dyn Worker>]>) -> Self {
        let pick = |mode: ConnectionMode| -> PublishedList {
            let workers: Arc<[Arc<dyn Worker>]> = members
                .iter()
                .filter(|w| *w.connection_mode() == mode)
                .cloned()
                .collect();
            PublishedList::new(workers)
        };
        Self {
            http: pick(ConnectionMode::Http),
            grpc: pick(ConnectionMode::Grpc),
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

fn grpc_regular_worker(at: usize, model: &str) -> Arc<dyn Worker> {
    let worker = <BasicWorkerBuilder>::new(url(at))
        .connection_mode(ConnectionMode::Grpc)
        .worker_type(WorkerType::Regular)
        .health_config(no_health_check())
        .model(ModelCard::new(model))
        .build();
    worker.set_status(WorkerStatus::Ready);
    Arc::new(worker)
}

#[test]
fn pending_room_expiring_during_batch_collection_survives_and_restaffs_on_next_sweep() {
    #[derive(Debug)]
    struct ExpireBDuringA {
        registry: Arc<WorkerRegistry<RoleLists>>,
        id_b1: Mutex<Option<smg_worker::registry::WorkerId>>,
    }

    impl ModelLists for ExpireBDuringA {
        fn lists_of(&self, _model: &str, _hand: &mut dyn FnMut(LentList<'_>)) {}

        fn role_lists_of(
            &self,
            model: &str,
            role: Role,
            hand: &mut dyn FnMut(LentList<'_>),
        ) -> bool {
            if role != Role::Single {
                return false;
            }
            if model == "model-a" {
                if let Some(id) = self.id_b1.lock().take() {
                    self.registry.remove(&id).expect("remove b1 during A scan");
                }
            }
            let gen = self.registry.generation(model);
            if !gen.single.workers().is_empty() {
                hand(gen.single.lent());
            }
            true
        }
    }

    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    let a0 = ready_worker(&url(0), "model-a");
    let a1 = ready_worker(&url(1), "model-a");
    let b0 = ready_worker(&url(2), "model-b");
    let b1 = ready_worker(&url(3), "model-b");
    let c0 = ready_worker(&url(4), "model-c");
    registry.register(Arc::clone(&a0)).expect("register a0");
    let id_a1 = registry.register(Arc::clone(&a1)).expect("register a1");
    registry.register(Arc::clone(&b0)).expect("register b0");
    let id_b1 = registry.register(Arc::clone(&b1)).expect("register b1");
    registry.register(Arc::clone(&c0)).expect("register c0");

    let engine = enforced(&single_enforce_spec(4));
    engine.set_lists(Arc::new(ExpireBDuringA {
        registry: Arc::clone(&registry),
        id_b1: Mutex::new(Some(id_b1)),
    }));
    let (_feed, loads) = monitor(&queued_report(&[
        (0, 0),
        (1, 0),
        (2, 0),
        (3, 0),
        (4, 0),
        (5, 0),
    ]));
    let now = Instant::now();
    engine.admitted_loads(&Arc::clone(&loads.borrow()), now);

    let gen_a = registry.generation("model-a");
    let gen_b = registry.generation("model-b");
    warm_single(engine, "model-a", &gen_a.single);
    warm_single(engine, "model-b", &gen_b.single);
    drop((gen_a, gen_b));

    registry.remove(&id_a1).expect("remove a1");
    engine.sweep(now + Duration::from_secs(1));
    assert_eq!(
        gauge_for(engine, "model-a", "single"),
        ("1".into(), "0".into())
    );
    assert_eq!(
        gauge_for(engine, "model-b", "single"),
        ("0".into(), "1".into()),
        "model-b expiring between scan and join must stay retained via pending_restaff"
    );

    engine.sweep(now + Duration::from_secs(2));
    assert_eq!(
        gauge_for(engine, "model-b", "single"),
        ("1".into(), "0".into()),
        "next sweep must restaff retained pending room model-b"
    );

    let b2 = ready_worker(&url(5), "model-b");
    let id_b2 = registry.register(Arc::clone(&b2)).expect("register b2");
    let gen_c = registry.generation("model-c");
    warm_single(engine, "model-c", &gen_c.single);
    assert_eq!(
        gauge_for(engine, "model-b", "single"),
        ("0".into(), "1".into()),
        "unrelated request cold join must retain model-b via pending_restaff"
    );
    engine.sweep(now + Duration::from_secs(3));
    assert_eq!(
        gauge_for(engine, "model-b", "single"),
        ("2".into(), "0".into())
    );
    let _ = (id_b2, gen_c);
}

#[test]
fn superseded_batch_token_does_not_rebind_newer_registration_booking() {
    #[derive(Debug)]
    struct ReassignDuringA {
        registry: Arc<WorkerRegistry<RoleLists>>,
        engine: &'static InProcess,
        id_old: Mutex<Option<smg_worker::registry::WorkerId>>,
        booked: Mutex<Option<crate::tracking::Placed>>,
    }

    impl ModelLists for ReassignDuringA {
        fn lists_of(&self, _model: &str, _hand: &mut dyn FnMut(LentList<'_>)) {}

        fn role_lists_of(
            &self,
            model: &str,
            role: Role,
            hand: &mut dyn FnMut(LentList<'_>),
        ) -> bool {
            if role != Role::Single {
                return false;
            }
            let gen = self.registry.generation(model);
            if !gen.single.workers().is_empty() {
                hand(gen.single.lent());
            }
            drop(gen);
            if model == "model-a" {
                if let Some(id_old) = self.id_old.lock().take() {
                    self.registry.remove(&id_old).expect("remove old from A");
                    let w_new = ready_worker(&url(0), "model-b");
                    self.registry.register(w_new).expect("register new on B");
                    let gen_b = self.registry.generation("model-b");
                    let req_b = PlaceRequest {
                        priority: -100,
                        ..PlaceRequest::of("model-b", WorkerLists::Single(gen_b.single.lent()))
                    };
                    let placed = crate::tracking::Placed::try_from(
                        self.engine.place(&req_b).expect("book B on w_new"),
                    )
                    .expect("owned booking on w_new");
                    *self.booked.lock() = Some(placed);
                }
            }
            true
        }
    }

    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    let w_old = ready_worker(&url(0), "model-a");
    let w_a1 = ready_worker(&url(1), "model-a");
    let id_old = registry.register(Arc::clone(&w_old)).expect("register old");
    let id_a1 = registry.register(Arc::clone(&w_a1)).expect("register a1");

    let engine = enforced(&sent_only_enforce_spec(1));
    let provider = Arc::new(ReassignDuringA {
        registry: Arc::clone(&registry),
        engine,
        id_old: Mutex::new(Some(id_old)),
        booked: Mutex::new(None),
    });
    engine.set_lists(Arc::clone(&provider) as Arc<dyn ModelLists>);
    let now = Instant::now();

    let gen_a = registry.generation("model-a");
    warm_single(engine, "model-a", &gen_a.single);
    drop(gen_a);

    registry.remove(&id_a1).expect("remove a1");
    engine.sweep(now + Duration::from_secs(1));

    assert_eq!(
        gauge_for(engine, "model-b", "single"),
        ("1".into(), "1".into()),
        "superseded A token must not rebind w_new or erase B's sent.requests booking"
    );
    let gen_b = registry.generation("model-b");
    let probe = PlaceRequest {
        priority: -100,
        ..PlaceRequest::of("model-b", WorkerLists::Single(gen_b.single.lent()))
    };
    assert!(
        matches!(engine.place(&probe), Err(Unplaced::Held(_))),
        "B must stay at limit 1 while its booking is held"
    );

    engine.sweep(now + Duration::from_secs(2));
    assert_eq!(
        gauge_for(engine, "model-a", "single"),
        ("<missing>".into(), "<missing>".into()),
        "retained model-a retires once next sweep confirms zero workers"
    );
    assert_eq!(
        gauge_for(engine, "model-b", "single"),
        ("1".into(), "1".into())
    );
    drop(provider.booked.lock().take());
}

#[test]
fn dual_transport_request_join_still_restaffs_other_transport_list_on_sweep() {
    #[derive(Debug)]
    struct DualHostLists(Arc<WorkerRegistry<DualRegularLists>>);

    impl ModelLists for DualHostLists {
        fn lists_of(&self, _model: &str, _hand: &mut dyn FnMut(LentList<'_>)) {}

        fn role_lists_of(
            &self,
            model: &str,
            role: Role,
            hand: &mut dyn FnMut(LentList<'_>),
        ) -> bool {
            if role != Role::Single {
                return false;
            }
            let gen = self.0.generation(model);
            if !gen.http.workers().is_empty() {
                hand(gen.http.lent());
            }
            if !gen.grpc.workers().is_empty() {
                hand(gen.grpc.lent());
            }
            true
        }
    }

    let registry = Arc::new(WorkerRegistry::<DualRegularLists>::new());
    let h0 = ready_worker(&url(0), MODEL);
    let g0 = grpc_regular_worker(1, MODEL);
    registry.register(Arc::clone(&h0)).expect("register h0");
    registry.register(Arc::clone(&g0)).expect("register g0");

    let engine = enforced(&single_enforce_spec(4));
    engine.set_lists(Arc::new(DualHostLists(Arc::clone(&registry))));
    let (_feed, loads) = monitor(&queued_report(&[(0, 0), (1, 0), (2, 0)]));
    let now = Instant::now();
    engine.admitted_loads(&Arc::clone(&loads.borrow()), now);

    let gen1 = registry.generation(MODEL);
    warm_single(engine, MODEL, &gen1.http);
    warm_single(engine, MODEL, &gen1.grpc);
    assert_eq!(gauge_pair(engine, "single"), ("2".into(), "0".into()));
    drop(gen1);

    let h1 = ready_worker(&url(2), MODEL);
    registry.register(Arc::clone(&h1)).expect("register h1");
    let gen2 = registry.generation(MODEL);
    warm_single(engine, MODEL, &gen2.http);
    assert_eq!(
        gauge_pair(engine, "single"),
        ("2".into(), "0".into()),
        "HTTP cold join pruned dead gRPC list, leaving only HTTP workers counted before sweep"
    );
    drop(gen2);

    engine.sweep(now + Duration::from_secs(1));
    assert_eq!(
        gauge_pair(engine, "single"),
        ("3".into(), "0".into()),
        "pending_restaff must cause sweep to restaff gRPC workers alongside live HTTP list"
    );
}

#[test]
fn worker_metadata_panic_in_join_pool_does_not_abort_other_models_in_batch() {
    #[derive(Debug)]
    struct ArmPanicAfterHand {
        registry: Arc<WorkerRegistry<RoleLists>>,
        mask: Arc<AtomicU8>,
    }

    impl ModelLists for ArmPanicAfterHand {
        fn lists_of(&self, _model: &str, _hand: &mut dyn FnMut(LentList<'_>)) {}

        fn role_lists_of(
            &self,
            model: &str,
            role: Role,
            hand: &mut dyn FnMut(LentList<'_>),
        ) -> bool {
            if role != Role::Single {
                return false;
            }
            let gen = self.registry.generation(model);
            if !gen.single.workers().is_empty() {
                hand(gen.single.lent());
            }
            if model == "model-b" {
                self.mask.store(PANIC_METADATA, Ordering::SeqCst);
            }
            true
        }
    }

    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    let a0 = ready_worker(&url(0), "model-a");
    let a1 = ready_worker(&url(1), "model-a");
    let b0_inner = ready_worker(&url(2), "model-b");
    let mask = Arc::new(AtomicU8::new(0));
    let b0 = panicking_reads_with(Arc::clone(&b0_inner), Arc::clone(&mask), Arc::new(|| {}));
    let b1 = ready_worker(&url(3), "model-b");
    let c0 = ready_worker(&url(4), "model-c");
    let c1 = ready_worker(&url(5), "model-c");

    registry.register(Arc::clone(&a0)).expect("register a0");
    let id_a1 = registry.register(Arc::clone(&a1)).expect("register a1");
    registry.register(b0).expect("register b0");
    let id_b1 = registry.register(Arc::clone(&b1)).expect("register b1");
    registry.register(Arc::clone(&c0)).expect("register c0");
    let id_c1 = registry.register(Arc::clone(&c1)).expect("register c1");

    let engine = enforced(&single_enforce_spec(4));
    engine.set_lists(Arc::new(ArmPanicAfterHand {
        registry: Arc::clone(&registry),
        mask: Arc::clone(&mask),
    }));
    let (_feed, loads) = monitor(&queued_report(&[
        (0, 0),
        (1, 0),
        (2, 0),
        (3, 0),
        (4, 0),
        (5, 0),
    ]));
    let now = Instant::now();
    engine.admitted_loads(&Arc::clone(&loads.borrow()), now);

    let gen_a = registry.generation("model-a");
    let gen_b = registry.generation("model-b");
    let gen_c = registry.generation("model-c");
    warm_single(engine, "model-a", &gen_a.single);
    warm_single(engine, "model-b", &gen_b.single);
    warm_single(engine, "model-c", &gen_c.single);
    drop((gen_a, gen_b, gen_c));

    registry.remove(&id_a1).expect("remove a1");
    registry.remove(&id_b1).expect("remove b1");
    registry.remove(&id_c1).expect("remove c1");

    let before = engine.upkeep_faults();
    engine.sweep(now + Duration::from_secs(1));
    assert!(
        engine.upkeep_faults() > before,
        "caught join_pool metadata panic must increment upkeep_faults"
    );
    assert_eq!(
        gauge_for(engine, "model-a", "single"),
        ("1".into(), "0".into()),
        "model-a before panicking model-b must restaff"
    );
    assert_eq!(
        gauge_for(engine, "model-c", "single"),
        ("1".into(), "0".into()),
        "model-c after panicking model-b must restaff"
    );
    assert_eq!(
        gauge_for(engine, "model-b", "single"),
        ("<missing>".into(), "<missing>".into()),
        "single-list room whose only join panicked must retire instead of leaking"
    );
}

#[test]
fn partial_room_join_panic_keeps_pending_and_retries_on_next_sweep() {
    #[derive(Debug)]
    struct ArmGrpcPanicOnce {
        registry: Arc<WorkerRegistry<DualRegularLists>>,
        mask: Arc<AtomicU8>,
        armed: AtomicBool,
    }

    impl ModelLists for ArmGrpcPanicOnce {
        fn lists_of(&self, _model: &str, _hand: &mut dyn FnMut(LentList<'_>)) {}

        fn role_lists_of(
            &self,
            model: &str,
            role: Role,
            hand: &mut dyn FnMut(LentList<'_>),
        ) -> bool {
            if role != Role::Single {
                return false;
            }
            let gen = self.registry.generation(model);
            if !gen.http.workers().is_empty() {
                hand(gen.http.lent());
            }
            if !gen.grpc.workers().is_empty() {
                hand(gen.grpc.lent());
            }
            if !self.armed.swap(true, Ordering::SeqCst) {
                self.mask.store(PANIC_METADATA, Ordering::SeqCst);
            }
            true
        }
    }

    let registry = Arc::new(WorkerRegistry::<DualRegularLists>::new());
    let h0 = ready_worker(&url(0), MODEL);
    let h1 = ready_worker(&url(1), MODEL);
    let g0_inner = grpc_regular_worker(2, MODEL);
    let mask = Arc::new(AtomicU8::new(0));
    let mask_drop = Arc::clone(&mask);
    let g0 = panicking_reads_with(
        Arc::clone(&g0_inner),
        Arc::clone(&mask),
        Arc::new(move || mask_drop.store(0, Ordering::SeqCst)),
    );
    registry.register(Arc::clone(&h0)).expect("register h0");
    let id_h1 = registry.register(Arc::clone(&h1)).expect("register h1");
    registry.register(g0).expect("register g0");

    let engine = enforced(&single_enforce_spec(4));
    engine.set_lists(Arc::new(ArmGrpcPanicOnce {
        registry: Arc::clone(&registry),
        mask: Arc::clone(&mask),
        armed: AtomicBool::new(false),
    }));
    let (_feed, loads) = monitor(&queued_report(&[(0, 0), (1, 0), (2, 0)]));
    let now = Instant::now();
    engine.admitted_loads(&Arc::clone(&loads.borrow()), now);

    let gen1 = registry.generation(MODEL);
    warm_single(engine, MODEL, &gen1.http);
    warm_single(engine, MODEL, &gen1.grpc);
    assert_eq!(gauge_pair(engine, "single"), ("3".into(), "0".into()));
    drop(gen1);

    registry.remove(&id_h1).expect("remove h1");
    engine.sweep(now + Duration::from_secs(1));
    assert_eq!(
        gauge_pair(engine, "single"),
        ("1".into(), "0".into()),
        "HTTP list joined while gRPC join panicked"
    );

    engine.sweep(now + Duration::from_secs(2));
    assert_eq!(
        gauge_pair(engine, "single"),
        ("2".into(), "0".into()),
        "pending_restaff must retry failed gRPC list on next sweep"
    );
}

#[test]
fn change_traffic_change_keeps_single_pool_regular() {
    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    let w0 = ready_worker(&url(0), MODEL);
    let w1 = ready_worker(&url(1), MODEL);
    registry.register(Arc::clone(&w0)).expect("register w0");
    let id1 = registry.register(Arc::clone(&w1)).expect("register w1");

    let engine = enforced(&single_enforce_spec(4));
    engine.set_lists(HostLists::new(Arc::clone(&registry)));
    let (_feed, loads) = monitor(&queued_report(&[(0, 0), (1, 0), (2, 0)]));
    let now = Instant::now();
    engine.admitted_loads(&Arc::clone(&loads.borrow()), now);

    let gen1 = registry.generation(MODEL);
    warm_single(engine, MODEL, &gen1.single);
    drop(gen1);

    registry.remove(&id1).expect("remove w1");
    engine.sweep(now + Duration::from_secs(1));
    assert_eq!(gauge_pair(engine, "single"), ("1".into(), "0".into()));

    let gen2 = registry.generation(MODEL);
    warm_single(engine, MODEL, &gen2.single);
    drop(gen2);

    let w2 = ready_worker(&url(2), MODEL);
    registry.register(Arc::clone(&w2)).expect("register w2");
    engine.sweep(now + Duration::from_secs(2));
    assert_eq!(
        gauge_pair(engine, "single"),
        ("2".into(), "0".into()),
        "traffic on restaffed generation must keep SinglePool::Regular across next change"
    );
}

#[test]
fn spec_reload_propagates_has_lists_and_mixed_clears_pending_restaff() {
    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    let b0 = ready_worker(&url(0), "model-b");
    let b1 = ready_worker(&url(1), "model-b");
    let c0 = ready_worker(&url(2), "model-c");
    registry.register(Arc::clone(&b0)).expect("register b0");
    let id_b1 = registry.register(Arc::clone(&b1)).expect("register b1");
    registry.register(Arc::clone(&c0)).expect("register c0");

    let engine = enforced(&single_enforce_spec(4));
    engine.set_lists(HostLists::new(Arc::clone(&registry)));

    let mut gen2_doc = single_enforce_spec(4);
    gen2_doc.generation = 2;
    let catalog = StageRegistry::builtin().holding_requests().holding_labels();
    let gen2_spec = AppliedSpec::validate_in(&gen2_doc, &catalog, &[]).expect("gen2 spec");
    engine.apply(gen2_spec).expect("reload gen2 spec");

    let (_feed, loads) = monitor(&queued_report(&[(0, 0), (1, 0), (2, 0), (3, 0)]));
    let now = Instant::now();
    engine.admitted_loads(&Arc::clone(&loads.borrow()), now);

    let gen_b = registry.generation("model-b");
    warm_single(engine, "model-b", &gen_b.single);
    drop(gen_b);

    registry.remove(&id_b1).expect("remove b1");
    let gen_c = registry.generation("model-c");
    warm_single(engine, "model-c", &gen_c.single);
    assert_eq!(
        gauge_for(engine, "model-b", "single"),
        ("0".into(), "1".into()),
        "reloaded spec must retain pending room across unrelated join"
    );
    drop(gen_c);

    let prefill = typed_worker(3, "model-b", WorkerType::Prefill);
    let prefill_list = PublishedList::new(Arc::from([prefill]));
    let req = PlaceRequest {
        priority: 0,
        ..PlaceRequest::of("model-b", WorkerLists::Single(prefill_list.lent()))
    };
    let _ = engine.place(&req);
    drop(prefill_list);

    engine.sweep(now + Duration::from_secs(1));
    assert_eq!(
        gauge_for(engine, "model-b", "single"),
        ("<missing>".into(), "<missing>".into()),
        "transition to SinglePool::Mixed must clear pending_restaff so room can retire"
    );
}

/// Reads of another model's worker over four sweeps, beside a room that lost its last worker and
/// stays alive with requests waiting.
fn reads_beside_an_empty_room(
    provider: impl FnOnce(&Arc<WorkerRegistry<RoleLists>>) -> Arc<dyn ModelLists>,
) -> usize {
    let mut doc = single_enforce_spec(1);
    let admission = doc.admissions.get_mut("batch").expect("the admission");
    admission.scheduler.as_mut().expect("a scheduler").queues[0].timeout_ms = Some(20_000);

    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    let id0 = registry
        .register(ready_worker(&url(0), MODEL))
        .expect("register w0");
    let reads = Arc::new(AtomicUsize::new(0));
    let other = count_worker_reads(ready_worker(&url(2), "other-model"), Arc::clone(&reads));
    registry.register(other).expect("register other");

    let engine = enforced(&doc);
    engine.set_lists(provider(&registry));
    let now = tokio::time::Instant::now().into_std();
    let (_feed, loads) = monitor(&queued_report(&[(0, 1), (2, 0)]));
    engine.admitted_loads(&Arc::clone(&loads.borrow()), now);

    let gen_other = registry.generation("other-model");
    warm_single(engine, "other-model", &gen_other.single);
    let gen_m = registry.generation(MODEL);
    let req = request(-100, 0, WorkerLists::Single(gen_m.single.lent()));
    let mut waits = Vec::new();
    for _ in 0..8 {
        let Err(Unplaced::Held(ticket)) = engine.place(&req) else {
            panic!("a full worker must hold the request");
        };
        let mut wait = Box::pin(engine.turn(ticket));
        assert_eq!(poll_once(wait.as_mut()), Poll::Pending);
        waits.push(wait);
    }
    drop(gen_m);

    registry.remove(&id0).expect("remove the last worker");
    engine.sweep(now + Duration::from_secs(1));
    assert_eq!(gauge_pair(engine, "single"), ("0".into(), "1".into()));

    reads.store(0, Ordering::SeqCst);
    for second in 2..=5 {
        engine.sweep(now + Duration::from_secs(second));
    }
    let read = reads.load(Ordering::SeqCst);
    assert_eq!(
        gauge_pair(engine, "single"),
        ("0".into(), "1".into()),
        "the room must outlive the sweeps"
    );
    read
}

#[tokio::test(start_paused = true)]
async fn empty_surviving_room_does_not_force_join_restate_on_subsequent_sweeps() {
    #[derive(Debug)]
    struct NoAnswer;
    impl ModelLists for NoAnswer {
        fn lists_of(&self, _model: &str, _hand: &mut dyn FnMut(LentList<'_>)) {}
    }

    /// Its second worker panics once the first has joined, so no list ever stands.
    #[derive(Debug)]
    struct JoinBreaksOff {
        list: PublishedList,
        mask: Arc<AtomicU8>,
    }
    impl ModelLists for JoinBreaksOff {
        fn lists_of(&self, _model: &str, _hand: &mut dyn FnMut(LentList<'_>)) {}

        fn role_lists_of(
            &self,
            _model: &str,
            _role: Role,
            hand: &mut dyn FnMut(LentList<'_>),
        ) -> bool {
            self.mask.store(0, Ordering::SeqCst);
            hand(self.list.lent());
            self.mask.store(PANIC_URL, Ordering::SeqCst);
            true
        }
    }
    let mask = Arc::new(AtomicU8::new(0));
    let breaks = panicking_reads_with(
        ready_worker(&url(4), MODEL),
        Arc::clone(&mask),
        Arc::new(|| {}),
    );
    let list = PublishedList::new(Arc::from([ready_worker(&url(3), MODEL), breaks]));

    let reads = [
        reads_beside_an_empty_room(|registry| HostLists::new(Arc::clone(registry))),
        reads_beside_an_empty_room(|_| Arc::new(NoAnswer)),
        reads_beside_an_empty_room(|_| Arc::new(PanickingLists)),
        reads_beside_an_empty_room(|_| Arc::new(JoinBreaksOff { list, mask })),
    ];
    assert_eq!(
        reads, [4; 4],
        "one restate a sweep where the provider has no worker, no answer, a panic, a broken join"
    );
}
