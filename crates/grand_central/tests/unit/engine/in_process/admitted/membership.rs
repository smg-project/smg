use std::{
    collections::HashMap,
    fmt,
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
        PANIC_METADATA, PANIC_ONCE, PANIC_ROUTING_STATE, PANIC_URL,
    },
    worker::{WorkerLoadResponse, WorkerStatus, WorkerType},
};

use super::{monitor, request, stock, url, Open, MODEL};
use crate::{
    document::spec::{Admission, AppliedSpec, PolicySpec},
    engine::{
        decision_engine::DecisionEngine,
        in_process::{
            lists::{LentList, ModelLists, PublishedList},
            membership::Members as RegistryMembers,
            request::Ticket,
            unplaced::{Turn, Unplaced},
        },
        view::Role,
        InProcess, PairLists, PartnerClasses, PlaceRequest, WorkerLists,
    },
    stages::registry::StageRegistry,
    tracking::{
        lease::{Outcome, Side, TransportClass},
        Placed,
    },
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

fn single_beside_pair_spec() -> PolicySpec {
    serde_json::from_value(json!({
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
    .expect("valid mixed spec")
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
        "an address that moves between two models gives no warning: {out}"
    );
}

#[tokio::test(start_paused = true)]
async fn heard_event_does_not_wake_paired_ticket_against_panicking_prefill() {
    let doc = single_beside_pair_spec();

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
    tokio::time::advance(Duration::from_millis(50)).await;
    tokio::task::yield_now().await;

    assert_eq!(
        poll_once(fut.as_mut()),
        Poll::Pending,
        "heard must not wake paired ticket against panicking prefill"
    );
    assert_eq!(host.calls(), 0, "a registry event asks for no list");

    mask.store(0, Ordering::SeqCst);
    tokio::time::advance(Duration::from_secs(1)).await;
    tokio::task::yield_now().await;
    assert!(
        host.calls() >= 1,
        "the sweep asks for the single model's list"
    );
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
fn a_parked_booking_outlives_the_sweeps_list() {
    use Placed;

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
        admitted.rooms_to_ask().is_empty(),
        "no sweep asks for the lists of a pair"
    );
    drop(doc_in_force);

    engine.sweep(now + Duration::from_secs(1));
    assert_eq!(host.calls(), 0, "no sweep asks for the lists of a pair");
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
        "no sweep asks for a list that is not regular, or for a mixed room"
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
async fn a_drop_that_panics_in_a_sweep_costs_no_wake() {
    type Order = Arc<Mutex<Vec<&'static str>>>;
    #[derive(Debug)]
    struct DropsLoudly(Order);
    impl RequestCompletionSink for DropsLoudly {
        fn request_completed(&self, _worker: &dyn Worker) {}
    }
    impl Drop for DropsLoudly {
        fn drop(&mut self) {
            self.0.lock().push("drop");
            panic!("simulated worker drop panic during the sweep");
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
        "the workers that left drop behind the ticket wakes"
    );
    assert_eq!(
        poll_once(fut_b.as_mut()),
        Poll::Ready(Turn::Now),
        "a drop that panics must not skip the ticket sweep"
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
    assert_eq!(gauge_pair(engine, "single").0, "0", "w0 is not ready");
    engine.sweep(now + Duration::from_secs(2));
    assert_eq!(
        gauge_pair(engine, "single"),
        ("<missing>".into(), "<missing>".into())
    );
}

/// A pair's request waits on its decode, which turns ready as its prefill turns unready and its
/// readiness reads panic by `mask_bits`. Answers what the request reads behind one sweep.
fn turn_behind_one_sweep(mask_bits: u8, provider: bool) -> Poll<Turn> {
    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    let single = [0, 1].map(|at| ready_worker(&url(at), "model-single"));
    let [_, id_s1] = single.map(|worker| registry.register(worker).expect("a single worker"));
    let p0 = typed_worker(2, "model-pair", WorkerType::Prefill);
    let d0 = typed_worker(3, "model-pair", WorkerType::Decode);
    d0.set_status(WorkerStatus::NotReady);
    let mask = Arc::new(AtomicU8::new(0));
    let panics = panicking_reads(Arc::clone(&p0), Arc::clone(&mask));
    registry.register(panics).expect("register p0");
    registry.register(Arc::clone(&d0)).expect("register d0");

    let engine = enforced(&single_beside_pair_spec());
    if provider {
        engine.set_lists(HostLists::new(Arc::clone(&registry)));
    }
    let now = tokio::time::Instant::now().into_std();
    let (_feed, loads) = monitor(&queued_report(&[(0, 0), (1, 0), (2, 3), (3, 3)]));
    engine.admitted_loads(&Arc::clone(&loads.borrow()), now);
    let gen_s = registry.generation("model-single");
    warm_single(engine, "model-single", &gen_s.single);
    drop(gen_s);
    let gen_p = registry.generation("model-pair");
    let classes = PartnerClasses::number(1, [&[0_u32][..]]);
    let pair = PairLists::of(gen_p.prefill.lent(), gen_p.decode.lent(), &classes, &Open);
    let req = PlaceRequest {
        priority: -100,
        ..PlaceRequest::of("model-pair", WorkerLists::Pair(pair))
    };
    let Err(Unplaced::Held(ticket)) = engine.place(&req) else {
        panic!("a decode that is not ready must hold the request");
    };
    let mut wait = Box::pin(engine.turn(ticket));
    assert_eq!(poll_once(wait.as_mut()), Poll::Pending);

    registry.remove(&id_s1).expect("remove s1");
    d0.set_status(WorkerStatus::Ready);
    p0.set_status(WorkerStatus::NotReady);
    mask.store(mask_bits, Ordering::SeqCst);
    let before = engine.upkeep_faults();
    engine.sweep(now + Duration::from_secs(1));
    assert!(engine.upkeep_faults() > before, "p0's read panicked");
    let turn = poll_once(wait.as_mut());
    if turn.is_pending() {
        assert_eq!(mask.load(Ordering::SeqCst), 0, "p0's read recovered");
        p0.set_status(WorkerStatus::Ready);
        engine.sweep(now + Duration::from_secs(2));
        assert_eq!(poll_once(wait.as_mut()), Poll::Ready(Turn::Now));
    }
    turn
}

#[tokio::test(start_paused = true)]
async fn a_panicked_read_turns_the_pair_as_it_does_without_a_provider() {
    for mask in [PANIC_ROUTING_STATE | PANIC_ONCE, PANIC_ROUTING_STATE] {
        let turns = [true, false].map(|provider| turn_behind_one_sweep(mask, provider));
        assert_eq!(turns[0], turns[1], "mask {mask}");
    }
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
async fn an_unrelated_join_turns_no_waiter_past_a_full_worker() {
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
    assert_eq!(gauge_pair(engine, "single"), ("1".into(), "1".into()));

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
fn a_room_that_expires_during_the_scan_keeps_its_worker_until_the_next_sweep() {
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
        ("1".into(), "0".into()),
        "model-b expiring between scan and join keeps its member"
    );

    engine.sweep(now + Duration::from_secs(2));
    assert_eq!(
        gauge_for(engine, "model-b", "single"),
        ("1".into(), "0".into()),
        "the next sweep takes model-b's new list"
    );

    let b2 = ready_worker(&url(5), "model-b");
    let id_b2 = registry.register(Arc::clone(&b2)).expect("register b2");
    let gen_c = registry.generation("model-c");
    warm_single(engine, "model-c", &gen_c.single);
    assert_eq!(
        gauge_for(engine, "model-b", "single"),
        ("1".into(), "0".into()),
        "an unrelated request's list takes no member of model-b"
    );
    engine.sweep(now + Duration::from_secs(3));
    assert_eq!(
        gauge_for(engine, "model-b", "single"),
        ("2".into(), "0".into())
    );
    let _ = (id_b2, gen_c);
}

#[test]
fn a_superseded_answer_takes_no_address_from_a_newer_booking() {
    #[derive(Debug)]
    struct ReassignDuringA {
        registry: Arc<WorkerRegistry<RoleLists>>,
        engine: &'static InProcess,
        id_old: Mutex<Option<smg_worker::registry::WorkerId>>,
        booked: Mutex<Option<Placed>>,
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
                    let placed =
                        Placed::try_from(self.engine.place(&req_b).expect("book B on w_new"))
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
fn a_request_of_one_transport_leaves_the_other_to_the_sweep() {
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
        ("3".into(), "0".into()),
        "an HTTP list takes no gRPC member"
    );
    drop(gen2);

    engine.sweep(now + Duration::from_secs(1));
    assert_eq!(
        gauge_pair(engine, "single"),
        ("3".into(), "0".into()),
        "the sweep takes the gRPC list beside the live HTTP one"
    );
}

#[test]
fn a_join_that_panics_costs_its_own_room_alone() {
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
        "model-a, asked ahead of model-b, counts"
    );
    assert_eq!(
        gauge_for(engine, "model-c", "single"),
        ("1".into(), "0".into()),
        "model-c, asked behind model-b, counts"
    );
    assert_eq!(gauge_for(engine, "model-b", "single").0, "1", "b0 stays");
    engine.sweep(now + Duration::from_secs(2));
    assert_eq!(
        gauge_for(engine, "model-b", "single"),
        ("<missing>".into(), "<missing>".into()),
        "a room whose join panics twice retires"
    );
}

#[test]
fn a_join_that_panics_is_tried_again_at_the_next_sweep() {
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
        ("2".into(), "0".into()),
        "the workers that stand stay counted while the gRPC join panics"
    );

    engine.sweep(now + Duration::from_secs(2));
    assert_eq!(
        gauge_pair(engine, "single"),
        ("2".into(), "0".into()),
        "the next sweep takes the gRPC list"
    );
}

#[test]
fn a_room_is_asked_again_behind_traffic() {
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
        "a request on the sweep's list leaves the room to the next sweep"
    );
}

#[test]
fn a_reloaded_spec_keeps_its_rooms_and_a_mixed_room_goes() {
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
        ("1".into(), "0".into()),
        "a reloaded spec's room keeps its member across an unrelated join"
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
        "a mixed room keeps no expired list, and retires"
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
async fn an_empty_room_that_stays_costs_no_restate_of_the_fleet() {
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

struct Answers<F>(F);

impl<F> fmt::Debug for Answers<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Answers")
    }
}

impl<F> ModelLists for Answers<F>
where
    F: Fn(&str, &mut dyn FnMut(LentList<'_>)) + Send + Sync + 'static,
{
    fn lists_of(&self, _model: &str, _hand: &mut dyn FnMut(LentList<'_>)) {}

    fn role_lists_of(&self, model: &str, _role: Role, hand: &mut dyn FnMut(LentList<'_>)) -> bool {
        (self.0)(model, hand);
        true
    }
}

fn hand_all(lists: &[&PublishedList], hand: &mut dyn FnMut(LentList<'_>)) {
    for list in lists.iter().filter(|list| !list.workers().is_empty()) {
        hand(list.lent());
    }
}

fn booked_on(engine: &'static InProcess, model: &str, list: &PublishedList) -> Option<Placed> {
    let req = PlaceRequest {
        priority: -100,
        ..PlaceRequest::of(model, WorkerLists::Single(list.lent()))
    };
    let decision = engine.place(&req).ok()?;
    Some(Placed::try_from(decision).expect("an owned booking"))
}

/// A reader pins the list that a sweep's provider hands. Behind the answer its worker's address
/// goes to a new registration for `next`, which a request books. Answers the gauges of `next`.
fn gauges_behind_a_pinned_answer(next: &'static str) -> (String, String) {
    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    let first = [0, 1].map(|at| ready_worker(&url(at), "model-a"));
    let [id0, id1] = first.map(|worker| registry.register(worker).expect("a first worker"));
    let engine = enforced(&sent_only_enforce_spec(1));
    let booked = Arc::new(Mutex::new(None));
    let (reg, book, id0) = (
        Arc::clone(&registry),
        Arc::clone(&booked),
        Mutex::new(Some(id0)),
    );
    let answers = move |model: &str, hand: &mut dyn FnMut(LentList<'_>)| {
        hand_all(&[&reg.generation(model).single], hand);
        if let Some(id0) = id0.lock().take() {
            reg.remove(&id0).expect("remove w0");
            reg.register(ready_worker(&url(0), next))
                .expect("register the newer worker");
            *book.lock() = booked_on(engine, next, &reg.generation(next).single);
        }
    };
    engine.set_lists(Arc::new(Answers(answers)));
    let gen = registry.generation("model-a");
    warm_single(engine, "model-a", &gen.single);
    drop(gen);
    registry.remove(&id1).expect("remove w1");
    let pinned = registry.generation("model-a");

    engine.sweep(Instant::now() + Duration::from_secs(1));
    drop(pinned);
    let gauges = gauge_for(engine, next, "single");
    assert!(
        booked.lock().take().is_some(),
        "the newer worker was booked"
    );
    gauges
}

#[test]
fn a_pinned_older_answer_takes_no_address_from_a_newer_booking() {
    let gauges = gauges_behind_a_pinned_answer("model-a");
    assert_eq!(gauges, ("1".into(), "1".into()));
}

#[test]
fn a_pinned_older_answer_takes_no_address_from_another_models_booking() {
    let gauges = gauges_behind_a_pinned_answer("model-b");
    assert_eq!(gauges, ("1".into(), "1".into()));
}

const FLEET: &str = smg_worker::UNKNOWN_MODEL_ID;

/// The model's room and the fleet's, each warmed on two workers, of which the second has left.
/// Answers the id of the first.
fn model_beside_its_fleet() -> (
    Arc<WorkerRegistry<RoleLists>>,
    &'static InProcess,
    smg_worker::registry::WorkerId,
) {
    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    let first = [0, 1].map(|at| ready_worker(&url(at), MODEL));
    let [id0, id1] = first.map(|worker| registry.register(worker).expect("a first worker"));
    let engine = enforced(&sent_only_enforce_spec(1));
    engine.set_lists(HostLists::new(Arc::clone(&registry)));
    for model in [FLEET, MODEL] {
        let gen = registry.generation(model);
        warm_single(engine, model, &gen.single);
    }
    registry.remove(&id1).expect("remove w1");
    (registry, engine, id0)
}

/// A registry batch gives a model its new list at once, and the fleet its own at the end.
#[test]
fn a_fleet_list_behind_its_registry_batch_takes_no_address_from_an_earlier_booking() {
    let (registry, engine, id0) = model_beside_its_fleet();
    let now = Instant::now();
    let _booked = registry.batch_membership(2, || {
        registry.remove(&id0).expect("remove w0");
        registry
            .register(ready_worker(&url(0), MODEL))
            .expect("register the newer worker");
        let booked = booked_on(engine, MODEL, &registry.generation(MODEL).single);
        assert!(booked.is_some(), "a request books it ahead of the scan");
        engine.sweep(now + Duration::from_secs(1));
        assert_eq!(gauge_for(engine, MODEL, "single"), ("1".into(), "1".into()));
        assert_eq!(
            gauge_for(engine, FLEET, "single"),
            ("1".into(), "0".into()),
            "the fleet's room counts the worker that stands, and the model's room its booking"
        );
        booked
    });
    engine.sweep(now + Duration::from_secs(2));
    assert_eq!(gauge_for(engine, MODEL, "single"), ("1".into(), "1".into()));
    assert_eq!(
        gauge_for(engine, FLEET, "single").0,
        "1",
        "the fleet's room is staffed at the sweep behind the batch"
    );
}

#[test]
fn an_address_that_two_answers_name_stays_with_the_booked_worker() {
    let (registry, engine, id0) = model_beside_its_fleet();
    let _booked = registry.batch_membership(3, || {
        registry.remove(&id0).expect("remove w0");
        registry
            .register(ready_worker(&url(0), MODEL))
            .expect("register the newer worker");
        let booked = booked_on(engine, MODEL, &registry.generation(MODEL).single);
        registry
            .register(ready_worker(&url(2), MODEL))
            .expect("register w2, which expires the booked list");
        engine.sweep(Instant::now() + Duration::from_secs(1));
        let gen = registry.generation(MODEL);
        let second = booked_on(engine, MODEL, &gen.single);
        assert!(second.is_some(), "w2 has room");
        assert!(
            booked_on(engine, MODEL, &gen.single).is_none(),
            "both workers hold a booking"
        );
        [booked, second]
    });
}

#[test]
fn an_older_empty_answer_does_not_settle_a_room_joined_since() {
    let registry = Arc::new(WorkerRegistry::<DualRegularLists>::new());
    let first = [ready_worker(&url(0), MODEL), grpc_regular_worker(1, MODEL)];
    let ids = first.map(|worker| registry.register(worker).expect("a first worker"));
    let engine = enforced(&single_enforce_spec(4));
    let (_feed, loads) = monitor(&queued_report(&[(0, 0), (1, 0), (2, 0), (3, 0)]));
    let now = Instant::now();
    engine.admitted_loads(&Arc::clone(&loads.borrow()), now);
    let (reg, asked) = (Arc::clone(&registry), AtomicBool::new(false));
    let answers = move |model: &str, hand: &mut dyn FnMut(LentList<'_>)| {
        let gen = reg.generation(model);
        hand_all(&[&gen.http, &gen.grpc], hand);
        if !asked.swap(true, Ordering::SeqCst) {
            reg.register(ready_worker(&url(2), MODEL)).expect("h1");
            reg.register(grpc_regular_worker(3, MODEL)).expect("g1");
            warm_single(engine, MODEL, &reg.generation(MODEL).http);
        }
    };
    engine.set_lists(Arc::new(Answers(answers)));
    let gen = registry.generation(MODEL);
    warm_single(engine, MODEL, &gen.http);
    warm_single(engine, MODEL, &gen.grpc);
    drop(gen);
    for id in &ids {
        registry.remove(id).expect("remove a first worker");
    }
    engine.sweep(now + Duration::from_secs(1));
    engine.sweep(now + Duration::from_secs(2));
    assert_eq!(
        gauge_pair(engine, "single"),
        ("2".into(), "0".into()),
        "the gRPC worker counts too"
    );
}

#[test]
fn an_empty_answer_settles_its_room_beside_a_join_of_another() {
    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    let id_a = registry
        .register(ready_worker(&url(0), "model-a"))
        .expect("register a0");
    registry
        .register(ready_worker(&url(1), "model-b"))
        .expect("register b0");
    let engine = enforced(&sent_only_enforce_spec(1));
    let (reg, asked) = (Arc::clone(&registry), AtomicBool::new(false));
    let answers = move |model: &str, hand: &mut dyn FnMut(LentList<'_>)| {
        hand_all(&[&reg.generation(model).single], hand);
        if !asked.swap(true, Ordering::SeqCst) {
            reg.register(ready_worker(&url(2), "model-b")).expect("b1");
            warm_single(engine, "model-b", &reg.generation("model-b").single);
        }
    };
    engine.set_lists(Arc::new(Answers(answers)));
    for model in ["model-a", "model-b"] {
        let gen = registry.generation(model);
        warm_single(engine, model, &gen.single);
    }
    registry.remove(&id_a).expect("remove a0");
    let now = Instant::now();
    engine.sweep(now + Duration::from_secs(1));
    assert_eq!(
        gauge_for(engine, "model-a", "single"),
        ("<missing>".into(), "<missing>".into()),
        "a list of another room holds nothing up"
    );
    engine.sweep(now + Duration::from_secs(2));
    assert_eq!(
        gauge_for(engine, "model-a", "single"),
        ("<missing>".into(), "<missing>".into()),
        "the next answer settles the room, and it retires"
    );
}

#[test]
fn a_list_that_fails_to_convert_costs_no_list_that_converted() {
    let registry = Arc::new(WorkerRegistry::<DualRegularLists>::new());
    let mask = Arc::new(AtomicU8::new(0));
    let http = [0, 1].map(|at| ready_worker(&url(at), MODEL));
    let [_, id1] = http.map(|worker| registry.register(worker).expect("an HTTP worker"));
    let breaks = panicking_reads(grpc_regular_worker(2, MODEL), Arc::clone(&mask));
    registry.register(breaks).expect("register g0");
    let engine = enforced(&single_enforce_spec(4));
    let (_feed, loads) = monitor(&queued_report(&[(0, 0), (1, 0), (2, 0)]));
    let now = Instant::now();
    engine.admitted_loads(&Arc::clone(&loads.borrow()), now);
    let (reg, asked) = (Arc::clone(&registry), AtomicBool::new(false));
    let answers = move |model: &str, hand: &mut dyn FnMut(LentList<'_>)| {
        let gen = reg.generation(model);
        hand_all(&[&gen.http], hand);
        if !asked.swap(true, Ordering::SeqCst) {
            mask.store(PANIC_METADATA, Ordering::SeqCst);
        }
        hand_all(&[&gen.grpc], hand);
        mask.store(0, Ordering::SeqCst);
    };
    engine.set_lists(Arc::new(Answers(answers)));
    let gen = registry.generation(MODEL);
    warm_single(engine, MODEL, &gen.http);
    warm_single(engine, MODEL, &gen.grpc);
    drop(gen);
    registry.remove(&id1).expect("remove h1");

    engine.sweep(now + Duration::from_secs(1));
    assert_eq!(
        gauge_pair(engine, "single"),
        ("2".into(), "0".into()),
        "the workers that stand stay counted"
    );
    engine.sweep(now + Duration::from_secs(2));
    assert_eq!(
        gauge_pair(engine, "single"),
        ("2".into(), "0".into()),
        "the next sweep asks for the other again"
    );
}

/// No sweep asks a pair's room. Its list still counts while a reader pins it, and no longer.
#[test]
fn an_expired_list_of_a_room_never_asked_holds_up_no_regular_room() {
    for pinned in [false, true] {
        let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
        let pair = [(0, WorkerType::Prefill), (3, WorkerType::Decode)];
        let pair = pair.map(|(at, kind)| typed_worker(at, "model-pair", kind));
        let [id_p0, _] = pair.map(|worker| registry.register(worker).expect("a pair worker"));
        let single = [1, 2].map(|at| ready_worker(&url(at), "model-single"));
        let [_, id_s2] = single.map(|worker| registry.register(worker).expect("a single worker"));
        let engine = enforced(&single_beside_pair_spec());
        engine.set_lists(HostLists::new(Arc::clone(&registry)));
        let (_feed, loads) = monitor(&queued_report(&[(0, 0), (1, 0), (2, 0), (3, 0)]));
        let now = Instant::now();
        engine.admitted_loads(&Arc::clone(&loads.borrow()), now);
        let gen_s = registry.generation("model-single");
        warm_single(engine, "model-single", &gen_s.single);
        drop(gen_s);
        let gen_p = registry.generation("model-pair");
        let classes = PartnerClasses::number(1, [&[0_u32][..]]);
        let lists = PairLists::of(gen_p.prefill.lent(), gen_p.decode.lent(), &classes, &Open);
        let req = PlaceRequest {
            priority: -100,
            ..PlaceRequest::of("model-pair", WorkerLists::Pair(lists))
        };
        drop(engine.place(&req).expect("warm pair passes"));
        let reader = pinned.then(|| Arc::clone(&gen_p));
        drop(gen_p);

        registry.remove(&id_p0).expect("remove p0");
        registry
            .register(ready_worker(&url(0), "model-single"))
            .expect("register at p0's address");
        registry.remove(&id_s2).expect("remove s2");
        engine.sweep(now + Duration::from_secs(1));
        let staffed = ("2".to_owned(), "0".to_owned());
        let first = gauge_for(engine, "model-single", "single");
        assert_eq!(first, staffed, "pinned: {pinned}");
        drop(reader);
        engine.sweep(now + Duration::from_secs(2));
        assert_eq!(gauge_for(engine, "model-single", "single"), staffed);
    }
}

#[test]
fn an_answer_replaced_behind_its_reading_holds_up_no_other_room() {
    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    let first = [
        (0, "model-a"),
        (1, "model-a"),
        (2, "model-b"),
        (3, "model-b"),
    ];
    let first = first.map(|(at, model)| ready_worker(&url(at), model));
    let ids = first.map(|worker| registry.register(worker).expect("a first worker"));
    let [id_a0, id_a1, _, id_b3] = ids;
    let engine = enforced(&sent_only_enforce_spec(1));
    let (reg, id_a0) = (Arc::clone(&registry), Mutex::new(Some(id_a0)));
    let answers = move |model: &str, hand: &mut dyn FnMut(LentList<'_>)| {
        hand_all(&[&reg.generation(model).single], hand);
        if let Some(id_a0) = id_a0.lock().take() {
            assert_eq!(model, "model-a", "it is asked first");
            reg.remove(&id_a0).expect("remove a0");
            reg.register(ready_worker(&url(0), "model-b"))
                .expect("register at a0's address");
            reg.register(ready_worker(&url(4), "model-a"))
                .expect("register a4");
        }
    };
    engine.set_lists(Arc::new(Answers(answers)));
    for model in ["model-a", "model-b"] {
        let gen = registry.generation(model);
        warm_single(engine, model, &gen.single);
    }
    registry.remove(&id_a1).expect("remove a1");
    registry.remove(&id_b3).expect("remove b3");
    let now = Instant::now();
    engine.sweep(now + Duration::from_secs(1));
    assert_eq!(
        gauge_for(engine, "model-b", "single"),
        ("2".into(), "0".into()),
        "the batch holds a0's workers, and its list has expired all the same"
    );
    engine.sweep(now + Duration::from_secs(2));
    assert_eq!(
        gauge_for(engine, "model-a", "single"),
        ("1".into(), "0".into()),
        "the room of the replaced answer is asked again"
    );
}

fn held_on(engine: &'static InProcess, model: &str, list: &PublishedList) -> Ticket {
    let req = PlaceRequest {
        priority: -100,
        ..PlaceRequest::of(model, WorkerLists::Single(list.lent()))
    };
    let Err(Unplaced::Held(ticket)) = engine.place(&req) else {
        panic!("full workers must hold the request");
    };
    ticket
}

/// A reader pins a pair's list, whose prefill left; its address now serves a regular worker.
#[test]
fn a_conflict_at_one_address_costs_no_other_worker_its_booking() {
    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    let pair = [(0, WorkerType::Prefill), (3, WorkerType::Decode)];
    let pair = pair.map(|(at, kind)| typed_worker(at, "model-pair", kind));
    let [id_p0, _] = pair.map(|worker| registry.register(worker).expect("a pair worker"));
    let single = [1, 2].map(|at| ready_worker(&url(at), "model-single"));
    let [_, id_s2] = single.map(|worker| registry.register(worker).expect("a single worker"));
    let engine = enforced(&single_beside_pair_spec());
    engine.set_lists(HostLists::new(Arc::clone(&registry)));
    let (_feed, loads) = monitor(&queued_report(&[(0, 0), (1, 0), (2, 0), (3, 0)]));
    let now = Instant::now();
    engine.admitted_loads(&Arc::clone(&loads.borrow()), now);
    let gen_p = registry.generation("model-pair");
    let classes = PartnerClasses::number(1, [&[0_u32][..]]);
    let lists = PairLists::of(gen_p.prefill.lent(), gen_p.decode.lent(), &classes, &Open);
    let req = PlaceRequest {
        priority: -100,
        ..PlaceRequest::of("model-pair", WorkerLists::Pair(lists))
    };
    drop(engine.place(&req).expect("warm pair passes"));

    let gen_s = registry.generation("model-single");
    let booked = [0, 1].map(|_| booked_on(engine, "model-single", &gen_s.single));
    assert!(booked.iter().all(Option::is_some), "s1 and s2 are booked");
    drop(gen_s);
    registry.remove(&id_p0).expect("remove p0");
    registry
        .register(ready_worker(&url(0), "model-single"))
        .expect("register s0 at p0's address");
    registry.remove(&id_s2).expect("remove s2");
    engine.sweep(now + Duration::from_secs(1));

    let gen_s = registry.generation("model-single");
    let more = booked_on(engine, "model-single", &gen_s.single);
    assert!(more.is_some(), "s0 has room");
    assert_eq!(
        gauge_for(engine, "model-single", "single"),
        ("2".into(), "1".into()),
        "one booking on s0, and s1 kept its own"
    );
    drop((gen_p, booked));
}

/// The same address, with a request that waits and none that arrives.
#[tokio::test(start_paused = true)]
async fn a_new_worker_at_a_pinned_address_turns_a_waiter() {
    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    let pair = [(0, WorkerType::Prefill), (3, WorkerType::Decode)];
    let pair = pair.map(|(at, kind)| typed_worker(at, "model-pair", kind));
    let [id_p0, _] = pair.map(|worker| registry.register(worker).expect("a pair worker"));
    registry
        .register(ready_worker(&url(1), "model-single"))
        .expect("register s1");
    let engine = enforced(&single_beside_pair_spec());
    engine.set_lists(HostLists::new(Arc::clone(&registry)));
    let now = tokio::time::Instant::now().into_std();
    let (_feed, loads) = monitor(&queued_report(&[(0, 0), (1, 1), (3, 0)]));
    engine.admitted_loads(&Arc::clone(&loads.borrow()), now);
    let gen_p = registry.generation("model-pair");
    let classes = PartnerClasses::number(1, [&[0_u32][..]]);
    let lists = PairLists::of(gen_p.prefill.lent(), gen_p.decode.lent(), &classes, &Open);
    let req = PlaceRequest {
        priority: -100,
        ..PlaceRequest::of("model-pair", WorkerLists::Pair(lists))
    };
    drop(engine.place(&req).expect("warm pair passes"));
    let gen_s = registry.generation("model-single");
    let mut wait = Box::pin(engine.turn(held_on(engine, "model-single", &gen_s.single)));
    assert_eq!(poll_once(wait.as_mut()), Poll::Pending);
    drop(gen_s);
    registry.remove(&id_p0).expect("remove p0");
    registry
        .register(ready_worker(&url(0), "model-single"))
        .expect("register s0 at p0's address");
    engine.sweep(now + Duration::from_secs(1));
    assert_eq!(
        poll_once(wait.as_mut()),
        Poll::Ready(Turn::Now),
        "s0 has room"
    );
    drop(gen_p);
}

/// One transport's list holds no worker of the labels. The other's panics as it is read, or as it
/// joins. Answers the waiters turned past its full worker behind each of two sweeps.
fn turned_by_a_partial_answer(panics_as_it_joins: bool) -> [usize; 2] {
    let mut doc = single_enforce_spec(1);
    doc.view.labels = vec!["tier=gold".to_owned()];
    doc.bindings[0].labels = vec!["tier=gold".to_owned()];
    let grpc = |at: usize| {
        let worker = <BasicWorkerBuilder>::new(url(at))
            .connection_mode(ConnectionMode::Grpc)
            .worker_type(WorkerType::Regular)
            .health_config(no_health_check())
            .model(ModelCard::new(MODEL))
            .label("tier", "gold")
            .build();
        worker.set_status(WorkerStatus::Ready);
        Arc::new(worker) as Arc<dyn Worker>
    };
    let registry = Arc::new(WorkerRegistry::<DualRegularLists>::new());
    let mask = Arc::new(AtomicU8::new(0));
    registry
        .register(tiered_worker(0, MODEL, "silver"))
        .expect("h0");
    registry
        .register(panicking_reads(grpc(1), Arc::clone(&mask)))
        .expect("g1");
    let id2 = registry.register(grpc(2)).expect("g2");

    let engine = enforced(&doc);
    let reg = Arc::clone(&registry);
    let breaks = Arc::clone(&mask);
    let answers = move |model: &str, hand: &mut dyn FnMut(LentList<'_>)| {
        let gen = reg.generation(model);
        breaks.store(0, Ordering::SeqCst);
        hand_all(&[&gen.http], hand);
        if panics_as_it_joins {
            hand_all(&[&gen.grpc], hand);
            breaks.store(PANIC_METADATA, Ordering::SeqCst);
        } else {
            breaks.store(PANIC_METADATA, Ordering::SeqCst);
            hand_all(&[&gen.grpc], hand);
            breaks.store(0, Ordering::SeqCst);
        }
    };
    engine.set_lists(Arc::new(Answers(answers)));
    let now = tokio::time::Instant::now().into_std();
    let (_feed, loads) = monitor(&queued_report(&[(0, 0), (1, 1), (2, 1)]));
    engine.admitted_loads(&Arc::clone(&loads.borrow()), now);
    let gen = registry.generation(MODEL);
    let tickets = [0, 1, 2].map(|_| held_on(engine, MODEL, &gen.grpc));
    let mut waits: Vec<_> = tickets
        .into_iter()
        .map(|ticket| Box::pin(engine.turn(ticket)))
        .collect();
    drop(gen);
    registry.remove(&id2).expect("remove g2");
    [1, 2].map(|second| {
        engine.sweep(now + Duration::from_millis(100 * second));
        waits.retain_mut(|wait| poll_once(wait.as_mut()).is_pending());
        3 - waits.len()
    })
}

#[tokio::test(start_paused = true)]
async fn a_partial_answer_turns_no_waiter_past_a_full_worker() {
    for panics_as_it_joins in [false, true] {
        assert_eq!(
            turned_by_a_partial_answer(panics_as_it_joins),
            [0, 1],
            "none, and then one as without a provider (as it joins: {panics_as_it_joins})"
        );
    }
}

/// Another model's request staffs a new list during each sweep's scan.
#[tokio::test(start_paused = true)]
async fn churn_of_another_model_holds_up_no_room() {
    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    let first = [(0, "model-a"), (1, "model-a"), (2, "model-b")];
    let first = first.map(|(at, model)| ready_worker(&url(at), model));
    let [_, id_a1, _] = first.map(|worker| registry.register(worker).expect("a first worker"));
    let engine = enforced(&single_enforce_spec(1));
    let (reg, next) = (Arc::clone(&registry), AtomicUsize::new(3));
    let answers = move |model: &str, hand: &mut dyn FnMut(LentList<'_>)| {
        hand_all(&[&reg.generation(model).single], hand);
        let at = next.fetch_add(1, Ordering::SeqCst);
        reg.register(ready_worker(&url(at), "model-b"))
            .expect("churn");
        warm_single(engine, "model-b", &reg.generation("model-b").single);
    };
    engine.set_lists(Arc::new(Answers(answers)));
    let now = tokio::time::Instant::now().into_std();
    let (_feed, loads) = monitor(&queued_report(&[(0, 1), (1, 1), (2, 0)]));
    engine.admitted_loads(&Arc::clone(&loads.borrow()), now);
    let gen = registry.generation("model-a");
    let tickets = [0, 1, 2].map(|_| held_on(engine, "model-a", &gen.single));
    let mut waits = tickets.map(|ticket| Box::pin(engine.turn(ticket)));
    drop(gen);
    registry.remove(&id_a1).expect("remove a1");
    for second in 1..=3 {
        engine.sweep(now + Duration::from_millis(200 * second));
        assert_eq!(
            gauge_for(engine, "model-a", "single"),
            ("1".into(), "1".into()),
            "sweep {second}"
        );
    }
    for wait in &mut waits {
        assert_eq!(poll_once(wait.as_mut()), Poll::Pending, "a0 is full");
    }
}

/// Sweeps until a quiet room whose only worker left is gone, by what its provider does.
fn sweeps_until_gone(
    answers: impl Fn(&WorkerRegistry<RoleLists>, &str, &mut dyn FnMut(LentList<'_>)) -> bool
        + Send
        + Sync
        + 'static,
) -> usize {
    struct Host<F>(Arc<WorkerRegistry<RoleLists>>, F);
    impl<F> fmt::Debug for Host<F> {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("Host")
        }
    }
    impl<F> ModelLists for Host<F>
    where
        F: Fn(&WorkerRegistry<RoleLists>, &str, &mut dyn FnMut(LentList<'_>)) -> bool
            + Send
            + Sync
            + 'static,
    {
        fn lists_of(&self, _model: &str, _hand: &mut dyn FnMut(LentList<'_>)) {}

        fn role_lists_of(
            &self,
            model: &str,
            _role: Role,
            hand: &mut dyn FnMut(LentList<'_>),
        ) -> bool {
            (self.1)(&self.0, model, hand)
        }
    }

    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    let id = registry
        .register(ready_worker(&url(0), MODEL))
        .expect("register w0");
    let engine = enforced(&single_enforce_spec(4));
    engine.set_lists(Arc::new(Host(Arc::clone(&registry), answers)));
    let (_feed, loads) = monitor(&queued_report(&[(0, 0)]));
    let now = Instant::now();
    engine.admitted_loads(&Arc::clone(&loads.borrow()), now);
    let gen = registry.generation(MODEL);
    warm_single(engine, MODEL, &gen.single);
    drop(gen);
    registry.remove(&id).expect("remove w0");
    let gone = |sweep: &usize| {
        engine.sweep(now + Duration::from_secs(*sweep as u64));
        gauge_pair(engine, "single").0 == "<missing>"
    };
    (1..=6).find(gone).expect("the room goes")
}

#[test]
fn every_wait_ends_by_the_second_sweep() {
    let whole = sweeps_until_gone(|registry, model, hand| {
        hand_all(&[&registry.generation(model).single], hand);
        true
    });
    let unsupported = sweeps_until_gone(|_, _, _| false);
    let panics = sweeps_until_gone(|_, _, _| panic!("a provider that breaks"));
    let made_for_the_call = sweeps_until_gone(|_, _, hand| {
        let list = PublishedList::new(Arc::from([ready_worker(&url(7), MODEL)]));
        hand(list.lent());
        true
    });
    assert_eq!(
        [whole, unsupported, panics, made_for_the_call],
        [1, 1, 2, 2]
    );
}

/// A worker that left the registry is not ready, so it gives nobody a turn while it stays.
#[tokio::test(start_paused = true)]
async fn a_departed_worker_that_stays_gives_no_waiter_a_turn() {
    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    let first = [0, 1].map(|at| ready_worker(&url(at), MODEL));
    let [_, id1] = first.map(|worker| registry.register(worker).expect("a first worker"));
    let engine = enforced(&sent_only_enforce_spec(1));
    engine.set_lists(Arc::new(PanickingLists));
    let gen = registry.generation(MODEL);
    let mut booked = [0, 1].map(|_| booked_on(engine, MODEL, &gen.single));
    let mut wait = Box::pin(engine.turn(held_on(engine, MODEL, &gen.single)));
    assert_eq!(poll_once(wait.as_mut()), Poll::Pending);
    drop(gen);
    registry.remove(&id1).expect("remove w1");
    let now = tokio::time::Instant::now().into_std();
    engine.sweep(now + Duration::from_millis(100));
    assert_eq!(
        gauge_pair(engine, "single").0,
        "1",
        "w1 stays and does not count"
    );
    assert_eq!(poll_once(wait.as_mut()), Poll::Pending, "w0 is full");
    let on_w1 = booked[1].take();
    drop(on_w1);
    engine.sweep(now + Duration::from_millis(150));
    drop(booked);
}

/// What `main` does with a booking on the worker that stays, where a sweep passes between two lists.
#[test]
fn a_survivors_booking_outlives_a_sweep_beside_a_provider() {
    let passed = [false, true].map(|provider| {
        let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
        let first = [0, 1].map(|at| ready_worker(&url(at), MODEL));
        let [_, id1] = first.map(|worker| registry.register(worker).expect("a first worker"));
        let engine = enforced(&sent_only_enforce_spec(1));
        if provider {
            engine.set_lists(HostLists::new(Arc::clone(&registry)));
        }
        let gen = registry.generation(MODEL);
        let _booked = [0, 1].map(|_| booked_on(engine, MODEL, &gen.single));
        drop(gen);
        registry.remove(&id1).expect("remove w1");
        engine.sweep(Instant::now() + Duration::from_secs(1));
        let gen = registry.generation(MODEL);
        booked_on(engine, MODEL, &gen.single).is_some()
    });
    assert_eq!(
        passed,
        [true, false],
        "without a provider the booking is lost"
    );
}

/// The cost: a worker that lost the label stays ready, and counts until an answer comes.
#[test]
fn a_relabelled_worker_counts_until_the_answer_or_the_second_sweep() {
    let mut doc = single_enforce_spec(4);
    doc.view.labels = vec!["tier=gold".to_owned()];
    doc.bindings[0].labels = vec!["tier=gold".to_owned()];
    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    for at in [0, 1] {
        registry
            .register(tiered_worker(at, MODEL, "gold"))
            .expect("a gold worker");
    }
    let engine = enforced(&doc);
    engine.set_lists(Arc::new(PanickingLists));
    let (_feed, loads) = monitor(&queued_report(&[(0, 0), (1, 0)]));
    let now = Instant::now();
    engine.admitted_loads(&Arc::clone(&loads.borrow()), now);
    let gen = registry.generation(MODEL);
    warm_single(engine, MODEL, &gen.single);
    drop(gen);
    registry.register_or_replace(tiered_worker(1, MODEL, "silver"));
    let read = [1, 2].map(|second| {
        engine.sweep(now + Duration::from_secs(second));
        gauge_pair(engine, "single").0
    });
    assert_eq!(
        read,
        ["2", "<missing>"],
        "one sweep too long, then as on main"
    );
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Went {
    Left,
    /// Left, and its address serves another model.
    Moved,
    /// Registered again without the label.
    Relabelled,
    /// Both workers left, and their addresses serve another model.
    AllMoved,
    /// Both workers left; a new one registers behind the first sweep.
    AllLeft,
}

/// Two workers full by bookings, or by their reports, and seven requests that wait. One worker
/// goes, another model's request staffs a list, and then the address of the one that went has room.
/// A sweep passes, and a request states the new list. Answers the waiters turned at each.
fn waiters_turned(went: Went, by_reports: bool, provider: bool) -> [usize; 4] {
    let mut doc = if by_reports {
        single_enforce_spec(4)
    } else {
        sent_only_enforce_spec(4)
    };
    doc.view.labels = vec!["tier=gold".to_owned()];
    doc.bindings[0].labels = vec!["tier=gold".to_owned()];
    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    let first = [(0, "model-a"), (1, "model-a"), (9, "model-b")];
    let first = first.map(|(at, model)| tiered_worker(at, model, "gold"));
    let [id0, id1, _] = first.map(|worker| registry.register(worker).expect("a first worker"));
    let engine = enforced(&doc);
    if provider {
        engine.set_lists(HostLists::new(Arc::clone(&registry)));
    }
    let now = tokio::time::Instant::now().into_std();
    let (_feed, loads) = monitor(&queued_report(&[(0, 4), (1, 4), (9, 0)]));
    if by_reports {
        engine.admitted_loads(&Arc::clone(&loads.borrow()), now);
    }
    let gen = registry.generation("model-a");
    let bookings = if by_reports { 0 } else { 8 };
    let booked = (0..bookings).map(|_| booked_on(engine, "model-a", &gen.single));
    let mut booked: Vec<Placed> = booked
        .map(|placed| placed.expect("a free worker"))
        .collect();
    let waiting = 7;
    let mut waits: Vec<_> = (0..waiting)
        .map(|_| Box::pin(engine.turn(held_on(engine, "model-a", &gen.single))))
        .collect();
    let mut turned = || {
        waits.retain_mut(|wait| poll_once(wait.as_mut()).is_pending());
        waiting - waits.len()
    };
    assert_eq!(turned(), 0, "both workers are full");
    drop(gen);
    if went == Went::Relabelled {
        registry.register_or_replace(tiered_worker(1, "model-a", "silver"));
    } else {
        registry.remove(&id1).expect("remove w1");
    }
    if matches!(went, Went::AllMoved | Went::AllLeft) {
        registry.remove(&id0).expect("remove w0");
    }
    let moved: &[usize] = match went {
        Went::Moved => &[1],
        Went::AllMoved => &[0, 1],
        _ => &[],
    };
    for &at in moved {
        registry
            .register(tiered_worker(at, "model-b", "gold"))
            .expect("register at the address");
    }
    drop(booked_on(
        engine,
        "model-b",
        &registry.generation("model-b").single,
    ));
    let passed = turned();
    booked.retain(|placed| placed.worker().url() != url(1));
    let (_feed, later) = monitor(&queued_report(&[(0, 4), (1, 0), (9, 0)]));
    engine.admitted_loads(&Arc::clone(&later.borrow()), now);
    engine.tickets.reported(&*engine.in_force(), now);
    let freed = turned();
    engine.sweep(now + Duration::from_millis(100));
    let swept = turned();
    if went == Went::AllLeft {
        registry
            .register(tiered_worker(5, "model-a", "gold"))
            .expect("a new worker");
        engine.sweep(now + Duration::from_millis(200));
        return [passed, freed, swept, turned()];
    }
    let gen = registry.generation("model-a");
    drop(booked_on(engine, "model-a", &gen.single));
    [passed, freed, swept, turned()]
}

/// By event, then without and with a provider.
#[tokio::test(start_paused = true)]
async fn waiters_turned_by_what_went_without_and_with_a_provider() {
    let table = [false, true].map(|by_reports| {
        [
            Went::Left,
            Went::Moved,
            Went::Relabelled,
            Went::AllMoved,
            Went::AllLeft,
        ]
        .map(|went| [false, true].map(|provider| waiters_turned(went, by_reports, provider)))
    });
    let by_bookings = [
        [[0, 1, 2, 3], [0, 0, 0, 0]],
        [[1, 1, 2, 3], [0, 0, 0, 0]],
        // It stays ready, and its room is free ahead of the sweep.
        [[0, 1, 2, 3], [0, 1, 1, 1]],
        [[1, 1, 2, 7], [1, 1, 2, 7]],
        [[0, 1, 2, 3], [0, 0, 1, 2]],
    ];
    let by_reports = [
        [[0, 1, 2, 2], [0, 0, 0, 0]],
        [[1, 1, 2, 2], [0, 0, 0, 0]],
        [[0, 1, 2, 2], [0, 0, 0, 0]],
        [[1, 1, 2, 7], [1, 1, 2, 7]],
        [[0, 1, 2, 3], [0, 0, 1, 2]],
    ];
    assert_eq!(table, [by_bookings, by_reports]);
}

/// Two of three full workers lose the label and are free again, ahead of a sweep.
#[tokio::test(start_paused = true)]
async fn workers_that_lose_a_label_can_turn_a_waiter_each() {
    let turned = [false, true].map(|provider| {
        let mut doc = sent_only_enforce_spec(1);
        doc.view.labels = vec!["tier=gold".to_owned()];
        doc.bindings[0].labels = vec!["tier=gold".to_owned()];
        let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
        for (at, model) in [
            (0, "model-a"),
            (1, "model-a"),
            (2, "model-a"),
            (9, "model-b"),
        ] {
            registry
                .register(tiered_worker(at, model, "gold"))
                .expect("a first worker");
        }
        let engine = enforced(&doc);
        if provider {
            engine.set_lists(HostLists::new(Arc::clone(&registry)));
        }
        let gen = registry.generation("model-a");
        let booked = [0; 3].map(|_| booked_on(engine, "model-a", &gen.single));
        let mut booked: Vec<Placed> = booked.into_iter().flatten().collect();
        assert_eq!(booked.len(), 3);
        let mut waits: Vec<_> = (0..4)
            .map(|_| Box::pin(engine.turn(held_on(engine, "model-a", &gen.single))))
            .collect();
        waits.retain_mut(|wait| poll_once(wait.as_mut()).is_pending());
        assert_eq!(waits.len(), 4, "every worker is full");
        drop(gen);
        for at in [1, 2] {
            registry.register_or_replace(tiered_worker(at, "model-a", "silver"));
        }
        drop(booked_on(
            engine,
            "model-b",
            &registry.generation("model-b").single,
        ));
        booked.retain(|placed| placed.worker().url() == url(0));
        let now = tokio::time::Instant::now().into_std();
        engine.tickets.reported(&*engine.in_force(), now);
        waits.retain_mut(|wait| poll_once(wait.as_mut()).is_pending());
        4 - waits.len()
    });
    assert_eq!(turned, [1, 2], "without a provider one passes at a time");
}

/// Requests alone would leave the other transport's expired list for ever.
#[test]
fn a_room_that_a_request_staffs_during_each_scan_waits_for_two_sweeps() {
    let registry = Arc::new(WorkerRegistry::<DualRegularLists>::new());
    registry.register(ready_worker(&url(0), MODEL)).expect("h0");
    registry
        .register(grpc_regular_worker(1, MODEL))
        .expect("g1");
    registry
        .register(grpc_regular_worker(2, MODEL))
        .expect("g2");
    let engine = enforced(&single_enforce_spec(4));
    let (reg, next) = (Arc::clone(&registry), AtomicUsize::new(4));
    let answers = move |model: &str, hand: &mut dyn FnMut(LentList<'_>)| {
        let gen = reg.generation(model);
        hand_all(&[&gen.http, &gen.grpc], hand);
        let at = next.fetch_add(1, Ordering::SeqCst);
        reg.register(ready_worker(&url(at), MODEL))
            .expect("another HTTP worker");
        warm_single(engine, MODEL, &reg.generation(model).http);
    };
    engine.set_lists(Arc::new(Answers(answers)));
    let gen = registry.generation(MODEL);
    warm_single(engine, MODEL, &gen.http);
    warm_single(engine, MODEL, &gen.grpc);
    drop(gen);
    registry
        .register(ready_worker(&url(3), MODEL))
        .expect("h3, which expires both lists");
    let now = Instant::now();
    let (_feed, loads) = monitor(&queued_report(&[0, 1, 2, 3, 4, 5].map(|at| (at, 0))));
    engine.admitted_loads(&Arc::clone(&loads.borrow()), now);
    let read = [1, 2].map(|second| {
        engine.sweep(now + Duration::from_secs(second));
        gauge_pair(engine, "single").0
    });
    assert_eq!(
        read,
        ["5", "4"],
        "g1 and g2 stay behind the first sweep, not behind the second"
    );
}

#[test]
fn a_grpc_list_replaces_an_expired_one_that_starts_with_a_zmq_worker() {
    let zmq = <BasicWorkerBuilder>::new(url(0))
        .connection_mode(ConnectionMode::Zmq)
        .worker_type(WorkerType::Regular)
        .health_config(no_health_check())
        .model(ModelCard::new(MODEL))
        .build();
    zmq.set_status(WorkerStatus::Ready);
    let grpc = grpc_regular_worker(1, MODEL);
    let engine = enforced(&sent_only_enforce_spec(1));
    engine.set_lists(Arc::new(PanickingLists));
    let first = PublishedList::new(Arc::from([Arc::new(zmq) as _, Arc::clone(&grpc)]));
    warm_single(engine, MODEL, &first);
    assert_eq!(gauge_pair(engine, "single").0, "2");
    drop(first);
    let next = PublishedList::new(Arc::from([grpc]));
    warm_single(engine, MODEL, &next);
    assert_eq!(
        gauge_pair(engine, "single").0,
        "1",
        "the ZMQ worker goes with its list"
    );
}

#[tokio::test(start_paused = true)]
async fn an_empty_list_of_a_request_ends_the_wait() {
    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    let id = registry
        .register(ready_worker(&url(0), MODEL))
        .expect("register w0");
    let engine = enforced(&sent_only_enforce_spec(1));
    engine.set_lists(HostLists::new(Arc::clone(&registry)));
    let gen = registry.generation(MODEL);
    let _booked = booked_on(engine, MODEL, &gen.single);
    let mut wait = Box::pin(engine.turn(held_on(engine, MODEL, &gen.single)));
    assert_eq!(poll_once(wait.as_mut()), Poll::Pending);
    drop(gen);
    registry.remove(&id).expect("remove w0");
    let empty = PublishedList::new(Arc::from([]));
    assert!(booked_on(engine, MODEL, &empty).is_none());
    assert_eq!(
        poll_once(wait.as_mut()),
        Poll::Ready(Turn::Now),
        "a model without a worker holds no request"
    );
}

/// A pair can draw on regular workers. Their lists are not a single role's to ask for.
#[test]
fn no_sweep_asks_for_the_regular_workers_of_a_pair() {
    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    let first = [0, 1].map(|at| ready_worker(&url(at), "model-pair"));
    let [_, id1] = first.map(|worker| registry.register(worker).expect("a regular worker"));
    registry
        .register(typed_worker(2, "model-pair", WorkerType::Decode))
        .expect("a decode worker");
    let engine = enforced(&single_beside_pair_spec());
    let host = HostLists::new(Arc::clone(&registry));
    engine.set_lists(Arc::clone(&host) as Arc<dyn ModelLists>);
    let now = Instant::now();
    let (_feed, loads) = monitor(&queued_report(&[(0, 0), (1, 0), (2, 0)]));
    engine.admitted_loads(&Arc::clone(&loads.borrow()), now);
    let gen = registry.generation("model-pair");
    let classes = PartnerClasses::number(2, [&[0_u32][..]]);
    let lists = PairLists::of(gen.single.lent(), gen.decode.lent(), &classes, &Open);
    let req = PlaceRequest {
        priority: -100,
        ..PlaceRequest::of("model-pair", WorkerLists::Pair(lists))
    };
    drop(engine.place(&req));
    assert_eq!(gauge_for(engine, "model-pair", "prefill").0, "2");
    drop(gen);
    registry.remove(&id1).expect("remove w1");
    engine.sweep(now + Duration::from_secs(1));
    assert_eq!(host.calls(), 0);
}

/// A worker's address goes to one that is not ready and panics as its address is read. Each sweep
/// tries to put it in the other's place.
#[test]
fn a_replacement_that_panics_costs_its_own_room_alone() {
    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    let first = [(0, "model-a"), (1, "model-b"), (2, "model-b")];
    let first = first.map(|(at, model)| ready_worker(&url(at), model));
    let b2 = Arc::clone(&first[2]);
    let [id_a0, _, _] = first.map(|worker| registry.register(worker).expect("a first worker"));
    let engine = enforced(&single_enforce_spec(4));
    let mask = Arc::new(AtomicU8::new(0));
    let (reg, arms) = (Arc::clone(&registry), Arc::clone(&mask));
    let answers = move |model: &str, hand: &mut dyn FnMut(LentList<'_>)| {
        hand_all(&[&reg.generation(model).single], hand);
        arms.store(PANIC_URL, Ordering::SeqCst);
    };
    engine.set_lists(Arc::new(Answers(answers)));
    let (_feed, loads) = monitor(&queued_report(&[(0, 0), (1, 0), (2, 0)]));
    let now = Instant::now();
    engine.admitted_loads(&Arc::clone(&loads.borrow()), now);
    for model in ["model-a", "model-b"] {
        let gen = registry.generation(model);
        warm_single(engine, model, &gen.single);
    }
    registry.remove(&id_a0).expect("remove a0");
    let next = ready_worker(&url(0), "model-a");
    next.set_status(WorkerStatus::NotReady);
    registry
        .register(panicking_reads(Arc::clone(&next), Arc::clone(&mask)))
        .expect("register at a0's address");
    b2.set_status(WorkerStatus::NotReady);
    for sweep in 1..=3 {
        let before = engine.upkeep_faults();
        engine.sweep(now + Duration::from_secs(sweep));
        assert_eq!(engine.upkeep_faults(), before + 1, "sweep {sweep}");
        assert_eq!(
            gauge_for(engine, "model-b", "single"),
            ("1".into(), "0".into()),
            "sweep {sweep} reads model-b's workers all the same"
        );
    }
    mask.store(0, Ordering::SeqCst);
    next.set_status(WorkerStatus::Ready);
    engine.sweep(now + Duration::from_secs(4));
    assert_eq!(
        gauge_for(engine, "model-a", "single"),
        ("1".into(), "0".into()),
        "it counts once its address reads"
    );
}

#[test]
fn a_ready_worker_at_the_same_address_counts_in_the_same_sweep() {
    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    let id0 = registry
        .register(ready_worker(&url(0), MODEL))
        .expect("register w0");
    let engine = enforced(&single_enforce_spec(4));
    engine.set_lists(HostLists::new(Arc::clone(&registry)));
    let (_feed, loads) = monitor(&queued_report(&[(0, 0)]));
    let now = Instant::now();
    engine.admitted_loads(&Arc::clone(&loads.borrow()), now);
    let gen = registry.generation(MODEL);
    warm_single(engine, MODEL, &gen.single);
    drop(gen);
    registry.remove(&id0).expect("remove w0");
    registry
        .register(ready_worker(&url(0), MODEL))
        .expect("register at w0's address");
    let out = logged(|| engine.sweep(now + Duration::from_secs(1)));
    assert_eq!(gauge_pair(engine, "single"), ("1".into(), "0".into()));
    assert!(!out.contains("counts no worker"), "{out}");
}

/// The address of a worker that left goes to another model, and the first model's answer is missing.
#[test]
fn a_room_that_waits_does_not_count_another_models_worker_at_its_address() {
    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    let first = [(0, "model-a"), (1, "model-b")];
    let first = first.map(|(at, model)| ready_worker(&url(at), model));
    let [id_a0, _] = first.map(|worker| registry.register(worker).expect("a first worker"));
    let engine = enforced(&single_enforce_spec(4));
    let reg = Arc::clone(&registry);
    let answers = move |model: &str, hand: &mut dyn FnMut(LentList<'_>)| {
        assert_ne!(model, "model-a", "no answer for this model");
        hand_all(&[&reg.generation(model).single], hand);
    };
    engine.set_lists(Arc::new(Answers(answers)));
    let report = [(0, 0), (1, 0)];
    let (_feed, loads) = monitor(&queued_report(&report));
    let now = Instant::now();
    engine.admitted_loads(&Arc::clone(&loads.borrow()), now);
    for model in ["model-a", "model-b"] {
        let gen = registry.generation(model);
        warm_single(engine, model, &gen.single);
    }
    registry.remove(&id_a0).expect("remove a0");
    let next = ready_worker(&url(0), "model-b");
    next.set_status(WorkerStatus::NotReady);
    registry
        .register(Arc::clone(&next))
        .expect("register at a0's address");
    engine.sweep(now + Duration::from_secs(1));
    next.set_status(WorkerStatus::Ready);
    let (_feed, later) = monitor(&queued_report(&report));
    engine.admitted_loads(&Arc::clone(&later.borrow()), now + Duration::from_secs(1));
    assert_eq!(gauge_for(engine, "model-a", "single").0, "0", "a0 left");
    engine.sweep(now + Duration::from_secs(2));
    assert_eq!(gauge_for(engine, "model-a", "single").0, "<missing>");
    assert_eq!(
        gauge_for(engine, "model-b", "single"),
        ("2".into(), "0".into())
    );
}

/// A pass between two sweeps has no answers to give, and is no sweep that went without one.
#[test]
fn a_pass_without_answers_ends_no_wait() {
    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    let id0 = registry
        .register(ready_worker(&url(0), MODEL))
        .expect("register w0");
    let engine = enforced(&sent_only_enforce_spec(1));
    engine.set_lists(Arc::new(PanickingLists));
    let gen = registry.generation(MODEL);
    warm_single(engine, MODEL, &gen.single);
    drop(gen);
    registry.remove(&id0).expect("remove w0");
    let now = Instant::now();
    for second in [0, 1] {
        let sweep = now + Duration::from_secs(second);
        for tenth in 1..=3 {
            let doc = engine.in_force();
            let admitted = doc.spec.engine().admitted().expect("admitted");
            drop(admitted.swept(&engine.clock, sweep + Duration::from_millis(100 * tenth)));
        }
        assert_eq!(gauge_pair(engine, "single").0, "0", "second {second}");
        engine.sweep(now + Duration::from_secs(second + 1));
    }
    assert_eq!(gauge_pair(engine, "single").0, "<missing>");
}
