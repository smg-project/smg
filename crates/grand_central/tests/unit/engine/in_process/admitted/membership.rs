use std::{
    collections::HashMap,
    future::Future,
    io,
    pin::Pin,
    sync::Arc,
    task::{Context, Poll, Waker},
    time::{Duration, Instant},
};

use parking_lot::Mutex;
use serde_json::json;
use smg_worker::{
    identity::{
        basic::{ConnectionMode, Worker},
        builder::BasicWorkerBuilder,
    },
    load::state::one_rank_load_reqs_only,
    model_card::ModelCard,
    registry::{Generation, WorkerRegistry},
    test_support::{no_health_check, ready_worker},
    worker::{WorkerLoadResponse, WorkerStatus, WorkerType},
};

use super::{monitor, request, settle, stock, url, MODEL};
use crate::{
    document::spec::{Admission, AppliedSpec, PolicySpec},
    engine::{
        decision_engine::DecisionEngine,
        in_process::{
            lists::{LentList, ModelLists, PublishedList},
            membership::Members as RegistryMembers,
            unplaced::{Turn, Unplaced},
        },
        records::worker_id,
        view::Role,
        InProcess, PairLists, PartnerClasses, PlaceRequest, WorkerLists,
    },
    stages::registry::StageRegistry,
    tracking::lease::{Membership, Outcome, Side, TransportClass},
};

#[derive(Debug)]
struct RoleLists {
    single: PublishedList,
    prefill: PublishedList,
    decode: PublishedList,
    encode: PublishedList,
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
            encode: pick(WorkerType::Encode),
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
struct HostLists(Arc<WorkerRegistry<RoleLists>>);

impl ModelLists for HostLists {
    fn lists_of(&self, model: &str, hand: &mut dyn FnMut(LentList<'_>)) {
        let gen = self.0.generation(model);
        for list in [&gen.single, &gen.prefill, &gen.decode, &gen.encode] {
            if !list.workers().is_empty() {
                hand(list.lent());
            }
        }
    }

    fn role_lists_of(&self, model: &str, role: Role, hand: &mut dyn FnMut(LentList<'_>)) {
        let gen = self.0.generation(model);
        let list = match role {
            Role::Single => &gen.single,
            Role::Prefill => &gen.prefill,
            Role::Decode => &gen.decode,
            Role::Encode => &gen.encode,
        };
        hand(list.lent());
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
    let _beside = tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default());
    tracing::subscriber::with_default(subscriber, run);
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
            "mode": "enforce",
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

fn pair_enforce_spec() -> PolicySpec {
    serde_json::from_value(json!({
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
                    "mode": "enforce",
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
    .expect("valid pair enforce spec")
}

fn poll_once<F: Future>(fut: Pin<&mut F>) -> Poll<F::Output> {
    let mut cx = Context::from_waker(Waker::noop());
    fut.poll(&mut cx)
}

#[test]
fn a_load_limit_keeps_its_staying_worker_after_another_worker_leaves() {
    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    registry
        .register(ready_worker(&url(0), MODEL))
        .expect("register w0");
    let id1 = registry
        .register(ready_worker(&url(1), MODEL))
        .expect("register w1");

    let engine = enforced(&single_enforce_spec(4));
    engine.set_lists(Arc::new(HostLists(Arc::clone(&registry))));
    let now = Instant::now();
    let (_feed, ch) = monitor(&queued_report(&[(0, 0), (1, 0)]));
    let snap = Arc::clone(&ch.borrow());
    engine.admitted_loads(&snap, now);

    let gen1 = registry.generation(MODEL);
    drop(
        engine
            .place(&request(-100, 0, WorkerLists::Single(gen1.single.lent())))
            .expect("placed"),
    );
    drop(gen1);
    assert_eq!(gauge_pair(engine, "single"), ("2".into(), "0".into()));

    let logs = logged(|| {
        registry.remove(&id1);
        engine.upkeep(now + Duration::from_secs(1));
    });

    assert_eq!(
        gauge_pair(engine, "single"),
        ("1".into(), "0".into()),
        "staying worker must remain counted with use 0 after sibling leaves"
    );
    assert!(
        !logs.contains("counts no worker"),
        "unexpected no-worker warning after sibling leave: {logs}"
    );
}

#[test]
fn a_load_limit_keeps_its_counted_worker_after_a_second_worker_joins() {
    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    registry
        .register(ready_worker(&url(0), MODEL))
        .expect("register w0");

    let engine = enforced(&single_enforce_spec(4));
    engine.set_lists(Arc::new(HostLists(Arc::clone(&registry))));
    let now = Instant::now();
    let (_feed, ch) = monitor(&queued_report(&[(0, 0), (1, 0)]));
    let snap = Arc::clone(&ch.borrow());
    engine.admitted_loads(&snap, now);

    let gen1 = registry.generation(MODEL);
    drop(
        engine
            .place(&request(-100, 0, WorkerLists::Single(gen1.single.lent())))
            .expect("placed"),
    );
    drop(gen1);
    assert_eq!(gauge_pair(engine, "single"), ("1".into(), "0".into()));

    let logs = logged(|| {
        registry
            .register(ready_worker(&url(1), MODEL))
            .expect("register w1");
        engine.upkeep(now + Duration::from_secs(1));
    });

    assert_eq!(
        gauge_pair(engine, "single"),
        ("2".into(), "0".into()),
        "existing and newly joined worker must be counted with use 0 after join"
    );
    assert!(
        !logs.contains("counts no worker"),
        "unexpected no-worker warning after join: {logs}"
    );
}

#[test]
fn a_load_limit_keeps_its_staying_worker_when_a_second_worker_joins_without_a_report() {
    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    registry
        .register(ready_worker(&url(0), MODEL))
        .expect("register w0");

    let engine = enforced(&single_enforce_spec(4));
    engine.set_lists(Arc::new(HostLists(Arc::clone(&registry))));
    let now = Instant::now();
    let (_feed, ch) = monitor(&queued_report(&[(0, 0)]));
    let snap = Arc::clone(&ch.borrow());
    engine.admitted_loads(&snap, now);

    let gen1 = registry.generation(MODEL);
    drop(
        engine
            .place(&request(-100, 0, WorkerLists::Single(gen1.single.lent())))
            .expect("placed"),
    );
    drop(gen1);
    assert_eq!(gauge_pair(engine, "single"), ("1".into(), "0".into()));

    let logs = logged(|| {
        registry
            .register(ready_worker(&url(1), MODEL))
            .expect("register w1");
        engine.upkeep(now + Duration::from_secs(1));
    });

    assert_eq!(
        gauge_pair(engine, "single"),
        ("1".into(), "0".into()),
        "staying worker must remain counted while unreported joiner waits for its first report"
    );
    assert!(
        !logs.contains("counts no worker"),
        "unexpected no-worker warning after unreported join: {logs}"
    );
}

#[test]
fn a_rolling_single_worker_replacement_keeps_the_limit_counted() {
    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    let id0 = registry
        .register(ready_worker(&url(0), MODEL))
        .expect("register w0");

    let engine = enforced(&single_enforce_spec(4));
    engine.set_lists(Arc::new(HostLists(Arc::clone(&registry))));
    let now = Instant::now();
    let (_feed, ch) = monitor(&queued_report(&[(0, 0), (1, 0)]));
    let snap = Arc::clone(&ch.borrow());
    engine.admitted_loads(&snap, now);

    let gen1 = registry.generation(MODEL);
    drop(
        engine
            .place(&request(-100, 0, WorkerLists::Single(gen1.single.lent())))
            .expect("placed"),
    );
    drop(gen1);

    let logs = logged(|| {
        registry
            .register(ready_worker(&url(1), MODEL))
            .expect("register w1");
        engine.upkeep(now + Duration::from_secs(1));
        registry.remove(&id0);
        engine.upkeep(now + Duration::from_secs(2));
    });

    assert_eq!(
        gauge_pair(engine, "single"),
        ("1".into(), "0".into()),
        "replacement worker must stay counted after original worker leaves"
    );
    assert!(
        !logs.contains("counts no worker"),
        "unexpected no-worker warning across rolling replace: {logs}"
    );
}

#[test]
fn a_pair_fleet_keeps_both_roles_counted_across_decode_join_and_leave() {
    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    registry
        .register(typed_worker(0, MODEL, WorkerType::Prefill))
        .expect("register p0");
    let d0 = registry
        .register(typed_worker(1, MODEL, WorkerType::Decode))
        .expect("register d0");

    let engine = enforced(&pair_enforce_spec());
    engine.set_lists(Arc::new(HostLists(Arc::clone(&registry))));
    let now = Instant::now();
    let (_feed, ch) = monitor(&queued_report(&[(0, 0), (1, 0), (2, 0)]));
    let snap = Arc::clone(&ch.borrow());
    engine.admitted_loads(&snap, now);

    let gen1 = registry.generation(MODEL);
    let classes = PartnerClasses::number(1, [&[0_u32][..]]);
    let mut placed = engine
        .place(&request(
            -100,
            0,
            WorkerLists::Pair(PairLists::of(
                gen1.prefill.lent(),
                gen1.decode.lent(),
                &classes,
                &super::Open,
            )),
        ))
        .expect("placed pair");
    placed.sent(Side::Prefill);
    placed.sent(Side::Decode);
    let ended = Outcome::reported(200, TransportClass::Ok);
    placed.ended(Side::Prefill, ended);
    placed.ended(Side::Decode, ended);
    drop(placed);
    engine.upkeep(now);
    drop(gen1);
    assert_eq!(gauge_pair(engine, "prefill"), ("1".into(), "0".into()));
    assert_eq!(gauge_pair(engine, "decode"), ("1".into(), "0".into()));

    let logs = logged(|| {
        registry
            .register(typed_worker(2, MODEL, WorkerType::Decode))
            .expect("register d1");
        engine.upkeep(now + Duration::from_secs(1));
        assert_eq!(gauge_pair(engine, "prefill"), ("1".into(), "0".into()));
        assert_eq!(gauge_pair(engine, "decode"), ("2".into(), "0".into()));

        registry.remove(&d0);
        engine.upkeep(now + Duration::from_secs(2));
    });

    assert_eq!(
        gauge_pair(engine, "prefill"),
        ("1".into(), "0".into()),
        "prefill role must keep its count across decode join and leave"
    );
    assert_eq!(
        gauge_pair(engine, "decode"),
        ("1".into(), "0".into()),
        "decode role must keep its replacement worker counted"
    );
    assert!(
        !logs.contains("counts no worker"),
        "unexpected no-worker warning across pair join/leave: {logs}"
    );
}

#[test]
fn all_workers_leaving_drops_to_zero_and_rejoin_recovers_without_a_request() {
    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    let id0 = registry
        .register(ready_worker(&url(0), MODEL))
        .expect("register w0");

    let engine = enforced(&single_enforce_spec(4));
    engine.set_lists(Arc::new(HostLists(Arc::clone(&registry))));
    let now = Instant::now();
    let (_feed, ch) = monitor(&queued_report(&[(0, 0), (1, 0)]));
    let snap = Arc::clone(&ch.borrow());
    engine.admitted_loads(&snap, now);

    let gen1 = registry.generation(MODEL);
    drop(
        engine
            .place(&request(-100, 0, WorkerLists::Single(gen1.single.lent())))
            .expect("placed"),
    );
    drop(gen1);
    assert_eq!(gauge_pair(engine, "single"), ("1".into(), "0".into()));

    let leave_logs = logged(|| {
        registry.remove(&id0);
        engine.upkeep(now + Duration::from_secs(1));
        // Repeated sweep while empty must not emit duplicate warnings.
        engine.upkeep(now + Duration::from_secs(2));
    });
    assert_eq!(gauge_pair(engine, "single"), ("0".into(), "1".into()));
    assert_eq!(
        leave_logs.matches("counts no worker").count(),
        1,
        "true loss of all workers must warn once: {leave_logs}"
    );

    let rejoin_logs = logged(|| {
        registry
            .register(ready_worker(&url(1), MODEL))
            .expect("register w1");
        engine.upkeep(now + Duration::from_secs(3));
    });
    assert_eq!(
        gauge_pair(engine, "single"),
        ("1".into(), "0".into()),
        "rejoined worker must recover count without waiting for a request"
    );
    assert!(
        rejoin_logs.contains("counts a worker again"),
        "expected recovery log on worker rejoin: {rejoin_logs}"
    );
}

#[test]
fn a_worker_that_leaves_with_counted_sends_takes_its_sends_with_it() {
    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    let w0 = ready_worker(&url(0), MODEL);
    let w1 = ready_worker(&url(1), MODEL);
    let id0 = registry.register(Arc::clone(&w0)).expect("register w0");
    let id1 = registry.register(Arc::clone(&w1)).expect("register w1");

    let mut doc = single_enforce_spec(4);
    doc.profiles
        .values_mut()
        .next()
        .expect("a profile")
        .sent_ttl_ms = Some(60_000);
    let engine = enforced(&doc);
    engine.set_lists(Arc::new(HostLists(Arc::clone(&registry))));
    let now = Instant::now();
    let (_feed, ch) = monitor(&queued_report(&[(0, 0), (1, 0)]));
    let snap = Arc::clone(&ch.borrow());
    engine.admitted_loads(&snap, now);

    let chosen_is_w0 = {
        let gen1 = registry.generation(MODEL);
        let mut placed = engine
            .place(&request(-100, 0, WorkerLists::Single(gen1.single.lent())))
            .expect("placed");
        let chosen = Arc::ptr_eq(&placed.worker, &w0);
        placed.sent(Side::Single);
        chosen
    };
    assert_eq!(gauge_pair(engine, "single"), ("2".into(), "0.125".into()));

    let leaving_worker = if chosen_is_w0 { &w0 } else { &w1 };
    let leaving_obj = if chosen_is_w0 { &id0 } else { &id1 };
    let leaving_id = worker_id(leaving_worker.as_ref());
    registry.remove(leaving_obj);
    engine.on_membership(&Membership::Removed(leaving_id));
    engine.upkeep(now + Duration::from_secs(1));

    assert_eq!(
        gauge_pair(engine, "single"),
        ("1".into(), "0".into()),
        "survivor must remain counted with use 0 after busy sibling departs"
    );
}

#[test]
fn unrelated_model_join_does_not_wipe_a_dropped_pool_before_restaff() {
    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    registry
        .register(ready_worker(&url(0), MODEL))
        .expect("register a0");
    let a1 = registry
        .register(ready_worker(&url(1), MODEL))
        .expect("register a1");
    registry
        .register(ready_worker(&url(2), "model-b"))
        .expect("register b0");

    let engine = enforced(&single_enforce_spec(4));
    engine.set_lists(Arc::new(HostLists(Arc::clone(&registry))));
    let now = Instant::now();
    let (_feed, ch) = monitor(&queued_report(&[(0, 0), (1, 0), (2, 0)]));
    let snap = Arc::clone(&ch.borrow());
    engine.admitted_loads(&snap, now);

    let gen_a = registry.generation(MODEL);
    drop(
        engine
            .place(&request(-100, 0, WorkerLists::Single(gen_a.single.lent())))
            .expect("placed model-a"),
    );
    drop(gen_a);
    assert_eq!(gauge_for(engine, MODEL, "single"), ("2".into(), "0".into()));

    // Model A's list drops, and before upkeep/restaff runs, model B staffs for the first time.
    let logs = logged(|| {
        registry.remove(&a1);
        let gen_b = registry.generation("model-b");
        let req_b = PlaceRequest {
            priority: -100,
            ..PlaceRequest::of("model-b", WorkerLists::Single(gen_b.single.lent()))
        };
        drop(engine.place(&req_b).expect("placed model-b"));
        drop(gen_b);
        assert_eq!(
            gauge_for(engine, MODEL, "single"),
            ("1".into(), "0".into()),
            "model B join must not wipe model A's survivor to 0/1 before model A restaffs"
        );
        engine.upkeep(now + Duration::from_secs(1));
    });

    assert_eq!(gauge_for(engine, MODEL, "single"), ("1".into(), "0".into()));
    assert_eq!(
        gauge_for(engine, "model-b", "single"),
        ("1".into(), "0".into())
    );
    assert!(
        !logs.contains("counts no worker"),
        "unexpected no-worker warning when model B joins: {logs}"
    );
}

#[test]
fn relabelled_worker_losing_required_label_leaves_counted_pool() {
    let mut doc = single_enforce_spec(4);
    doc.view.labels = vec!["tier=gold".to_owned()];
    doc.bindings[0].labels = vec!["tier=gold".to_owned()];

    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    registry
        .register(tiered_worker(0, MODEL, "gold"))
        .expect("register gold w0");

    let engine = enforced(&doc);
    engine.set_lists(Arc::new(HostLists(Arc::clone(&registry))));
    let now = Instant::now();
    let (_feed, ch) = monitor(&queued_report(&[(0, 0)]));
    let snap = Arc::clone(&ch.borrow());
    engine.admitted_loads(&snap, now);

    let gen1 = registry.generation(MODEL);
    drop(
        engine
            .place(&request(-100, 0, WorkerLists::Single(gen1.single.lent())))
            .expect("placed on gold worker"),
    );
    drop(gen1);
    assert_eq!(gauge_pair(engine, "single"), ("1".into(), "0".into()));

    // Same-URL replacement changes label from tier=gold to tier=silver.
    registry.register_or_replace(tiered_worker(0, MODEL, "silver"));
    engine.upkeep(now + Duration::from_secs(1));

    assert_eq!(
        gauge_pair(engine, "single"),
        ("0".into(), "1".into()),
        "relabelled worker losing required tier=gold label must leave counted pool"
    );
}

#[tokio::test(start_paused = true)]
async fn waiting_tickets_on_full_survivor_get_no_unbooked_turn_across_sibling_leave() {
    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    let w0 = ready_worker(&url(0), MODEL);
    let w1 = ready_worker(&url(1), MODEL);
    let id0 = registry.register(Arc::clone(&w0)).expect("register w0");
    let id1 = registry.register(Arc::clone(&w1)).expect("register w1");

    let engine = enforced(&single_enforce_spec(1));
    engine.set_lists(Arc::new(HostLists(Arc::clone(&registry))));
    let now = Instant::now();
    let (feed, ch) = monitor(&queued_report(&[(0, 1), (1, 1)]));
    let snap = Arc::clone(&ch.borrow());
    engine.admitted_loads(&snap, now);

    // Fill pool (both workers already at limit 1 via queued load) and enqueue two waiting tickets.
    let gen1 = registry.generation(MODEL);
    let Err(Unplaced::Held(t1)) =
        engine.place(&request(-100, 0, WorkerLists::Single(gen1.single.lent())))
    else {
        panic!("first request must be held");
    };
    let Err(Unplaced::Held(t2)) =
        engine.place(&request(-100, 0, WorkerLists::Single(gen1.single.lent())))
    else {
        panic!("second request must be held");
    };
    drop(gen1);

    let mut fut1 = Box::pin(engine.turn(t1));
    let mut fut2 = Box::pin(engine.turn(t2));
    assert_eq!(poll_once(fut1.as_mut()), Poll::Pending);
    assert_eq!(poll_once(fut2.as_mut()), Poll::Pending);

    // Sibling w1 leaves while w0 stays full; restaff keeps w0 live without setting UNLISTED.
    registry.remove(&id1);
    let _ = id0;
    engine.sweep(now + Duration::from_secs(1));
    assert_eq!(
        poll_once(fut1.as_mut()),
        Poll::Pending,
        "full survivor must not grant an unbooked UNLISTED turn across sibling leave"
    );
    assert_eq!(poll_once(fut2.as_mut()), Poll::Pending);

    // Now w0 opens 1 slot; only ticket 1 may wake, ticket 2 stays held.
    feed.publish(&queued_report(&[(0, 0)]));
    let snap2 = Arc::clone(&ch.borrow());
    engine.admitted_loads(&snap2, now + Duration::from_secs(2));
    assert_eq!(poll_once(fut1.as_mut()), Poll::Ready(Turn::Now));
    assert_eq!(
        poll_once(fut2.as_mut()),
        Poll::Pending,
        "second ticket must remain held on single free slot"
    );
}

#[test]
fn address_reuse_across_models_does_not_resurrect_old_model_membership() {
    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    let id_a = registry
        .register(ready_worker(&url(0), MODEL))
        .expect("register model-a worker");

    let engine = enforced(&single_enforce_spec(4));
    engine.set_lists(Arc::new(HostLists(Arc::clone(&registry))));
    let now = Instant::now();
    let (_feed, ch) = monitor(&queued_report(&[(0, 0)]));
    let snap = Arc::clone(&ch.borrow());
    engine.admitted_loads(&snap, now);

    let gen_a = registry.generation(MODEL);
    drop(
        engine
            .place(&request(-100, 0, WorkerLists::Single(gen_a.single.lent())))
            .expect("placed model-a"),
    );
    drop(gen_a);
    assert_eq!(gauge_for(engine, MODEL, "single"), ("1".into(), "0".into()));

    // Remove model-a worker and register a new worker serving only model-b at the same URL.
    registry.remove(&id_a);
    registry
        .register(ready_worker(&url(0), "model-b"))
        .expect("register model-b at same url");
    let gen_b = registry.generation("model-b");
    let req_b = PlaceRequest {
        priority: -100,
        ..PlaceRequest::of("model-b", WorkerLists::Single(gen_b.single.lent()))
    };
    drop(engine.place(&req_b).expect("placed model-b"));
    drop(gen_b);
    engine.upkeep(now + Duration::from_secs(1));

    assert_eq!(
        gauge_for(engine, MODEL, "single"),
        ("0".into(), "1".into()),
        "model-a must not count model-b worker registered at the reused address"
    );
    assert_eq!(
        gauge_for(engine, "model-b", "single"),
        ("1".into(), "0".into())
    );
}

#[test]
fn delayed_left_after_regain_does_not_evict_live_worker() {
    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    let w0 = ready_worker(&url(0), MODEL);
    let wid = worker_id(w0.as_ref());
    registry.register(w0).expect("register w0");

    let engine = enforced(&single_enforce_spec(4));
    engine.set_lists(Arc::new(HostLists(Arc::clone(&registry))));
    let now = Instant::now();
    let (_feed, ch) = monitor(&queued_report(&[(0, 0)]));
    let snap = Arc::clone(&ch.borrow());
    engine.admitted_loads(&snap, now);

    let gen1 = registry.generation(MODEL);
    drop(
        engine
            .place(&request(-100, 0, WorkerLists::Single(gen1.single.lent())))
            .expect("placed"),
    );
    drop(gen1);

    // Delayed Left notification arrives after the worker is live in the current generation.
    engine.on_membership(&Membership::Left {
        id: wid,
        models: &[MODEL.to_owned()],
    });
    engine.upkeep(now + Duration::from_secs(1));

    assert_eq!(
        gauge_pair(engine, "single"),
        ("1".into(), "0".into()),
        "delayed Left must not evict a worker present in the current published list"
    );
}

#[tokio::test(start_paused = true)]
async fn heard_event_restaffs_without_waiting_for_upkeep() {
    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    registry
        .register(ready_worker(&url(0), MODEL))
        .expect("register w0");
    let id1 = registry
        .register(ready_worker(&url(1), MODEL))
        .expect("register w1");

    let engine = enforced(&single_enforce_spec(4));
    engine.set_registry(Arc::clone(&registry) as Arc<dyn RegistryMembers>);
    engine.set_lists(Arc::new(HostLists(Arc::clone(&registry))));
    let (_feed, ch) = monitor(&queued_report(&[(0, 0), (1, 0)]));
    engine.set_loads(ch);
    #[expect(
        clippy::disallowed_methods,
        reason = "test spawns the engine task and aborts it before returning"
    )]
    let task = tokio::spawn(engine.run());
    settle().await;

    let gen1 = registry.generation(MODEL);
    drop(
        engine
            .place(&request(-100, 0, WorkerLists::Single(gen1.single.lent())))
            .expect("placed"),
    );
    drop(gen1);
    assert_eq!(gauge_pair(engine, "single"), ("2".into(), "0".into()));

    // Remove w1; the engine task's heard path restaffs immediately without advancing the 1 s timer.
    let logs = logged(|| {
        registry.remove(&id1);
    });
    settle().await;

    assert_eq!(
        gauge_pair(engine, "single"),
        ("1".into(), "0".into()),
        "heard membership event must restaff without waiting for the 1 s upkeep tick"
    );
    assert!(!logs.contains("counts no worker"), "{logs}");
    task.abort();
}

#[cfg(feature = "controller")]
#[test]
fn controller_objects_keep_counted_workers_across_join_and_leave() {
    use crate::{
        engine::{
            decision_engine::{Request, RequestMaker},
            view::RequestFacts,
            LendsLists,
        },
        service::controller::service::ControllerLists,
        store::{GatewayId, MemoryStore, Registrant, WorkerFacts},
        tracking::DecisionGuard,
        worker_host::{Members, Objects},
    };

    struct SingleMaker<'a>(LentList<'a>);
    impl RequestMaker for SingleMaker<'_> {
        fn model(&self) -> &str {
            MODEL
        }
        fn make<'w>(&'w self, _: &'w AppliedSpec) -> Request<'w> {
            Request::of(
                b"req-1",
                RequestFacts {
                    model: MODEL,
                    priority: -100,
                    ..RequestFacts::default()
                },
            )
        }
    }
    impl LendsLists for SingleMaker<'_> {
        fn workers(&self) -> WorkerLists<'_> {
            WorkerLists::Single(self.0)
        }
    }

    let store = MemoryStore::new();
    let catalog = StageRegistry::builtin().holding_requests().holding_labels();
    let spec = AppliedSpec::validate_in(&single_enforce_spec(4), &catalog, &[])
        .expect("valid controller spec");
    store.apply(spec).expect("apply spec");

    let objects = Arc::new(Objects::<Members>::new(Arc::new(WorkerRegistry::new())));
    store.with_snapshot(|world| {
        world
            .applied()
            .set_lists(Arc::new(ControllerLists(Arc::clone(&objects))));
    });

    let facts = |at: usize| WorkerFacts {
        key: url(at),
        engine: url(at),
        incarnation: 1,
        models: vec![MODEL.to_owned()],
        dp_size: 1,
        ..WorkerFacts::default()
    };
    let c0 = objects
        .upsert(&store, facts(0), Registrant::Control)
        .expect("upsert w0");
    let c1 = objects
        .upsert(&store, facts(1), Registrant::Control)
        .expect("upsert w1");
    let _ = c0;
    for (_, w) in objects.registry().get_all_with_ids() {
        w.set_status(WorkerStatus::Ready);
    }

    let now = Instant::now();
    let (_feed, ch) = monitor(&queued_report(&[(0, 0), (1, 0), (2, 0)]));
    let snap = Arc::clone(&ch.borrow());
    store.deciding(|world| world.applied().reported(&snap, now));

    let gen1 = objects.registry().generation(MODEL);
    let maker = SingleMaker(objects.lent(&gen1, Role::Single));
    store.deciding(|world| {
        let guard =
            DecisionGuard::decide_under(world.front().object, GatewayId::LOCAL, &maker, now)
                .expect("decided on controller");
        drop(guard);
    });
    drop(gen1);

    let read_controller_gauges = || {
        let mut page = String::new();
        store.deciding(|world| world.applied().render_series(&mut page));
        let read = |metric: &str| {
            page.lines()
                .find(|line| {
                    line.starts_with(metric)
                        && line.contains("role=\"single\"")
                        && line.contains(&format!("model=\"{MODEL}\""))
                })
                .and_then(|line| line.split_whitespace().last())
                .unwrap_or("<missing>")
                .to_owned()
        };
        (
            read("smg_policy_admission_load_limit_workers{"),
            read("smg_policy_admission_load_limit_use_ratio{"),
        )
    };
    assert_eq!(read_controller_gauges(), ("2".into(), "0".into()));

    // Remove w1 through Objects and run controller sweep; staying w0 remains counted.
    let w1_id = c1.id();
    let w1_rev = objects.read_row(w1_id).expect("w1 row").revision;
    objects.remove(&store, w1_id, w1_rev);
    let logs = logged(|| {
        store.deciding(|world| world.applied().sweep(now + Duration::from_secs(1)));
    });
    assert_eq!(
        read_controller_gauges(),
        ("1".into(), "0".into()),
        "controller sweep must keep staying worker counted after leave"
    );
    assert!(
        !logs.contains("counts no worker"),
        "unexpected no-worker warning on controller leave: {logs}"
    );

    // Join w2 through Objects and run controller sweep; both w0 and w2 are counted.
    objects
        .upsert(&store, facts(2), Registrant::Control)
        .expect("upsert w2");
    for (_, w) in objects.registry().get_all_with_ids() {
        w.set_status(WorkerStatus::Ready);
    }
    let logs = logged(|| {
        store.deciding(|world| world.applied().sweep(now + Duration::from_secs(2)));
    });
    assert_eq!(
        read_controller_gauges(),
        ("2".into(), "0".into()),
        "controller sweep must count newly joined worker alongside survivor"
    );
    assert!(
        !logs.contains("counts no worker"),
        "unexpected no-worker warning on controller join: {logs}"
    );
}
