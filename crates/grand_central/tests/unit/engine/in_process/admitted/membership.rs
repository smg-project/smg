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
        framework::admission::on_staff_step,
        in_process::{
            lists::{LentList, ListCell, ModelLists, PublishedList},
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
            PublishedList::new(workers).with_role(Role::from(kind))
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

    fn resolve_model_alias(&self, model: &str) -> Option<Arc<str>> {
        self.0.resolve_model_alias(model)
    }

    fn model_alias_generation(&self) -> Option<u64> {
        Some(self.0.model_alias_generation())
    }

    fn model_has_worker(&self, model: &str, worker: &Arc<dyn Worker>) -> Option<bool> {
        Some(self.0.contains_model_worker(model, worker))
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
    tokio::time::advance(Duration::from_millis(1)).await;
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
    assert_eq!(
        gauge_for(engine, MODEL, "single"),
        ("0".into(), "1".into()),
        "model-a must not count model-b replacement worker before upkeep"
    );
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

#[cfg(feature = "controller")]
#[test]
fn controller_lists_absent_model_does_not_fill_shared_empty_generation_cell() {
    use crate::{
        service::controller::service::ControllerLists,
        worker_host::{Members, Objects},
    };

    let objects = Arc::new(Objects::<Members>::new(Arc::new(WorkerRegistry::new())));
    let lists = ControllerLists(Arc::clone(&objects));
    let engine = enforced(&single_enforce_spec(4));

    let empty_gen = objects.registry().generation("absent-model");
    let shared_cell = objects.lent(&empty_gen, Role::Single).cell;
    let mut handed = 0usize;
    lists.role_lists_of("absent-model", Role::Single, &mut |lent| {
        handed += 1;
        assert!(lent.workers.is_empty());
        assert!(
            !std::ptr::eq(lent.cell, shared_cell),
            "absent model must lend a call-owned ListCell, not empty_generation's shared cell"
        );
        let _ = engine.conversions(lent);
    });
    assert_eq!(handed, 1);

    let cell_dbg = format!("{shared_cell:?}");
    assert!(
        cell_dbg.contains("values: 0"),
        "shared empty_generation cell must retain no PoolMembers: {cell_dbg}"
    );

    let g0 = lists.model_alias_generation();
    let aliased: Arc<dyn Worker> = Arc::new(
        <BasicWorkerBuilder>::new(url(9))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .model(ModelCard::new("model-b").with_alias("alias-a"))
            .health_config(no_health_check())
            .build(),
    );
    objects
        .registry()
        .register(Arc::clone(&aliased))
        .expect("register aliased worker");
    assert_eq!(
        lists.resolve_model_alias("alias-a").as_deref(),
        Some("model-b")
    );
    assert!(lists.model_alias_generation() > g0);
    assert_eq!(lists.model_has_worker("alias-a", &aliased), Some(true));
    assert_eq!(lists.model_has_worker("missing", &aliased), Some(false));
}

#[test]
fn standalone_decode_in_pool_zero_restaffs_from_decode_workers_not_prefill() {
    use crate::engine::{
        decision_engine::{Request, RequestMaker},
        view::{Phase, RequestFacts},
        LendsLists,
    };

    struct PhaseMaker<'a>(LentList<'a>, Phase);
    impl RequestMaker for PhaseMaker<'_> {
        fn model(&self) -> &str {
            MODEL
        }
        fn make<'w>(&'w self, _: &'w AppliedSpec) -> Request<'w> {
            Request::of(
                b"req-decode",
                RequestFacts {
                    model: MODEL,
                    phase: self.1,
                    priority: -100,
                    ..RequestFacts::default()
                },
            )
        }
    }
    impl LendsLists for PhaseMaker<'_> {
        fn workers(&self) -> WorkerLists<'_> {
            WorkerLists::Single(self.0)
        }
    }

    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    for at in 0..3 {
        registry
            .register(typed_worker(at, MODEL, WorkerType::Prefill))
            .expect("register prefill");
    }
    registry
        .register(typed_worker(3, MODEL, WorkerType::Decode))
        .expect("register d0");

    let engine = enforced(&single_enforce_spec(4));
    engine.set_lists(Arc::new(HostLists(Arc::clone(&registry))));
    let now = Instant::now();
    let (_feed, ch) = monitor(&queued_report(&[(0, 0), (1, 0), (2, 0), (3, 0), (4, 0)]));
    let snap = Arc::clone(&ch.borrow());
    engine.admitted_loads(&snap, now);

    let gen1 = registry.generation(MODEL);
    let maker = PhaseMaker(gen1.decode.lent(), Phase::Decode);
    engine.decide_at(&maker, || now).expect("decided decode");
    drop(gen1);
    assert_eq!(gauge_pair(engine, "single").0, "1");

    registry
        .register(typed_worker(4, MODEL, WorkerType::Decode))
        .expect("register d1");
    engine.upkeep(now + Duration::from_secs(1));

    assert_eq!(
        gauge_pair(engine, "single").0,
        "2",
        "standalone decode in pool 0 must restaff from decode workers (2), not prefill workers (3)"
    );
}

#[test]
fn restaffing_one_role_in_shared_pool_zero_preserves_live_list_of_another_role() {
    use crate::engine::{
        decision_engine::{Request, RequestMaker},
        view::{Phase, RequestFacts},
        LendsLists,
    };

    struct PhaseMaker<'a>(LentList<'a>, Phase);
    impl RequestMaker for PhaseMaker<'_> {
        fn model(&self) -> &str {
            MODEL
        }
        fn make<'w>(&'w self, _: &'w AppliedSpec) -> Request<'w> {
            Request::of(
                b"req-phase",
                RequestFacts {
                    model: MODEL,
                    phase: self.1,
                    priority: -100,
                    ..RequestFacts::default()
                },
            )
        }
    }
    impl LendsLists for PhaseMaker<'_> {
        fn workers(&self) -> WorkerLists<'_> {
            WorkerLists::Single(self.0)
        }
    }

    #[derive(Debug)]
    struct DecodeOnlyProvider(Mutex<Arc<PublishedList>>);

    impl ModelLists for DecodeOnlyProvider {
        fn role_lists_of(&self, _model: &str, role: Role, hand: &mut dyn FnMut(LentList<'_>)) {
            if role == Role::Decode {
                let list = Arc::clone(&self.0.lock());
                hand(list.lent());
            }
        }
    }

    let live_single = PublishedList::new(Arc::from([ready_worker(&url(0), MODEL)]));
    let old_decode = PublishedList::new(Arc::from([typed_worker(1, MODEL, WorkerType::Decode)]));
    let new_decode = Arc::new(PublishedList::new(Arc::from([typed_worker(
        2,
        MODEL,
        WorkerType::Decode,
    )])));

    let engine = enforced(&single_enforce_spec(4));
    engine.set_lists(Arc::new(DecodeOnlyProvider(Mutex::new(Arc::clone(
        &new_decode,
    )))));
    let now = Instant::now();
    let (_feed, ch) = monitor(&queued_report(&[(0, 0), (1, 0), (2, 0)]));
    let snap = Arc::clone(&ch.borrow());
    engine.admitted_loads(&snap, now);

    drop(
        engine
            .place(&request(-100, 0, WorkerLists::Single(live_single.lent())))
            .expect("placed single"),
    );
    let maker = PhaseMaker(old_decode.lent(), Phase::Decode);
    engine.decide_at(&maker, || now).expect("decided decode");
    assert_eq!(gauge_pair(engine, "single").0, "2");

    drop(old_decode);
    engine.upkeep(now + Duration::from_secs(1));

    assert_eq!(
        gauge_pair(engine, "single").0,
        "2",
        "restaffing decode in pool 0 must preserve the still-live single list alongside new decode"
    );
    drop(live_single);
}

#[test]
fn http_placement_before_restaff_does_not_lose_surviving_grpc_workers() {
    #[derive(Debug)]
    struct DualTransportGen {
        http: PublishedList,
        grpc: PublishedList,
        all: Arc<[Arc<dyn Worker>]>,
    }

    impl Generation for DualTransportGen {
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

    #[derive(Debug)]
    struct DualTransportLists(Arc<WorkerRegistry<DualTransportGen>>);

    impl ModelLists for DualTransportLists {
        fn role_lists_of(&self, model: &str, role: Role, hand: &mut dyn FnMut(LentList<'_>)) {
            if role != Role::Single {
                return;
            }
            let gen = self.0.generation(model);
            let mut handed = false;
            for list in [&gen.http, &gen.grpc] {
                if !list.workers().is_empty() {
                    hand(list.lent());
                    handed = true;
                }
            }
            if !handed {
                let own = ListCell::default();
                hand(LentList::of(gen.http.workers(), &own));
            }
        }
    }

    let grpc_worker = |at: usize| -> Arc<dyn Worker> {
        let worker = <BasicWorkerBuilder>::new(url(at))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new(MODEL))
            .health_config(no_health_check())
            .build();
        worker.set_status(WorkerStatus::Ready);
        Arc::new(worker)
    };

    let registry = Arc::new(WorkerRegistry::<DualTransportGen>::new());
    registry
        .register(ready_worker(&url(0), MODEL))
        .expect("register h0");
    registry.register(grpc_worker(1)).expect("register g0");

    let engine = enforced(&single_enforce_spec(4));
    engine.set_lists(Arc::new(DualTransportLists(Arc::clone(&registry))));
    let now = Instant::now();
    let (_feed, ch) = monitor(&queued_report(&[(0, 0), (1, 0), (2, 0)]));
    let snap = Arc::clone(&ch.borrow());
    engine.admitted_loads(&snap, now);

    let gen1 = registry.generation(MODEL);
    drop(
        engine
            .place(&request(-100, 0, WorkerLists::Single(gen1.http.lent())))
            .expect("placed http"),
    );
    drop(
        engine
            .place(&request(-100, 0, WorkerLists::Single(gen1.grpc.lent())))
            .expect("placed grpc"),
    );
    drop(gen1);
    assert_eq!(gauge_pair(engine, "single"), ("2".into(), "0".into()));

    // A new HTTP worker joins (killing both old HTTP and gRPC slices). Before upkeep runs,
    // an HTTP placement staffs the new HTTP slice and prunes both expired slices.
    registry
        .register(ready_worker(&url(2), MODEL))
        .expect("register h1");
    let gen2 = registry.generation(MODEL);
    drop(
        engine
            .place(&request(-100, 0, WorkerLists::Single(gen2.http.lent())))
            .expect("placed http on gen2"),
    );
    drop(gen2);

    engine.upkeep(now + Duration::from_secs(1));
    assert_eq!(
        gauge_pair(engine, "single"),
        ("3".into(), "0".into()),
        "upkeep must still reconcile surviving gRPC worker after an intervening HTTP placement"
    );
}

#[test]
fn replacing_decoder_between_upkeep_passes_emits_no_false_no_worker_warning() {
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

    // Replace decoder d0 -> d1 between upkeep passes (no intermediate upkeep).
    let logs = logged(|| {
        registry
            .register(typed_worker(2, MODEL, WorkerType::Decode))
            .expect("register d1");
        registry.remove(&d0);
        engine.upkeep(now + Duration::from_secs(1));
    });

    assert_eq!(gauge_pair(engine, "prefill"), ("1".into(), "0".into()));
    assert_eq!(gauge_pair(engine, "decode"), ("1".into(), "0".into()));
    assert!(
        !logs.contains("counts no worker"),
        "batched restaff across prefill+decode must emit no false no-worker warning: {logs}"
    );
}

fn sent_only_enforce_spec(limit: u32) -> PolicySpec {
    let mut doc = stock("round_robin");
    let admission: Admission = serde_json::from_value(json!({
        "load_limits": {
            "single": [{ "limit": limit, "metrics": [{ "name": "sent.requests" }] }]
        },
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 8, "timeout_ms": 500 }],
        },
    }))
    .expect("valid admission");
    doc.generation = 1;
    doc.profiles
        .values_mut()
        .next()
        .expect("a profile")
        .sent_ttl_ms = Some(60_000);
    doc.admissions.insert("batch".to_owned(), admission);
    doc.bindings[0].admission = Some("batch".to_owned());
    doc
}

#[tokio::test(start_paused = true)]
async fn heard_join_of_ready_worker_wakes_fifo_ticket_under_sent_requests_limit() {
    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    registry
        .register(ready_worker(&url(0), MODEL))
        .expect("register w0");

    let engine = enforced(&sent_only_enforce_spec(1));
    engine.set_registry(Arc::clone(&registry) as Arc<dyn RegistryMembers>);
    engine.set_lists(Arc::new(HostLists(Arc::clone(&registry))));
    #[expect(
        clippy::disallowed_methods,
        reason = "test spawns the engine task and aborts it before returning"
    )]
    let task = tokio::spawn(engine.run());
    settle().await;

    let gen1 = registry.generation(MODEL);
    let mut first = engine
        .place(&request(-100, 0, WorkerLists::Single(gen1.single.lent())))
        .expect("first placed");
    first.sent(Side::Single);
    drop(first);

    let Err(Unplaced::Held(t1)) =
        engine.place(&request(-100, 0, WorkerLists::Single(gen1.single.lent())))
    else {
        panic!("second request must be held while w0 is at sent.requests limit 1");
    };
    drop(gen1);

    let mut fut1 = Box::pin(engine.turn(t1));
    assert_eq!(poll_once(fut1.as_mut()), Poll::Pending);

    // Join a ready second worker; heard restaff must wake t1 immediately without upkeep.
    registry
        .register(ready_worker(&url(1), MODEL))
        .expect("register w1");
    settle().await;

    assert_eq!(
        poll_once(fut1.as_mut()),
        Poll::Ready(Turn::Now),
        "joining a ready worker must wake waiting FIFO ticket on heard path without waiting for upkeep"
    );
    task.abort();
}

#[tokio::test(start_paused = true)]
async fn heard_removal_of_last_worker_wakes_fifo_ticket_immediately() {
    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    let id0 = registry
        .register(ready_worker(&url(0), MODEL))
        .expect("register w0");

    let engine = enforced(&sent_only_enforce_spec(1));
    engine.set_registry(Arc::clone(&registry) as Arc<dyn RegistryMembers>);
    engine.set_lists(Arc::new(HostLists(Arc::clone(&registry))));
    #[expect(
        clippy::disallowed_methods,
        reason = "test spawns the engine task and aborts it before returning"
    )]
    let task = tokio::spawn(engine.run());
    settle().await;

    let gen1 = registry.generation(MODEL);
    let mut first = engine
        .place(&request(-100, 0, WorkerLists::Single(gen1.single.lent())))
        .expect("first placed");
    first.sent(Side::Single);
    drop(first);

    let Err(Unplaced::Held(t1)) =
        engine.place(&request(-100, 0, WorkerLists::Single(gen1.single.lent())))
    else {
        panic!("second request must be held while w0 is full");
    };
    drop(gen1);

    let mut fut1 = Box::pin(engine.turn(t1));
    assert_eq!(poll_once(fut1.as_mut()), Poll::Pending);

    // Remove the last worker; heard restaff empties the pool and must wake t1 immediately.
    registry.remove(&id0);
    settle().await;

    assert_eq!(
        poll_once(fut1.as_mut()),
        Poll::Ready(Turn::Now),
        "emptying a pool must wake waiting FIFO ticket on heard path without waiting for upkeep"
    );
    task.abort();
}

#[tokio::test(start_paused = true)]
async fn list_expiring_between_restaff_scan_and_sweep_grants_no_unbooked_turn() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};

    #[derive(Debug)]
    struct DropHeldOnTrigger {
        registry: Arc<WorkerRegistry<RoleLists>>,
        held: Mutex<Option<Arc<RoleLists>>>,
        armed: AtomicBool,
        model_fetches: AtomicUsize,
        model_fetches_at_drop: AtomicUsize,
    }

    impl ModelLists for DropHeldOnTrigger {
        fn role_lists_of(&self, model: &str, role: Role, hand: &mut dyn FnMut(LentList<'_>)) {
            if model == MODEL {
                self.model_fetches.fetch_add(1, SeqCst);
            }
            if model == "trigger" && self.armed.swap(false, SeqCst) {
                self.model_fetches_at_drop
                    .store(self.model_fetches.load(SeqCst), SeqCst);
                let _ = self.held.lock().take();
            }
            let gen = self.registry.generation(model);
            let list = match role {
                Role::Single => &gen.single,
                Role::Prefill => &gen.prefill,
                Role::Decode => &gen.decode,
                Role::Encode => &gen.encode,
            };
            if list.workers().is_empty() {
                let own = ListCell::default();
                hand(LentList::of(list.workers(), &own));
            } else {
                hand(list.lent());
            }
        }
    }

    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    registry
        .register(ready_worker(&url(0), MODEL))
        .expect("register w0");
    let id1 = registry
        .register(ready_worker(&url(1), MODEL))
        .expect("register w1");
    let trig_id = registry
        .register(ready_worker(&url(2), "trigger"))
        .expect("register trig");

    let engine = enforced(&single_enforce_spec(1));
    let now = Instant::now();
    let (_feed, ch) = monitor(&queued_report(&[(0, 1), (1, 1), (2, 0)]));
    let snap = Arc::clone(&ch.borrow());
    engine.admitted_loads(&snap, now);

    // Staff trigger model so its drop causes restaff_unlisted to invoke role_lists_of("trigger").
    let trig_gen = registry.generation("trigger");
    let trig_req = PlaceRequest {
        priority: -100,
        ..PlaceRequest::of("trigger", WorkerLists::Single(trig_gen.single.lent()))
    };
    drop(engine.place(&trig_req).expect("placed trigger"));
    drop(trig_gen);

    // Staff MODEL on two full workers and enqueue two waiting tickets.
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

    let provider = Arc::new(DropHeldOnTrigger {
        registry: Arc::clone(&registry),
        held: Mutex::new(Some(gen1)),
        armed: AtomicBool::new(false),
        model_fetches: AtomicUsize::new(0),
        model_fetches_at_drop: AtomicUsize::new(usize::MAX),
    });
    engine.set_lists(Arc::clone(&provider) as Arc<dyn ModelLists>);

    // Clear initial staffing refresh bits while the trigger is unarmed and gen1 is still pinned.
    engine.sweep(now);
    provider.model_fetches.store(0, SeqCst);

    let mut fut1 = Box::pin(engine.turn(t1));
    let mut fut2 = Box::pin(engine.turn(t2));
    assert_eq!(poll_once(fut1.as_mut()), Poll::Pending);
    assert_eq!(poll_once(fut2.as_mut()), Poll::Pending);

    registry.remove(&id1);
    registry.remove(&trig_id);
    provider.armed.store(true, SeqCst);
    engine.sweep(now + Duration::from_secs(1));

    assert_eq!(
        provider.model_fetches_at_drop.load(SeqCst),
        0,
        "MODEL must not be fetched on the first pass while gen1 is pinned"
    );
    assert_eq!(
        provider.model_fetches.load(SeqCst),
        1,
        "sweep retry must fetch MODEL after gen1 expires during the first pass"
    );
    assert_eq!(
        poll_once(fut1.as_mut()),
        Poll::Pending,
        "provider-backed list expiring between restaff scan and sweep must not set UNLISTED or grant an unbooked turn"
    );
    assert_eq!(poll_once(fut2.as_mut()), Poll::Pending);
    assert_eq!(gauge_pair(engine, "single"), ("1".into(), "1".into()));
}

#[tokio::test(start_paused = true)]
async fn panic_during_restaff_in_sweep_does_not_skip_admitted_and_ticket_sweeps() {
    use std::sync::atomic::{AtomicBool, Ordering::SeqCst};

    use smg_worker::identity::basic::RequestCompletionSink;

    #[derive(Debug)]
    struct DropsLoudly(Arc<AtomicBool>);
    impl RequestCompletionSink for DropsLoudly {
        fn request_completed(&self, _worker: &dyn Worker) {}
    }
    impl Drop for DropsLoudly {
        fn drop(&mut self) {
            assert!(
                !self.0.load(SeqCst),
                "simulated worker drop panic during restaff"
            );
        }
    }

    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    let armed = Arc::new(AtomicBool::new(false));
    let w_a = ready_worker(&url(0), MODEL);
    w_a.set_completion_sink(Some(Arc::new(DropsLoudly(Arc::clone(&armed)))));
    let id_a = registry.register(w_a).expect("register w_a");

    // model-b starts with one NotReady worker so a request waits on a ticket; then w_b becomes
    // Ready so only admitted_swept + tickets.sweep can notice readiness and wake the ticket.
    let w_b = ready_worker(&url(1), "model-b");
    w_b.set_status(WorkerStatus::NotReady);
    registry.register(Arc::clone(&w_b)).expect("register w_b");

    let engine = enforced(&single_enforce_spec(4));
    engine.set_lists(Arc::new(HostLists(Arc::clone(&registry))));
    let now = Instant::now();
    let (_feed, ch) = monitor(&queued_report(&[(0, 0), (1, 0)]));
    let snap = Arc::clone(&ch.borrow());
    engine.admitted_loads(&snap, now);

    let gen_a = registry.generation(MODEL);
    drop(
        engine
            .place(&request(-100, 0, WorkerLists::Single(gen_a.single.lent())))
            .expect("placed model-a"),
    );
    drop(gen_a);

    let gen_b = registry.generation("model-b");
    let req_b = PlaceRequest {
        priority: -100,
        ..PlaceRequest::of("model-b", WorkerLists::Single(gen_b.single.lent()))
    };
    let Err(Unplaced::Held(t_b)) = engine.place(&req_b) else {
        panic!("model-b request must be held while w_b is NotReady");
    };
    let mut fut_b = Box::pin(engine.turn(t_b));
    assert_eq!(poll_once(fut_b.as_mut()), Poll::Pending);

    // Remove w_a so restaff_unlisted retires and drops it (triggering DropsLoudly panic),
    // and flip w_b Ready so admitted_swept + tickets.sweep must wake t_b.
    registry.remove(&id_a);
    armed.store(true, SeqCst);
    w_b.set_status(WorkerStatus::Ready);

    engine.upkeep(now + Duration::from_secs(1));

    assert!(
        engine.upkeep_faults() >= 1,
        "caught restaff panic must increment upkeep_faults"
    );
    assert_eq!(
        poll_once(fut_b.as_mut()),
        Poll::Ready(Turn::Now),
        "panic in restaff_unlisted must not skip admitted_swept and tickets.sweep"
    );
    drop(gen_b);
}

#[test]
fn multi_model_in_place_replacement_racing_heard_emits_no_false_no_worker_warning() {
    let make = || -> Arc<dyn Worker> {
        let w = <BasicWorkerBuilder>::new(url(0))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .models(vec![ModelCard::new(MODEL), ModelCard::new("model-b")])
            .health_config(no_health_check())
            .build();
        w.set_status(WorkerStatus::Ready);
        Arc::new(w)
    };

    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    registry.register(make()).expect("register shared worker");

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

    let gen_b = registry.generation("model-b");
    let req_b = PlaceRequest {
        priority: -100,
        ..PlaceRequest::of("model-b", WorkerLists::Single(gen_b.single.lent()))
    };
    drop(engine.place(&req_b).expect("placed model-b"));
    drop(gen_b);

    assert_eq!(gauge_for(engine, MODEL, "single"), ("1".into(), "0".into()));
    assert_eq!(
        gauge_for(engine, "model-b", "single"),
        ("1".into(), "0".into())
    );

    // Replace in place; model-a placement races ahead of heard/upkeep restaffing model-b.
    registry.register_or_replace(make());
    let logs = logged(|| {
        let gen_a2 = registry.generation(MODEL);
        drop(
            engine
                .place(&request(-100, 0, WorkerLists::Single(gen_a2.single.lent())))
                .expect("placed model-a on replacement"),
        );
        drop(gen_a2);
        assert_eq!(
            gauge_for(engine, "model-b", "single"),
            ("1".into(), "0".into()),
            "in-place replacement serving model-b must keep model-b counted before upkeep"
        );
        engine.upkeep(now + Duration::from_secs(1));
    });

    assert!(
        !logs.contains("counts no worker"),
        "in-place replacement of multi-model worker must emit no false no-worker warning: {logs}"
    );
    assert_eq!(gauge_for(engine, MODEL, "single"), ("1".into(), "0".into()));
    assert_eq!(
        gauge_for(engine, "model-b", "single"),
        ("1".into(), "0".into())
    );
}

#[test]
fn single_phase_prefill_list_keeps_prefill_role_across_refresh() {
    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    registry
        .register(typed_worker(0, MODEL, WorkerType::Prefill))
        .expect("register p0");
    let id1 = registry
        .register(typed_worker(1, MODEL, WorkerType::Prefill))
        .expect("register p1");

    let engine = enforced(&single_enforce_spec(4));
    engine.set_lists(Arc::new(HostLists(Arc::clone(&registry))));
    let now = Instant::now();
    let (_feed, ch) = monitor(&queued_report(&[(0, 0), (1, 0)]));
    let snap = Arc::clone(&ch.borrow());
    engine.admitted_loads(&snap, now);

    // Mirrors HTTP PD token counting: WorkerLists::Single over a prefill list on a PD-only model.
    let gen1 = registry.generation(MODEL);
    drop(
        engine
            .place(&request(-100, 0, WorkerLists::Single(gen1.prefill.lent())))
            .expect("placed over prefill list"),
    );
    assert_eq!(gauge_pair(engine, "single"), ("2".into(), "0".into()));

    engine.upkeep(now + Duration::from_secs(1));
    assert_eq!(
        gauge_pair(engine, "single"),
        ("2".into(), "0".into()),
        "refresh must preserve the prefill list role rather than replacing it with empty regular workers"
    );
    drop(gen1);

    registry.remove(&id1);
    engine.upkeep(now + Duration::from_secs(2));
    assert_eq!(
        gauge_pair(engine, "single"),
        ("1".into(), "0".into()),
        "leaving prefill worker must still restaff from Role::Prefill"
    );
}

#[tokio::test(start_paused = true)]
async fn sequence_conflict_with_empty_filtered_http_list_grants_no_unbooked_turn() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};

    #[derive(Debug)]
    struct DualGen {
        http: PublishedList,
        grpc: PublishedList,
        all: Arc<[Arc<dyn Worker>]>,
    }

    impl Generation for DualGen {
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

    #[derive(Debug)]
    struct RacingDualLists {
        registry: Arc<WorkerRegistry<DualGen>>,
        engine: &'static InProcess,
        race_once: AtomicBool,
        calls: AtomicUsize,
    }

    impl ModelLists for RacingDualLists {
        fn role_lists_of(&self, model: &str, role: Role, hand: &mut dyn FnMut(LentList<'_>)) {
            if role != Role::Single {
                return;
            }
            self.calls.fetch_add(1, SeqCst);
            let gen = self.registry.generation(model);
            if self.race_once.swap(false, SeqCst) {
                // Intervening HTTP placement installs an empty filtered cut and advances staff_seq.
                let _ = self
                    .engine
                    .place(&request(-100, 0, WorkerLists::Single(gen.http.lent())));
            }
            let mut handed = false;
            for list in [&gen.http, &gen.grpc] {
                if !list.workers().is_empty() {
                    hand(list.lent());
                    handed = true;
                }
            }
            if !handed {
                let own = ListCell::default();
                hand(LentList::of(gen.http.workers(), &own));
            }
        }
    }

    let make = |at: usize, mode: ConnectionMode, tier: &str| -> Arc<dyn Worker> {
        let w = <BasicWorkerBuilder>::new(url(at))
            .worker_type(WorkerType::Regular)
            .connection_mode(mode)
            .model(ModelCard::new(MODEL))
            .label("tier", tier)
            .health_config(no_health_check())
            .build();
        w.set_status(WorkerStatus::Ready);
        Arc::new(w)
    };

    let mut doc = single_enforce_spec(1);
    doc.view.labels = vec!["tier=gold".to_owned()];
    doc.bindings[0].labels = vec!["tier=gold".to_owned()];

    let registry = Arc::new(WorkerRegistry::<DualGen>::new());
    registry
        .register(make(0, ConnectionMode::Http, "silver"))
        .expect("register silver http");
    registry
        .register(make(1, ConnectionMode::Grpc, "gold"))
        .expect("register gold g0");
    let id_g1 = registry
        .register(make(2, ConnectionMode::Grpc, "gold"))
        .expect("register gold g1");

    let engine = enforced(&doc);
    let provider = Arc::new(RacingDualLists {
        registry: Arc::clone(&registry),
        engine,
        race_once: AtomicBool::new(false),
        calls: AtomicUsize::new(0),
    });
    engine.set_lists(Arc::clone(&provider) as Arc<dyn ModelLists>);

    let now = Instant::now();
    let (_feed, ch) = monitor(&queued_report(&[(0, 0), (1, 1), (2, 1)]));
    let snap = Arc::clone(&ch.borrow());
    engine.admitted_loads(&snap, now);

    let gen1 = registry.generation(MODEL);
    let Err(Unplaced::Held(t1)) =
        engine.place(&request(-100, 0, WorkerLists::Single(gen1.grpc.lent())))
    else {
        panic!("first request must be held while gold gRPC workers are full");
    };
    let Err(Unplaced::Held(t2)) =
        engine.place(&request(-100, 0, WorkerLists::Single(gen1.grpc.lent())))
    else {
        panic!("second request must be held");
    };
    drop(gen1);

    let mut fut1 = Box::pin(engine.turn(t1));
    let mut fut2 = Box::pin(engine.turn(t2));
    assert_eq!(poll_once(fut1.as_mut()), Poll::Pending);
    assert_eq!(poll_once(fut2.as_mut()), Poll::Pending);

    registry.remove(&id_g1);
    provider.race_once.store(true, SeqCst);
    engine.sweep(now + Duration::from_secs(1));

    assert_eq!(
        poll_once(fut1.as_mut()),
        Poll::Pending,
        "sequence conflict with empty filtered HTTP cut must not grant unbooked turns against full gRPC survivor"
    );
    assert_eq!(poll_once(fut2.as_mut()), Poll::Pending);
    assert_eq!(gauge_pair(engine, "single"), ("1".into(), "1".into()));
    assert!(
        provider.calls.load(SeqCst) >= 2,
        "conflicting pool must be reconciled before sweep completes"
    );
}

#[tokio::test(start_paused = true)]
async fn panicking_provider_refresh_protects_expired_pool_from_unlisted_turn() {
    use std::sync::atomic::{AtomicBool, Ordering::SeqCst};

    #[derive(Debug)]
    struct PanicAfterHand {
        registry: Arc<WorkerRegistry<RoleLists>>,
        should_panic: AtomicBool,
    }

    impl ModelLists for PanicAfterHand {
        fn role_lists_of(&self, model: &str, role: Role, hand: &mut dyn FnMut(LentList<'_>)) {
            if role != Role::Single {
                return;
            }
            let gen = self.registry.generation(model);
            hand(gen.single.lent());
            assert!(
                !self.should_panic.load(SeqCst),
                "simulated provider panic after handing surviving worker"
            );
        }
    }

    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    registry
        .register(ready_worker(&url(0), MODEL))
        .expect("register w0");
    let id1 = registry
        .register(ready_worker(&url(1), MODEL))
        .expect("register w1");

    let engine = enforced(&single_enforce_spec(1));
    let provider = Arc::new(PanicAfterHand {
        registry: Arc::clone(&registry),
        should_panic: AtomicBool::new(true),
    });
    engine.set_lists(Arc::clone(&provider) as Arc<dyn ModelLists>);

    let now = Instant::now();
    let (_feed, ch) = monitor(&queued_report(&[(0, 1), (1, 1)]));
    let snap = Arc::clone(&ch.borrow());
    engine.admitted_loads(&snap, now);

    let gen1 = registry.generation(MODEL);
    let Err(Unplaced::Held(t1)) =
        engine.place(&request(-100, 0, WorkerLists::Single(gen1.single.lent())))
    else {
        panic!("first request must be held while workers are full");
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

    registry.remove(&id1);
    engine.sweep(now + Duration::from_secs(1));

    assert!(
        engine.upkeep_faults() >= 1,
        "provider panic must be counted as an upkeep fault"
    );
    assert_eq!(
        poll_once(fut1.as_mut()),
        Poll::Pending,
        "failed provider refresh must not mark the phase uncovered or grant an unbooked FIFO turn"
    );
    assert_eq!(poll_once(fut2.as_mut()), Poll::Pending);
    assert_eq!(gauge_pair(engine, "single"), ("1".into(), "1".into()));

    // Once the provider recovers, the next sweep reconciles cleanly.
    provider.should_panic.store(false, SeqCst);
    engine.sweep(now + Duration::from_secs(2));
    assert_eq!(poll_once(fut1.as_mut()), Poll::Pending);
    assert_eq!(poll_once(fut2.as_mut()), Poll::Pending);
    assert_eq!(gauge_pair(engine, "single"), ("1".into(), "1".into()));
}

#[tokio::test(start_paused = true)]
async fn list_expiring_during_staffed_into_walk_does_not_mark_unstaffed() {
    #[derive(Debug)]
    struct DualGen {
        http: PublishedList,
        grpc: PublishedList,
        all: Arc<[Arc<dyn Worker>]>,
    }

    impl Generation for DualGen {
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

    #[derive(Debug)]
    struct DualLists(Arc<WorkerRegistry<DualGen>>);

    impl ModelLists for DualLists {
        fn role_lists_of(&self, model: &str, role: Role, hand: &mut dyn FnMut(LentList<'_>)) {
            if role != Role::Single {
                return;
            }
            let gen = self.0.generation(model);
            let mut handed = false;
            for list in [&gen.http, &gen.grpc] {
                if !list.workers().is_empty() {
                    hand(list.lent());
                    handed = true;
                }
            }
            if !handed {
                let own = ListCell::default();
                hand(LentList::of(gen.http.workers(), &own));
            }
        }
    }

    let make = |at: usize, mode: ConnectionMode, tier: &str| -> Arc<dyn Worker> {
        let w = <BasicWorkerBuilder>::new(url(at))
            .worker_type(WorkerType::Regular)
            .connection_mode(mode)
            .model(ModelCard::new(MODEL))
            .label("tier", tier)
            .health_config(no_health_check())
            .build();
        w.set_status(WorkerStatus::Ready);
        Arc::new(w)
    };

    let mut doc = single_enforce_spec(1);
    doc.view.labels = vec!["tier=gold".to_owned()];
    doc.bindings[0].labels = vec!["tier=gold".to_owned()];

    let registry = Arc::new(WorkerRegistry::<DualGen>::new());
    registry
        .register(make(0, ConnectionMode::Http, "silver"))
        .expect("register silver http");
    registry
        .register(make(1, ConnectionMode::Grpc, "gold"))
        .expect("register gold g0");
    let id_g1 = registry
        .register(make(2, ConnectionMode::Grpc, "gold"))
        .expect("register gold g1");

    let engine = enforced(&doc);
    engine.set_lists(Arc::new(DualLists(Arc::clone(&registry))));

    let now = Instant::now();
    let (_feed, ch) = monitor(&queued_report(&[(0, 0), (1, 1), (2, 1)]));
    let snap = Arc::clone(&ch.borrow());
    engine.admitted_loads(&snap, now);

    // Pin gen1 so dead == 0 when the HTTP placement enters staffed_into.
    let gen1 = Arc::new(Mutex::new(Some(registry.generation(MODEL))));
    let Err(Unplaced::Held(t1)) = engine.place(&request(
        -100,
        0,
        WorkerLists::Single(gen1.lock().as_ref().expect("gen1").grpc.lent()),
    )) else {
        panic!("first request must be held while gold gRPC workers are full");
    };
    let mut fut1 = Box::pin(engine.turn(t1));
    assert_eq!(poll_once(fut1.as_mut()), Poll::Pending);

    registry.remove(&id_g1);
    let gen2 = registry.generation(MODEL);

    let drop_gen1 = Arc::clone(&gen1);
    let _hook = on_staff_step(move || {
        drop(drop_gen1.lock().take());
    });
    // HTTP placement sees dead == 0, then gen1 drops before restated prunes.
    let _ = engine.place(&request(-100, 0, WorkerLists::Single(gen2.http.lent())));
    drop(_hook);

    // Next wake must NOT turn the waiting ticket unbooked against the full gRPC survivor.
    engine.admitted_loads(&snap, now + Duration::from_millis(10));
    assert_eq!(
        poll_once(fut1.as_mut()),
        Poll::Pending,
        "pool must stay staffed when old list expires during staffed_into walk"
    );
    drop(gen2);
}

#[test]
fn silver_replacement_does_not_inherit_gold_only_membership_before_upkeep() {
    let make = |tier: &str| -> Arc<dyn Worker> {
        let w = <BasicWorkerBuilder>::new(url(0))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .models(vec![ModelCard::new(MODEL), ModelCard::new("model-b")])
            .label("tier", tier)
            .health_config(no_health_check())
            .build();
        w.set_status(WorkerStatus::Ready);
        Arc::new(w)
    };

    let doc: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "view": { "labels": ["tier=gold"] },
        "profiles": {
            "rr": { "filter": ["healthy"], "pick": "round-robin" },
        },
        "admissions": {
            "batch": {
                "load_limits": {
                    "single": [{ "limit": 4, "metrics": [{ "name": "load.queued" }, { "name": "sent.requests" }] }]
                },
                "scheduler": {
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }],
                },
            }
        },
        "bindings": [
            { "match": { "model": MODEL }, "profile": "rr", "admission": "batch", "labels": ["tier=gold"] },
            { "match": { "model": "model-b" }, "profile": "rr", "admission": "batch" },
        ],
    }))
    .expect("valid spec");

    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    registry.register(make("gold")).expect("register gold");

    let engine = enforced(&doc);
    engine.set_lists(Arc::new(HostLists(Arc::clone(&registry))));
    let now = Instant::now();
    let (_feed, ch) = monitor(&queued_report(&[(0, 0)]));
    let snap = Arc::clone(&ch.borrow());
    engine.admitted_loads(&snap, now);

    let gen_a = registry.generation(MODEL);
    drop(
        engine
            .place(&request(-100, 0, WorkerLists::Single(gen_a.single.lent())))
            .expect("placed gold model-a"),
    );
    drop(gen_a);

    let gen_b = registry.generation("model-b");
    let req_b = PlaceRequest {
        priority: -100,
        ..PlaceRequest::of("model-b", WorkerLists::Single(gen_b.single.lent()))
    };
    drop(engine.place(&req_b).expect("placed unfiltered model-b"));
    drop(gen_b);
    assert_eq!(gauge_for(engine, MODEL, "single"), ("1".into(), "0".into()));

    // Gold-for-gold in-place replacement still qualifies for gold-only model-a before upkeep.
    registry.register_or_replace(make("gold"));
    let logs = logged(|| {
        let gen_b2 = registry.generation("model-b");
        let req_b2 = PlaceRequest {
            priority: -100,
            ..PlaceRequest::of("model-b", WorkerLists::Single(gen_b2.single.lent()))
        };
        drop(engine.place(&req_b2).expect("placed model-b on gold2"));
        drop(gen_b2);
        assert_eq!(
            gauge_for(engine, MODEL, "single"),
            ("1".into(), "0".into()),
            "gold replacement must preserve gold-only model-a count before upkeep"
        );
    });
    assert!(
        !logs.contains("counts no worker"),
        "unexpected warning: {logs}"
    );

    // Replacing gold with silver serving both models must NOT restore gold-only model-a on model-b placement.
    registry.register_or_replace(make("silver"));
    let gen_b3 = registry.generation("model-b");
    let req_b3 = PlaceRequest {
        priority: -100,
        ..PlaceRequest::of("model-b", WorkerLists::Single(gen_b3.single.lent()))
    };
    drop(engine.place(&req_b3).expect("placed model-b on silver"));
    drop(gen_b3);

    assert_eq!(
        gauge_for(engine, MODEL, "single"),
        ("0".into(), "1".into()),
        "silver replacement must not inherit gold-only model-a membership before upkeep"
    );
    assert_eq!(
        gauge_for(engine, "model-b", "single"),
        ("1".into(), "0".into())
    );
}

#[tokio::test(start_paused = true)]
async fn full_gold_placement_over_expired_empty_filtered_cut_does_not_bypass_fifo() {
    let mut doc = single_enforce_spec(1);
    doc.view.labels = vec!["tier=gold".to_owned()];
    doc.bindings[0].labels = vec!["tier=gold".to_owned()];

    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    registry
        .register(tiered_worker(0, MODEL, "silver"))
        .expect("register silver");

    let engine = enforced(&doc);
    engine.set_lists(Arc::new(HostLists(Arc::clone(&registry))));
    let now = Instant::now();
    let (_feed, ch) = monitor(&queued_report(&[(0, 0), (1, 1)]));
    let snap = Arc::clone(&ch.borrow());
    engine.admitted_loads(&snap, now);

    // Staff and confirm the empty filtered cut for the silver-only generation.
    let gen1 = registry.generation(MODEL);
    let _ = engine.place(&request(-100, 0, WorkerLists::Single(gen1.single.lent())));
    engine.sweep(now + Duration::from_secs(1));
    drop(gen1);

    // Register a full gold worker so gen1 expires while gen2 introduces a saturated gold worker.
    registry
        .register(tiered_worker(1, MODEL, "gold"))
        .expect("register full gold");

    // Placement before upkeep must publish nonempty membership and hold the request in FIFO.
    let gen2 = registry.generation(MODEL);
    let placed = engine.place(&request(-100, 0, WorkerLists::Single(gen2.single.lent())));
    let Err(Unplaced::Held(t)) = placed else {
        panic!(
            "placement installing full gold worker over expired empty cut must enter FIFO, got {placed:?}"
        );
    };
    let mut fut = Box::pin(engine.turn(t));
    assert_eq!(
        poll_once(fut.as_mut()),
        Poll::Pending,
        "full gold worker must hold FIFO ticket instead of bypassing booking"
    );
    drop(gen2);
}

#[tokio::test(start_paused = true)]
async fn persistent_provider_failure_bounds_retained_expired_listings() {
    use std::sync::atomic::{AtomicBool, Ordering::SeqCst};

    #[derive(Debug)]
    struct AlwaysPanicAfterHand {
        registry: Arc<WorkerRegistry<RoleLists>>,
        should_panic: AtomicBool,
    }

    impl ModelLists for AlwaysPanicAfterHand {
        fn role_lists_of(&self, model: &str, role: Role, hand: &mut dyn FnMut(LentList<'_>)) {
            if role != Role::Single {
                return;
            }
            let gen = self.registry.generation(model);
            hand(gen.single.lent());
            assert!(
                !self.should_panic.load(SeqCst),
                "simulated persistent provider panic"
            );
        }
    }

    for confirm_first in [false, true] {
        let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
        registry
            .register(ready_worker(&url(0), MODEL))
            .expect("register w0");

        let engine = enforced(&single_enforce_spec(1));
        let provider = Arc::new(AlwaysPanicAfterHand {
            registry: Arc::clone(&registry),
            should_panic: AtomicBool::new(!confirm_first),
        });
        engine.set_lists(Arc::clone(&provider) as Arc<dyn ModelLists>);

        let now = Instant::now();
        let mut full_loads = vec![(0, 1)];
        full_loads.extend((11..=50).map(|i| (i, 1)));
        let (_feed, ch) = monitor(&queued_report(&full_loads));
        let snap = Arc::clone(&ch.borrow());
        engine.admitted_loads(&snap, now);

        let gen0 = registry.generation(MODEL);
        let Err(Unplaced::Held(t)) =
            engine.place(&request(-100, 0, WorkerLists::Single(gen0.single.lent())))
        else {
            panic!("request must be held while w0 is full");
        };
        let mut fut = Box::pin(engine.turn(t));
        assert_eq!(poll_once(fut.as_mut()), Poll::Pending);
        if confirm_first {
            engine.sweep(now + Duration::from_secs(1));
            provider.should_panic.store(true, SeqCst);
        }
        drop(gen0);

        for step in 1..=40usize {
            let churn = registry
                .register(ready_worker(&url(step + 10), MODEL))
                .expect("register churn");
            let gen = registry.generation(MODEL);
            let _ = engine.place(&request(-100, 0, WorkerLists::Single(gen.single.lent())));
            drop(gen);
            registry.remove(&churn);
            engine.sweep(now + Duration::from_secs((step + 2) as u64));
        }

        let doc = engine.in_force();
        let admitted = doc.spec.engine().admitted().expect("admitted");
        let (lists, indexed) = admitted.kept_listing_counts();
        assert!(
            lists <= 3,
            "confirm_first={confirm_first}: retained listings must stay bounded under persistent provider failure, got {lists}"
        );
        assert!(
            indexed <= 6,
            "confirm_first={confirm_first}: reverse-index entries must stay bounded under persistent provider failure, got {indexed}"
        );
        assert_eq!(
            poll_once(fut.as_mut()),
            Poll::Pending,
            "confirm_first={confirm_first}: surviving full worker must keep FIFO ticket held"
        );
    }
}

#[test]
fn empty_single_phase_prefill_list_preserves_prefill_role_across_refresh() {
    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    let engine = enforced(&single_enforce_spec(4));
    engine.set_lists(Arc::new(HostLists(Arc::clone(&registry))));
    let now = Instant::now();
    let (_feed, ch) = monitor(&queued_report(&[(0, 0), (1, 0)]));
    let snap = Arc::clone(&ch.borrow());
    engine.admitted_loads(&snap, now);

    // Staff an empty prefill list via WorkerLists::Single before any prefill workers join.
    let gen0 = registry.generation(MODEL);
    assert!(gen0.prefill.workers().is_empty());
    let _ = engine.place(&request(-100, 0, WorkerLists::Single(gen0.prefill.lent())));
    drop(gen0);

    registry
        .register(typed_worker(0, MODEL, WorkerType::Prefill))
        .expect("register p0");
    registry
        .register(typed_worker(1, MODEL, WorkerType::Prefill))
        .expect("register p1");

    engine.upkeep(now + Duration::from_secs(1));
    assert_eq!(
        gauge_pair(engine, "single"),
        ("2".into(), "0".into()),
        "empty single-phase prefill list must preserve Role::Prefill across refresh"
    );
}

#[tokio::test(start_paused = true)]
async fn upkeep_restaff_does_not_wake_fifo_before_retry_of_panicking_worker_read() {
    use std::sync::atomic::{AtomicU8, Ordering::SeqCst};

    use smg_worker::test_support::{panicking_reads_with, PANIC_ROUTING_STATE};

    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    registry
        .register(typed_worker(0, MODEL, WorkerType::Prefill))
        .expect("register p0");
    let p1_inner = typed_worker(1, MODEL, WorkerType::Prefill);
    let mask = Arc::new(AtomicU8::new(0));
    let mask_drop = Arc::clone(&mask);
    let p1 = panicking_reads_with(
        Arc::clone(&p1_inner),
        Arc::clone(&mask),
        Arc::new(move || mask_drop.store(0, SeqCst)),
    );
    registry.register(p1).expect("register p1");
    registry
        .register(typed_worker(2, MODEL, WorkerType::Decode))
        .expect("register d0");

    let engine = enforced(&pair_enforce_spec());
    engine.set_lists(Arc::new(HostLists(Arc::clone(&registry))));
    let now = Instant::now();
    let (_feed, ch) = monitor(&queued_report(&[(0, 4), (1, 3), (2, 4), (3, 3)]));
    let snap = Arc::clone(&ch.borrow());
    engine.admitted_loads(&snap, now);

    let gen1 = registry.generation(MODEL);
    let classes = PartnerClasses::number(1, [&[0_u32][..]]);
    let Err(Unplaced::Held(ticket)) = engine.place(&request(
        -100,
        0,
        WorkerLists::Pair(PairLists::of(
            gen1.prefill.lent(),
            gen1.decode.lent(),
            &classes,
            &super::Open,
        )),
    )) else {
        panic!("full decoder must hold FIFO ticket");
    };
    let mut fut = Box::pin(engine.turn(ticket));
    assert_eq!(poll_once(fut.as_mut()), Poll::Pending);

    engine.sweep(now);
    assert_eq!(poll_once(fut.as_mut()), Poll::Pending);
    drop(gen1);

    registry
        .register(typed_worker(3, MODEL, WorkerType::Decode))
        .expect("register d1");
    p1_inner.set_status(WorkerStatus::NotReady);
    mask.store(PANIC_ROUTING_STATE, SeqCst);

    engine.sweep(now + Duration::from_secs(1));
    assert_eq!(
        mask.load(SeqCst),
        0,
        "p1 routing_state panic must fire during upkeep restaff and clear before retry"
    );
    assert_eq!(
        poll_once(fut.as_mut()),
        Poll::Pending,
        "upkeep restaff must not wake FIFO ticket against stale prefill room before retry"
    );

    p1_inner.set_status(WorkerStatus::Ready);
    engine.sweep(now + Duration::from_secs(2));
    assert!(
        matches!(poll_once(fut.as_mut()), Poll::Ready(Turn::Now)),
        "subsequent upkeep must wake FIFO ticket via tickets.sweep once prefill room is ready"
    );
}

#[test]
fn rejected_alias_on_address_reuse_does_not_inherit_old_model_membership() {
    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    registry
        .register(ready_worker(&url(0), MODEL))
        .expect("register a1");
    registry
        .register(ready_worker(&url(1), MODEL))
        .expect("register a2");

    let engine = enforced(&single_enforce_spec(4));
    engine.set_lists(Arc::new(HostLists(Arc::clone(&registry))));
    let now = Instant::now();
    let (_feed, ch) = monitor(&queued_report(&[(0, 0), (1, 0)]));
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

    let b_with_alias = <BasicWorkerBuilder>::new(url(0))
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Http)
        .model(ModelCard::new("model-b").with_alias(MODEL))
        .health_config(no_health_check())
        .build();
    b_with_alias.set_status(WorkerStatus::Ready);
    registry.register_or_replace(Arc::new(b_with_alias));
    assert_eq!(
        registry.generation(MODEL).single.workers().len(),
        1,
        "colliding alias must be rejected while canonical model-a stays registered"
    );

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
        "rejected alias on replacement worker must not inherit canonical model-a membership"
    );
    assert_eq!(
        gauge_for(engine, "model-b", "single"),
        ("1".into(), "0".into())
    );

    engine.upkeep(now + Duration::from_secs(1));
    assert_eq!(gauge_for(engine, MODEL, "single"), ("1".into(), "0".into()));
}

#[test]
fn accepted_alias_on_address_reuse_preserves_model_membership_before_upkeep() {
    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    registry
        .register(ready_worker(&url(0), MODEL))
        .expect("register first model-a worker");
    registry
        .register(ready_worker(&url(1), MODEL))
        .expect("register second model-a worker");

    let engine = enforced(&single_enforce_spec(4));
    engine.set_lists(Arc::new(HostLists(Arc::clone(&registry))));
    let now = Instant::now();
    let (_feed, ch) = monitor(&queued_report(&[(0, 0), (1, 0)]));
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

    let b_with_alias = || {
        let w = <BasicWorkerBuilder>::new(url(1))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .model(ModelCard::new("model-b").with_alias(MODEL))
            .health_config(no_health_check())
            .build();
        w.set_status(WorkerStatus::Ready);
        Arc::new(w)
    };
    registry.register_or_replace(ready_worker(&url(0), "model-b"));
    registry.register_or_replace(b_with_alias());
    assert_eq!(
        registry.resolve_model_alias(MODEL).as_deref(),
        Some("model-b"),
        "alias must be accepted once canonical model-a workers are replaced"
    );
    assert_eq!(registry.generation(MODEL).single.workers().len(), 2);

    let place_b = || {
        let gen_b = registry.generation("model-b");
        let req_b = PlaceRequest {
            priority: -100,
            ..PlaceRequest::of("model-b", WorkerLists::Single(gen_b.single.lent()))
        };
        drop(engine.place(&req_b).expect("placed model-b"));
        drop(gen_b);
    };

    let logs = logged(|| {
        place_b();
        assert_eq!(
            gauge_for(engine, MODEL, "single"),
            ("2".into(), "0".into()),
            "accepted alias on replacement workers must preserve model-a membership before upkeep"
        );
        assert_eq!(
            gauge_for(engine, "model-b", "single"),
            ("2".into(), "0".into())
        );
    });
    assert!(
        !logs.contains("counts no worker"),
        "accepted alias rebind must emit no false no-worker warning: {logs}"
    );

    // Replacing only the claimant without the alias drops model-a for unchanged peer workers too.
    registry.register_or_replace(ready_worker(&url(1), "model-b"));
    assert_eq!(registry.resolve_model_alias(MODEL), None);
    place_b();
    assert_eq!(
        gauge_for(engine, MODEL, "single"),
        ("0".into(), "1".into()),
        "withdrawing alias must retire model-a membership across unchanged peer workers before upkeep"
    );
    assert_eq!(
        gauge_for(engine, "model-b", "single"),
        ("2".into(), "0".into())
    );
    engine.upkeep(now + Duration::from_secs(1));
    assert_eq!(gauge_for(engine, MODEL, "single"), ("0".into(), "1".into()));

    // Same withdrawal after upkeep restaffed model-a under the alias also retires unchanged peers.
    registry.register_or_replace(b_with_alias());
    assert_eq!(
        registry.resolve_model_alias(MODEL).as_deref(),
        Some("model-b")
    );
    engine.upkeep(now + Duration::from_secs(2));
    assert_eq!(gauge_for(engine, MODEL, "single"), ("2".into(), "0".into()));

    registry.register_or_replace(ready_worker(&url(1), "model-b"));
    assert_eq!(registry.resolve_model_alias(MODEL), None);
    place_b();
    assert_eq!(
        gauge_for(engine, MODEL, "single"),
        ("0".into(), "1".into()),
        "withdrawing restaffed alias must retire unchanged peer workers before upkeep"
    );
    engine.upkeep(now + Duration::from_secs(3));
    assert_eq!(gauge_for(engine, MODEL, "single"), ("0".into(), "1".into()));
}

#[test]
fn published_role_is_passed_into_pool_records_construction() {
    use crate::engine::records::{DecisionClock, PoolRecords};

    let spec = AppliedSpec::validate(&PolicySpec::preset("round_robin").expect("preset"))
        .expect("valid preset");
    let engine = InProcess::new(spec);
    let clock = DecisionClock::new();
    let doc = engine.in_force();

    let empty_prefill = PublishedList::new(Arc::from([])).with_role(Role::Prefill);
    let prefill_members = engine.members_of(empty_prefill.lent());
    let prefill_records = prefill_members.records(&doc.spec, &clock);
    assert_eq!(
        prefill_records.list_role(),
        Some(Role::Prefill),
        "published role must be passed into PoolRecords construction"
    );
    assert!(prefill_records.regular());

    let empty_decode = PublishedList::new(Arc::from([])).with_role(Role::Decode);
    let decode_records = engine
        .members_of(empty_decode.lent())
        .records(&doc.spec, &clock);
    assert_eq!(decode_records.list_role(), Some(Role::Decode));
    assert!(decode_records.regular());

    let prefills: Arc<[Arc<dyn Worker>]> = (0..64)
        .map(|i| typed_worker(i, MODEL, WorkerType::Prefill))
        .collect();
    let decodes: Arc<[Arc<dyn Worker>]> = (64..128)
        .map(|i| typed_worker(i, MODEL, WorkerType::Decode))
        .collect();
    let prefill_list = PublishedList::new(Arc::clone(&prefills)).with_role(Role::Prefill);
    let decode_list = PublishedList::new(Arc::clone(&decodes)).with_role(Role::Decode);
    let pr = engine
        .members_of(prefill_list.lent())
        .records(&doc.spec, &clock);
    let dr = engine
        .members_of(decode_list.lent())
        .records(&doc.spec, &clock);
    assert_eq!(pr.list_role(), Some(Role::Prefill));
    assert!(!pr.regular());
    assert_eq!(dr.list_role(), Some(Role::Decode));
    assert!(!dr.regular());

    // Unpublished homogeneous and mixed lists still infer uniformity and regular accurately.
    let inferred = PoolRecords::new(&prefills, &doc.spec, &clock);
    assert_eq!(inferred.list_role(), Some(Role::Prefill));
    assert!(!inferred.regular());

    let mixed: Vec<Arc<dyn Worker>> = vec![
        typed_worker(200, MODEL, WorkerType::Regular),
        typed_worker(201, MODEL, WorkerType::Prefill),
    ];
    let mixed_records = PoolRecords::new(&mixed, &doc.spec, &clock);
    assert_eq!(mixed_records.list_role(), None);
    assert!(!mixed_records.regular());

    let singles: Vec<Arc<dyn Worker>> = vec![
        typed_worker(202, MODEL, WorkerType::Regular),
        typed_worker(203, MODEL, WorkerType::Regular),
    ];
    let single_records = PoolRecords::new(&singles, &doc.spec, &clock);
    assert_eq!(single_records.list_role(), Some(Role::Single));
    assert!(single_records.regular());
}

#[test]
fn wildcard_rebind_short_circuits_before_scanning_model_cards() {
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

    use smg_worker::{test_support::counting_url_and_metadata_reads, UNKNOWN_MODEL_ID};

    let doc: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "rr": { "filter": ["healthy"], "pick": "round-robin" },
        },
        "admissions": {
            "batch": {
                "load_limits": {
                    "single": [{ "limit": 4, "metrics": [{ "name": "load.queued" }, { "name": "sent.requests" }] }]
                },
                "scheduler": {
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }],
                },
            }
        },
        "bindings": [
            { "match": {}, "profile": "rr", "admission": "batch" },
        ],
    }))
    .expect("valid wildcard spec");

    let cards = || -> Vec<ModelCard> {
        (0..8)
            .map(|i| ModelCard::new(format!("model-{i}")))
            .collect()
    };
    let make_worker = || -> Arc<dyn Worker> {
        let w = <BasicWorkerBuilder>::new(url(0))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .models(cards())
            .health_config(no_health_check())
            .build();
        w.set_status(WorkerStatus::Ready);
        Arc::new(w)
    };

    let run = |with_dead_wildcard: bool| -> (usize, Option<(String, String)>) {
        let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
        registry.register(make_worker()).expect("register w0");

        let engine = enforced(&doc);
        engine.set_lists(Arc::new(HostLists(Arc::clone(&registry))));
        let now = Instant::now();
        let (_feed, ch) = monitor(&queued_report(&[(0, 0)]));
        let snap = Arc::clone(&ch.borrow());
        engine.admitted_loads(&snap, now);

        // Keep model-0's old list alive so only the optional wildcard membership is dead-eligible.
        let gen_m0_pin = registry.generation("model-0");
        let req_m0 = PlaceRequest {
            priority: -100,
            ..PlaceRequest::of("model-0", WorkerLists::Single(gen_m0_pin.single.lent()))
        };
        drop(engine.place(&req_m0).expect("placed model-0"));

        if with_dead_wildcard {
            let gen_wild = registry.generation(UNKNOWN_MODEL_ID);
            let req_wild = PlaceRequest {
                priority: -100,
                ..PlaceRequest::of(
                    UNKNOWN_MODEL_ID,
                    WorkerLists::Single(gen_wild.single.lent()),
                )
            };
            drop(engine.place(&req_wild).expect("placed wildcard"));
            drop(gen_wild);
            assert_eq!(
                gauge_for(engine, UNKNOWN_MODEL_ID, "single"),
                ("1".into(), "0".into())
            );
        }

        let url_reads = Arc::new(AtomicUsize::new(0));
        let metadata_reads = Arc::new(AtomicUsize::new(0));
        let wrapped = counting_url_and_metadata_reads(
            make_worker(),
            Arc::clone(&url_reads),
            Arc::clone(&metadata_reads),
        );
        registry.register_or_replace(wrapped);

        let gen_m0_next = registry.generation("model-0");
        metadata_reads.store(0, Relaxed);
        let req_next = PlaceRequest {
            priority: -100,
            ..PlaceRequest::of("model-0", WorkerLists::Single(gen_m0_next.single.lent()))
        };
        drop(engine.place(&req_next).expect("placed replacement model-0"));
        let reads = metadata_reads.load(Relaxed);
        drop(gen_m0_next);
        drop(gen_m0_pin);
        let wild_gauge = with_dead_wildcard.then(|| gauge_for(engine, UNKNOWN_MODEL_ID, "single"));
        (reads, wild_gauge)
    };

    let (base_reads, _) = run(false);
    let (wild_reads, wild_gauge) = run(true);
    assert_eq!(
        wild_gauge,
        Some(("1".into(), "0".into())),
        "wildcard membership must still be rejoined on replacement"
    );
    assert_eq!(
        wild_reads, base_reads,
        "wildcard rebind must short-circuit UNKNOWN_MODEL_ID before scanning worker model cards"
    );
}

#[test]
fn refreshed_model_cards_do_not_restore_unindexed_alias_membership() {
    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    registry
        .register(ready_worker(&url(0), MODEL))
        .expect("register sole model-a regular worker");

    let engine = enforced(&single_enforce_spec(4));
    engine.set_lists(Arc::new(HostLists(Arc::clone(&registry))));
    let now = Instant::now();
    let (_feed, ch) = monitor(&queued_report(&[(0, 0), (1, 0)]));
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

    let c_worker: Arc<dyn Worker> = ready_worker(&url(0), "model-c");
    registry.register_or_replace(Arc::clone(&c_worker));

    let b_prefiller = <BasicWorkerBuilder>::new(url(1))
        .worker_type(WorkerType::Prefill)
        .connection_mode(ConnectionMode::Http)
        .model(ModelCard::new("model-b").with_alias(MODEL))
        .health_config(no_health_check())
        .build();
    b_prefiller.set_status(WorkerStatus::Ready);
    registry
        .register(Arc::new(b_prefiller))
        .expect("register model-b prefiller claiming model-a");
    assert_eq!(
        registry.resolve_model_alias(MODEL).as_deref(),
        Some("model-b")
    );
    assert!(registry.generation(MODEL).single.workers().is_empty());

    assert!(registry.refresh_models(
        &c_worker,
        vec![ModelCard::new("model-c"), ModelCard::new("model-b")],
    ));
    assert!(
        registry.generation("model-b").single.workers().is_empty(),
        "refresh_models must not index model-c worker under model-b"
    );

    let gen_c = registry.generation("model-c");
    let req_c = PlaceRequest {
        priority: -100,
        ..PlaceRequest::of("model-c", WorkerLists::Single(gen_c.single.lent()))
    };
    drop(engine.place(&req_c).expect("placed model-c"));
    drop(gen_c);

    assert_eq!(
        gauge_for(engine, MODEL, "single"),
        ("0".into(), "1".into()),
        "refreshed model cards on an unindexed worker must not restore resolved-alias membership"
    );
    assert_eq!(
        gauge_for(engine, "model-c", "single"),
        ("1".into(), "0".into())
    );
    engine.upkeep(now + Duration::from_secs(1));
    assert_eq!(gauge_for(engine, MODEL, "single"), ("0".into(), "1".into()));
}

#[test]
fn cold_replacement_skips_incoming_pool_and_caches_alias_resolution() {
    use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

    #[derive(Debug)]
    struct CountingLists {
        inner: HostLists,
        alias_calls: Arc<AtomicUsize>,
        worker_calls: Arc<AtomicUsize>,
    }

    impl ModelLists for CountingLists {
        fn lists_of(&self, model: &str, hand: &mut dyn FnMut(LentList<'_>)) {
            self.inner.lists_of(model, hand);
        }

        fn role_lists_of(&self, model: &str, role: Role, hand: &mut dyn FnMut(LentList<'_>)) {
            self.inner.role_lists_of(model, role, hand);
        }

        fn resolve_model_alias(&self, model: &str) -> Option<Arc<str>> {
            self.alias_calls.fetch_add(1, SeqCst);
            self.inner.resolve_model_alias(model)
        }

        fn model_alias_generation(&self) -> Option<u64> {
            self.inner.model_alias_generation()
        }

        fn model_has_worker(&self, model: &str, worker: &Arc<dyn Worker>) -> Option<bool> {
            self.worker_calls.fetch_add(1, SeqCst);
            self.inner.model_has_worker(model, worker)
        }
    }

    const N: usize = 8;
    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    for i in 0..N {
        registry
            .register(ready_worker(&url(i), MODEL))
            .expect("register worker");
    }

    let alias_calls = Arc::new(AtomicUsize::new(0));
    let worker_calls = Arc::new(AtomicUsize::new(0));
    let engine = enforced(&single_enforce_spec(4));
    engine.set_lists(Arc::new(CountingLists {
        inner: HostLists(Arc::clone(&registry)),
        alias_calls: Arc::clone(&alias_calls),
        worker_calls: Arc::clone(&worker_calls),
    }));
    let now = Instant::now();
    let entries: Vec<(usize, u32)> = (0..N).map(|i| (i, 0)).collect();
    let (_feed, ch) = monitor(&queued_report(&entries));
    let snap = Arc::clone(&ch.borrow());
    engine.admitted_loads(&snap, now);

    let gen1 = registry.generation(MODEL);
    drop(
        engine
            .place(&request(-100, 0, WorkerLists::Single(gen1.single.lent())))
            .expect("placed initial generation"),
    );
    drop(gen1);

    for i in 0..N {
        registry.register_or_replace(ready_worker(&url(i), MODEL));
    }
    alias_calls.store(0, SeqCst);
    worker_calls.store(0, SeqCst);
    let gen2 = registry.generation(MODEL);
    drop(
        engine
            .place(&request(-100, 0, WorkerLists::Single(gen2.single.lent())))
            .expect("placed replacement generation"),
    );
    drop(gen2);
    assert_eq!(
        alias_calls.load(SeqCst),
        0,
        "replacing N workers of one canonical model must skip resolve_model_alias for the incoming pool"
    );
    assert_eq!(
        worker_calls.load(SeqCst),
        0,
        "replacing N workers of one canonical model must skip model_has_worker for the incoming pool"
    );

    for i in 0..(N - 1) {
        registry.register_or_replace(ready_worker(&url(i), "model-b"));
    }
    let last_b = <BasicWorkerBuilder>::new(url(N - 1))
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Http)
        .model(ModelCard::new("model-b").with_alias(MODEL))
        .health_config(no_health_check())
        .build();
    last_b.set_status(WorkerStatus::Ready);
    registry.register_or_replace(Arc::new(last_b));

    alias_calls.store(0, SeqCst);
    worker_calls.store(0, SeqCst);
    let gen_b = registry.generation("model-b");
    let req_b = PlaceRequest {
        priority: -100,
        ..PlaceRequest::of("model-b", WorkerLists::Single(gen_b.single.lent()))
    };
    drop(engine.place(&req_b).expect("placed model-b"));
    drop(gen_b);
    assert_eq!(
        gauge_for(engine, MODEL, "single"),
        (N.to_string(), "0".into())
    );
    assert_eq!(
        alias_calls.load(SeqCst),
        1,
        "alias resolution must be queried at most once per model across N replacement workers"
    );
    assert_eq!(
        worker_calls.load(SeqCst),
        0,
        "incoming canonical list must confirm its own alias without querying model_has_worker"
    );
}

#[test]
fn compaction_and_restaff_park_expired_listing_to_preserve_sent_requests_tally() {
    use crate::tracking::Placed;

    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    let w0 = ready_worker(&url(0), MODEL);
    let w1 = ready_worker(&url(1), MODEL);
    registry
        .register(Arc::clone(&w1))
        .expect("register replacement worker w1");

    // Case A: compaction in join_pool (`compact_provisional`) must park expired listing before upkeep.
    {
        let engine = enforced(&sent_only_enforce_spec(1));
        engine.set_lists(Arc::new(HostLists(Arc::clone(&registry))));

        let arr0: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w0)]);
        let booking0 = {
            let pub0 = PublishedList::new(Arc::clone(&arr0)).with_role(Role::Single);
            Placed::try_from(
                engine
                    .place(&request(-100, 0, WorkerLists::Single(pub0.lent())))
                    .expect("first booking on w0 admitted"),
            )
            .expect("owned booking on w0")
        };

        let pub1 = PublishedList::new(Arc::from([Arc::clone(&w1)])).with_role(Role::Single);
        let _booking1 = engine
            .place(&request(-100, 0, WorkerLists::Single(pub1.lent())))
            .expect("booking on different worker w1 admitted");

        let pub0_again = PublishedList::new(Arc::clone(&arr0)).with_role(Role::Single);
        let second = engine.place(&request(-100, 0, WorkerLists::Single(pub0_again.lent())));
        assert!(
            matches!(second, Err(Unplaced::Held(_))),
            "republished array must resume parked Since and enforce sent.requests=1 before upkeep, got {second:?}"
        );
        drop(booking0);
    }

    // Case B: restaff_pools replacing an expired slot must also park the removed listing.
    {
        let engine = enforced(&sent_only_enforce_spec(1));
        engine.set_lists(Arc::new(HostLists(Arc::clone(&registry))));
        let now = Instant::now();

        let arr0: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w0)]);
        let booking0 = {
            let pub0 = PublishedList::new(Arc::clone(&arr0)).with_role(Role::Single);
            Placed::try_from(
                engine
                    .place(&request(-100, 0, WorkerLists::Single(pub0.lent())))
                    .expect("first booking on w0 admitted"),
            )
            .expect("owned booking on w0")
        };

        engine.upkeep(now + Duration::from_secs(1));

        // Fill w1 as well so only w0's resumed parked tally prevents admission on pub0_again.
        let gen1 = registry.generation(MODEL);
        let booking1 = Placed::try_from(
            engine
                .place(&request(-100, 0, WorkerLists::Single(gen1.single.lent())))
                .expect("booking on replacement worker w1 admitted"),
        )
        .expect("owned booking on w1");
        drop(gen1);

        let pub0_again = PublishedList::new(Arc::clone(&arr0)).with_role(Role::Single);
        let second = engine.place(&request(-100, 0, WorkerLists::Single(pub0_again.lent())));
        assert!(
            matches!(second, Err(Unplaced::Held(_))),
            "republished array after restaff_pools replacement must resume parked Since, got {second:?}"
        );
        drop(booking1);
        drop(booking0);
    }
}

#[tokio::test(start_paused = true)]
async fn retargeting_alias_to_full_replacement_at_same_address_grants_no_unbooked_turn() {
    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    let b_worker = <BasicWorkerBuilder>::new(url(0))
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Http)
        .model(ModelCard::new("model-b").with_alias(MODEL))
        .health_config(no_health_check())
        .build();
    b_worker.set_status(WorkerStatus::Ready);
    registry
        .register(Arc::new(b_worker))
        .expect("register full model-b worker claiming model-a");

    let engine = enforced(&single_enforce_spec(1));
    engine.set_lists(Arc::new(HostLists(Arc::clone(&registry))));
    let now = Instant::now();
    let (feed, ch) = monitor(&queued_report(&[(0, 1)]));
    let snap = Arc::clone(&ch.borrow());
    engine.admitted_loads(&snap, now);

    let gen_a = registry.generation(MODEL);
    let Err(Unplaced::Held(t1)) =
        engine.place(&request(-100, 0, WorkerLists::Single(gen_a.single.lent())))
    else {
        panic!("request for alias model-a must be held while full model-b worker serves it");
    };
    drop(gen_a);
    let mut fut1 = Box::pin(engine.turn(t1));
    assert_eq!(poll_once(fut1.as_mut()), Poll::Pending);

    // Replace at same address with a full model-c worker also claiming alias model-a.
    let c_worker = <BasicWorkerBuilder>::new(url(0))
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Http)
        .model(ModelCard::new("model-c").with_alias(MODEL))
        .health_config(no_health_check())
        .build();
    c_worker.set_status(WorkerStatus::Ready);
    registry.register_or_replace(Arc::new(c_worker));
    assert_eq!(
        registry.resolve_model_alias(MODEL).as_deref(),
        Some("model-c")
    );

    let gen_c = registry.generation("model-c");
    let req_c = PlaceRequest {
        priority: -100,
        ..PlaceRequest::of("model-c", WorkerLists::Single(gen_c.single.lent()))
    };
    let _ = engine.place(&req_c);
    drop(gen_c);

    assert_eq!(
        poll_once(fut1.as_mut()),
        Poll::Pending,
        "retargeting alias to full replacement at same address must not grant an unbooked free turn"
    );
    assert_eq!(
        gauge_for(engine, MODEL, "single"),
        ("1".into(), "1".into()),
        "retargeted full replacement must remain counted under model-a before upkeep"
    );

    // Once capacity opens on the replacement, the queued ticket wakes cleanly.
    tokio::time::advance(Duration::from_millis(1)).await;
    feed.publish(&queued_report(&[(0, 0)]));
    let snap2 = Arc::clone(&ch.borrow());
    engine.admitted_loads(&snap2, now + Duration::from_secs(1));
    assert_eq!(poll_once(fut1.as_mut()), Poll::Ready(Turn::Now));

    // Also verify 2-worker retargeting retires unchanged peer of old target while keeping replacement.
    let registry2 = Arc::new(WorkerRegistry::<RoleLists>::new());
    registry2
        .register(ready_worker(&url(0), "model-b"))
        .expect("register unchanged b peer");
    let b_claim = <BasicWorkerBuilder>::new(url(1))
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Http)
        .model(ModelCard::new("model-b").with_alias(MODEL))
        .health_config(no_health_check())
        .build();
    b_claim.set_status(WorkerStatus::Ready);
    registry2
        .register(Arc::new(b_claim))
        .expect("register b claimant");

    let engine2 = enforced(&single_enforce_spec(1));
    engine2.set_lists(Arc::new(HostLists(Arc::clone(&registry2))));
    let (_feed2, ch2) = monitor(&queued_report(&[(0, 1), (1, 1)]));
    let snap3 = Arc::clone(&ch2.borrow());
    engine2.admitted_loads(&snap3, now);
    let gen_a2 = registry2.generation(MODEL);
    let Err(Unplaced::Held(t2)) =
        engine2.place(&request(-100, 0, WorkerLists::Single(gen_a2.single.lent())))
    else {
        panic!("request on full 2-worker model-b must be held");
    };
    drop(gen_a2);
    let mut fut2 = Box::pin(engine2.turn(t2));
    assert_eq!(poll_once(fut2.as_mut()), Poll::Pending);

    let c_claim = <BasicWorkerBuilder>::new(url(1))
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Http)
        .model(ModelCard::new("model-c").with_alias(MODEL))
        .health_config(no_health_check())
        .build();
    c_claim.set_status(WorkerStatus::Ready);
    registry2.register_or_replace(Arc::new(c_claim));

    let gen_c2 = registry2.generation("model-c");
    let req_c2 = PlaceRequest {
        priority: -100,
        ..PlaceRequest::of("model-c", WorkerLists::Single(gen_c2.single.lent()))
    };
    let _ = engine2.place(&req_c2);
    drop(gen_c2);

    assert_eq!(
        poll_once(fut2.as_mut()),
        Poll::Pending,
        "2-worker retargeting to full replacement must not grant an unbooked free turn"
    );
    assert_eq!(
        gauge_for(engine2, MODEL, "single"),
        ("1".into(), "1".into()),
        "unchanged model-b peer must leave model-a while model-c replacement stays counted"
    );
}

#[test]
fn partial_alias_refresh_panic_persists_decode_refresh_until_convergence() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};

    #[derive(Debug)]
    struct PanicDecodeOnce {
        inner: HostLists,
        arm: Arc<AtomicBool>,
        decode_calls: Arc<AtomicUsize>,
    }

    impl ModelLists for PanicDecodeOnce {
        fn lists_of(&self, model: &str, hand: &mut dyn FnMut(LentList<'_>)) {
            self.inner.lists_of(model, hand);
        }

        fn role_lists_of(&self, model: &str, role: Role, hand: &mut dyn FnMut(LentList<'_>)) {
            if model == MODEL && role == Role::Decode {
                self.decode_calls.fetch_add(1, SeqCst);
                assert!(
                    !self.arm.swap(false, SeqCst),
                    "injected one-shot decode refresh failure"
                );
            }
            self.inner.role_lists_of(model, role, hand);
        }

        fn resolve_model_alias(&self, model: &str) -> Option<Arc<str>> {
            self.inner.resolve_model_alias(model)
        }

        fn model_alias_generation(&self) -> Option<u64> {
            self.inner.model_alias_generation()
        }

        fn model_has_worker(&self, model: &str, worker: &Arc<dyn Worker>) -> Option<bool> {
            self.inner.model_has_worker(model, worker)
        }
    }

    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    let b_prefill = <BasicWorkerBuilder>::new(url(0))
        .worker_type(WorkerType::Prefill)
        .connection_mode(ConnectionMode::Http)
        .model(ModelCard::new("model-b").with_alias(MODEL))
        .health_config(no_health_check())
        .build();
    b_prefill.set_status(WorkerStatus::Ready);
    let b_decode = <BasicWorkerBuilder>::new(url(1))
        .worker_type(WorkerType::Decode)
        .connection_mode(ConnectionMode::Http)
        .model(ModelCard::new("model-b").with_alias(MODEL))
        .health_config(no_health_check())
        .build();
    b_decode.set_status(WorkerStatus::Ready);
    registry.register(Arc::new(b_prefill)).expect("b prefill");
    registry.register(Arc::new(b_decode)).expect("b decode");

    let arm = Arc::new(AtomicBool::new(false));
    let decode_calls = Arc::new(AtomicUsize::new(0));
    let engine = enforced(&pair_enforce_spec());
    engine.set_lists(Arc::new(PanicDecodeOnce {
        inner: HostLists(Arc::clone(&registry)),
        arm: Arc::clone(&arm),
        decode_calls: Arc::clone(&decode_calls),
    }));
    let now = Instant::now();
    let (_feed, ch) = monitor(&queued_report(&[(0, 0), (1, 0), (2, 0), (3, 0), (4, 0)]));
    let snap = Arc::clone(&ch.borrow());
    engine.admitted_loads(&snap, now);

    // Staff and confirm both prefill and decode of A -> B.
    let gen_a = registry.generation(MODEL);
    let classes = PartnerClasses::number(1, [&[0_u32][..]]);
    let req_pd = PlaceRequest {
        priority: -100,
        ..PlaceRequest::of(
            MODEL,
            WorkerLists::Pair(PairLists::of(
                gen_a.prefill.lent(),
                gen_a.decode.lent(),
                &classes,
                &super::Open,
            )),
        )
    };
    drop(engine.place(&req_pd).expect("placed PD under alias A -> B"));
    drop(gen_a);
    engine.upkeep(now + Duration::from_secs(1));
    assert_eq!(
        gauge_for(engine, MODEL, "prefill"),
        ("1".into(), "0".into())
    );
    assert_eq!(gauge_for(engine, MODEL, "decode"), ("1".into(), "0".into()));

    // Register canonical A (1 prefill + 2 decodes) while B stays live, and panic decode once.
    registry
        .register(typed_worker(2, MODEL, WorkerType::Prefill))
        .expect("canonical A prefill");
    registry
        .register(typed_worker(3, MODEL, WorkerType::Decode))
        .expect("canonical A decode 1");
    registry
        .register(typed_worker(4, MODEL, WorkerType::Decode))
        .expect("canonical A decode 2");
    assert_eq!(registry.resolve_model_alias(MODEL), None);

    decode_calls.store(0, SeqCst);
    arm.store(true, SeqCst);
    engine.upkeep(now + Duration::from_secs(2));
    assert_eq!(
        decode_calls.load(SeqCst),
        1,
        "first upkeep attempted decode"
    );

    // Second upkeep must retry decode (still marked pending) and converge to canonical A's 2 decoders.
    engine.upkeep(now + Duration::from_secs(3));
    assert_eq!(
        decode_calls.load(SeqCst),
        2,
        "subsequent upkeep must retry the failed decode slot after prefill succeeded"
    );
    assert_eq!(
        gauge_for(engine, MODEL, "decode"),
        ("2".into(), "0".into()),
        "decode pool must converge to canonical model-a's 2 decoders instead of staying on model-b"
    );
}

#[test]
fn rebind_of_one_worker_in_large_model_avoids_full_list_scan() {
    use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

    use crate::engine::framework::admission::rebind_probes;

    #[derive(Debug)]
    struct CountingLists {
        inner: HostLists,
        has_worker_calls: Arc<AtomicUsize>,
    }

    impl ModelLists for CountingLists {
        fn lists_of(&self, model: &str, hand: &mut dyn FnMut(LentList<'_>)) {
            self.inner.lists_of(model, hand);
        }

        fn role_lists_of(&self, model: &str, role: Role, hand: &mut dyn FnMut(LentList<'_>)) {
            self.inner.role_lists_of(model, role, hand);
        }

        fn resolve_model_alias(&self, model: &str) -> Option<Arc<str>> {
            self.inner.resolve_model_alias(model)
        }

        fn model_alias_generation(&self) -> Option<u64> {
            self.inner.model_alias_generation()
        }

        fn model_has_worker(&self, model: &str, worker: &Arc<dyn Worker>) -> Option<bool> {
            self.has_worker_calls.fetch_add(1, SeqCst);
            self.inner.model_has_worker(model, worker)
        }
    }

    const N: usize = 128;
    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    for i in 0..N {
        registry
            .register(ready_worker(&url(i), MODEL))
            .expect("register worker");
    }

    let has_worker_calls = Arc::new(AtomicUsize::new(0));
    let engine = enforced(&single_enforce_spec(4));
    engine.set_lists(Arc::new(CountingLists {
        inner: HostLists(Arc::clone(&registry)),
        has_worker_calls: Arc::clone(&has_worker_calls),
    }));
    let now = Instant::now();
    let entries: Vec<(usize, u32)> = (0..N).map(|i| (i, 0)).collect();
    let (_feed, ch) = monitor(&queued_report(&entries));
    let snap = Arc::clone(&ch.borrow());
    engine.admitted_loads(&snap, now);

    let gen_a = registry.generation(MODEL);
    drop(
        engine
            .place(&request(-100, 0, WorkerLists::Single(gen_a.single.lent())))
            .expect("placed model-a"),
    );
    drop(gen_a);

    let ab = <BasicWorkerBuilder>::new(url(0))
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Http)
        .models(vec![ModelCard::new(MODEL), ModelCard::new("model-b")])
        .health_config(no_health_check())
        .build();
    ab.set_status(WorkerStatus::Ready);
    registry.register_or_replace(Arc::new(ab));

    has_worker_calls.store(0, SeqCst);
    let gen_b = registry.generation("model-b");
    let req_b = PlaceRequest {
        priority: -100,
        ..PlaceRequest::of("model-b", WorkerLists::Single(gen_b.single.lent()))
    };
    let probes = rebind_probes(|| {
        drop(engine.place(&req_b).expect("placed model-b"));
    });
    drop(gen_b);

    assert_eq!(
        gauge_for(engine, MODEL, "single"),
        (N.to_string(), "0".into())
    );
    assert_eq!(
        gauge_for(engine, "model-b", "single"),
        ("1".into(), "0".into())
    );
    assert_eq!(
        has_worker_calls.load(SeqCst),
        0,
        "placing model-b must confirm model-a membership by the worker's published models, with no host lookup"
    );
    assert!(
        probes <= 4,
        "single-worker rebind in N={N} model must stay O(1), got {probes} probes"
    );
}

#[test]
fn cold_placement_of_unrelated_model_performs_zero_alias_lookups() {
    use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

    #[derive(Debug)]
    struct CountingLists {
        inner: HostLists,
        alias_calls: Arc<AtomicUsize>,
    }

    impl ModelLists for CountingLists {
        fn lists_of(&self, model: &str, hand: &mut dyn FnMut(LentList<'_>)) {
            self.inner.lists_of(model, hand);
        }

        fn role_lists_of(&self, model: &str, role: Role, hand: &mut dyn FnMut(LentList<'_>)) {
            self.inner.role_lists_of(model, role, hand);
        }

        fn resolve_model_alias(&self, model: &str) -> Option<Arc<str>> {
            self.alias_calls.fetch_add(1, SeqCst);
            self.inner.resolve_model_alias(model)
        }

        fn model_alias_generation(&self) -> Option<u64> {
            self.inner.model_alias_generation()
        }

        fn model_has_worker(&self, model: &str, worker: &Arc<dyn Worker>) -> Option<bool> {
            self.inner.model_has_worker(model, worker)
        }
    }

    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    let b_worker = <BasicWorkerBuilder>::new(url(0))
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Http)
        .model(ModelCard::new("model-b").with_alias(MODEL))
        .health_config(no_health_check())
        .build();
    b_worker.set_status(WorkerStatus::Ready);
    registry.register(Arc::new(b_worker)).expect("register b");

    let alias_calls = Arc::new(AtomicUsize::new(0));
    let engine = enforced(&single_enforce_spec(4));
    engine.set_lists(Arc::new(CountingLists {
        inner: HostLists(Arc::clone(&registry)),
        alias_calls: Arc::clone(&alias_calls),
    }));
    let now = Instant::now();
    let (_feed, ch) = monitor(&queued_report(&[(0, 0), (1, 0)]));
    let snap = Arc::clone(&ch.borrow());
    engine.admitted_loads(&snap, now);

    // Staff alias MODEL -> model-b.
    let gen_a = registry.generation(MODEL);
    drop(
        engine
            .place(&request(-100, 0, WorkerLists::Single(gen_a.single.lent())))
            .expect("placed alias model-a"),
    );
    drop(gen_a);

    // Register and cold-place an unrelated canonical model.
    registry
        .register(ready_worker(&url(1), "model-u"))
        .expect("register unrelated model-u");
    alias_calls.store(0, SeqCst);
    let gen_u = registry.generation("model-u");
    let req_u = PlaceRequest {
        priority: -100,
        ..PlaceRequest::of("model-u", WorkerLists::Single(gen_u.single.lent()))
    };
    drop(engine.place(&req_u).expect("placed unrelated model-u"));
    drop(gen_u);
    assert_eq!(
        alias_calls.load(SeqCst),
        0,
        "cold placement of an unrelated model must perform zero alias lookups"
    );

    // Replacing the unrelated model's worker still performs zero alias lookups.
    registry.register_or_replace(ready_worker(&url(1), "model-u"));
    let gen_u2 = registry.generation("model-u");
    let req_u2 = PlaceRequest {
        priority: -100,
        ..PlaceRequest::of("model-u", WorkerLists::Single(gen_u2.single.lent()))
    };
    drop(
        engine
            .place(&req_u2)
            .expect("placed replaced unrelated model-u"),
    );
    drop(gen_u2);
    assert_eq!(
        alias_calls.load(SeqCst),
        0,
        "unrelated worker replacement placement must still perform zero alias lookups"
    );

    // Withdrawing the alias bumps model_alias_generation and invalidates MODEL on the next join.
    registry.register_or_replace(ready_worker(&url(0), "model-b"));
    let gen_b = registry.generation("model-b");
    let req_b = PlaceRequest {
        priority: -100,
        ..PlaceRequest::of("model-b", WorkerLists::Single(gen_b.single.lent()))
    };
    drop(
        engine
            .place(&req_b)
            .expect("placed model-b after withdrawal"),
    );
    drop(gen_b);
    assert_eq!(gauge_for(engine, MODEL, "single"), ("0".into(), "1".into()));
}

#[test]
fn rejoining_many_expired_aliases_of_one_target_stays_linear() {
    use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

    use smg_worker::test_support::panicking_reads;

    use crate::engine::framework::admission::rebind_probes;

    #[derive(Debug)]
    struct CountingLists {
        inner: HostLists,
        has_worker_calls: Arc<AtomicUsize>,
    }

    impl ModelLists for CountingLists {
        fn lists_of(&self, model: &str, hand: &mut dyn FnMut(LentList<'_>)) {
            self.inner.lists_of(model, hand);
        }

        fn role_lists_of(&self, model: &str, role: Role, hand: &mut dyn FnMut(LentList<'_>)) {
            self.inner.role_lists_of(model, role, hand);
        }

        fn resolve_model_alias(&self, model: &str) -> Option<Arc<str>> {
            self.inner.resolve_model_alias(model)
        }

        fn model_alias_generation(&self) -> Option<u64> {
            self.inner.model_alias_generation()
        }

        fn model_has_worker(&self, model: &str, worker: &Arc<dyn Worker>) -> Option<bool> {
            self.has_worker_calls.fetch_add(1, SeqCst);
            self.inner.model_has_worker(model, worker)
        }
    }

    const M: usize = 64;
    let names: Vec<String> = (0..M).map(|i| format!("alias-m-{i}")).collect();
    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    let initial = <BasicWorkerBuilder>::new(url(0))
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Http)
        .models(
            names
                .iter()
                .map(|n| ModelCard::new(n.as_str()))
                .collect::<Vec<_>>(),
        )
        .health_config(no_health_check())
        .build();
    initial.set_status(WorkerStatus::Ready);
    registry.register(Arc::new(initial)).expect("register w0");

    let has_worker_calls = Arc::new(AtomicUsize::new(0));
    let engine = enforced(&single_enforce_spec(4));
    engine.set_lists(Arc::new(CountingLists {
        inner: HostLists(Arc::clone(&registry)),
        has_worker_calls: Arc::clone(&has_worker_calls),
    }));
    let now = Instant::now();
    let (_feed, ch) = monitor(&queued_report(&[(0, 0)]));
    let snap = Arc::clone(&ch.borrow());
    engine.admitted_loads(&snap, now);

    for name in &names {
        let gen = registry.generation(name);
        let req = PlaceRequest {
            priority: -100,
            ..PlaceRequest::of(name, WorkerLists::Single(gen.single.lent()))
        };
        drop(engine.place(&req).expect("placed canonical alias-m"));
        drop(gen);
    }

    let mut card_b = ModelCard::new("model-b");
    for name in &names {
        card_b = card_b.with_alias(name.as_str());
    }
    let replacement = <BasicWorkerBuilder>::new(url(0))
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Http)
        .models(vec![card_b, ModelCard::new("model-c")])
        .health_config(no_health_check())
        .build();
    replacement.set_status(WorkerStatus::Ready);
    // A wrapper carries no published models, so the host is asked: once for all M aliases.
    registry.register_or_replace(panicking_reads(Arc::new(replacement), Arc::default()));

    has_worker_calls.store(0, SeqCst);
    let gen_c = registry.generation("model-c");
    let req_c = PlaceRequest {
        priority: -100,
        ..PlaceRequest::of("model-c", WorkerLists::Single(gen_c.single.lent()))
    };
    let probes = rebind_probes(|| {
        drop(engine.place(&req_c).expect("placed model-c"));
    });
    drop(gen_c);

    for name in &names {
        assert_eq!(gauge_for(engine, name, "single"), ("1".into(), "0".into()));
    }
    assert_eq!(
        has_worker_calls.load(SeqCst),
        1,
        "confirming M expired aliases of one canonical target must check that target once, not M times"
    );
    assert!(
        probes <= 3 * M,
        "rejoining M={M} expired aliases of one target must stay O(M), got {probes} probes"
    );

    // A second replacement claims all M aliases for model-d, which is placed before upkeep.
    let mut card_d = ModelCard::new("model-d");
    for name in &names {
        card_d = card_d.with_alias(name.as_str());
    }
    let replacement_d = <BasicWorkerBuilder>::new(url(0))
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Http)
        .model(card_d)
        .health_config(no_health_check())
        .build();
    replacement_d.set_status(WorkerStatus::Ready);
    registry.register_or_replace(Arc::new(replacement_d));

    has_worker_calls.store(0, SeqCst);
    let gen_d = registry.generation("model-d");
    let req_d = PlaceRequest {
        priority: -100,
        ..PlaceRequest::of("model-d", WorkerLists::Single(gen_d.single.lent()))
    };
    let probes_d = rebind_probes(|| {
        drop(engine.place(&req_d).expect("placed model-d"));
    });
    drop(gen_d);

    for name in &names {
        assert_eq!(gauge_for(engine, name, "single"), ("1".into(), "0".into()));
    }
    let asks_d = has_worker_calls.load(SeqCst);
    assert!(
        probes_d <= 3 * M && asks_d == 0,
        "retargeting M={M} aliases to the placed model must stay O(M) and ask the host nothing, got {probes_d} probes and {asks_d} asks"
    );
}

/// [`HostLists`] that counts the engine's alias asks and worker-membership asks.
#[derive(Debug)]
struct CountedHost(HostLists, Arc<Mutex<(usize, usize)>>);

impl ModelLists for CountedHost {
    fn role_lists_of(&self, model: &str, role: Role, hand: &mut dyn FnMut(LentList<'_>)) {
        self.0.role_lists_of(model, role, hand);
    }

    fn resolve_model_alias(&self, model: &str) -> Option<Arc<str>> {
        self.1.lock().0 += 1;
        self.0.resolve_model_alias(model)
    }

    fn model_alias_generation(&self) -> Option<u64> {
        self.0.model_alias_generation()
    }

    fn model_has_worker(&self, model: &str, worker: &Arc<dyn Worker>) -> Option<bool> {
        self.1.lock().1 += 1;
        self.0.model_has_worker(model, worker)
    }
}

fn serving(at: usize, cards: Vec<ModelCard>) -> Arc<dyn Worker> {
    let worker = <BasicWorkerBuilder>::new(url(at))
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Http)
        .models(cards)
        .health_config(no_health_check())
        .build();
    worker.set_status(WorkerStatus::Ready);
    Arc::new(worker)
}

fn place_single(engine: &'static InProcess, model: &str, list: &PublishedList) -> bool {
    let req = PlaceRequest {
        priority: -100,
        ..PlaceRequest::of(model, WorkerLists::Single(list.lent()))
    };
    engine.place(&req).is_ok()
}

#[test]
fn one_worker_placement_reads_no_other_worker_of_a_retargeted_alias() {
    const N: usize = 64;
    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    for i in 0..N - 1 {
        registry
            .register(ready_worker(&url(i), "model-b"))
            .expect("a model-b worker");
    }
    let claimant = |model: &str| serving(N - 1, vec![ModelCard::new(model).with_alias(MODEL)]);
    registry
        .register(claimant("model-b"))
        .expect("the alias claimant");

    let asks = Arc::new(Mutex::new((0, 0)));
    let engine = enforced(&single_enforce_spec(4));
    let host = HostLists(Arc::clone(&registry));
    engine.set_lists(Arc::new(CountedHost(host, Arc::clone(&asks))));
    let now = Instant::now();
    let entries: Vec<(usize, u32)> = (0..N).map(|i| (i, 0)).collect();
    let (_feed, ch) = monitor(&queued_report(&entries));
    let snap = Arc::clone(&ch.borrow());
    engine.admitted_loads(&snap, now);

    assert!(place_single(
        engine,
        MODEL,
        &registry.generation(MODEL).single
    ));
    assert_eq!(
        gauge_for(engine, MODEL, "single"),
        (N.to_string(), "0".into())
    );

    registry.register_or_replace(claimant("model-c"));
    assert_eq!(
        registry.resolve_model_alias(MODEL).as_deref(),
        Some("model-c")
    );
    asks.lock().1 = 0;
    assert!(place_single(
        engine,
        "model-c",
        &registry.generation("model-c").single
    ));

    assert_eq!(
        (gauge_for(engine, MODEL, "single"), asks.lock().1),
        (("1".into(), "0".into()), 0),
        "placing one model-c worker keeps it under the retargeted alias, retires the model-b peers, and asks the host about none of the N={N}"
    );
    engine.upkeep(now + Duration::from_secs(1));
    assert_eq!(gauge_for(engine, MODEL, "single"), ("1".into(), "0".into()));
}

#[test]
fn bulk_replacement_confirms_each_worker_by_its_published_models() {
    const N: usize = 64;
    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    for i in 0..N {
        registry
            .register(ready_worker(&url(i), MODEL))
            .expect("a model-a worker");
    }

    let asks = Arc::new(Mutex::new((0, 0)));
    let engine = enforced(&single_enforce_spec(4));
    let host = HostLists(Arc::clone(&registry));
    engine.set_lists(Arc::new(CountedHost(host, Arc::clone(&asks))));
    let now = Instant::now();
    let entries: Vec<(usize, u32)> = (0..N).map(|i| (i, 0)).collect();
    let (_feed, ch) = monitor(&queued_report(&entries));
    let snap = Arc::clone(&ch.borrow());
    engine.admitted_loads(&snap, now);
    assert!(place_single(
        engine,
        MODEL,
        &registry.generation(MODEL).single
    ));

    for i in 0..N {
        let both = vec![ModelCard::new(MODEL), ModelCard::new("model-b")];
        registry.register_or_replace(serving(i, both));
    }
    *asks.lock() = (0, 0);
    assert!(place_single(
        engine,
        "model-b",
        &registry.generation("model-b").single
    ));
    let workers = |model: &str| gauge_for(engine, model, "single").0;
    let all = (workers(MODEL), workers("model-b"), *asks.lock());

    // Replace all N again: the first half still serve both models; the second half serve model-b
    // alone, one of them with a refreshed card that names model-a again.
    for i in 0..N / 2 {
        let both = vec![ModelCard::new(MODEL), ModelCard::new("model-b")];
        registry.register_or_replace(serving(i, both));
    }
    for i in N / 2..N {
        let b_only = serving(i, vec![ModelCard::new("model-b")]);
        registry.register_or_replace(Arc::clone(&b_only));
        if i == N - 1 {
            let refreshed = vec![ModelCard::new("model-b"), ModelCard::new(MODEL)];
            assert!(registry.refresh_models(&b_only, refreshed));
        }
    }
    *asks.lock() = (0, 0);
    assert!(place_single(
        engine,
        "model-b",
        &registry.generation("model-b").single
    ));
    let half = (workers(MODEL), asks.lock().1);

    assert_eq!(
        (all, half),
        (
            (N.to_string(), N.to_string(), (1, 0)),
            ((N / 2).to_string(), 0)
        ),
        "each replaced worker answers for model-a by its own published models: one alias ask for the pass, no worker ask"
    );
}

#[test]
fn metadata_panic_in_alias_reconciliation_keeps_the_listing_and_orphans_no_index_entry() {
    use std::sync::atomic::{AtomicBool, AtomicU8, Ordering::SeqCst};

    use smg_worker::test_support::{panicking_reads, PANIC_METADATA};

    /// Fails the provider's read of `MODEL` while armed, so upkeep restaffs the other model alone.
    #[derive(Debug)]
    struct FailingForModel(HostLists, Arc<AtomicBool>);

    impl ModelLists for FailingForModel {
        fn role_lists_of(&self, model: &str, role: Role, hand: &mut dyn FnMut(LentList<'_>)) {
            assert!(
                model != MODEL || !self.1.load(SeqCst),
                "injected provider failure"
            );
            self.0.role_lists_of(model, role, hand);
        }

        fn resolve_model_alias(&self, model: &str) -> Option<Arc<str>> {
            self.0.resolve_model_alias(model)
        }

        fn model_alias_generation(&self) -> Option<u64> {
            self.0.model_alias_generation()
        }

        fn model_has_worker(&self, model: &str, worker: &Arc<dyn Worker>) -> Option<bool> {
            self.0.model_has_worker(model, worker)
        }
    }

    let mut doc = single_enforce_spec(1);
    doc.view.labels = vec!["tier=gold".to_owned()];
    doc.bindings[0].labels = vec!["tier=gold".to_owned()];
    let engine = enforced(&doc);

    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    let panics = Arc::new(AtomicU8::new(0));
    let claimant = <BasicWorkerBuilder>::new(url(0))
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Http)
        .model(ModelCard::new("model-b").with_alias(MODEL))
        .health_config(no_health_check())
        .label("tier", "gold")
        .build();
    claimant.set_status(WorkerStatus::Ready);
    let w0 = panicking_reads(Arc::new(claimant), Arc::clone(&panics));
    let w1 = tiered_worker(1, "model-b", "gold");
    let other = tiered_worker(3, "model-u", "gold");
    for worker in [&w0, &w1, &other] {
        registry.register(Arc::clone(worker)).expect("registered");
    }

    let failing = Arc::new(AtomicBool::new(false));
    let host = HostLists(Arc::clone(&registry));
    engine.set_lists(Arc::new(FailingForModel(host, Arc::clone(&failing))));
    let now = Instant::now();
    let report = queued_report(&[(0, 0), (1, 1), (2, 0), (3, 0)]);
    let (feed, ch) = monitor(&report);
    let snap = Arc::clone(&ch.borrow());
    engine.admitted_loads(&snap, now);

    // The alias lists w0 in an expired list and the full w1 in a live one; model-u's list expired.
    let listed = |worker: &Arc<dyn Worker>| {
        PublishedList::new(Arc::from([Arc::clone(worker)])).with_role(Role::Single)
    };
    let (of_w0, of_w1, of_other) = (listed(&w0), listed(&w1), listed(&other));
    assert!(place_single(engine, MODEL, &of_w0));
    assert!(place_single(engine, MODEL, &of_w1));
    assert!(place_single(engine, "model-u", &of_other));
    drop((of_w0, of_other));

    // A canonical worker withdraws the alias; the armed upkeep restaffs model-u and reconciles.
    registry
        .register(tiered_worker(2, MODEL, "gold"))
        .expect("the canonical worker");
    assert_eq!(registry.resolve_model_alias(MODEL), None);
    failing.store(true, SeqCst);
    panics.store(PANIC_METADATA, SeqCst);
    engine.upkeep(now + Duration::from_secs(1));
    let kept = gauge_for(engine, MODEL, "single");

    panics.store(0, SeqCst);
    failing.store(false, SeqCst);
    engine.upkeep(now + Duration::from_secs(2));
    feed.publish(&report);
    let snap = Arc::clone(&ch.borrow());
    engine.admitted_loads(&snap, now + Duration::from_secs(2));
    let settled = gauge_for(engine, MODEL, "single");

    assert_eq!(
        (kept, settled),
        (("1".into(), "0".into()), ("1".into(), "0".into())),
        "w0's listing stays for the retry while the full w1 leaves, and no orphaned index entry brings w1 back beside the canonical worker"
    );
    drop(of_w1);
}

#[test]
fn alias_of_the_literal_unknown_model_inherits_no_unrelated_worker() {
    use smg_worker::{test_support::panicking_reads, UNKNOWN_MODEL_ID};

    // The alias's worker gives way to a model-c worker while a prefiller named `unknown` claims it.
    let inherited = |wrapped: bool, wildcard: bool| -> String {
        let wrap = |worker: Arc<dyn Worker>| {
            if wrapped {
                panicking_reads(worker, Arc::default())
            } else {
                worker
            }
        };
        let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
        let first = if wrapped {
            serving(0, vec![ModelCard::new("model-b").with_alias(MODEL)])
        } else {
            ready_worker(&url(0), MODEL)
        };
        registry.register(wrap(first)).expect("the alias's worker");

        let engine = enforced(&single_enforce_spec(4));
        engine.set_lists(Arc::new(HostLists(Arc::clone(&registry))));
        let (_feed, ch) = monitor(&queued_report(&[(0, 0), (1, 0)]));
        let snap = Arc::clone(&ch.borrow());
        engine.admitted_loads(&snap, Instant::now());
        assert!(place_single(
            engine,
            MODEL,
            &registry.generation(MODEL).single
        ));

        registry.register_or_replace(wrap(ready_worker(&url(0), "model-c")));
        let prefiller = <BasicWorkerBuilder>::new(url(1))
            .worker_type(WorkerType::Prefill)
            .connection_mode(ConnectionMode::Http)
            .model(ModelCard::new(UNKNOWN_MODEL_ID).with_alias(MODEL))
            .health_config(no_health_check())
            .build();
        prefiller.set_status(WorkerStatus::Ready);
        registry
            .register(wrap(Arc::new(prefiller)))
            .expect("the prefiller named unknown");
        assert_eq!(
            registry.resolve_model_alias(MODEL).as_deref(),
            Some(UNKNOWN_MODEL_ID)
        );

        let placed = if wildcard {
            UNKNOWN_MODEL_ID
        } else {
            "model-c"
        };
        assert!(place_single(
            engine,
            placed,
            &registry.generation(placed).single
        ));
        assert_eq!(gauge_for(engine, placed, "single").0, "1");
        gauge_for(engine, MODEL, "single").0
    };

    assert_eq!(
        [inherited(false, false), inherited(true, false), inherited(false, true)],
        ["0", "0", "0"],
        "the model-c worker must stay out of the alias: by its published models, by the host's index, and when a wildcard list names it"
    );
}

#[test]
fn retargeted_alias_keeps_the_placed_list_without_a_host_membership_index() {
    use smg_worker::test_support::panicking_reads;

    /// A host that keeps the documented `model_has_worker` default of `None`.
    #[derive(Debug)]
    struct NoIndex(HostLists);

    impl ModelLists for NoIndex {
        fn role_lists_of(&self, model: &str, role: Role, hand: &mut dyn FnMut(LentList<'_>)) {
            self.0.role_lists_of(model, role, hand);
        }

        fn resolve_model_alias(&self, model: &str) -> Option<Arc<str>> {
            self.0.resolve_model_alias(model)
        }

        fn model_alias_generation(&self) -> Option<u64> {
            self.0.model_alias_generation()
        }
    }

    // Retarget the alias from model-b to model-c at one address, then place the alias or model-c.
    let kept = |placed: &str| -> (String, String) {
        let claimant = |model: &str| {
            let worker = serving(0, vec![ModelCard::new(model).with_alias(MODEL)]);
            panicking_reads(worker, Arc::default())
        };
        let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
        registry
            .register(claimant("model-b"))
            .expect("the model-b claimant");

        let engine = enforced(&single_enforce_spec(4));
        engine.set_lists(Arc::new(NoIndex(HostLists(Arc::clone(&registry)))));
        let (_feed, ch) = monitor(&queued_report(&[(0, 0)]));
        let snap = Arc::clone(&ch.borrow());
        engine.admitted_loads(&snap, Instant::now());
        assert!(place_single(
            engine,
            MODEL,
            &registry.generation(MODEL).single
        ));
        assert_eq!(gauge_for(engine, MODEL, "single"), ("1".into(), "0".into()));

        registry.register_or_replace(claimant("model-c"));
        let _ = place_single(engine, placed, &registry.generation(placed).single);
        gauge_for(engine, MODEL, "single")
    };

    assert_eq!(
        [kept(MODEL), kept("model-c")],
        [("1".into(), "0".into()), ("1".into(), "0".into())],
        "the alias must keep counting the worker this pass was handed, whether the alias or its new target was placed"
    );
}

#[test]
fn retargeted_live_alias_keeps_unchanged_dual_target_worker_across_unrelated_join() {
    let registry = Arc::new(WorkerRegistry::<RoleLists>::new());
    registry
        .register(serving(
            0,
            vec![ModelCard::new("model-b"), ModelCard::new("model-c")],
        ))
        .expect("register unchanged dual-target w0");
    registry
        .register(serving(
            1,
            vec![ModelCard::new("model-b").with_alias(MODEL)],
        ))
        .expect("register model-b alias claimant w1");
    registry
        .register(ready_worker(&url(2), "model-u"))
        .expect("register unrelated model-u");

    let asks = Arc::new(Mutex::new((0, 0)));
    let engine = enforced(&single_enforce_spec(1));
    let host = HostLists(Arc::clone(&registry));
    engine.set_lists(Arc::new(CountedHost(host, Arc::clone(&asks))));
    let now = Instant::now();
    let (_feed, ch) = monitor(&queued_report(&[(0, 0), (1, 1), (2, 0)]));
    let snap = Arc::clone(&ch.borrow());
    engine.admitted_loads(&snap, now);

    // Hold gen_a live across the retargeting and unrelated placement, matching an in-flight request.
    let gen_a = registry.generation(MODEL);
    assert!(place_single(engine, MODEL, &gen_a.single));

    registry.register_or_replace(serving(
        1,
        vec![ModelCard::new("model-c").with_alias(MODEL)],
    ));
    assert_eq!(
        registry.resolve_model_alias(MODEL).as_deref(),
        Some("model-c")
    );

    *asks.lock() = (0, 0);
    assert!(place_single(
        engine,
        "model-u",
        &registry.generation("model-u").single
    ));

    let gauge_before_upkeep = gauge_for(engine, MODEL, "single");
    let placed_before_upkeep = place_single(engine, MODEL, &gen_a.single);
    let worker_asks = asks.lock().1;
    assert_eq!(
        (gauge_before_upkeep, placed_before_upkeep, worker_asks),
        (("2".into(), "0.5".into()), true, 0),
        "an unrelated join must not drop a live retargeted alias's unchanged dual-target worker or shrink its room before upkeep"
    );

    // Upkeep reconciles the live alias off the request path to [w0, w1_c] and settles alias_target.
    engine.upkeep(now + Duration::from_secs(1));
    drop(gen_a);
    assert_eq!(
        gauge_for(engine, MODEL, "single"),
        ("2".into(), "0.5".into())
    );
}
