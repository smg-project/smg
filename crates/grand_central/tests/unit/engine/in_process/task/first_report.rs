use std::{sync::Arc, time::Duration};

use serde_json::{json, Value};
use smg_worker::{
    common_proto::EngineLoad,
    identity::basic::{ConnectionMode, Worker, WorkerType},
    load::state::{one_rank_load, LoadSnapshot},
    model_card::ModelCard,
    test_support::{ready_worker, BasicWorkerBuilder, LoadReaders, WorkerMonitor, WorkerRegistry},
    worker::WorkerStatus,
};
use tokio::{
    sync::watch,
    time::{advance, Instant},
};

use super::{asks, monitor, pool, reports, url, MODEL};
use crate::{
    document::spec::{AppliedSpec, PolicySpec},
    engine::{
        decision::Decision,
        in_process::{admitted, lists::PublishedList, InProcess, Loaded},
        view::RequestFacts,
    },
    load::{load_report::tests::ranked_load, SignalCells},
    stages::registry::StageRegistry,
};

fn load_limit(pool: &str) -> Value {
    let metrics = json!([{ "name": "load.running" }, { "name": "sent.requests" }]);
    json!({ pool: [{ "limit": 10, "metrics": metrics }] })
}

fn limited(mut document: PolicySpec, limits: Value) -> PolicySpec {
    document.view.max_report_age_ms = Some(15_000);
    let admission = json!({
        "load_limits": limits,
        "scheduler": {
            "mode": "enforce",
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }],
        },
    });
    let admission = serde_json::from_value(admission).expect("an admission");
    document.admissions.insert("gate".to_owned(), admission);
    document.bindings[0].admission = Some("gate".to_owned());
    document
}

fn engine(document: &PolicySpec) -> InProcess {
    let catalog = StageRegistry::builtin()
        .stating_priorities()
        .holding_requests();
    let spec = AppliedSpec::validate_in(document, &catalog, &[]).expect("a valid policy");
    InProcess::new(spec)
}

fn single() -> PolicySpec {
    limited(
        PolicySpec::preset("round_robin").expect("a preset"),
        load_limit("single"),
    )
}

fn waiting(engine: &InProcess, worker: &Arc<dyn Worker>) -> bool {
    let mut missing = false;
    engine.missing_load_reports([(worker, Vec::new())], |_, _| missing = true);
    missing
}

#[cfg(feature = "follower")]
#[test]
fn a_host_that_asks_a_controller_awaits_no_load_report() {
    let engine = engine(&single());
    let worker = ready_worker(&url(0), MODEL);
    assert!(waiting(&engine, &worker));
    engine.asks_a_controller();
    assert!(!waiting(&engine, &worker));
}

#[test]
fn only_the_pool_that_a_load_limit_reads_waits_for_reports() {
    let pair = PolicySpec::pair_presets("round_robin", "round_robin").expect("pair");
    let epd = PolicySpec::epd_presets("round_robin", "round_robin", "round_robin").expect("epd");
    let encoder = json!({
        "prefill": [{ "limit": 10, "metrics": [{ "name": "sent.requests" }] }],
        "encode": [{ "limit": 10, "metrics": [{ "name": "load.queued" }] }],
    });
    for (document, pool) in [
        (single(), WorkerType::Regular),
        (
            limited(pair.clone(), load_limit("prefill")),
            WorkerType::Prefill,
        ),
        (limited(pair, load_limit("decode")), WorkerType::Decode),
        (limited(epd, encoder), WorkerType::Encode),
    ] {
        let engine = engine(&document);
        for role in [
            WorkerType::Regular,
            WorkerType::Prefill,
            WorkerType::Decode,
            WorkerType::Encode,
        ] {
            let worker = BasicWorkerBuilder::new("grpc://worker:8000")
                .model(ModelCard::new(MODEL))
                .status(WorkerStatus::Ready)
                .worker_type(role)
                .connection_mode(ConnectionMode::Grpc)
                .build();
            let worker: Arc<dyn Worker> = Arc::new(worker);
            assert_eq!(waiting(&engine, &worker), role == pool, "{pool:?} {role:?}");
        }
    }
}

fn join(own: Loaded<'_, '_>, list: &PublishedList, loads: Option<&Arc<LoadSnapshot>>) {
    let members = own.members_of(list.lent());
    let facts = RequestFacts {
        model: MODEL,
        priority: -100,
        ..RequestFacts::default()
    };
    let now = Instant::now().into_std();
    assert!(admitted::held_by(own, &facts, &[members], loads, now).is_some());
}

fn capacity(engine: &InProcess) -> Vec<(u32, f64)> {
    let mut rows = Vec::new();
    engine.admission_load_limits(|limit| rows.push((limit.workers, limit.ceiling)));
    rows
}

fn load_monitor(list: &PublishedList) -> Arc<WorkerMonitor> {
    let registry = Arc::new(WorkerRegistry::new());
    for worker in list.workers().iter() {
        registry.register(Arc::clone(worker)).expect("register");
    }
    let readers = Arc::new(LoadReaders::Aware);
    Arc::new(WorkerMonitor::new(registry, readers, 1, false, false))
}

#[tokio::test(start_paused = true)]
async fn a_busy_rank_closes_the_pool_even_if_its_sample_is_no_later_than_the_idle_rank() {
    let now = Instant::now().into_std();
    for age_ms in [0, 1] {
        let list = PublishedList::new(pool(1));
        let worker = &list.workers()[0];
        let monitor = load_monitor(&list);
        monitor.apply_pushed_load(worker, 0, &EngineLoad::default(), now);
        monitor.flush_pushed_for_test();
        let idle = monitor.load_snapshot();
        let rank = EngineLoad {
            running_requests: 10,
            age_ms,
            ..EngineLoad::default()
        };
        monitor.apply_pushed_load(worker, 1, &rank, now);
        monitor.flush_pushed_for_test();
        let busy = monitor.load_snapshot();

        for (published, given) in [(&idle, &busy), (&busy, &idle)] {
            let engine = engine(&single());
            engine.reported(published, now);
            let mut request = asks(1, &list, Some(Arc::clone(given)));
            request.request.facts.priority = -100;
            let answer = engine.decide_at(&request, || now).expect("a decision");
            let (outcome, _) = answer.whole().expect("held band");
            assert!(
                matches!(outcome.decision, Decision::Queue(_)),
                "age {age_ms}"
            );
        }

        let engine = engine(&single());
        let document = engine.in_force();
        join(engine.under(&document), &list, Some(&idle));
        engine.reported(&busy, now);
        engine.reported(&idle, now);
        let mut used = Vec::new();
        engine.admission_load_limits(|limit| used.push(limit.used));
        assert_eq!(used, [10.0], "age {age_ms}");
    }
}

#[tokio::test(start_paused = true)]
async fn the_first_request_queues_when_each_snapshot_has_one_newer_busy_worker() {
    let engine = engine(&single());
    let list = PublishedList::new(pool(2));
    let task = load_monitor(&list);
    let caller = load_monitor(&list);
    let push = |monitor: &Arc<WorkerMonitor>, at: usize, running_requests| {
        let record = EngineLoad {
            running_requests,
            ..EngineLoad::default()
        };
        let now = Instant::now().into_std();
        monitor.apply_pushed_load(&list.workers()[at], 0, &record, now);
        monitor.flush_pushed_for_test();
    };
    push(&task, 1, 0);
    push(&caller, 0, 0);
    advance(Duration::from_millis(1)).await;
    push(&task, 0, 10);
    push(&caller, 1, 10);
    let busy_at = Instant::now().into_std();
    let mut channel = task.subscribe();
    engine.keep_loads(&mut None, &mut SignalCells::default(), Some(&mut channel));
    let mut request = asks(1, &list, Some(caller.load_snapshot()));
    request.request.facts.priority = -100;
    let answer = engine.decide_at(&request, || busy_at).expect("a decision");
    let (outcome, _) = answer.whole().expect("admission checks the request");
    assert!(matches!(outcome.decision, Decision::Queue(_)));
    let mut usage = Vec::new();
    engine.admission_load_limits(|limit| usage.push((limit.used, limit.ceiling)));
    assert_eq!(usage, [(20.0, 20.0)]);
}

#[tokio::test(start_paused = true)]
async fn a_second_list_cannot_reopen_a_busy_pool_with_an_older_report() {
    let mut limit = load_limit("single");
    limit["single"][0]["metrics"] = json!([{ "name": "load.queued" }, { "name": "sent.requests" }]);
    let spec = limited(PolicySpec::preset("round_robin").expect("preset"), limit);
    let now = Instant::now().into_std();
    let busy_at = now - Duration::from_nanos(1);
    let earlier = busy_at - Duration::from_nanos(1);
    for same_push in [false, true] {
        let engine = engine(&spec);
        let document = engine.in_force();
        let own = engine.under(&document);
        let workers = pool(1);
        let first = PublishedList::new(Arc::clone(&workers));
        let second = PublishedList::new(Arc::from(&workers[..]));
        let snapshot = |queued, at| {
            let stamp = if same_push { earlier } else { at };
            let mut report = ranked_load(stamp, &[(0, Some(earlier)), (queued, Some(at))]);
            if queued != 0 {
                report.loads.reverse();
            }
            LoadSnapshot::from_loads_with_sources_for_test(vec![(url(0), report)], |_| {
                Some(Arc::clone(&workers[0]))
            })
        };
        let idle = snapshot(0, earlier);
        let busy = snapshot(10, busy_at);
        engine.reported(&idle, now);
        join(own, &first, Some(&busy));
        let used = || {
            let mut usage = Vec::new();
            engine.admission_load_limits(|limit| usage.push(limit.used));
            usage
        };
        assert_eq!(used(), [10.0], "the request brought a newer sample");
        let mut request = asks(1, &second, None);
        request.request.facts.priority = -100;
        let answer = engine.decide_at(&request, || now).expect("a decision");
        let (outcome, _) = answer.whole().expect("held band");
        let Decision::Queue(queue) = &outcome.decision else {
            panic!("the second list must still see the busy worker");
        };
        engine.reported(&idle, now);
        assert_eq!(used(), [10.0], "the old publication arrived again");
        engine.reported(&snapshot(0, now), now);
        assert_eq!(used(), [1.0], "the waiting request booked its turn");
        engine.given_up(queue.ticket);
        assert_eq!(used(), [0.0], "giving up the turn releases its booking");
    }
}

#[tokio::test(start_paused = true)]
async fn a_report_must_supply_every_field_the_limit_reads() {
    let tokens =
        json!([{ "name": "load.resident_tokens" }, { "name": "load.waiting_uncached_tokens" }]);
    let limits = json!({ "single": [
        { "limit": 10, "metrics": [{ "name": "sent.requests" }] },
        { "limit": 10, "metrics": tokens },
    ] });
    let stock = PolicySpec::preset("round_robin").expect("preset");
    let engine = engine(&limited(stock, limits));
    let worker = ready_worker(&url(0), MODEL);
    for (resident, tokens, age, missing) in [
        (Some(1), 2, 16, true),
        (None, 2, 0, true),
        (Some(1), 0, 0, true),
        (Some(8), 2, 0, false),
    ] {
        advance(Duration::from_millis(1)).await;
        let mut report = one_rank_load(tokens, 0.0, 0.0);
        report.sampled_at = Some(Instant::now().into_std() - Duration::from_secs(age));
        report.loads[0].num_waiting_reqs = 1;
        report.loads[0].num_resident_tokens = resident;
        let loads = LoadSnapshot::from_loads_with_sources_for_test(vec![(url(0), report)], |_| {
            Some(Arc::clone(&worker))
        });
        let (_feed, mut channel) = watch::channel(loads);
        engine.keep_loads(&mut None, &mut SignalCells::default(), Some(&mut channel));
        assert_eq!(waiting(&engine, &worker), missing);
    }
}

#[tokio::test(start_paused = true)]
async fn a_replacement_contributes_nothing_until_its_own_report() {
    let engine = engine(&single());
    let document = engine.in_force();
    let own = engine.under(&document);
    let old = ready_worker(&url(0), MODEL);
    let list = PublishedList::new(pool(1));
    let report = |worker: &Arc<dyn Worker>| {
        let row = (url(0), one_rank_load(0, 0.0, 0.0));
        LoadSnapshot::from_loads_with_sources_for_test(vec![row], |_| Some(Arc::clone(worker)))
    };
    let (feed, mut channel) = watch::channel(report(&old));
    let mut keep = || {
        engine.keep_loads(&mut None, &mut SignalCells::default(), Some(&mut channel));
    };
    keep();
    join(own, &list, None);
    assert_eq!(capacity(&engine), [(0, 0.0)]);
    feed.send_replace(report(&list.workers()[0]));
    keep();
    assert_eq!(capacity(&engine), [(1, 10.0)]);
}

#[tokio::test(start_paused = true)]
async fn a_list_joining_during_or_after_publication_counts_the_new_report() {
    for during in [true, false] {
        let engine = engine(&single());
        let document = engine.in_force();
        let own = engine.under(&document);
        let list = PublishedList::new(pool(1));
        let mut request = asks(1, &list, None);
        request.request.facts.priority = -100;
        let missing = || waiting(&engine, &list.workers()[0]);
        let before = own.loads_read(&request);
        assert!(before.snapshot().is_none());
        let rows = reports(1, 0).into_iter().collect();
        let snapshot = LoadSnapshot::from_loads_with_sources_for_test(rows, |_| {
            Some(Arc::clone(&list.workers()[0]))
        });
        let (_feed, mut channel) = watch::channel(snapshot);
        engine.loads.keep(Some(&mut channel), |newest| {
            engine.tell_loads(&mut None, &mut SignalCells::default(), newest);
            assert!(missing(), "the engine has not kept the snapshot yet");
            assert!(capacity(&engine).is_empty(), "no list has joined");
            if during {
                join(own, &list, before.snapshot());
            }
        });
        assert!(!missing(), "the engine kept the snapshot");
        if !during {
            join(own, &list, before.snapshot());
        }
        assert_eq!(
            capacity(&engine),
            [(1, 10.0)],
            "joined during publication: {during}"
        );
        let now = Instant::now().into_std();
        let answer = engine.decide_at(&request, || now).expect("a decision");
        let (outcome, _) = answer.whole().expect("a held band");
        let pick = outcome.decision.pick().expect("the first request passes");
        assert_eq!(pick.targets.first().expect("a worker").position, 0);
    }
}

#[tokio::test(start_paused = true)]
async fn a_later_worker_adds_capacity_at_its_first_report() {
    let engine = engine(&single());
    let document = engine.in_force();
    let own = engine.under(&document);
    let (feed, mut channel) = monitor(&reports(1, 0));
    let mut keep = || {
        engine.keep_loads(&mut None, &mut SignalCells::default(), Some(&mut channel));
    };
    let workers = pool(3);
    let first = PublishedList::new(Arc::from(&workers[..1]));
    let two = PublishedList::new(Arc::from(&workers[..2]));
    let all = PublishedList::new(workers);
    keep();
    let request = asks(1, &all, None);
    let earlier = own.loads_read(&request);
    assert!(earlier.snapshot().is_some());
    join(own, &first, earlier.snapshot());
    assert_eq!(capacity(&engine), [(1, 10.0)]);
    join(own, &two, earlier.snapshot());
    assert_eq!(capacity(&engine), [(1, 10.0)]);

    feed.publish(&reports(3, 0));
    assert_eq!(capacity(&engine), [(1, 10.0)]);
    keep();
    assert_eq!(capacity(&engine), [(2, 20.0)]);
    join(own, &all, earlier.snapshot());
    assert_eq!(capacity(&engine), [(3, 30.0)]);
}
