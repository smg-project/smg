use std::{sync::Arc, time::Duration};

use axum::{http::StatusCode, routing::get, Router};
use serde_json::{json, Value};
use smg_worker::{
    identity::basic::{ConnectionMode, Worker},
    load::{monitor::poll_group_once_for_test, state::LoadSnapshot},
    model_card::ModelCard,
    test_support::{
        no_health_check, BasicWorkerBuilder, LoadReaders, WorkerMonitor, WorkerRegistry,
    },
    worker::{WorkerGroupKey, WorkerType},
};
use tokio::{net::TcpListener, sync::watch, task::JoinSet, time::Instant};

use super::{asks, pool, reports, url, MODEL};
use crate::{
    document::spec::{AppliedSpec, PolicySpec},
    engine::{
        decision::Decision,
        in_process::{lists::PublishedList, InProcess, Loaded},
        records::{worker_id, worker_rank, WorkerVerdict},
        view::{RequestFacts, Role},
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
    let catalog = StageRegistry::builtin().holding_requests();
    let spec = AppliedSpec::validate_in(document, &catalog, &[]).expect("a valid policy");
    InProcess::new(spec)
}

fn single() -> PolicySpec {
    limited(
        PolicySpec::preset("round_robin").expect("a preset"),
        load_limit("single"),
    )
}

fn join(own: Loaded<'_, '_>, list: &PublishedList, loads: Option<&Arc<LoadSnapshot>>) {
    let members = own.members_of(list.lent());
    let facts = RequestFacts {
        model: MODEL,
        priority: -100,
        ..RequestFacts::default()
    };
    let now = Instant::now().into_std();
    assert!(own.holding_limits(&facts, &[members], loads, now).is_some());
}

fn capacity(engine: &InProcess) -> Vec<(u32, f64)> {
    let mut rows = Vec::new();
    engine.admission_load_limits(|limit| rows.push((limit.workers, limit.ceiling)));
    rows
}

#[tokio::test]
async fn only_a_successful_poll_can_withdraw_a_virtual_rank() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("a port");
    let url = format!("http://{}", listener.local_addr().expect("the address"));
    let failed = (StatusCode::SERVICE_UNAVAILABLE, "");
    let omitted = (
        StatusCode::OK,
        r#"{"dp_rank_count":2,"loads":[{"dp_rank":0}]}"#,
    );
    let idle = (
        StatusCode::OK,
        r#"{"dp_rank_count":2,"loads":[{"dp_rank":1}]}"#,
    );
    let busy = (
        StatusCode::OK,
        r#"{"dp_rank_count":2,"loads":[{"dp_rank":1,"num_running_reqs":10}]}"#,
    );
    let (serve, response) = watch::channel(failed);
    let answer = move || {
        let reply = *response.borrow();
        async move { reply }
    };
    let routes = Router::new().route("/v1/loads", get(answer));
    let mut server = JoinSet::new();
    server.spawn(async move { axum::serve(listener, routes).await });
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .model(ModelCard::new(MODEL))
            .dp_config(1, 2)
            .health_config(no_health_check())
            .build(),
    );
    let registry = Arc::new(WorkerRegistry::new());
    registry.register(Arc::clone(&worker)).expect("rank 1");
    let readers = Arc::new(LoadReaders::Aware);
    let monitor = Arc::new(WorkerMonitor::new(registry, readers, 1, false, false));
    let group = WorkerGroupKey {
        model_id: MODEL.into(),
        worker_type: WorkerType::Regular,
        connection_mode: ConnectionMode::Http,
    };
    let mut spec = single();
    spec.view.max_report_age_ms = None;
    let engine = engine(&spec);
    let document = engine.in_force();
    let own = engine.under(&document);
    let list = PublishedList::new(Arc::from([Arc::clone(&worker)]));
    join(own, &list, None);
    let now = Instant::now().into_std();
    let key = (worker_id(worker.as_ref()), worker_rank(worker.as_ref()));
    let facts = RequestFacts {
        model: MODEL,
        ..RequestFacts::default()
    };
    let mut last_report = None;
    for (reply, count, over) in [
        (idle, 1, false),
        (failed, 1, false),
        (omitted, 0, false),
        (failed, 0, false),
        (busy, 1, true),
        (failed, 1, true),
        (omitted, 0, false),
        (idle, 1, false),
    ] {
        serve.send_replace(reply);
        poll_group_once_for_test(&monitor, &group, Duration::from_secs(10), now).await;
        let published = monitor.load_snapshot();
        assert_eq!(published.report_for(&worker).is_some(), count == 1);
        engine.reported(&published, now);
        let expected = [(count, 10.0 * f64::from(count))];
        assert_eq!(capacity(&engine), expected);
        let next = PublishedList::new(Arc::from([Arc::clone(&worker)]));
        join(own, &next, last_report.as_ref());
        if count == 0 {
            engine.reported(last_report.as_ref().expect("a withdrawn sample"), now);
        } else {
            last_report = Some(published);
        }
        assert_eq!(capacity(&engine), expected);
        let members = own.members_of(next.lent());
        let verdict = own
            .worker_verdicts(&facts, &[members], None, now)
            .expect("the single role's load limit");
        assert_eq!(
            verdict.overloaded(Role::Single, key),
            Some(over),
            "{reply:?}"
        );
    }
}

#[tokio::test(start_paused = true)]
async fn a_replayed_snapshot_cannot_withdraw_a_sample_a_join_brought_since() {
    let mut spec = single();
    spec.view.max_report_age_ms = None;
    let engine = engine(&spec);
    let document = engine.in_force();
    let own = engine.under(&document);
    let now = Instant::now().into_std();
    let workers = pool(1);
    let before = LoadSnapshot::from_loads_for_test(Vec::new());
    let report = ranked_load(now, &[(0, Some(now))]);
    let current = LoadSnapshot::from_loads_for_test(vec![(url(0), report)]);
    let list = PublishedList::new(workers);
    engine.reported(&before, now);
    join(own, &list, Some(&current));
    assert_eq!(capacity(&engine), [(1, 10.0)]);
    engine.reported(&before, now);
    assert_eq!(capacity(&engine), [(1, 10.0)]);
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
        assert!(
            matches!(outcome.decision, Decision::Queue(_)),
            "the second list must still see the busy worker"
        );
        engine.reported(&idle, now);
        assert_eq!(used(), [10.0], "the old publication arrived again");
        // A turn books on its worker only where it is placed.
        engine.reported(&snapshot(0, now), now);
        assert_eq!(used(), [0.0], "a newer publication is read");
    }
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
        let before = own.loads_read(&request);
        assert!(before.snapshot().is_none());
        let rows = reports(1, 0).into_iter().collect();
        let snapshot = LoadSnapshot::from_loads_with_sources_for_test(rows, |_| {
            Some(Arc::clone(&list.workers()[0]))
        });
        let (_feed, mut channel) = watch::channel(snapshot);
        engine.loads.keep(Some(&mut channel), |newest| {
            engine.tell_loads(&mut None, &mut SignalCells::default(), newest);
            assert!(capacity(&engine).is_empty(), "no list has joined");
            if during {
                join(own, &list, before.snapshot());
            }
        });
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
