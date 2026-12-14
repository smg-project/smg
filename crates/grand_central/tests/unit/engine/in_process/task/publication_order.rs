use std::{sync::Arc, time::Duration};

use serde_json::{json, Value};
use smg_worker::load::state::LoadSnapshot;
use tokio::{sync::watch, time::Instant};

use super::{asks, pool, reports, url, MODEL};
use crate::{
    document::spec::{AppliedSpec, PolicySpec},
    engine::{
        decision::Decision,
        in_process::{lists::PublishedList, InProcess, Loaded},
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
