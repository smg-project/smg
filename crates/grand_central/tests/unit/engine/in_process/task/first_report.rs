use std::{sync::Arc, time::Duration};

use serde_json::{json, Value};
use smg_worker::{
    load::state::{one_rank_load, LoadSnapshot},
    test_support::ready_worker,
};
use tokio::time::Instant;

use super::{asks, monitor, pool, reports, url, MODEL};
use crate::{
    document::spec::{AppliedSpec, Bounds, PolicySpec},
    engine::{
        in_process::{admitted, lists::PublishedList, InProcess, Loaded},
        view::{RequestFacts, Role},
    },
    load::SignalCells,
    stages::registry::StageRegistry,
};

fn load_limit(pool: &str) -> Value {
    json!([{
        "pool": pool,
        "used": { "load.running": 1, "sent.requests": 1 },
        "capacity_per_worker": 10,
    }])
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

#[cfg(feature = "follower")]
#[test]
fn a_host_that_asks_a_controller_awaits_no_load_report() {
    let engine = engine(&single());
    assert!(engine.missing_load_reports().is_some());
    engine.asks_a_controller();
    assert!(engine.missing_load_reports().is_none());
}

#[test]
fn only_the_pool_that_a_load_limit_reads_waits_for_reports() {
    let worker = ready_worker(&url(0), MODEL);
    let pair = PolicySpec::pair_presets("round_robin", "round_robin").expect("pair");
    let epd = PolicySpec::epd_presets("round_robin", "round_robin", "round_robin").expect("epd");
    let encoder = json!([
        { "pool": "prefill", "used": { "sent.requests": 1 }, "capacity_per_worker": 10 },
        { "pool": "encode", "used": { "load.queued": 1 }, "capacity_per_worker": 10 },
    ]);
    for (document, pool) in [
        (single(), Role::Single),
        (limited(pair.clone(), load_limit("prefill")), Role::Prefill),
        (limited(pair, load_limit("decode")), Role::Decode),
        (limited(epd, encoder), Role::Encode),
    ] {
        let engine = engine(&document);
        let missing = engine.missing_load_reports().expect("a load limit");
        for role in [Role::Single, Role::Prefill, Role::Decode, Role::Encode] {
            assert_eq!(
                missing(MODEL, role, &*worker),
                role == pool,
                "{pool:?} {role:?}"
            );
        }
    }
}

#[test]
fn a_binding_outside_the_queued_bands_waits_for_no_report() {
    let mut document = single();
    let mut fallback = document.bindings[0].clone();
    fallback.admission = None;
    document.bindings.push(fallback);
    let worker = ready_worker(&url(0), MODEL);
    for min in [0, -100] {
        document.bindings[0].matcher.priority = Some(Bounds {
            min: Some(min),
            max: None,
        });
        let engine = engine(&document);
        let missing = engine.missing_load_reports().expect("a load limit");
        assert_eq!(missing(MODEL, Role::Single, &*worker), min < 0);
    }
}

#[test]
fn a_fallback_waits_only_for_priorities_that_reach_its_queue() {
    let worker = ready_worker(&url(0), MODEL);
    let waits = |document: &PolicySpec| {
        let engine = engine(document);
        let missing = engine.missing_load_reports().expect("a load limit");
        missing(MODEL, Role::Single, &*worker)
    };
    let mut document = single();
    let mut earlier = document.bindings[0].clone();
    earlier.admission = None;
    earlier.matcher.priority = Some(Bounds {
        min: None,
        max: Some(-1),
    });
    document.bindings.insert(0, earlier.clone());
    assert!(!waits(&document), "the first binding takes every queued priority");

    earlier.matcher.priority = Some(Bounds {
        min: Some(-99),
        max: Some(-1),
    });
    document.bindings.insert(0, earlier);
    for (max, expected) in [(-101, true), (-100, false)] {
        document.bindings[1].matcher.priority = Some(Bounds {
            min: None,
            max: Some(max),
        });
        assert_eq!(waits(&document), expected, "second binding ends at {max}");
    }
    document.bindings[1].matcher.prompt_tokens = Some(Bounds {
        min: Some(1),
        max: None,
    });
    assert!(waits(&document), "empty prompts can reach the fallback");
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

#[tokio::test(start_paused = true)]
async fn a_lists_first_request_counts_a_newer_report_from_either_source() {
    for supplied in [true, false] {
        let engine = engine(&single());
        let document = engine.in_force();
        let own = engine.under(&document);
        let list = PublishedList::new(pool(1));
        let mut idle = one_rank_load(0, 0.0, 0.0);
        idle.loads[0].num_running_reqs = 0;
        idle.sampled_at = Some(Instant::now().into_std());
        let (feed, mut channel) = monitor(&[(url(0), idle)].into());
        let mut keep = || {
            engine.keep_loads(&mut None, &mut SignalCells::default(), Some(&mut channel));
        };
        keep();
        let mut full = one_rank_load(0, 0.0, 0.0);
        full.loads[0].num_running_reqs = 10;
        full.sampled_at = Some((Instant::now() + Duration::from_millis(1)).into_std());
        let given = supplied.then(|| LoadSnapshot::from_loads_for_test(vec![(url(0), full.clone())]));
        let request = asks(1, &list, given);
        let read = own.loads_read(&request);
        if !supplied {
            feed.publish(&[(url(0), full)].into());
            keep();
        }
        join(own, &list, read.snapshot());
        let mut usage = Vec::new();
        engine.admission_load_limits(|limit| usage.push((limit.used, limit.ceiling)));
        assert_eq!(usage, [(10.0, 10.0)], "request supplied the report: {supplied}");
    }
}

#[tokio::test(start_paused = true)]
async fn a_list_joining_during_or_after_publication_counts_the_new_report() {
    for during in [true, false] {
        let engine = engine(&single());
        let document = engine.in_force();
        let own = engine.under(&document);
        let list = PublishedList::new(pool(1));
        let request = asks(1, &list, None);
        let waiting = || {
            let missing = engine.missing_load_reports().expect("a load limit");
            missing(MODEL, Role::Single, &*list.workers()[0])
        };
        let before = own.loads_read(&request);
        assert!(before.snapshot().is_none());
        let (_feed, mut channel) = monitor(&reports(1, 0));
        engine.loads.keep(Some(&mut channel), |newest| {
            engine.tell_loads(&mut None, &mut SignalCells::default(), newest);
            assert!(waiting(), "the engine has not kept the snapshot yet");
            if during {
                join(own, &list, before.snapshot());
            }
        });
        assert!(!waiting(), "the engine kept the snapshot");
        if !during {
            join(own, &list, before.snapshot());
        }
        assert_eq!(
            capacity(&engine),
            [(1, 10.0)],
            "joined during publication: {during}"
        );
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
