//! The cases of a role's overload limits judged at a worker's load
//! report: what a limit reads of the report, its line and its reopen
//! mark, and the values a report lacks.

use std::sync::Arc;

use serde_json::{json, Value};
use smg_worker::{
    health::overload::{OverloadLimits, RoleOverloadLimits},
    worker::{NamedValue, SchedulerLoadSnapshot, WorkerLoadResponse},
};

use crate::document::spec::{OverloadLimitsSpec, PolicySpec};

/// The limits `section` builds, for the round-robin preset that declares
/// `kv_tokens_used` and `kv_tokens_capacity` in tokens.
fn table(section: Value) -> RoleOverloadLimits {
    aged_table(section, json!({ "unit": "tokens" }))
}

/// As [`table`], with both signals declared as `signal`.
fn aged_table(section: Value, signal: Value) -> RoleOverloadLimits {
    let mut document = PolicySpec::preset("round_robin").expect("a built-in preset");
    for name in ["kv_tokens_used", "kv_tokens_capacity"] {
        let signal = serde_json::from_value(signal.clone()).expect("a signal");
        document.signals.insert(name.to_owned(), signal);
    }
    document.overload_limits =
        serde_json::from_value::<OverloadLimitsSpec>(section).expect("a well-formed section");
    document.role_overload_limits().expect("the limits build")
}

/// The limits of the decode role of `section`.
fn decode(section: Value) -> Arc<dyn OverloadLimits> {
    table(json!({ "decode": section }))
        .decode
        .expect("the decode role has limits")
}

fn rank(waiting: i32, usage: f64) -> SchedulerLoadSnapshot {
    SchedulerLoadSnapshot {
        num_waiting_reqs: waiting,
        token_usage: usage,
        ..Default::default()
    }
}

fn report(loads: Vec<SchedulerLoadSnapshot>) -> WorkerLoadResponse {
    WorkerLoadResponse {
        dp_rank_count: i32::try_from(loads.len()).unwrap_or(i32::MAX),
        loads,
        ..Default::default()
    }
}

/// A rank that states its KV tokens in use and its capacity: the two
/// named values every sized engine offers.
fn sized(used: i32, capacity: i32) -> SchedulerLoadSnapshot {
    SchedulerLoadSnapshot {
        num_used_tokens: used,
        max_total_num_tokens: capacity,
        ..Default::default()
    }
}

/// A queue limit vetoes at its capacity and not under it, as the waiting
/// threshold flag does.
#[test]
fn a_queue_at_its_capacity_vetoes_and_one_under_it_does_not() {
    let limits = decode(json!([{ "used": { "load.queued": 1 }, "capacity": 48 }]));
    assert_eq!(limits.crossed(&report(vec![rank(47, 0.0)]), false), None);
    assert_eq!(limits.crossed(&report(vec![rank(48, 0.0)]), false), Some(0));
    // A worker of several ranks stands as one: their queues add up.
    let two = report(vec![rank(30, 0.0), rank(18, 0.0)]);
    assert_eq!(limits.crossed(&two, false), Some(0));
}

/// `load.active_kv_permille` reads what the usage threshold flag reads:
/// the active usage where a rank reports it, its usage where it does not,
/// averaged over the ranks.
#[test]
fn active_kv_reads_the_flags_kv_pressure() {
    let limits = decode(json!([{ "used": { "load.active_kv_permille": 1 }, "capacity": 950 }]));
    let mut active = rank(0, 0.99);
    active.active_token_usage = Some(0.5);
    assert_eq!(limits.crossed(&report(vec![active.clone()]), false), None);
    active.active_token_usage = Some(0.96);
    assert_eq!(limits.crossed(&report(vec![active]), false), Some(0));
    assert_eq!(limits.crossed(&report(vec![rank(0, 0.96)]), false), Some(0));
    let mean = report(vec![rank(0, 1.0), rank(0, 0.8)]);
    assert_eq!(
        limits.crossed(&mean, false),
        None,
        "a mean of 0.9 is under 0.95"
    );
}

/// A limit over two signals: the tokens in use against the capacity the
/// same report states, less a headroom of a tenth.
#[test]
fn a_signal_held_against_a_signal_capacity_vetoes_at_its_share() {
    let limits = decode(json!([{
        "used": { "signal.kv_tokens_used": 1 },
        "capacity": "signal.kv_tokens_capacity",
        "headroom": 0.1,
    }]));
    assert_eq!(
        limits.crossed(&report(vec![sized(899, 1_000)]), false),
        None
    );
    assert_eq!(
        limits.crossed(&report(vec![sized(900, 1_000)]), false),
        Some(0)
    );
}

/// A vetoed worker stays vetoed down to the reopen mark, and is cleared
/// under it. A worker not vetoed is vetoed at the line alone.
#[test]
fn a_vetoed_worker_is_held_down_to_the_reopen_mark() {
    let limits = decode(json!([{ "used": { "load.queued": 1 }, "capacity": 100, "reopen": 0.8 }]));
    let at = |waiting| report(vec![rank(waiting, 0.0)]);
    assert_eq!(limits.crossed(&at(90), false), None);
    assert_eq!(limits.crossed(&at(90), true), Some(0));
    assert_eq!(limits.crossed(&at(80), true), Some(0));
    assert_eq!(limits.crossed(&at(79), true), None);
}

/// A limit whose value the report lacks vetoes nothing and holds no
/// veto: a signal no rank states, one stated under another unit, one only
/// some of the ranks state, and a capacity of zero.
#[test]
fn a_value_the_report_lacks_vetoes_nothing() {
    let limits = decode(json!([{
        "used": { "signal.kv_tokens_used": 1 },
        "capacity": "signal.kv_tokens_capacity",
    }]));
    // No capacity: a rank that keeps no token count offers neither value.
    assert_eq!(limits.crossed(&report(vec![sized(900, 0)]), true), None);
    let mut other_unit = rank(0, 0.0);
    for (name, value) in [("kv_tokens_used", 9.0), ("kv_tokens_capacity", 10.0)] {
        other_unit.values.push(NamedValue {
            name: name.into(),
            unit: "blocks".into(),
            value,
            age_ms: None,
        });
    }
    assert_eq!(limits.crossed(&report(vec![other_unit]), true), None);
    let partial = report(vec![sized(900, 1_000), sized(0, 0)]);
    assert_eq!(limits.crossed(&partial, true), None);
    let fixed = decode(json!([{ "used": { "signal.kv_tokens_used": 1 }, "capacity": 10 }]));
    assert_eq!(fixed.crossed(&report(vec![rank(0, 0.0)]), true), None);
}

/// A signal's value older than its maximum age is no value, as a
/// decision reads it: a kept count the engine stopped restating vetoes
/// nothing and holds no veto. One within the age is read.
#[test]
fn a_value_past_its_signals_maximum_age_vetoes_nothing() {
    let section = json!({ "decode": [{
        "used": { "signal.kv_tokens_used": 1 },
        "capacity": "signal.kv_tokens_capacity",
    }] });
    let limits = aged_table(section, json!({ "unit": "tokens", "max_age_ms": 500 }))
        .decode
        .expect("the decode role has limits");
    let aged = |age_ms: u32| {
        let mut kept = rank(0, 0.0);
        // A full cache: the sum is at its line.
        for (name, value) in [("kv_tokens_used", 1_000.0), ("kv_tokens_capacity", 1_000.0)] {
            kept.values.push(NamedValue {
                name: name.into(),
                unit: "tokens".into(),
                value,
                age_ms: Some(age_ms),
            });
        }
        report(vec![kept])
    };
    assert_eq!(limits.crossed(&aged(10), false), Some(0));
    assert_eq!(limits.crossed(&aged(60_000), false), None);
    assert_eq!(limits.crossed(&aged(60_000), true), None);
}

/// The verdict names the first limit, in the document's order, that holds
/// the worker. Coefficients weigh the names of a sum.
#[test]
fn the_first_limit_that_holds_is_named() {
    let limits = decode(json!([
        { "used": { "load.queued": 1 }, "capacity": 48 },
        { "used": { "load.queued": 2, "load.running": 1 }, "capacity": 40 },
    ]));
    let mut busy = rank(15, 0.0);
    busy.num_running_reqs = 10;
    assert_eq!(limits.crossed(&report(vec![busy.clone()]), false), Some(1));
    busy.num_waiting_reqs = 48;
    assert_eq!(limits.crossed(&report(vec![busy]), false), Some(0));
}

/// A role builds limits where it lists some; the others have none and
/// keep the host's default thresholds.
#[test]
fn only_the_roles_that_list_limits_have_them() {
    let limit = json!([{ "used": { "load.queued": 1 }, "capacity": 8 }]);
    let built = table(json!({ "prefill": limit, "regular": limit }));
    assert!(built.prefill.is_some() && built.regular.is_some());
    assert!(built.decode.is_none() && built.encode.is_none());
    assert!(!table(json!({})).any());
}
