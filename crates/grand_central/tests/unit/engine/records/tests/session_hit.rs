//! Session hit stamped from the session table onto candidate records.

use std::time::{Duration, Instant};

use super::*;
use crate::{
    document::spec::PolicySpec,
    engine::view::{Header, Identity},
    stages::Lifecycle,
    tracking::{Lease, Side},
};

fn affinity_spec(weight: f32) -> AppliedSpec {
    let json = serde_json::json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "view": {
            "headers": ["x-pin"],
            "routing_key": { "sources": [{ "header": "x-session-id" }] }
        },
        "profiles": {
            "pin": { "filter": ["healthy"], "pick": "passthrough" },
            "weighted": {
                "filter": ["healthy"],
                "score": [
                    { "session-affinity": { "weight": weight } },
                    { "least-requests": { "weight": 1.0 } }
                ],
                "pick": "best"
            }
        },
        "sessions": {
            "sticky": { "ttl_s": 10, "sweep_s": 10 }
        },
        "bindings": [
            {
                "match": { "model": "*", "header": { "name": "x-pin", "values": ["1"] } },
                "profile": "pin",
                "sessions": "sticky"
            },
            {
                "match": { "model": "*" },
                "profile": "weighted"
            }
        ]
    });
    let doc: PolicySpec = serde_json::from_value(json).expect("affinity spec parses");
    AppliedSpec::validate(&doc).expect("affinity spec validates")
}

fn pin_worker(
    engine: &Engine,
    pool: &PoolRecords,
    workers: &[Arc<dyn Worker>],
    clock: &DecisionClock,
    now: Instant,
    key: &str,
    place: u32,
) {
    let live = Live::at(engine, clock, now, None, None);
    let headers = [Header {
        name: 0,
        value: "1",
    }];
    let mut facts = RequestFacts {
        headers: &headers,
        session_key: Identity::plain(key),
        ..single()
    };
    let places = [place];
    let cx = Constraints {
        places: Some(&places),
        ..Constraints::default()
    };
    let decision = decide(engine, pool, workers, &live, &mut facts, &cx);
    let pick = decision.pick().expect("pin setup picks");
    let target = *pick.targets.first().expect("pin setup target");
    assert_eq!(target.position, place);
    let lease = Lease {
        session: facts.session(),
        session_verdict: pick.session_verdict,
        issued_micros: facts.now_micros,
        ..Lease::default()
    };
    engine.on_dispatched(&lease, &target, Side::Single, 0);
}

fn decide_keyed(
    engine: &Engine,
    pool: &PoolRecords,
    workers: &[Arc<dyn Worker>],
    clock: &DecisionClock,
    now: Instant,
    key: Option<&str>,
) -> u32 {
    let live = Live::at(engine, clock, now, None, None);
    let mut facts = RequestFacts {
        session_key: key.map_or(Identity::NONE, Identity::plain),
        ..single()
    };
    let cx = Constraints::default();
    picked(&decide(engine, pool, workers, &live, &mut facts, &cx)).0
}

#[test]
fn session_affinity_follows_pinned_worker_by_weight_and_clears_on_standing_rows() {
    let clock = DecisionClock::new();
    let now = Instant::now();
    let workers = fleet(2);

    let heavy = affinity_spec(3.0);
    let pool = PoolRecords::new(&workers, &heavy, &clock);
    pin_worker(heavy.engine(), &pool, &workers, &clock, now, "talk-1", 0);
    workers[0].increment_load();

    // Heavy session-affinity weight outweighs one in-flight request on worker 0.
    assert_eq!(
        decide_keyed(heavy.engine(), &pool, &workers, &clock, now, Some("talk-1")),
        0
    );
    // Reusing standing rows for another key clears worker 0's session_hit.
    assert_eq!(
        decide_keyed(heavy.engine(), &pool, &workers, &clock, now, Some("talk-2")),
        1
    );
    assert_eq!(
        decide_keyed(heavy.engine(), &pool, &workers, &clock, now, None),
        1
    );

    // Light session-affinity weight yields to idle worker 1.
    let light = affinity_spec(0.2);
    let pool_light = PoolRecords::new(&workers, &light, &clock);
    pin_worker(
        light.engine(),
        &pool_light,
        &workers,
        &clock,
        now,
        "talk-1",
        0,
    );
    assert_eq!(
        decide_keyed(
            light.engine(),
            &pool_light,
            &workers,
            &clock,
            now,
            Some("talk-1")
        ),
        1
    );
}

#[test]
fn session_hit_falls_over_to_failover_pin_when_preferred_is_unhealthy() {
    let clock = DecisionClock::new();
    let now = Instant::now();
    let workers = fleet(3);
    let spec = affinity_spec(3.0);
    let pool = PoolRecords::new(&workers, &spec, &clock);

    pin_worker(spec.engine(), &pool, &workers, &clock, now, "talk-1", 0);
    workers[0].set_status(WorkerStatus::NotReady);
    pin_worker(spec.engine(), &pool, &workers, &clock, now, "talk-1", 1);

    // Worker 0 is preferred and down; worker 1 is failover and loaded; worker 2 is idle.
    workers[1].increment_load();
    assert_eq!(
        decide_keyed(spec.engine(), &pool, &workers, &clock, now, Some("talk-1")),
        1
    );

    // Once worker 0 recovers, only the preferred pin scores a hit.
    workers[0].set_status(WorkerStatus::Ready);
    workers[0].increment_load();
    workers[0].increment_load();
    assert_eq!(
        decide_keyed(spec.engine(), &pool, &workers, &clock, now, Some("talk-1")),
        0
    );
}

#[test]
fn expired_session_pin_sets_no_session_hit() {
    let clock = DecisionClock::new();
    let now = Instant::now();
    let workers = fleet(2);
    let spec = affinity_spec(3.0);
    let pool = PoolRecords::new(&workers, &spec, &clock);

    pin_worker(spec.engine(), &pool, &workers, &clock, now, "talk-1", 0);
    workers[0].increment_load();
    assert_eq!(
        decide_keyed(spec.engine(), &pool, &workers, &clock, now, Some("talk-1")),
        0
    );

    let after_ttl = now + Duration::from_secs(25);
    assert_eq!(
        decide_keyed(
            spec.engine(),
            &pool,
            &workers,
            &clock,
            after_ttl,
            Some("talk-1")
        ),
        1
    );
}

#[test]
fn session_affinity_weighs_respill_at_inflight_cap() {
    let json = serde_json::json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "view": { "headers": ["x-session-id"] },
        "profiles": {
            "sticky_heavy": {
                "filter": ["healthy"],
                "score": [
                    { "session-affinity": { "weight": 3.0 } },
                    { "least-requests": { "weight": 1.0 } }
                ],
                "pick": "best"
            }
        },
        "sessions": {
            "capped": { "sticky_header": "x-session-id", "inflight_cap": 1 }
        },
        "bindings": [
            { "match": { "model": "*" }, "profile": "sticky_heavy", "sessions": "capped" }
        ]
    });
    let doc: PolicySpec = serde_json::from_value(json).expect("capped spec parses");
    let spec = AppliedSpec::validate(&doc).expect("capped spec validates");
    let clock = DecisionClock::new();
    let now = Instant::now();
    let workers = fleet(2);
    let pool = PoolRecords::new(&workers, &spec, &clock);

    let live = Live::at(spec.engine(), &clock, now, None, Some("talk-1"));
    let mut facts = RequestFacts {
        session_key: Identity::plain("talk-1"),
        session_counted: true,
        ..single()
    };
    let cx = Constraints::default();
    let first = decide(spec.engine(), &pool, &workers, &live, &mut facts, &cx);
    let pick = first.pick().expect("first pick");
    let target = *pick.targets.first().expect("first target");
    let lease = Lease {
        session: facts.session(),
        session_verdict: pick.session_verdict,
        issued_micros: facts.now_micros,
        ..Lease::default()
    };
    spec.engine()
        .on_dispatched(&lease, &target, Side::Single, 0);

    // Put the pinned worker at its inflight cap of 1 while the other stays idle.
    let pinned = target.position as usize;
    workers[pinned].increment_load();
    workers[pinned].increment_routing_key_load("talk-1");

    let second = decide(spec.engine(), &pool, &workers, &live, &mut facts, &cx);
    assert_eq!(picked(&second).0, target.position);
}

#[test]
fn reads_session_hit_is_false_without_session_affinity_or_host_stages() {
    assert!(!applied("round_robin").engine().reads_session_hit());
    assert!(!applied("least_load").engine().reads_session_hit());
    assert!(!applied("manual").engine().reads_session_hit());
    assert!(affinity_spec(1.0).engine().reads_session_hit());
}

#[test]
fn stalled_mask_fails_session_hit_over_to_second_pin() {
    let clock = DecisionClock::new();
    let now = Instant::now();
    let workers = fleet(3);
    let spec = affinity_spec(3.0);
    let pool = PoolRecords::new(&workers, &spec, &clock);

    pin_worker(spec.engine(), &pool, &workers, &clock, now, "talk-1", 0);
    workers[0].set_status(WorkerStatus::NotReady);
    pin_worker(spec.engine(), &pool, &workers, &clock, now, "talk-1", 1);
    workers[0].set_status(WorkerStatus::Ready);
    workers[1].increment_load();

    let live = Live::at(spec.engine(), &clock, now, None, None);
    let mut facts = RequestFacts {
        session_key: Identity::plain("talk-1"),
        ..single()
    };
    let stalled = [0];
    let cx = Constraints {
        stalled: &stalled,
        ..Constraints::default()
    };
    assert_eq!(
        picked(&decide(
            spec.engine(),
            &pool,
            &workers,
            &live,
            &mut facts,
            &cx
        ))
        .0,
        1
    );
}

#[test]
fn write_kept_marks_and_clears_session_hit_per_phase() {
    let clock = DecisionClock::new();
    let now = Instant::now();
    let workers = fleet(2);
    let spec = affinity_spec(3.0);
    let pool = PoolRecords::new(&workers, &spec, &clock);

    let now_micros = clock.micros(now);
    let prefill_facts = RequestFacts {
        phase: Phase::Prefill,
        session_key: Identity::plain("talk-1"),
        now_micros,
        ..single()
    };
    let decode_facts = RequestFacts {
        phase: Phase::Decode,
        ..prefill_facts
    };
    let rule = spec
        .engine()
        .binding_at(0)
        .expect("pin binding")
        .sessions
        .expect("sessions rule");
    let prefill_id = worker_id(workers[0].as_ref());
    let decode_id = worker_id(workers[1].as_ref());
    let _ = spec.engine().sessions().claim(
        prefill_facts.session(),
        [WorkerId(0); 2],
        prefill_id,
        now_micros,
        &rule,
    );
    let _ = spec.engine().sessions().claim(
        decode_facts.session(),
        [WorkerId(0); 2],
        decode_id,
        now_micros,
        &rule,
    );

    let live = Live::at(spec.engine(), &clock, now, None, None);
    let mut kept = KeptRows::default();
    let (rows, _) = pool.write_kept(&workers, &live, &mut kept);
    {
        let mut guard = SessionHitGuard::stamp(
            &pool,
            spec.engine(),
            &prefill_facts,
            Phase::Prefill,
            &[],
            rows,
        );
        assert_eq!(
            guard
                .rows_mut()
                .iter()
                .map(|r| r.session_hit)
                .collect::<Vec<_>>(),
            [true, false]
        );
    }
    assert_eq!(
        rows.iter().map(|r| r.session_hit).collect::<Vec<_>>(),
        [false, false]
    );

    let (rows, _) = pool.write_kept(&workers, &live, &mut kept);
    {
        let mut guard = SessionHitGuard::stamp(
            &pool,
            spec.engine(),
            &prefill_facts,
            Phase::Decode,
            &[],
            rows,
        );
        assert_eq!(
            guard
                .rows_mut()
                .iter()
                .map(|r| r.session_hit)
                .collect::<Vec<_>>(),
            [false, true]
        );
    }
    assert_eq!(
        rows.iter().map(|r| r.session_hit).collect::<Vec<_>>(),
        [false, false]
    );
}
