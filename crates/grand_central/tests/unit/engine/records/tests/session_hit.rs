//! Session hit stamped from the session table onto candidate records.

use std::time::{Duration, Instant};

use super::*;
use crate::{
    document::spec::{PolicySpec, Recovery, RulePlaced},
    engine::{
        sticky_sessions::SessionRule,
        view::{Header, Identity},
    },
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
fn write_kept_isolates_session_hit_per_phase_without_mutating_rows() {
    use crate::engine::framework::Scratch;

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
    // Load both workers unevenly per check: prefill prefers loaded 0, decode prefers loaded 1.
    workers[0].increment_load();
    workers[1].increment_load();
    let live = Live::at(spec.engine(), &clock, now, None, None);
    let mut kept = KeptRows::default();
    let mut scratch = Scratch::new();

    let (rows, pool_facts) = pool.write_kept(&workers, &live, &mut kept);
    rows[1].in_flight = 0;
    let prefill_pick = spec.engine().decide(
        &prefill_facts,
        &pool_facts,
        rows,
        &Constraints::default(),
        &mut scratch,
    );
    assert_eq!(picked(&prefill_pick).0, 0);
    assert_eq!(
        rows.iter().map(|r| r.session_hit).collect::<Vec<_>>(),
        [false, false]
    );

    let (rows, pool_facts) = pool.write_kept(&workers, &live, &mut kept);
    rows[0].in_flight = 0;
    rows[1].in_flight = 1;
    let decode_pick = spec.engine().decide(
        &decode_facts,
        &pool_facts,
        rows,
        &Constraints::default(),
        &mut scratch,
    );
    assert_eq!(picked(&decode_pick).0, 1);
    assert_eq!(
        rows.iter().map(|r| r.session_hit).collect::<Vec<_>>(),
        [false, false]
    );
}

#[test]
fn session_hit_skips_preferred_pin_outside_places() {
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
    let places = [1, 2];
    let cx = Constraints {
        places: Some(&places),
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
fn session_hit_skips_preferred_pin_in_tried_or_excluded() {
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
                "filter": ["healthy", "not-tried"],
                "score": [
                    { "session-affinity": { "weight": 3.0 } },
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
    let doc: PolicySpec = serde_json::from_value(json).expect("spec parses");
    let spec = AppliedSpec::validate(&doc).expect("spec validates");
    let clock = DecisionClock::new();
    let now = Instant::now();
    let workers = fleet(3);
    let pool = PoolRecords::new(&workers, &spec, &clock);

    pin_worker(spec.engine(), &pool, &workers, &clock, now, "talk-1", 0);
    workers[0].set_status(WorkerStatus::NotReady);
    pin_worker(spec.engine(), &pool, &workers, &clock, now, "talk-1", 1);
    workers[0].set_status(WorkerStatus::Ready);
    workers[1].increment_load();

    let live = Live::at(spec.engine(), &clock, now, None, None);
    let preferred = [worker_id(workers[0].as_ref())];

    let mut facts = RequestFacts {
        session_key: Identity::plain("talk-1"),
        tried: &preferred,
        ..single()
    };
    assert_eq!(
        picked(&decide(
            spec.engine(),
            &pool,
            &workers,
            &live,
            &mut facts,
            &Constraints::default()
        ))
        .0,
        1
    );

    let mut facts = RequestFacts {
        session_key: Identity::plain("talk-1"),
        ..single()
    };
    let cx = Constraints {
        excluded: &preferred,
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
fn drawn_session_hit_fails_over_when_preferred_pin_is_unhealthy_or_stalled() {
    use std::sync::atomic::{AtomicBool, Ordering};

    use crate::{
        engine::framework::{Scorer, TieBand},
        stages::StageRegistry,
    };

    #[derive(Debug)]
    struct RowHitScorer {
        target: WorkerId,
        saw_hit: Arc<AtomicBool>,
    }

    impl Lifecycle for RowHitScorer {}

    impl Scorer for RowHitScorer {
        fn name(&self) -> &'static str {
            "row-hit-test"
        }

        fn row_wise(&self) -> bool {
            true
        }

        fn score(
            &self,
            _facts: &RequestFacts<'_>,
            candidates: &[Candidate],
            kept: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            for (&i, slot) in kept.iter().zip(out.iter_mut()) {
                let c = &candidates[i as usize];
                if c.id == self.target && c.session_hit {
                    self.saw_hit.store(true, Ordering::Relaxed);
                }
                *slot = if c.session_hit { 1.0 } else { 0.0 };
            }
            TieBand(0.0)
        }
    }

    let workers = fleet(16);
    let failover = worker_id(workers[1].as_ref());
    let saw_hit = Arc::new(AtomicBool::new(false));
    let seen = Arc::clone(&saw_hit);
    let mut catalog = StageRegistry::builtin();
    catalog
        .scorer("row-hit-test", move || {
            Box::new(RowHitScorer {
                target: failover,
                saw_hit: Arc::clone(&seen),
            })
        })
        .expect("free scorer name");

    let json = serde_json::json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "view": {
            "headers": ["x-pin"],
            "routing_key": { "sources": [{ "header": "x-session-id" }] }
        },
        "profiles": {
            "pin": { "filter": ["healthy"], "pick": "passthrough" },
            "drawn": {
                "filter": ["healthy"],
                "score": ["row-hit-test"],
                "pick": "power-of-two"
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
                "profile": "drawn"
            }
        ]
    });
    let doc: PolicySpec = serde_json::from_value(json).expect("spec parses");
    let spec = AppliedSpec::validate_in(&doc, &catalog, &[]).expect("spec validates");
    let clock = DecisionClock::new();
    let now = Instant::now();
    let pool = PoolRecords::new(&workers, &spec, &clock);

    pin_worker(spec.engine(), &pool, &workers, &clock, now, "talk-1", 0);
    workers[0].set_status(WorkerStatus::NotReady);
    pin_worker(spec.engine(), &pool, &workers, &clock, now, "talk-1", 1);

    let live = Live::at(spec.engine(), &clock, now, None, None);
    let unsaid = pool.facts(&live, false);

    // Unpinned keys still take the lazy draw road; pinned non-stock keys defer to the full
    // write so session_hit resolves over the full surviving set without scanning duplicates.
    let unpinned = RequestFacts {
        seed: 1,
        session_key: Identity::plain("talk-unpinned"),
        ..single()
    };
    assert!(
        spec.engine()
            .drawn_or_again(&unpinned, &unsaid, pool.len())
            .is_some(),
        "unpinned key on row-wise scorer and power-of-two still takes the draw road"
    );

    // Preferred pin 0 is unhealthy: failover pin 1 must receive session_hit.
    for seed in 1..=256u64 {
        let mut facts = RequestFacts {
            seed: seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1,
            session_key: Identity::plain("talk-1"),
            ..single()
        };
        assert!(
            spec.engine()
                .drawn_or_again(&facts, &unsaid, pool.len())
                .is_none(),
            "pinned non-stock key defers draw to full write"
        );
        let _ = decide(
            spec.engine(),
            &pool,
            &workers,
            &live,
            &mut facts,
            &Constraints::default(),
        );
    }
    assert!(
        saw_hit.swap(false, Ordering::Relaxed),
        "drawn failover pin 1 must see session_hit when preferred pin 0 is unhealthy"
    );

    // Preferred pin 0 is healthy but stalled: drawn failover pin 1 must receive session_hit.
    workers[0].set_status(WorkerStatus::Ready);
    let stalled = [0];
    let cx = Constraints {
        stalled: &stalled,
        ..Constraints::default()
    };
    for seed in 1..=256u64 {
        let mut facts = RequestFacts {
            seed: seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1,
            session_key: Identity::plain("talk-1"),
            ..single()
        };
        let _ = decide(spec.engine(), &pool, &workers, &live, &mut facts, &cx);
    }
    assert!(
        saw_hit.swap(false, Ordering::Relaxed),
        "drawn failover pin 1 must see session_hit when preferred pin 0 is stalled"
    );

    // On the held() road (folded filters + draw-eligible profile + cx.places),
    // preferred pin 0 outside places must not steal the hit from failover pin 1.
    let places = [1, 2];
    let cx = Constraints {
        places: Some(&places),
        ..Constraints::default()
    };
    let mut facts = RequestFacts {
        seed: 7,
        session_key: Identity::plain("talk-1"),
        ..single()
    };
    let _ = decide(spec.engine(), &pool, &workers, &live, &mut facts, &cx);
    assert!(
        saw_hit.load(Ordering::Relaxed),
        "held() failover pin 1 must see session_hit when preferred pin 0 is outside places"
    );
}

#[test]
fn session_hit_keeps_preferred_pin_when_tried_without_not_tried_filter() {
    let clock = DecisionClock::new();
    let now = Instant::now();
    let workers = fleet(2);
    // `affinity_spec` uses `filter: ["healthy"]` (no `not-tried` filter).
    let spec = affinity_spec(3.0);
    let pool = PoolRecords::new(&workers, &spec, &clock);

    pin_worker(spec.engine(), &pool, &workers, &clock, now, "talk-1", 0);
    workers[0].set_status(WorkerStatus::NotReady);
    pin_worker(spec.engine(), &pool, &workers, &clock, now, "talk-1", 1);
    workers[0].set_status(WorkerStatus::Ready);
    workers[0].increment_load();

    let live = Live::at(spec.engine(), &clock, now, None, None);
    let tried = [worker_id(workers[0].as_ref())];
    let mut facts = RequestFacts {
        session_key: Identity::plain("talk-1"),
        tried: &tried,
        ..single()
    };
    assert_eq!(
        picked(&decide(
            spec.engine(),
            &pool,
            &workers,
            &live,
            &mut facts,
            &Constraints::default()
        ))
        .0,
        0,
        "without not-tried, both pins survive and preferred pin 0 keeps session_hit"
    );
}

#[test]
fn session_hit_keeps_preferred_pin_under_not_tried_soft_fallback() {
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
                "filter": ["healthy", "has-room", "not-tried"],
                "score": [
                    { "session-affinity": { "weight": 3.0 } },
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
    let doc: PolicySpec = serde_json::from_value(json).expect("spec parses");
    let spec = AppliedSpec::validate(&doc).expect("spec validates");
    let clock = DecisionClock::new();
    let now = Instant::now();
    let workers = fleet(3);
    let pool = PoolRecords::new(&workers, &spec, &clock);

    pin_worker(spec.engine(), &pool, &workers, &clock, now, "talk-1", 0);
    workers[0].set_status(WorkerStatus::NotReady);
    pin_worker(spec.engine(), &pool, &workers, &clock, now, "talk-1", 1);
    workers[0].set_status(WorkerStatus::Ready);

    // When has-room keeps [0, 2] (dropping 1) and both 0 and 2 are tried, not-tried falls
    // back softly and keeps [0, 2], so preferred pin 0 must receive session_hit and beat idle 2.
    let live = Live::at(spec.engine(), &clock, now, None, None);
    let mut rows = Vec::new();
    let (written, pool_facts) = pool.write(&workers, &live, &mut rows);
    written[0].in_flight = 1;
    written[1].has_room = false;
    let tried = [
        worker_id(workers[0].as_ref()),
        worker_id(workers[2].as_ref()),
    ];
    let facts = RequestFacts {
        session_key: Identity::plain("talk-1"),
        tried: &tried,
        ..single()
    };
    let mut scratch = Scratch::new();
    let decision = spec.engine().decide(
        &facts,
        &pool_facts,
        written,
        &Constraints::default(),
        &mut scratch,
    );
    assert_eq!(
        picked(&decision).0,
        0,
        "has-room drops untried pin 1 before not-tried runs, so soft-fallback keeps pin 0"
    );
}

#[test]
fn session_hit_fails_over_when_preferred_pin_is_overloaded_under_has_capacity() {
    #[derive(Debug)]
    struct Overloaded(WorkerId);

    impl WorkerVerdict for Overloaded {
        fn overloaded(&self, _role: Role, key: (WorkerId, u16)) -> Option<bool> {
            Some(key.0 == self.0)
        }
    }

    let json = serde_json::json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "view": {
            "headers": ["x-pin"],
            "routing_key": { "sources": [{ "header": "x-session-id" }] }
        },
        "profiles": {
            "pin": { "filter": ["healthy"], "pick": "passthrough" },
            "with_cap": {
                "filter": ["healthy", "has-capacity"],
                "score": [
                    { "session-affinity": { "weight": 3.0 } },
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
                "profile": "with_cap"
            }
        ]
    });
    let doc: PolicySpec = serde_json::from_value(json).expect("spec parses");
    let spec = AppliedSpec::validate(&doc).expect("spec validates");
    let clock = DecisionClock::new();
    let now = Instant::now();
    let workers = fleet(3);
    let pool = PoolRecords::new(&workers, &spec, &clock);

    pin_worker(spec.engine(), &pool, &workers, &clock, now, "talk-1", 0);
    workers[0].set_status(WorkerStatus::NotReady);
    pin_worker(spec.engine(), &pool, &workers, &clock, now, "talk-1", 1);
    workers[0].set_status(WorkerStatus::Ready);
    workers[1].increment_load();

    let verdict = Overloaded(worker_id(workers[0].as_ref()));
    let live =
        Live::at(spec.engine(), &clock, now, None, None).judged_by(Role::Single, Some(&verdict));
    let mut facts = RequestFacts {
        session_key: Identity::plain("talk-1"),
        ..single()
    };
    assert_eq!(
        picked(&decide(
            spec.engine(),
            &pool,
            &workers,
            &live,
            &mut facts,
            &Constraints::default()
        ))
        .0,
        1,
        "has-capacity drops overloaded pin 0, so failover pin 1 must get session_hit and beat idle 2"
    );

    // Without an overload filter (`filter: ["healthy"]`), overloaded pin 0 survives and keeps hit.
    let no_cap = affinity_spec(3.0);
    let pool_no_cap = PoolRecords::new(&workers, &no_cap, &clock);
    pin_worker(
        no_cap.engine(),
        &pool_no_cap,
        &workers,
        &clock,
        now,
        "talk-1",
        0,
    );
    workers[0].set_status(WorkerStatus::NotReady);
    pin_worker(
        no_cap.engine(),
        &pool_no_cap,
        &workers,
        &clock,
        now,
        "talk-1",
        1,
    );
    workers[0].set_status(WorkerStatus::Ready);
    workers[0].increment_load();
    workers[0].increment_load();
    let live_no_cap =
        Live::at(no_cap.engine(), &clock, now, None, None).judged_by(Role::Single, Some(&verdict));
    let mut facts = RequestFacts {
        session_key: Identity::plain("talk-1"),
        ..single()
    };
    assert_eq!(
        picked(&decide(
            no_cap.engine(),
            &pool_no_cap,
            &workers,
            &live_no_cap,
            &mut facts,
            &Constraints::default()
        ))
        .0,
        0,
        "without has-capacity/not-overloaded, overloaded preferred pin 0 survives and keeps hit"
    );
}

#[test]
fn session_hit_resolves_eligible_duplicate_id_occurrence_in_draw_and_whole_pass() {
    use std::sync::atomic::{AtomicBool, Ordering};

    use crate::{
        engine::framework::{Scorer, TieBand},
        stages::StageRegistry,
    };

    #[derive(Debug)]
    struct RowHitAt {
        place: u32,
        saw_hit: Arc<AtomicBool>,
    }

    impl Lifecycle for RowHitAt {}

    impl Scorer for RowHitAt {
        fn name(&self) -> &'static str {
            "row-hit-place"
        }

        fn row_wise(&self) -> bool {
            true
        }

        fn score(
            &self,
            _facts: &RequestFacts<'_>,
            candidates: &[Candidate],
            kept: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            for (&i, slot) in kept.iter().zip(out.iter_mut()) {
                let c = &candidates[i as usize];
                if c.position == self.place && c.session_hit {
                    self.saw_hit.store(true, Ordering::Relaxed);
                }
                *slot = if c.session_hit { 1.0 } else { 0.0 };
            }
            TieBand(0.0)
        }
    }

    // 16 workers with duplicate worker ID at places 0 and 1.
    let mut workers = fleet(16);
    workers[1] = ready_worker(&url(0), MODEL);
    assert_eq!(
        worker_id(workers[0].as_ref()),
        worker_id(workers[1].as_ref())
    );

    let saw_hit = Arc::new(AtomicBool::new(false));
    let seen = Arc::clone(&saw_hit);
    let mut catalog = StageRegistry::builtin();
    catalog
        .scorer("row-hit-place", move || {
            Box::new(RowHitAt {
                place: 1,
                saw_hit: Arc::clone(&seen),
            })
        })
        .expect("free scorer name");

    let json = serde_json::json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "view": {
            "headers": ["x-pin"],
            "routing_key": { "sources": [{ "header": "x-session-id" }] }
        },
        "profiles": {
            "pin": { "filter": ["healthy"], "pick": "passthrough" },
            "drawn": {
                "filter": ["healthy"],
                "score": ["row-hit-place"],
                "pick": "power-of-two-count-first"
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
                "profile": "drawn"
            }
        ]
    });
    let doc: PolicySpec = serde_json::from_value(json).expect("spec parses");
    let spec = AppliedSpec::validate_in(&doc, &catalog, &[]).expect("spec validates");
    let clock = DecisionClock::new();
    let now = Instant::now();
    let pool = PoolRecords::new(&workers, &spec, &clock);

    pin_worker(spec.engine(), &pool, &workers, &clock, now, "talk-1", 0);

    // Stall place 0: place 1 carries the same pinned worker ID and is eligible.
    let stalled = [0];
    let cx = Constraints {
        stalled: &stalled,
        ..Constraints::default()
    };
    let live = Live::at(spec.engine(), &clock, now, None, None);

    // Unconstrained road (pinned non-stock key defers lazy draw to full write).
    let unsaid = pool.facts(&live, false);
    let pinned_check = RequestFacts {
        seed: 1,
        session_key: Identity::plain("talk-1"),
        ..single()
    };
    assert!(
        spec.engine()
            .drawn_or_again(&pinned_check, &unsaid, pool.len())
            .is_none(),
        "pinned non-stock key defers draw to full write"
    );
    let mut picked_place_1 = false;
    for seed in 1..=64u64 {
        let mut facts = RequestFacts {
            seed,
            session_key: Identity::plain("talk-1"),
            ..single()
        };
        let decision = decide(spec.engine(), &pool, &workers, &live, &mut facts, &cx);
        if saw_hit.swap(false, Ordering::Relaxed) {
            assert_eq!(picked(&decision).0, 1);
            picked_place_1 = true;
            break;
        }
    }
    assert!(
        picked_place_1,
        "must mark eligible duplicate-ID occurrence at place 1 and pick it when drawn"
    );

    // Whole pass road (using cx.places to force whole pass over [0, 1, 2]).
    let places = [0, 1, 2];
    let whole_cx = Constraints {
        places: Some(&places),
        stalled: &stalled,
        ..Constraints::default()
    };
    let mut facts = RequestFacts {
        seed: 1,
        session_key: Identity::plain("talk-1"),
        ..single()
    };
    let _ = decide(spec.engine(), &pool, &workers, &live, &mut facts, &whole_cx);
    assert!(
        saw_hit.load(Ordering::Relaxed),
        "whole pass must also mark eligible duplicate-ID occurrence at place 1"
    );
}

#[test]
fn drawn_session_hit_reuses_sampled_pin_state_without_rereading() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use crate::{
        engine::framework::{Scorer, TieBand},
        stages::StageRegistry,
    };

    #[derive(Debug)]
    struct FlipPinAfterOther {
        pin_id: WorkerId,
        pin_worker: Arc<dyn Worker>,
        pin_reads: Arc<AtomicUsize>,
    }

    impl WorkerVerdict for FlipPinAfterOther {
        fn overloaded(&self, _role: Role, key: (WorkerId, u16)) -> Option<bool> {
            if key.0 == self.pin_id {
                self.pin_reads.fetch_add(1, Ordering::Relaxed);
            } else {
                // Flip pinned worker to NotReady after selection, before draw writes its row.
                self.pin_worker.set_status(WorkerStatus::NotReady);
            }
            Some(false)
        }
    }

    #[derive(Debug)]
    struct RecordPinHit {
        pin_id: WorkerId,
        saw_hit: Arc<AtomicBool>,
    }

    impl Lifecycle for RecordPinHit {}

    impl Scorer for RecordPinHit {
        fn name(&self) -> &'static str {
            "record-pin-hit"
        }

        fn row_wise(&self) -> bool {
            true
        }

        fn score(
            &self,
            _facts: &RequestFacts<'_>,
            candidates: &[Candidate],
            kept: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            for (&i, slot) in kept.iter().zip(out.iter_mut()) {
                let c = &candidates[i as usize];
                if c.id == self.pin_id && c.session_hit {
                    self.saw_hit.store(true, Ordering::Relaxed);
                }
                *slot = if c.session_hit { 1.0 } else { 0.0 };
            }
            TieBand(0.0)
        }
    }

    // Include one unpublished worker so pool.states is empty and Singly reads worker objects.
    let mut workers = fleet(16);
    let unpublished = <BasicWorkerBuilder>::new(url(15))
        .health_config(no_health_check())
        .build();
    workers[15] = Arc::new(unpublished);
    let pin_id = worker_id(workers[0].as_ref());

    let saw_hit = Arc::new(AtomicBool::new(false));
    let seen = Arc::clone(&saw_hit);
    let mut catalog = StageRegistry::builtin();
    catalog
        .scorer("record-pin-hit", move || {
            Box::new(RecordPinHit {
                pin_id,
                saw_hit: Arc::clone(&seen),
            })
        })
        .expect("free scorer name");

    let json = serde_json::json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "view": {
            "headers": ["x-pin"],
            "routing_key": { "sources": [{ "header": "x-session-id" }] }
        },
        "profiles": {
            "pin": { "filter": ["healthy"], "pick": "passthrough" },
            "drawn": {
                "filter": ["healthy"],
                "score": ["record-pin-hit"],
                "pick": "power-of-two"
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
                "profile": "drawn"
            }
        ]
    });
    let doc: PolicySpec = serde_json::from_value(json).expect("spec parses");
    let spec = AppliedSpec::validate_in(&doc, &catalog, &[]).expect("spec validates");
    let clock = DecisionClock::new();
    let now = Instant::now();
    let pool = PoolRecords::new(&workers, &spec, &clock);

    pin_worker(spec.engine(), &pool, &workers, &clock, now, "talk-1", 0);

    // Run across seeds until a draw visits another worker first and pin 0 second.
    let mut saw_consistent = false;
    for seed in 1..=256u64 {
        workers[0].set_status(WorkerStatus::Ready);
        let pin_reads = Arc::new(AtomicUsize::new(0));
        let verdict = FlipPinAfterOther {
            pin_id,
            pin_worker: Arc::clone(&workers[0]),
            pin_reads: Arc::clone(&pin_reads),
        };
        let live = Live::at(spec.engine(), &clock, now, None, None)
            .judged_by(Role::Single, Some(&verdict));
        let mut facts = RequestFacts {
            seed: seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1,
            session_key: Identity::plain("talk-1"),
            ..single()
        };
        let _ = decide(
            spec.engine(),
            &pool,
            &workers,
            &live,
            &mut facts,
            &Constraints::default(),
        );
        // Pin 0 was flipped by another worker during the draw, so if the draw reused its sampled
        // row it stayed healthy with session_hit=true and was read only once.
        if workers[0].status() == WorkerStatus::NotReady {
            assert_eq!(
                pin_reads.load(Ordering::Relaxed),
                1,
                "pinned worker must be sampled once per drawn decision"
            );
            if saw_hit.swap(false, Ordering::Relaxed) {
                saw_consistent = true;
                break;
            }
        }
    }
    assert!(
        saw_consistent,
        "drawn pin 0 must reuse its sampled ready state instead of rereading NotReady"
    );
}

#[test]
fn session_hit_fails_over_under_configured_has_room_rule() {
    let json = serde_json::json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "view": {
            "headers": ["x-pin"],
            "routing_key": { "sources": [{ "header": "x-session-id" }] }
        },
        "profiles": {
            "pin": { "filter": ["healthy"], "pick": "passthrough" },
            "room_rule": {
                "filter": [
                    "healthy",
                    { "has-room": { "used": { "candidate.in_flight": 1 }, "capacity_per_worker": 1 } }
                ],
                "score": [
                    { "session-affinity": { "weight": 3.0 } },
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
                "profile": "room_rule"
            }
        ]
    });
    let doc: PolicySpec = serde_json::from_value(json).expect("room rule spec parses");
    let spec = AppliedSpec::validate(&doc).expect("room rule spec validates");
    let clock = DecisionClock::new();
    let now = Instant::now();
    let workers = fleet(3);
    let pool = PoolRecords::new(&workers, &spec, &clock);

    // Pins [0, 1] via preferred 0 then failover 1 (default recovery is Original).
    pin_worker(spec.engine(), &pool, &workers, &clock, now, "talk-1", 0);
    pin_worker(spec.engine(), &pool, &workers, &clock, now, "talk-1", 1);
    let key = RequestFacts {
        session_key: Identity::plain("talk-1"),
        ..single()
    }
    .session();
    assert_eq!(
        spec.engine().sessions().pins(key),
        Some([
            worker_id(workers[0].as_ref()),
            worker_id(workers[1].as_ref())
        ])
    );

    // Worker 0 exceeds capacity_per_worker (2 > 1); worker 1 is at 1; worker 2 is idle.
    workers[0].increment_load();
    workers[0].increment_load();
    workers[1].increment_load();
    let live = Live::at(spec.engine(), &clock, now, None, None);
    let mut facts = RequestFacts {
        session_key: Identity::plain("talk-1"),
        ..single()
    };
    let decision = decide(
        spec.engine(),
        &pool,
        &workers,
        &live,
        &mut facts,
        &Constraints::default(),
    );
    assert_eq!(
        picked(&decision).0,
        1,
        "configured has-room drops pin 0 (2 > 1), so failover pin 1 must take session_hit and beat idle 2"
    );

    // Soft fallback: all three workers exceed capacity_per_worker (2 > 1), so preferred pin 0 survives.
    workers[1].increment_load();
    workers[2].increment_load();
    workers[2].increment_load();
    let fallback = decide(
        spec.engine(),
        &pool,
        &workers,
        &live,
        &mut facts,
        &Constraints::default(),
    );
    assert_eq!(
        picked(&fallback).0,
        0,
        "when configured has-room falls back softly, preferred pin 0 survives and keeps session_hit"
    );
}

#[test]
fn standalone_prefill_and_decode_use_single_binding_filters() {
    let json = serde_json::json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "view": {
            "routing_key": { "sources": [{ "header": "x-session-id" }] }
        },
        "profiles": {
            "retry_affinity": {
                "filter": ["healthy", "not-tried"],
                "score": [
                    { "session-affinity": { "weight": 3.0 } },
                    { "least-requests": { "weight": 1.0 } }
                ],
                "pick": "best"
            }
        },
        "bindings": [
            {
                "match": { "model": "*" },
                "plan": "single",
                "profile": "retry_affinity"
            }
        ]
    });
    let doc: PolicySpec = serde_json::from_value(json).expect("single plan spec parses");
    let spec = AppliedSpec::validate(&doc).expect("single plan spec validates");
    let clock = DecisionClock::new();
    let now = Instant::now();
    let workers = fleet(3);
    let pool = PoolRecords::new(&workers, &spec, &clock);
    workers[1].increment_load();

    let rule = SessionRule {
        assignment: Assignment::Delegate,
        inflight_cap: 0,
        ttl_micros: None,
        sweep_micros: 0,
        recovery: Recovery::Latest,
        rule_placed: RulePlaced::Told,
        sides: Default::default(),
    };
    let table = spec.engine().sessions();

    for phase in [Phase::Prefill, Phase::Decode] {
        let base = RequestFacts {
            phase,
            session_key: Identity::plain("talk-1"),
            ..single()
        };
        let key = base.session();
        let _ = table.claim(
            key,
            [WorkerId(0); 2],
            worker_id(workers[1].as_ref()),
            0,
            &rule,
        );
        table.dispatched(
            key,
            SessionVerdict::Claimed(worker_id(workers[1].as_ref())),
            worker_id(workers[1].as_ref()),
            0,
        );
        table.respilled(key, worker_id(workers[0].as_ref()), 0);
        assert_eq!(
            table.pins(key),
            Some([
                worker_id(workers[0].as_ref()),
                worker_id(workers[1].as_ref())
            ])
        );

        let tried = [worker_id(workers[0].as_ref())];
        let mut facts = RequestFacts {
            tried: &tried,
            ..base
        };
        let live = Live::at(spec.engine(), &clock, now, None, None);
        let decision = decide(
            spec.engine(),
            &pool,
            &workers,
            &live,
            &mut facts,
            &Constraints::default(),
        );
        assert_eq!(
            picked(&decision).0,
            1,
            "standalone {phase:?} under Plan::Single must apply not-tried so failover pin 1 beats idle 2"
        );
    }
}

#[test]
fn shadow_resolves_session_hit_against_its_own_filters() {
    use crate::engine::{explain::shadow::Shadow, records::with_shadow};

    let json = serde_json::json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "view": {
            "headers": ["x-pin"],
            "routing_key": { "sources": [{ "header": "x-session-id" }] }
        },
        "profiles": {
            "pin": { "filter": ["healthy"], "pick": "passthrough" },
            "live": {
                "filter": ["healthy"],
                "score": [
                    { "session-affinity": { "weight": 3.0 } },
                    { "least-requests": { "weight": 1.0 } }
                ],
                "pick": "best"
            },
            "shadow": {
                "filter": ["healthy", "not-tried"],
                "score": [
                    { "session-affinity": { "weight": 3.0 } },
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
                "profile": "live",
                "shadow": "shadow"
            }
        ]
    });
    let doc: PolicySpec = serde_json::from_value(json).expect("shadow spec parses");
    let spec = AppliedSpec::validate(&doc).expect("shadow spec validates");
    let clock = DecisionClock::new();
    let now = Instant::now();
    let workers = fleet(3);
    let pool = PoolRecords::new(&workers, &spec, &clock);

    pin_worker(spec.engine(), &pool, &workers, &clock, now, "talk-1", 0);
    pin_worker(spec.engine(), &pool, &workers, &clock, now, "talk-1", 1);
    let key = RequestFacts {
        session_key: Identity::plain("talk-1"),
        ..single()
    }
    .session();
    assert_eq!(
        spec.engine().sessions().pins(key),
        Some([
            worker_id(workers[0].as_ref()),
            worker_id(workers[1].as_ref())
        ])
    );

    // Worker 1 is loaded, worker 2 is idle; pin 0 is tried.
    workers[1].increment_load();
    let tried = [worker_id(workers[0].as_ref())];
    let live = Live::at(spec.engine(), &clock, now, None, None);
    let mut facts = RequestFacts {
        session_key: Identity::plain("talk-1"),
        tried: &tried,
        ..single()
    };
    let lends = |_: u16| None;
    let (decision, shadow) = with_shadow::decide_by_request(
        spec.engine(),
        &pool,
        &workers,
        &live,
        &mut facts,
        &Constraints::default(),
        &lends,
    );
    assert_eq!(
        picked(&decision).0,
        0,
        "live profile has no not-tried filter so preferred pin 0 wins"
    );
    let Shadow::Said(said) = shadow else {
        panic!("expected shadow outcome, got {shadow:?}");
    };
    assert_eq!(
        said.first,
        Some(worker_id(workers[1].as_ref())),
        "shadow profile has not-tried so failover pin 1 must get session_hit and beat idle 2"
    );
}

#[test]
fn duplicate_id_pool_reads_each_worker_at_most_once() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use crate::{
        engine::framework::{Scorer, TieBand},
        stages::StageRegistry,
    };

    #[derive(Debug)]
    struct CountReads {
        counts: Arc<Vec<AtomicUsize>>,
        ids: Vec<WorkerId>,
    }

    impl WorkerVerdict for CountReads {
        fn overloaded(&self, _role: Role, key: (WorkerId, u16)) -> Option<bool> {
            // Count every time a worker object is sampled; duplicate IDs share key.0, so count
            // total reads on the pinned ID.
            if let Some(pos) = self.ids.iter().position(|&id| id == key.0) {
                self.counts[pos].fetch_add(1, Ordering::Relaxed);
            }
            Some(false)
        }
    }

    #[derive(Debug)]
    struct HitScorer;

    impl Lifecycle for HitScorer {}

    impl Scorer for HitScorer {
        fn name(&self) -> &'static str {
            "hit-scorer"
        }

        fn row_wise(&self) -> bool {
            true
        }

        fn score(
            &self,
            _facts: &RequestFacts<'_>,
            candidates: &[Candidate],
            kept: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            for (&i, slot) in kept.iter().zip(out.iter_mut()) {
                *slot = if candidates[i as usize].session_hit {
                    1.0
                } else {
                    0.0
                };
            }
            TieBand(0.0)
        }
    }

    // 32 workers: positions 0..16 share one duplicate ID (all stalled), 16 is failover pin,
    // 17..31 are other workers, and 31 is unpublished so Singly reads worker objects.
    let mut workers: Vec<Arc<dyn Worker>> = Vec::with_capacity(32);
    let dup = <BasicWorkerBuilder>::new(url(0))
        .health_config(no_health_check())
        .build();
    let dup: Arc<dyn Worker> = Arc::new(dup);
    dup.set_status(WorkerStatus::Ready);
    for _ in 0..16 {
        workers.push(Arc::clone(&dup));
    }
    for i in 16..31 {
        let w = <BasicWorkerBuilder>::new(url(i))
            .health_config(no_health_check())
            .build();
        w.set_status(WorkerStatus::Ready);
        workers.push(Arc::new(w));
    }
    let unpublished = <BasicWorkerBuilder>::new(url(31))
        .health_config(no_health_check())
        .build();
    workers.push(Arc::new(unpublished));

    let mut catalog = StageRegistry::builtin();
    catalog
        .scorer("hit-scorer", || Box::new(HitScorer))
        .expect("free scorer name");
    let json = serde_json::json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "view": {
            "routing_key": { "sources": [{ "header": "x-session-id" }] }
        },
        "profiles": {
            "pin": { "filter": ["healthy"], "pick": "passthrough" },
            "drawn": {
                "filter": ["healthy"],
                "score": ["hit-scorer"],
                "pick": "power-of-two-count-first"
            }
        },
        "bindings": [
            { "match": { "model": "other" }, "profile": "pin" },
            { "match": { "model": "*" }, "profile": "drawn" }
        ]
    });
    let doc: PolicySpec = serde_json::from_value(json).expect("spec parses");
    let spec = AppliedSpec::validate_in(&doc, &catalog, &[]).expect("spec validates");
    let clock = DecisionClock::new();
    let now = Instant::now();
    let pool = PoolRecords::new(&workers, &spec, &clock);

    let rule = SessionRule {
        assignment: Assignment::Delegate,
        inflight_cap: 0,
        ttl_micros: None,
        sweep_micros: 0,
        recovery: Recovery::Latest,
        rule_placed: RulePlaced::Told,
        sides: Default::default(),
    };
    let key = RequestFacts {
        session_key: Identity::plain("talk-1"),
        ..single()
    }
    .session();
    let _ = spec.engine().sessions().claim(
        key,
        [WorkerId(0); 2],
        worker_id(workers[16].as_ref()),
        0,
        &rule,
    );
    spec.engine().sessions().dispatched(
        key,
        SessionVerdict::Claimed(worker_id(workers[16].as_ref())),
        worker_id(workers[16].as_ref()),
        0,
    );
    spec.engine()
        .sessions()
        .respilled(key, worker_id(workers[0].as_ref()), 0);
    assert_eq!(
        spec.engine().sessions().pins(key),
        Some([
            worker_id(workers[0].as_ref()),
            worker_id(workers[16].as_ref())
        ])
    );

    let stalled: Vec<u32> = (0..16).collect();
    let cx = Constraints {
        stalled: &stalled,
        ..Constraints::default()
    };
    // Find a seed that hits stalled duplicates in a draw; before the fix, drawn_session_hit
    // reads all 16 duplicates upfront (caching only 2) and then decide_drawn rereads drawn
    // duplicates, exceeding 16 reads on the duplicate ID.
    // Count reads per position (verdict sees key.0; also check total reads <= 16, and no pre-draw scan).
    let mut saw_extra_read = false;
    let mut max_dup_reads = 0usize;
    for seed in 1..=64u64 {
        let counts = Arc::new(vec![AtomicUsize::new(0)]);
        let verdict = CountReads {
            counts: Arc::clone(&counts),
            ids: vec![worker_id(workers[0].as_ref())],
        };
        let live = Live::at(spec.engine(), &clock, now, None, None)
            .judged_by(Role::Single, Some(&verdict));
        let mut facts = RequestFacts {
            seed: seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1,
            session_key: Identity::plain("talk-1"),
            ..single()
        };
        let _ = decide(spec.engine(), &pool, &workers, &live, &mut facts, &cx);
        let reads = counts[0].load(Ordering::Relaxed);
        max_dup_reads = max_dup_reads.max(reads);
        if reads > 16 {
            saw_extra_read = true;
        }
    }
    assert!(
        !saw_extra_read && max_dup_reads > 0 && max_dup_reads <= 16,
        "duplicate pin ID must be read once per row at most (got {max_dup_reads} reads for 16 rows)"
    );
}

#[test]
fn direct_engine_decide_and_custom_filter_resolve_session_hit() {
    use crate::{
        engine::{
            framework::{Filter, Scratch},
            view::PoolFacts,
        },
        stages::StageRegistry,
    };

    #[derive(Debug)]
    struct DropId(WorkerId);

    impl Filter for DropId {
        fn name(&self) -> &'static str {
            "drop-id"
        }

        fn keep(&self, _facts: &RequestFacts<'_>, c: &Candidate, _cx: &Constraints<'_>) -> bool {
            c.id != self.0
        }
    }

    let mut catalog = StageRegistry::builtin();
    catalog
        .filter("drop-id", || Box::new(DropId(WorkerId(10))))
        .expect("free filter name");
    let json = serde_json::json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "view": {
            "routing_key": { "sources": [{ "header": "x-session-id" }] }
        },
        "profiles": {
            "custom": {
                "filter": ["healthy", "drop-id"],
                "score": [
                    { "session-affinity": { "weight": 3.0 } },
                    { "least-requests": { "weight": 1.0 } }
                ],
                "pick": "best"
            }
        },
        "bindings": [
            { "match": { "model": "*" }, "profile": "custom" }
        ]
    });
    let doc: PolicySpec = serde_json::from_value(json).expect("custom filter spec parses");
    let spec = AppliedSpec::validate_in(&doc, &catalog, &[]).expect("custom filter spec validates");

    let rule = SessionRule {
        assignment: Assignment::Delegate,
        inflight_cap: 0,
        ttl_micros: None,
        sweep_micros: 0,
        recovery: Recovery::Latest,
        rule_placed: RulePlaced::Told,
        sides: Default::default(),
    };
    let facts = RequestFacts {
        session_key: Identity::plain("talk-1"),
        ..single()
    };
    let key = facts.session();
    let _ = spec
        .engine()
        .sessions()
        .claim(key, [WorkerId(0); 2], WorkerId(20), 0, &rule);
    spec.engine().sessions().dispatched(
        key,
        SessionVerdict::Claimed(WorkerId(20)),
        WorkerId(20),
        0,
    );
    spec.engine().sessions().respilled(key, WorkerId(10), 0);
    assert_eq!(
        spec.engine().sessions().pins(key),
        Some([WorkerId(10), WorkerId(20)])
    );

    let mut candidates = [
        Candidate::ready(0, WorkerId(10), Role::Single),
        Candidate::ready(1, WorkerId(20), Role::Single),
        Candidate::ready(2, WorkerId(30), Role::Single),
    ];
    candidates[1].in_flight = 1;
    let pool_facts = PoolFacts {
        pool_size: 3,
        ..PoolFacts::default()
    };
    let mut scratch = Scratch::new();
    let decision = spec.engine().decide(
        &facts,
        &pool_facts,
        &candidates,
        &Constraints::default(),
        &mut scratch,
    );
    assert_eq!(
        picked(&decision).0,
        1,
        "direct Engine::decide with custom filter dropping pin 10 must fail over session_hit to pin 20"
    );
}

#[test]
fn scoped_stage_open_receives_surviving_session_hit_under_has_room_rule() {
    use std::sync::Mutex;

    use crate::{
        engine::framework::{DecisionScope, Scorer, TieBand},
        stages::StageRegistry,
    };

    #[derive(Debug)]
    struct SeenScope {
        hits: Arc<Mutex<Vec<bool>>>,
    }

    impl DecisionScope for SeenScope {
        fn open(&self, _facts: &RequestFacts<'_>, candidates: &[Candidate], _pool: &PoolFacts<'_>) {
            let mut hits = self.hits.lock().expect("lock");
            *hits = candidates.iter().map(|c| c.session_hit).collect();
        }

        fn close(&self) {}
    }

    #[derive(Debug)]
    struct ScopedScorer {
        scope: SeenScope,
    }

    impl Lifecycle for ScopedScorer {}

    impl Scorer for ScopedScorer {
        fn name(&self) -> &'static str {
            "scoped-hit"
        }

        fn scope(&self) -> Option<&dyn DecisionScope> {
            Some(&self.scope)
        }

        fn score(
            &self,
            _facts: &RequestFacts<'_>,
            _candidates: &[Candidate],
            kept: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            let hits = self.scope.hits.lock().expect("lock");
            for (&i, slot) in kept.iter().zip(out.iter_mut()) {
                *slot = if hits[i as usize] { 1.0 } else { 0.0 };
            }
            TieBand::NORMALIZED
        }
    }

    let seen = Arc::new(Mutex::new(Vec::new()));
    let seen_copy = Arc::clone(&seen);
    let mut catalog = StageRegistry::builtin();
    catalog
        .scorer("scoped-hit", move || {
            Box::new(ScopedScorer {
                scope: SeenScope {
                    hits: Arc::clone(&seen_copy),
                },
            })
        })
        .expect("free scorer name");
    let json = serde_json::json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "view": {
            "routing_key": { "sources": [{ "header": "x-session-id" }] }
        },
        "profiles": {
            "scoped": {
                "filter": [
                    "healthy",
                    { "has-room": { "used": { "candidate.in_flight": 1 }, "capacity_per_worker": 1 } }
                ],
                "score": [
                    { "scoped-hit": { "weight": 3.0 } },
                    { "least-requests": { "weight": 1.0 } }
                ],
                "pick": "best"
            }
        },
        "bindings": [
            { "match": { "model": "*" }, "profile": "scoped" }
        ]
    });
    let doc: PolicySpec = serde_json::from_value(json).expect("scoped spec parses");
    let spec = AppliedSpec::validate_in(&doc, &catalog, &[]).expect("scoped spec validates");
    let clock = DecisionClock::new();
    let now = Instant::now();
    let workers = fleet(3);
    let pool = PoolRecords::new(&workers, &spec, &clock);

    let rule = SessionRule {
        assignment: Assignment::Delegate,
        inflight_cap: 0,
        ttl_micros: None,
        sweep_micros: 0,
        recovery: Recovery::Latest,
        rule_placed: RulePlaced::Told,
        sides: Default::default(),
    };
    let key = RequestFacts {
        session_key: Identity::plain("talk-1"),
        ..single()
    }
    .session();
    let _ = spec.engine().sessions().claim(
        key,
        [WorkerId(0); 2],
        worker_id(workers[1].as_ref()),
        0,
        &rule,
    );
    spec.engine().sessions().dispatched(
        key,
        SessionVerdict::Claimed(worker_id(workers[1].as_ref())),
        worker_id(workers[1].as_ref()),
        0,
    );
    spec.engine()
        .sessions()
        .respilled(key, worker_id(workers[0].as_ref()), 0);

    // Worker 0 exceeds capacity_per_worker (2 > 1); worker 1 is at 1; worker 2 is idle.
    workers[0].increment_load();
    workers[0].increment_load();
    workers[1].increment_load();
    let live = Live::at(spec.engine(), &clock, now, None, None);
    let mut facts = RequestFacts {
        session_key: Identity::plain("talk-1"),
        ..single()
    };
    let decision = decide(
        spec.engine(),
        &pool,
        &workers,
        &live,
        &mut facts,
        &Constraints::default(),
    );
    assert_eq!(*seen.lock().expect("lock"), vec![false, true, false]);
    assert_eq!(picked(&decision).0, 1);
}

#[test]
fn session_hit_resolves_under_ranked_pass_with_warmup_slice() {
    use crate::engine::{framework::Scratch, view::PoolFacts};

    let json = serde_json::json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "view": {
            "routing_key": { "sources": [{ "header": "x-session-id" }] }
        },
        "profiles": {
            "ranked": {
                "filter": ["healthy"],
                "score": [
                    { "warmup-slice": { "weight": 20.0 } },
                    { "session-affinity": { "weight": 3.0 } },
                    { "least-requests": { "weight": 1.0 } }
                ],
                "pick": "best"
            }
        },
        "bindings": [
            { "match": { "model": "*" }, "profile": "ranked" }
        ]
    });
    let doc: PolicySpec = serde_json::from_value(json).expect("ranked spec parses");
    let spec = AppliedSpec::validate(&doc).expect("ranked spec validates");
    let rule = SessionRule {
        assignment: Assignment::Delegate,
        inflight_cap: 0,
        ttl_micros: None,
        sweep_micros: 0,
        recovery: Recovery::Latest,
        rule_placed: RulePlaced::Told,
        sides: Default::default(),
    };
    let facts = RequestFacts {
        session_key: Identity::plain("talk-1"),
        ..single()
    };
    let _ =
        spec.engine()
            .sessions()
            .claim(facts.session(), [WorkerId(0); 2], WorkerId(105), 0, &rule);
    let mut candidates: Vec<Candidate> = (0u32..20)
        .map(|i| Candidate::ready(i, WorkerId(100 + u64::from(i)), Role::Single))
        .collect();
    candidates[5].in_flight = 1;
    let pool_facts = PoolFacts {
        pool_size: 20,
        reported: true,
        ..PoolFacts::default()
    };
    let mut scratch = Scratch::new();
    let decision = spec.engine().decide(
        &facts,
        &pool_facts,
        &candidates,
        &Constraints::default(),
        &mut scratch,
    );
    assert_eq!(picked(&decision).0, 5);
}
