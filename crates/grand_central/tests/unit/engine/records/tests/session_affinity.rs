//! Session-affinity scoring against the session table's pins.

use std::time::{Duration, Instant};

use super::*;
use crate::{
    document::spec::{PolicySpec, Recovery, RulePlaced},
    engine::{
        framework::{Filter, Scratch},
        sticky_sessions::SessionRule,
        view::{Header, Identity, PoolFacts},
    },
    stages::{Lifecycle, StageRegistry},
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

fn seed_two_pins(
    engine: &Engine,
    phase: Phase,
    key: &str,
    preferred: WorkerId,
    failover: WorkerId,
    now_micros: u64,
) {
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
        phase,
        session_key: Identity::plain(key),
        ..single()
    };
    let session = facts.session();
    let table = engine.sessions();
    if failover == WorkerId(0) {
        let _ = table.claim(session, [WorkerId(0); 2], preferred, now_micros, &rule);
        table.dispatched(
            session,
            SessionVerdict::Claimed(preferred),
            preferred,
            now_micros,
        );
    } else {
        let _ = table.claim(session, [WorkerId(0); 2], failover, now_micros, &rule);
        table.dispatched(
            session,
            SessionVerdict::Claimed(failover),
            failover,
            now_micros,
        );
        table.respilled(session, preferred, now_micros);
    }
    assert_eq!(table.pins_at(session, now_micros), [preferred, failover]);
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
fn session_affinity_follows_pinned_worker_by_weight() {
    let clock = DecisionClock::new();
    let now = Instant::now();
    let workers = fleet(2);

    let heavy = affinity_spec(3.0);
    let pool = PoolRecords::new(&workers, &heavy, &clock);
    pin_worker(heavy.engine(), &pool, &workers, &clock, now, "talk-1", 0);
    workers[0].increment_load();

    assert_eq!(
        decide_keyed(heavy.engine(), &pool, &workers, &clock, now, Some("talk-1")),
        0
    );
    assert_eq!(
        decide_keyed(heavy.engine(), &pool, &workers, &clock, now, Some("talk-2")),
        1
    );
    assert_eq!(
        decide_keyed(heavy.engine(), &pool, &workers, &clock, now, None),
        1
    );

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
fn session_affinity_fails_over_when_preferred_is_filtered_and_prefers_primary_when_both_survive() {
    let clock = DecisionClock::new();
    let now = Instant::now();
    let workers = fleet(3);
    let json = serde_json::json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "view": {
            "routing_key": { "sources": [{ "header": "x-session-id" }] }
        },
        "profiles": {
            "weighted": {
                "filter": ["healthy", "not-tried"],
                "score": [
                    { "session-affinity": { "weight": 3.0 } },
                    { "least-requests": { "weight": 1.0 } }
                ],
                "pick": "best"
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "weighted" }]
    });
    let doc: PolicySpec = serde_json::from_value(json).expect("spec parses");
    let spec = AppliedSpec::validate(&doc).expect("spec validates");
    let pool = PoolRecords::new(&workers, &spec, &clock);
    let engine = spec.engine();
    seed_two_pins(
        engine,
        Phase::Single,
        "talk-1",
        worker_id(workers[0].as_ref()),
        worker_id(workers[1].as_ref()),
        clock.micros(now),
    );
    // Worker 0 (preferred) is heavier than worker 1 (failover), which is heavier than idle worker 2.
    workers[0].increment_load();
    workers[0].increment_load();
    workers[1].increment_load();

    // Both pins survive: preferred worker 0 beats failover worker 1 and idle worker 2.
    assert_eq!(
        decide_keyed(engine, &pool, &workers, &clock, now, Some("talk-1")),
        0
    );

    // Preferred worker 0 unhealthy: failover worker 1 beats idle worker 2.
    workers[0].set_status(WorkerStatus::NotReady);
    assert_eq!(
        decide_keyed(engine, &pool, &workers, &clock, now, Some("talk-1")),
        1
    );
    workers[0].set_status(WorkerStatus::Ready);

    // Preferred worker 0 stalled via mask: failover worker 1 beats idle worker 2.
    let live = Live::at(engine, &clock, now, None, None);
    let mut facts = RequestFacts {
        session_key: Identity::plain("talk-1"),
        ..single()
    };
    let cx = Constraints {
        stalled: &[0],
        ..Constraints::default()
    };
    assert_eq!(
        picked(&decide(engine, &pool, &workers, &live, &mut facts, &cx)).0,
        1
    );

    // Preferred worker 0 outside cx.places: failover worker 1 beats idle worker 2.
    let cx = Constraints {
        places: Some(&[1, 2]),
        ..Constraints::default()
    };
    assert_eq!(
        picked(&decide(engine, &pool, &workers, &live, &mut facts, &cx)).0,
        1
    );

    // Preferred worker 0 in facts.tried under not-tried: failover worker 1 beats idle worker 2.
    let tried = [worker_id(workers[0].as_ref())];
    let mut tried_facts = RequestFacts {
        tried: &tried,
        ..facts
    };
    assert_eq!(
        picked(&decide(
            engine,
            &pool,
            &workers,
            &live,
            &mut tried_facts,
            &Constraints::default()
        ))
        .0,
        1
    );

    // Preferred worker 0 in cx.excluded: failover worker 1 beats idle worker 2.
    let excluded = [worker_id(workers[0].as_ref())];
    let cx = Constraints {
        excluded: &excluded,
        ..Constraints::default()
    };
    assert_eq!(
        picked(&decide(engine, &pool, &workers, &live, &mut facts, &cx)).0,
        1
    );

    // Soft fallback when all workers are tried: preferred worker 0 survives and wins.
    let all_tried = [
        worker_id(workers[0].as_ref()),
        worker_id(workers[1].as_ref()),
        worker_id(workers[2].as_ref()),
    ];
    let mut all_tried_facts = RequestFacts {
        tried: &all_tried,
        ..facts
    };
    assert_eq!(
        picked(&decide(
            engine,
            &pool,
            &workers,
            &live,
            &mut all_tried_facts,
            &Constraints::default()
        ))
        .0,
        0
    );
}

#[test]
fn expired_session_pin_scores_zero() {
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
    let expired = now + Duration::from_secs(30);
    assert_eq!(
        decide_keyed(
            spec.engine(),
            &pool,
            &workers,
            &clock,
            expired,
            Some("talk-1")
        ),
        1
    );
}

#[test]
fn session_affinity_weighs_respill_at_inflight_cap() {
    let make = |weight: f32| {
        let json = serde_json::json!({
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "view": {
                "routing_key": { "sources": [{ "header": "x-session-id" }] }
            },
            "profiles": {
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
                "capped": { "assignment": "delegate", "inflight_cap": 1 }
            },
            "bindings": [{
                "match": { "model": "*" },
                "profile": "weighted",
                "sessions": "capped"
            }]
        });
        let doc: PolicySpec = serde_json::from_value(json).expect("capped spec parses");
        AppliedSpec::validate(&doc).expect("capped spec validates")
    };

    let clock = DecisionClock::new();
    let now = Instant::now();
    for (weight, expected_pos, expected_verdict) in [
        (3.0, 0, SessionVerdict::Pinned),
        (0.2, 1, SessionVerdict::Respill),
    ] {
        let spec = make(weight);
        let workers = fleet(2);
        let pool = PoolRecords::new(&workers, &spec, &clock);
        let engine = spec.engine();
        let w0 = worker_id(workers[0].as_ref());
        seed_two_pins(
            engine,
            Phase::Single,
            "talk-1",
            w0,
            WorkerId(0),
            clock.micros(now),
        );
        workers[0].increment_load();
        workers[0].increment_routing_key_load("talk-1");

        let live = Live::at(engine, &clock, now, None, Some("talk-1"));
        let mut facts = RequestFacts {
            session_key: Identity::plain("talk-1"),
            session_counted: true,
            ..single()
        };
        let decision = decide(
            engine,
            &pool,
            &workers,
            &live,
            &mut facts,
            &Constraints::default(),
        );
        let pick = decision.pick().expect("respill pick");
        assert_eq!(pick.targets.first().expect("target").position, expected_pos);
        assert_eq!(pick.session_verdict, expected_verdict);
    }
}

#[test]
fn session_affinity_fails_over_under_configured_has_room_rule() {
    let json = serde_json::json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "view": {
            "routing_key": { "sources": [{ "header": "x-session-id" }] }
        },
        "profiles": {
            "roomed": {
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
        "bindings": [{ "match": { "model": "*" }, "profile": "roomed" }]
    });
    let doc: PolicySpec = serde_json::from_value(json).expect("has-room spec parses");
    let spec = AppliedSpec::validate(&doc).expect("has-room spec validates");
    let clock = DecisionClock::new();
    let now = Instant::now();
    let workers = fleet(3);
    let pool = PoolRecords::new(&workers, &spec, &clock);
    let engine = spec.engine();
    seed_two_pins(
        engine,
        Phase::Single,
        "talk-1",
        worker_id(workers[0].as_ref()),
        worker_id(workers[1].as_ref()),
        clock.micros(now),
    );
    // Worker 0 exceeds capacity 1 (dropped by soft has-room); worker 1 has load 1; worker 2 idle.
    workers[0].increment_load();
    workers[0].increment_load();
    workers[1].increment_load();
    assert_eq!(
        decide_keyed(engine, &pool, &workers, &clock, now, Some("talk-1")),
        1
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
            "weighted": {
                "filter": ["healthy", "not-tried"],
                "score": [
                    { "session-affinity": { "weight": 3.0 } },
                    { "least-requests": { "weight": 1.0 } }
                ],
                "pick": "best"
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "weighted" }]
    });
    let doc: PolicySpec = serde_json::from_value(json).expect("standalone spec parses");
    let spec = AppliedSpec::validate(&doc).expect("standalone spec validates");
    let clock = DecisionClock::new();
    let now = Instant::now();
    let workers = fleet(3);
    let pool = PoolRecords::new(&workers, &spec, &clock);
    let engine = spec.engine();
    workers[1].increment_load();
    let tried = [worker_id(workers[0].as_ref())];

    for phase in [Phase::Prefill, Phase::Decode, Phase::Encode] {
        seed_two_pins(
            engine,
            phase,
            "talk-1",
            worker_id(workers[0].as_ref()),
            worker_id(workers[1].as_ref()),
            clock.micros(now),
        );
        let live = Live::at(engine, &clock, now, None, None);
        let mut facts = RequestFacts {
            phase,
            session_key: Identity::plain("talk-1"),
            tried: &tried,
            ..single()
        };
        let decision = decide(
            engine,
            &pool,
            &workers,
            &live,
            &mut facts,
            &Constraints::default(),
        );
        assert_eq!(picked(&decision).0, 1, "standalone phase {phase:?}");
    }
}

#[test]
fn shadow_resolves_session_affinity_against_its_own_filters_and_reuses_live_snapshot() {
    let json = serde_json::json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "view": {
            "routing_key": { "sources": [{ "header": "x-session-id" }] }
        },
        "profiles": {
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
        "bindings": [{
            "match": { "model": "*" },
            "profile": "live",
            "shadow": "shadow"
        }]
    });
    let doc: PolicySpec = serde_json::from_value(json).expect("shadow spec parses");
    let spec = AppliedSpec::validate(&doc).expect("shadow spec validates");
    let clock = DecisionClock::new();
    let now = Instant::now();
    let workers = fleet(3);
    let pool = PoolRecords::new(&workers, &spec, &clock);
    let engine = spec.engine();
    let w0 = worker_id(workers[0].as_ref());
    let w1 = worker_id(workers[1].as_ref());
    let w2 = worker_id(workers[2].as_ref());
    seed_two_pins(engine, Phase::Single, "talk-1", w0, w1, clock.micros(now));
    workers[1].increment_load();

    let live = Live::at(engine, &clock, now, None, None);
    let mut rows = Vec::new();
    let (written, pool_facts) = pool.write(&workers, &live, &mut rows);
    let tried = [w0];
    let facts = RequestFacts {
        now_micros: live.now_micros(),
        session_key: Identity::plain("talk-1"),
        tried: &tried,
        ..single()
    };
    let cx = Constraints::default();
    let mut scratch = Scratch::new();

    let live_pick = engine.decide_keeping(&facts, &pool_facts, written, &cx, &mut scratch);
    assert_eq!(picked(&live_pick).0, 0, "live keeps tried pin 0");

    // Mutate the session table between live and shadow: shadow must reuse live's saved snapshot.
    engine
        .sessions()
        .respilled(facts.session(), w2, live.now_micros());
    let shadow_pick = engine
        .shadow(&facts, &pool_facts, written, &cx, &mut scratch)
        .expect("shadow ran");
    assert_eq!(
        picked(&shadow_pick).0,
        1,
        "shadow uses live's pre-mutation pins [w0, w1] and fails over past tried w0 to w1"
    );

    // Live miss snapshot is also preserved when a concurrent pin arrives before shadow.
    workers[0].increment_load();
    let (written, pool_facts) = pool.write(&workers, &live, &mut rows);
    let miss_facts = RequestFacts {
        now_micros: live.now_micros(),
        session_key: Identity::plain("talk-miss"),
        seed: 9,
        ..single()
    };
    let live_miss = engine.decide_keeping(&miss_facts, &pool_facts, written, &cx, &mut scratch);
    assert_eq!(picked(&live_miss).0, 2, "unpinned miss picks idle worker 2");
    seed_two_pins(
        engine,
        Phase::Single,
        "talk-miss",
        w0,
        WorkerId(0),
        live.now_micros(),
    );
    let shadow_miss = engine
        .shadow(&miss_facts, &pool_facts, written, &cx, &mut scratch)
        .expect("shadow ran on miss");
    assert_eq!(
        picked(&shadow_miss).0,
        2,
        "shadow reuses live's miss snapshot instead of observing concurrent pin on w0"
    );
}

#[test]
fn session_affinity_resolves_under_ranked_pass_with_kv_pressure() {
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
                    { "kv-pressure": { "weight": 1.0 } },
                    { "session-affinity": { "weight": 3.0 } },
                    { "least-requests": { "weight": 1.0 } }
                ],
                "pick": "best"
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "ranked" }]
    });
    let doc: PolicySpec = serde_json::from_value(json).expect("ranked spec parses");
    let spec = AppliedSpec::validate(&doc).expect("ranked spec validates");
    let engine = spec.engine();
    let clock = DecisionClock::new();
    let workers = fleet(DRAW_FROM);
    let pool = PoolRecords::new(&workers, &spec, &clock);
    let (loads, _) = reports(&[100; DRAW_FROM], Duration::from_millis(5));
    let now = Instant::now();
    let pinned = DRAW_FROM - 1;
    seed_two_pins(
        engine,
        Phase::Single,
        "talk-ranked",
        worker_id(workers[pinned].as_ref()),
        WorkerId(0),
        clock.micros(now),
    );
    workers[pinned].increment_load();

    // Verify all workers have reports so `run_ranked` -> `combine_ranked` executes.
    let live = Live::at(engine, &clock, now, Some(&loads), None);
    let mut rows = Vec::new();
    let (written, pool_facts) = pool.write(&workers, &live, &mut rows);
    assert!(pool_facts.reported);
    assert!(written.len() >= DRAW_FROM);

    let facts = RequestFacts {
        now_micros: live.now_micros(),
        session_key: Identity::plain("talk-ranked"),
        ..single()
    };
    let mut scratch = Scratch::new();
    let decision = engine.decide(
        &facts,
        &pool_facts,
        written,
        &Constraints::default(),
        &mut scratch,
    );
    assert_eq!(picked(&decision).0, pinned as u32);
}

#[test]
fn direct_engine_decide_and_custom_filter_resolve_session_affinity() {
    #[derive(Debug)]
    struct DropPos0;
    impl Lifecycle for DropPos0 {}
    impl Filter for DropPos0 {
        fn name(&self) -> &'static str {
            "drop-pos-0"
        }
        fn keep(&self, _: &RequestFacts<'_>, c: &Candidate, _: &Constraints<'_>) -> bool {
            c.position != 0
        }
    }

    let mut catalog = StageRegistry::builtin();
    catalog
        .filter("drop-pos-0", || Box::new(DropPos0))
        .expect("custom filter registers");
    let json = serde_json::json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "view": {
            "routing_key": { "sources": [{ "header": "x-session-id" }] }
        },
        "profiles": {
            "custom": {
                "filter": ["healthy", "drop-pos-0"],
                "score": [
                    { "session-affinity": { "weight": 3.0 } },
                    { "least-requests": { "weight": 1.0 } }
                ],
                "pick": "best"
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "custom" }]
    });
    let doc: PolicySpec = serde_json::from_value(json).expect("custom spec parses");
    let spec = AppliedSpec::validate_in(&doc, &catalog, &[]).expect("custom spec validates");
    let engine = spec.engine();
    let mut rows = [
        Candidate::ready(0, WorkerId(10), Role::Single),
        Candidate::ready(1, WorkerId(20), Role::Single),
        Candidate::ready(2, WorkerId(30), Role::Single),
    ];
    rows[1].in_flight = 1;
    seed_two_pins(
        engine,
        Phase::Single,
        "talk-1",
        WorkerId(10),
        WorkerId(20),
        100,
    );

    let facts = RequestFacts {
        now_micros: 100,
        session_key: Identity::plain("talk-1"),
        ..single()
    };
    let pool_facts = PoolFacts {
        pool_size: 3,
        generation: 1,
        ..PoolFacts::default()
    };
    let mut scratch = Scratch::new();
    let decision = engine.decide(
        &facts,
        &pool_facts,
        &rows,
        &Constraints::default(),
        &mut scratch,
    );
    assert_eq!(picked(&decision).0, 1);
}
