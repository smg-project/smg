//! In these single-request cases, applying a route rule must match filtering the list
//! before scoring. A scorer that [orders by its rows](crate::engine::Scorer::orders_by_its_rows)
//! can change the order of two workers when a third is removed.
//! Here `ruled` excludes the third worker. Otherwise the list contains just the first two.
//! `loads` counts requests in flight at placement.
//!
//! In the prefix-affinity case the spill gate uses the admitted workers' mean load;
//! counting the excluded worker would raise the first mean enough to prevent a spill
//! and lower the second enough to cause one. In the warmup-slice case the slice uses
//! the admitted workers' minimum load, so excluding an idle worker lets a busy warming
//! worker tied with the admitted peer take the miss.

use kv_index::ChainIndex;

use super::{
    prompt_entry::{holders, stating, stores, Entry},
    *,
};
use crate::{
    document::spec::WarmupSliceParams,
    engine::{
        framework::HeldAhead,
        in_process::single::tests::{lent, Also},
    },
    policies::power_of_two::PowerOfTwoMetric,
};

/// The first request leaves its entire prompt on worker 0 for the second request.
fn second_sent_to(loads: [u32; 3], ruled: bool) -> usize {
    let (engine, tree) = lent("cache_aware", Also::Nothing);
    let engine = hosted(engine);
    let list = pool(3);
    let id = |at: usize| worker_id(list[at].as_ref());
    let members = PublishedList::new(Arc::clone(&list));
    let tokens: Vec<u32> = (0..1_600).collect();
    let holder = id(0);
    {
        let alone = |worker: &dyn Worker| worker_id(worker) == holder;
        let entry = Entry::of(&tokens);
        let placement = engine.place(&stating(&members, &entry, Some(&alone)));
        assert_eq!(placement.expect("a placement").id(), holder);
    }
    assert_eq!(holders(&tree, &tokens), [holder], "the one holder");
    for (worker, load) in list.iter().zip(loads) {
        for _ in 0..load {
            worker.increment_load();
        }
    }
    let refused = id(2);
    let rule = |worker: &dyn Worker| worker_id(worker) != refused;
    let two: Arc<[Arc<dyn Worker>]> = list[..2].iter().cloned().collect();
    let narrowed = PublishedList::new(two);
    let entry = Entry::of(&tokens);
    let request = if ruled {
        stating(&members, &entry, Some(&rule))
    } else {
        stating(&narrowed, &entry, None)
    };
    let placed = engine.place(&request).expect("a placement").id();
    let at = (0..3).find(|at| id(*at) == placed);
    at.expect("a worker of the list")
}

/// The holder keeps the prompt's next request while under the spill gate.
#[test]
fn a_holder_is_held_to_the_spill_gate_over_the_workers_a_routes_rule_takes() {
    let mut read = Vec::new();
    for loads in [[40, 0, 200], [30, 28, 0]] {
        let alone = second_sent_to(loads, false);
        let ruled = second_sent_to(loads, true);
        read.push((loads, alone, ruled));
    }
    let expected = vec![([40, 0, 200], 1, 1), ([30, 28, 0], 0, 0)];
    assert_eq!(read, expected, "(loads, alone, ruled)");
}

/// With cache events and no borrowed tree, workers 1 and 2 store prompts meeting
/// the four-block threshold, so worker 0 warms as thin. Worker 1 holds four of the
/// request's ten blocks: a warmup miss, yet `prefix-affinity` prefers worker 1 if neutral.
fn miss_sent_to(loads: [u32; 3], ruled: bool) -> usize {
    struct Hands(Arc<ChainIndex>);
    impl CacheIndexes for Hands {
        fn index(&self, _: &str) -> Option<Arc<dyn CacheIndex>> {
            Some(Arc::clone(&self.0) as Arc<dyn CacheIndex>)
        }

        fn block_size(&self, _: &str) -> Option<u32> {
            None
        }
    }
    let mut document = PolicySpec::preset("cache_aware").expect("a built-in preset");
    document.generation = 1;
    let profile = document.profiles.get_mut("cache_aware");
    profile.expect("the preset's profile").score[0] = ScoreStage::WarmupSlice(WarmupSliceParams {
        weight: 8.0,
        blocks: Some(4),
        ..WarmupSliceParams::default()
    })
    .into();
    let index = Arc::new(ChainIndex::new());
    let engine = engine_of(&document);
    engine
        .affinity
        .set_indexes(Arc::new(Hands(Arc::clone(&index))));
    let engine = hosted(engine);
    let list = pool(3);
    let id = |at: usize| worker_id(list[at].as_ref());
    let stored: Vec<u32> = (0..1_600).collect();
    let other: Vec<u32> = (200_000..201_600).collect();
    stores(engine, &index, list[1].as_ref(), &stored);
    stores(engine, &index, list[2].as_ref(), &other);
    for (worker, load) in list.iter().zip(loads) {
        for _ in 0..load {
            worker.increment_load();
        }
    }
    let refused = id(2);
    let rule = |worker: &dyn Worker| worker_id(worker) != refused;
    let members = PublishedList::new(Arc::clone(&list));
    let two: Arc<[Arc<dyn Worker>]> = list[..2].iter().cloned().collect();
    let narrowed = PublishedList::new(two);
    let mut tokens: Vec<u32> = (0..64).collect();
    tokens.extend(100_000..100_096);
    let entry = Entry::of(&tokens);
    let request = if ruled {
        stating(&members, &entry, Some(&rule))
    } else {
        stating(&narrowed, &entry, None)
    };
    let placed = engine.place(&request).expect("a placement").id();
    let at = (0..3).find(|at| id(*at) == placed);
    at.expect("a worker of the list")
}

/// For this miss, the least loaded warming worker gets the request when no admitted peer has less in flight.
#[test]
fn a_warming_worker_is_held_to_the_fewest_in_flight_over_the_workers_a_routes_rule_takes() {
    let mut read = Vec::new();
    for loads in [[1, 0, 200], [28, 28, 0]] {
        let alone = miss_sent_to(loads, false);
        let ruled = miss_sent_to(loads, true);
        read.push((loads, alone, ruled));
    }
    let expected = vec![([1, 0, 200], 1, 1), ([28, 28, 0], 0, 0)];
    assert_eq!(read, expected, "(loads, alone, ruled)");
}

/// `first` and `third` give queued and optional resident token counts. Worker 1 has
/// `held` requests in flight and no report. In each case its cost starts at the best
/// admitted report for the metric, plus its own in-flight charge. Including worker 2's
/// zero would put worker 1 ahead of worker 0.
async fn silent_sent_to(
    engine: &'static InProcess,
    first: (i32, Option<i64>),
    third: (i32, Option<i64>),
    held: u32,
    ruled: bool,
) -> usize {
    let list = pool(3);
    let reports: HashMap<_, _> = [(0, first), (2, third)]
        .into_iter()
        .map(|(at, (queued, resident))| {
            let url = format!("http://worker-{at}:8000");
            let mut report = one_rank_load(queued, 0.1, 1_000.0);
            report.loads[0].num_resident_tokens = resident;
            (url, report)
        })
        .collect();
    let mut channel = None;
    let feed = TestFeed::attached_to(|loads| channel = loads);
    feed.publish(&reports);
    engine.set_loads(channel.expect("the feed's channel"));
    #[expect(
        clippy::disallowed_methods,
        reason = "the case holds the task's handle and ends the task"
    )]
    let task = tokio::spawn(engine.run());
    // The task's first step takes the channel and keeps its snapshot.
    sleep(Duration::from_millis(1)).await;
    for _ in 0..held {
        list[1].increment_load();
    }
    let id = |at: usize| worker_id(list[at].as_ref());
    let refused = id(2);
    let rule = |worker: &dyn Worker| worker_id(worker) != refused;
    let members = PublishedList::new(Arc::clone(&list));
    let two: Arc<[Arc<dyn Worker>]> = list[..2].iter().cloned().collect();
    let narrowed = PublishedList::new(two);
    let request = if ruled {
        PlaceRequest {
            admits: Some(&rule),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        }
    } else {
        PlaceRequest::of(MODEL, WorkerLists::Single(narrowed.lent()))
    };
    let placed = engine.place(&request).expect("a placement").id();
    task.abort();
    let at = (0..3).find(|at| id(*at) == placed);
    at.expect("a worker of the list")
}

#[tokio::test(start_paused = true)]
async fn a_silent_worker_is_costed_over_the_workers_a_routes_rule_takes() {
    let sent = |ruled| {
        let engine = hosted(preset("least_load"));
        silent_sent_to(engine, (90_000, None), (0, None), 4, ruled)
    };
    let (alone, ruled) = (sent(false).await, sent(true).await);
    assert_eq!((alone, ruled), (0, 0), "(alone, ruled)");
}

/// A missing resident count incurs the fallback cost. A reported zero can set the minimum.
#[tokio::test(start_paused = true)]
async fn an_uncounted_worker_is_costed_over_the_workers_a_routes_rule_takes() {
    let sent = |ruled| {
        let metric = PowerOfTwoMetric::ResidentTokens { request_tokens: 0 };
        let document = PolicySpec::power_of_two(metric).expect("the form");
        let engine = hosted(engine_of(&document));
        silent_sent_to(engine, (0, Some(90_000)), (0, Some(0)), 1, ruled)
    };
    let (alone, ruled) = (sent(false).await, sent(true).await);
    assert_eq!((alone, ruled), (0, 0), "(alone, ruled)");
}

/// Here a missing report costs the least admitted queue plus one token per request in flight.
#[tokio::test(start_paused = true)]
async fn an_unreported_worker_is_priced_over_the_workers_a_routes_rule_takes() {
    let sent = |ruled| {
        let cost = serde_json::json!({
            "least-cost": {
                "terms": { "load.waiting_uncached_tokens": 1 },
                "unreported": { "over-least": { "request_cost": 1 } },
            }
        });
        let mut document = PolicySpec::preset("least_load").expect("a built-in preset");
        document.generation = 1;
        let profile = document.profiles.get_mut("least_load");
        let profile = profile.expect("the preset's profile");
        profile.score = vec![serde_json::from_value(cost).expect("a scorer")];
        let engine = hosted(engine_of(&document));
        silent_sent_to(engine, (90_000, None), (0, None), 4, ruled)
    };
    let (alone, ruled) = (sent(false).await, sent(true).await);
    assert_eq!((alone, ruled), (0, 0), "(alone, ruled)");
}

/// For a single request with a route rule, `Some` means filter before the first decision.
/// The flag identifies the built-in rotation. See
/// [turns_for](crate::engine::framework::Engine::turns_for).
fn held(document: &PolicySpec) -> Option<bool> {
    let spec = AppliedSpec::validate(document).expect("the document validates");
    match spec.engine().turns_for(MODEL, Phase::Single) {
        HeldAhead::Yes(rotation) => Some(rotation),
        HeldAhead::No | HeldAhead::ByRequest => None,
    }
}

fn scored(score: serde_json::Value) -> PolicySpec {
    let mut document = PolicySpec::preset("least_load").expect("a built-in preset");
    document.generation = 1;
    let profile = document.profiles.get_mut("least_load");
    let profile = profile.expect("the preset's profile");
    profile.score = serde_json::from_value(score).expect("the scorers");
    document
}

/// For unordered pickers, check row dependence for single requests. `bucket` orders only prefills.
#[test]
fn a_stock_scorer_that_orders_by_its_rows_holds_a_ruled_request() {
    use serde_json::json;

    let queued = json!({ "load.waiting_uncached_tokens": 1 });
    let over_least = json!({ "over-least": { "request_cost": 1 } });
    let in_flight = json!({ "candidate.in_flight": 1 });
    let scorers = [
        ("least-load", json!(["least-load"]), true),
        (
            "resident-work",
            json!([{ "resident-work": { "request_tokens": 0 } }]),
            true,
        ),
        (
            "least-cost, priced over the least",
            json!([{ "least-cost": { "terms": queued, "unreported": over_least } }]),
            true,
        ),
        (
            "least-cost, a margin",
            json!([{ "least-cost": { "terms": in_flight, "margin": 2 } }]),
            true,
        ),
        (
            "least-cost, neither",
            json!([{ "least-cost": { "terms": in_flight } }]),
            false,
        ),
        ("least-requests", json!(["least-requests"]), false),
        ("fewest-sessions", json!(["fewest-sessions"]), false),
        ("session-affinity", json!(["session-affinity"]), true),
    ];
    for (name, score, holds) in scorers {
        assert_eq!(held(&scored(score)), holds.then_some(false), "{name}");
    }
    let stages = [
        ("warmup-slice", true),
        ("prefix-affinity", true),
        ("kv-pressure", false),
        ("least-load", true),
    ];
    for (at, (name, holds)) in stages.into_iter().enumerate() {
        let mut document = PolicySpec::preset("cache_aware").expect("a built-in preset");
        document.generation = 1;
        let profile = document.profiles.get_mut("cache_aware");
        let profile = profile.expect("the preset's profile");
        profile.score = vec![profile.score[at].clone()];
        assert_eq!(held(&document), holds.then_some(false), "{name}");
    }
    let presets = [
        ("cache_aware", true),
        ("least_load", true),
        ("power_of_two", true),
        ("bucket", false),
        ("consistent_hashing", false),
        ("prefix_hash", true),
        ("random", false),
        ("passthrough", false),
        ("manual", false),
    ];
    for (name, holds) in presets {
        let mut document = PolicySpec::preset(name).expect("a built-in preset");
        document.generation = 1;
        assert_eq!(held(&document), holds.then_some(false), "{name}");
    }
    let mut bounded = PolicySpec::preset("consistent_hashing").expect("a built-in preset");
    bounded.generation = 1;
    for profile in bounded.profiles.values_mut() {
        profile.score[0] = ScoreStage::ConsistentHash(ConsistentHashParams {
            bounded_load: Some(BoundedLoadParams::default()),
            ..ConsistentHashParams::default()
        })
        .into();
    }
    assert_eq!(held(&bounded), Some(false), "consistent_hashing, a bound");
    // The rotation holds such a request by its picker's word.
    let mut turns = PolicySpec::preset("round_robin").expect("a built-in preset");
    turns.generation = 1;
    assert!(held(&turns).is_some(), "round_robin");
}

/// Only `sized` depends on prompt length. If neither profile holds, the build can rule out a hold.
#[test]
fn a_model_answers_for_its_hold_or_leaves_it_to_its_request() {
    let turns = r#"{"filter":["healthy","not-tried"],"pick":"round-robin"}"#;
    let draws = r#"{"filter":["healthy","not-tried"],"pick":"random"}"#;
    let asked = |first: &str, second: &str, model: &str| {
        let text = format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":1,
            "profiles":{{"first":{first},"second":{second}}},
            "bindings":[
              {{"match":{{"model":"sized","prompt_tokens":{{"min":8}}}},"profile":"first"}},
              {{"match":{{"model":"*"}},"profile":"second"}}]}}"#
        );
        let document: PolicySpec = serde_json::from_str(&text).expect("a well-formed document");
        let spec = AppliedSpec::validate(&document).expect("the document validates");
        spec.engine().turns_for(model, Phase::Single)
    };
    assert_eq!(asked(draws, turns, MODEL), HeldAhead::Yes(true));
    assert_eq!(asked(turns, draws, MODEL), HeldAhead::No);
    assert_eq!(asked(draws, turns, "sized"), HeldAhead::ByRequest);
    assert_eq!(asked(turns, draws, "sized"), HeldAhead::ByRequest);
    assert_eq!(asked(draws, draws, "sized"), HeldAhead::No);
}

/// Check the list in order before scoring. Recheck the pick. Rejecting all skips the decision.
#[test]
fn a_rule_is_asked_of_the_whole_list_ahead_under_a_scorer_that_orders_by_its_rows() {
    let engine = hosted(preset("least_load"));
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let listed: Vec<WorkerId> = list.iter().map(|one| worker_id(one.as_ref())).collect();
    let asked = RefCell::new(Vec::new());
    let takes = Cell::new(true);
    let rule = |worker: &dyn Worker| {
        asked.borrow_mut().push(worker_id(worker));
        takes.get()
    };
    let request = PlaceRequest {
        admits: Some(&rule),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let placed = engine.place(&request).expect("a placement").id();
    let with_pick = [&listed[..], &[placed]].concat();
    assert_eq!(*asked.borrow(), with_pick, "the list, then the pick");

    takes.set(false);
    asked.borrow_mut().clear();
    let shed = Unplaced::Shed {
        reason: ShedReason::NoEndpoints,
        emptied_by: "admits",
        retry_after_secs: 1,
        side: None,
    };
    assert_eq!(engine.place(&request).err(), Some(shed));
    assert_eq!(*asked.borrow(), listed, "the list, and no decision");
}

/// Excluding the preferred pin through `admits` must leave failover's affinity credit intact.
#[test]
fn session_affinity_failover_keeps_credit_when_route_rule_excludes_preferred() {
    use crate::{
        document::spec::{Assignment, Recovery, RulePlaced},
        engine::{
            sticky_sessions::SessionRule,
            view::{Identity, RequestFacts},
            SessionVerdict,
        },
    };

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
    let document: PolicySpec = serde_json::from_value(json).expect("spec parses");
    let engine = hosted(engine_of(&document));
    let list = pool(3);
    let id = |at: usize| worker_id(list[at].as_ref());
    let (preferred, failover) = (id(0), id(1));

    // Loads 2 / 1 / 0 so with weights 3:1, clearing failover's credit ranks A, C, B.
    for _ in 0..2 {
        list[0].increment_load();
    }
    list[1].increment_load();

    let rule = SessionRule {
        assignment: Assignment::Delegate,
        inflight_cap: 0,
        ttl_micros: None,
        sweep_micros: 0,
        recovery: Recovery::Latest,
        rule_placed: RulePlaced::Told,
        sides: Default::default(),
    };
    let session = RequestFacts {
        model: MODEL,
        phase: Phase::Single,
        session_key: Identity::plain("talk-1"),
        ..RequestFacts::default()
    }
    .session();
    let table = engine.loaded().document.spec.engine().sessions();
    let _ = table.claim(session, [WorkerId(0); 2], failover, 0, &rule);
    table.dispatched(session, SessionVerdict::Claimed(failover), failover, 0);
    table.respilled(session, preferred, 0);

    let members = PublishedList::new(Arc::clone(&list));
    let headers = [("x-session-id", "talk-1")];
    let excludes_preferred = |worker: &dyn Worker| worker_id(worker) != preferred;
    let request = PlaceRequest {
        headers: &headers,
        admits: Some(&excludes_preferred),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let placed = engine.place(&request).expect("failover placed").id();
    assert_eq!(
        placed, failover,
        "failover keeps affinity credit over idle C"
    );
}

/// A healthy sticky hit under `session-affinity` alone asks `admits` once for the pinned worker.
#[test]
fn session_affinity_sticky_hit_checks_admits_once() {
    use crate::tracking::lease::{Outcome, Side, TransportClass};

    let json = serde_json::json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "view": {
            "routing_key": { "sources": [{ "header": "x-session-id" }] }
        },
        "profiles": {
            "affinity": {
                "filter": ["healthy", "not-tried"],
                "score": ["session-affinity"],
                "pick": "best"
            }
        },
        "sessions": { "sticky": {} },
        "bindings": [{ "match": { "model": "*" }, "profile": "affinity", "sessions": "sticky" }]
    });
    let document: PolicySpec = serde_json::from_value(json).expect("spec parses");
    let engine = hosted(engine_of(&document));
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let headers = [("x-session-id", "talk-1")];

    let mut initial = engine
        .place(&PlaceRequest {
            headers: &headers,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        })
        .expect("initial placement");
    let pinned = initial.id();
    initial.sent(Side::Single);
    initial.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));

    let asked = RefCell::new(Vec::new());
    let admits = |worker: &dyn Worker| {
        asked.borrow_mut().push(worker_id(worker));
        true
    };
    let placed = engine
        .place(&PlaceRequest {
            headers: &headers,
            admits: Some(&admits),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        })
        .expect("sticky hit placed")
        .id();
    assert_eq!(placed, pinned);
    assert_eq!(
        *asked.borrow(),
        vec![pinned],
        "sticky hit should check admits once"
    );
}
