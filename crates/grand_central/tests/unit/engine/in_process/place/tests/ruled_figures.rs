//! The cases of a stage whose order of two workers turns on a figure it
//! takes over every row it is handed
//! ([`Scorer::orders_by_its_rows`](crate::engine::Scorer::orders_by_its_rows)),
//! for a single request that states a route's rule. Each of the first
//! five asks one state twice: under a rule that refuses one worker of the
//! list, and over a list of the workers the rule takes alone. A router
//! that narrows its candidates by the rule ahead of its policy answers
//! the second. The last three hold which stock scorers say the word, what
//! a model answers for its hold, and what the call asks its rule of under
//! a scorer that says the word.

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

/// The place, in a list of three workers under the `cache_aware` preset,
/// that the second request of one prompt is sent to. The first worker
/// holds the prompt whole: the first request's rule takes it alone.
/// `loads` are the three workers' requests in flight at the second
/// request. Where `ruled`, that request's rule refuses the third worker.
/// Else its list holds the first two workers alone.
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

/// Under `cache_aware` a holder keeps a request of its prompt while it
/// stands under the spill gate, and the gate reads the mean of the
/// requests in flight. For a request whose route's rule refuses a worker,
/// that mean is the one over the workers the rule takes: the request goes
/// where it goes over a list of those workers alone.
///
/// The holder at 40, the second worker idle, the refused one at 200. Over
/// the rule's two the mean is 20 and the holder is over the gate: the
/// request goes to the second. Counted in, the refused worker lifts the
/// mean to 80, and the holder keeps the request.
///
/// The holder at 30, the second at 28, the refused one idle. Over the
/// rule's two the mean is 29 and the holder keeps the request. Counted in,
/// the refused worker lowers the mean to under 20, and the holder is over
/// the gate.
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

/// The place, in a list of three workers under `cache_aware`, that a
/// prompt nobody holds is sent to. The host hands its index of cache
/// events, and the events of the second and of the third worker store
/// another prompt whole: the first worker's index is thin beside theirs,
/// so it warms. The warm-up stage rules by four blocks, so that the one
/// stored prompt makes a level. `loads` are the three workers' requests in
/// flight. Where `ruled`, the request's rule refuses the third worker.
/// Else its list holds the first two workers alone.
fn miss_sent_to(loads: [u32; 3], ruled: bool) -> usize {
    /// A host that hands its index of cache events and lends no tree.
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
    for holder in &list[1..] {
        stores(engine, &index, holder.as_ref(), &stored);
    }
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
    let tokens: Vec<u32> = (100_000..101_600).collect();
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

/// Under `cache_aware` a miss goes to the least loaded warming worker
/// while that worker stands under the spill gate, and the gate reads the
/// mean of the requests in flight. For a request whose route's rule
/// refuses a worker, that mean is the one over the workers the rule takes:
/// the request goes where it goes over a list of those workers alone.
///
/// The warming worker at 20, the second worker idle, the refused one at
/// 200. Over the rule's two the mean is 10 and the warming worker is over
/// the gate: the miss goes to the second. Counted in, the refused worker
/// lifts the mean to over 73, and the warming worker takes the miss.
///
/// The warming worker at 30, the second at 28, the refused one idle. Over
/// the rule's two the mean is 29 and the warming worker takes the miss.
/// Counted in, the refused worker lowers the mean to under 20, and the
/// warming worker is over the gate.
#[test]
fn a_warming_worker_is_held_to_the_spill_gate_over_the_workers_a_routes_rule_takes() {
    let mut read = Vec::new();
    for loads in [[20, 0, 200], [30, 28, 0]] {
        let alone = miss_sent_to(loads, false);
        let ruled = miss_sent_to(loads, true);
        read.push((loads, alone, ruled));
    }
    let expected = vec![([20, 0, 200], 1, 1), ([30, 28, 0], 0, 0)];
    assert_eq!(read, expected, "(loads, alone, ruled)");
}

/// The place, in a list of three workers under `engine`, that a request is
/// sent to. `first` and `third` are what the first and the third worker
/// report: the tokens of their queues, and the resident tokens they count,
/// where they count them. The second worker reports nothing and holds
/// `held` requests. Where `ruled`, the request's rule refuses the third
/// worker. Else its list holds the first two workers alone.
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

/// Under `least_load` a worker with no report costs the least cost among
/// the workers that report, and its own requests in flight on top. For a
/// request whose route's rule refuses a worker, that least cost is the one
/// among the workers the rule takes: the request goes where it goes over a
/// list of those workers alone.
///
/// The first worker reports a long queue, the second nothing with four
/// requests in flight, and the refused third an empty queue. Over the
/// rule's two the silent worker costs the first worker's long wait and its
/// own four requests more, and the first worker takes the request. Counted
/// in, the refused worker's empty queue is the least cost: the silent
/// worker costs its four requests alone, and leads the first.
#[tokio::test(start_paused = true)]
async fn a_silent_worker_is_costed_over_the_workers_a_routes_rule_takes() {
    let sent = |ruled| {
        let engine = hosted(preset("least_load"));
        silent_sent_to(engine, (90_000, None), (0, None), 4, ruled)
    };
    let (alone, ruled) = (sent(false).await, sent(true).await);
    assert_eq!((alone, ruled), (0, 0), "(alone, ruled)");
}

/// Under the resident form of `power_of_two` a worker whose report counts
/// no resident tokens costs the best worker that counts them, and its own
/// requests in flight on top. For a request whose route's rule refuses a
/// worker, that best worker is one the rule takes: the request goes where
/// it goes over a list of those workers alone.
///
/// The first worker counts 90,000 resident tokens, the second reports
/// nothing with one request in flight, and the refused third counts none
/// resident. Over the rule's two the silent worker costs the first one's
/// tokens and its own request more, and the first worker takes the
/// request. Counted in, the refused worker is the best: the silent worker
/// costs its one request alone, and leads the first.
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

/// Under a `least-cost` stage that prices a worker with no report over
/// the least cost, that least cost is the one among the workers that
/// report, and the worker's own requests in flight come on top. For a
/// request whose route's rule refuses a worker, it is the least among the
/// workers the rule takes: the request goes where it goes over a list of
/// those workers alone.
///
/// The stage costs a worker by its queued tokens. The first worker
/// reports a long queue, the second nothing with four requests in flight,
/// and the refused third an empty queue. Over the rule's two the silent
/// worker costs the first worker's queue and its own four requests more,
/// and the first worker takes the request. Counted in, the refused
/// worker's empty queue is the least cost: the silent worker costs its
/// four requests alone, and leads the first.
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

/// What the build reads of `document` for a single request of the model:
/// whether one that states a route's rule is held to the rule's workers
/// ahead of its first decision, and whether by the crate's own rotation
/// ([`Engine::turns_for`](crate::engine::framework::Engine::turns_for)).
fn held(document: &PolicySpec) -> Option<bool> {
    let spec = AppliedSpec::validate(document).expect("the document validates");
    match spec.engine().turns_for(MODEL, Phase::Single) {
        HeldAhead::Yes(rotation) => Some(rotation),
        HeldAhead::No | HeldAhead::ByRequest => None,
    }
}

/// The `least_load` preset with `score` in its scorers' place.
fn scored(score: serde_json::Value) -> PolicySpec {
    let mut document = PolicySpec::preset("least_load").expect("a built-in preset");
    document.generation = 1;
    let profile = document.profiles.get_mut("least_load");
    let profile = profile.expect("the preset's profile");
    profile.score = serde_json::from_value(score).expect("the scorers");
    document
}

/// Every stock scorer says whether it orders by its rows, and under a
/// picker that keeps no order the build holds a single request that
/// states a route's rule by that word. `prefix-affinity`, `warmup-slice`,
/// `least-load` and `resident-work` say yes. So does `least-cost` where it
/// prices a worker with no report over the least cost, or ties the
/// workers within a margin of it, and `consistent-hash` under a
/// bounded-load rule, which holds a key's owner against the mean of the
/// requests in flight. So the presets `cache_aware`, `least_load`,
/// `power_of_two` and `prefix_hash` hold such a request. Every other stock
/// scorer says no: `bucket` orders a prefill alone, and the ring with no
/// such rule reads each worker by its place.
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
        (
            "weighted requests and sessions",
            json!([{ "least-requests": { "weight": 2 } }, "fewest-sessions"]),
            true,
        ),
        (
            "only requests order a single worker list",
            json!(["least-requests", "kv-pressure", "bucket"]),
            false,
        ),
        ("session-affinity", json!(["session-affinity"]), false),
    ];
    for (name, score, holds) in scorers {
        assert_eq!(held(&scored(score)), holds.then_some(false), "{name}");
    }
    // The stages of `cache_aware`, each as the preset's one scorer.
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
    // The ring's own preset, its stage under a bounded-load rule.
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

/// A model answers for the hold of its ruled requests in three ways
/// ([`Engine::turns_for`](crate::engine::framework::Engine::turns_for)).
/// Here the first binding asks the requests of the model `sized` their
/// prompt's size, and the second takes every other request. A model the
/// second binding alone takes answers for itself, whatever the document
/// asks of `sized`: yes, with the rotation's word, under a picker that
/// takes turns, and no under one that draws. `sized` has no one profile:
/// it answers that its request says, whichever of its two profiles holds
/// one. Under a document none of whose profiles holds a request it
/// answers no, by the build's mark.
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

/// Under a scorer that orders by its rows a single request's rule is
/// asked of every worker of its list ahead of the decision, in the list's
/// order, and of the decision's pick behind that. A rule that takes no
/// worker sheds the request under its name with no decision made: it is
/// asked of the list alone.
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
