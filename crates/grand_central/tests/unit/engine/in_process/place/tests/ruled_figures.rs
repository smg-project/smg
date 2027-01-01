//! In single-request cases, a route rule must give the same placement as filtering the list before
//! scoring, even when a row-ordering scorer reorders two workers once a third is removed.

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
    profile.expect("the preset's profile").score.insert(
        0,
        ScoreStage::WarmupSlice(WarmupSliceParams {
            weight: 8.0,
            blocks: Some(4),
            ..WarmupSliceParams::default()
        })
        .into(),
    );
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

/// `silent_sent_to`'s cost for the unreported worker 1 starts at the best admitted report; counting
/// worker 2's zero would put worker 1 ahead of worker 0.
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
        ("warmup-slice", json!(["warmup-slice"]), true),
    ];
    for (name, score, holds) in scorers {
        assert_eq!(held(&scored(score)), holds.then_some(false), "{name}");
    }
    let stages = [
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
    let mut turns = PolicySpec::preset("round_robin").expect("a built-in preset");
    turns.generation = 1;
    assert!(held(&turns).is_some(), "round_robin");
}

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

async fn decode_kv_sent_to(encode: bool, ruled: bool) -> usize {
    use openai_protocol::model_card::ModelCard;
    use smg_worker::{
        test_support::{no_health_check, BasicWorkerBuilder},
        worker::{SchedulerLoadSnapshot, WorkerLoadResponse, WorkerType},
    };

    let make = |url: &str, worker_type: WorkerType| -> Arc<dyn Worker> {
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(url)
                .models(vec![ModelCard::new(MODEL)])
                .worker_type(worker_type)
                .health_config(no_health_check())
                .build(),
        );
        worker.set_status(WorkerStatus::Ready);
        worker
    };
    let prefills: Arc<[Arc<dyn Worker>]> = Arc::from([make("http://p0:8000", WorkerType::Prefill)]);
    let decodes: Arc<[Arc<dyn Worker>]> = Arc::from([
        make("http://d0:8000", WorkerType::Decode),
        make("http://d1:8000", WorkerType::Decode),
        make("http://d2:8000", WorkerType::Decode),
    ]);
    let encoders: Arc<[Arc<dyn Worker>]> = Arc::from([make("http://e0:8000", WorkerType::Regular)]);
    for _ in 0..4 {
        decodes[0].increment_load();
    }
    for _ in 0..5 {
        decodes[1].increment_load();
    }
    for _ in 0..100 {
        decodes[2].increment_load();
    }
    let decode_report = |running: i32, active: f64| WorkerLoadResponse {
        dp_rank_count: 1,
        dp_rank_count_unverified: false,
        loads: vec![SchedulerLoadSnapshot {
            dp_rank: 0,
            num_running_reqs: running,
            max_total_num_tokens: 1_000_000,
            token_usage: active,
            active_token_usage: Some(active),
            ..Default::default()
        }],
        ..Default::default()
    };
    let reports = HashMap::from([
        (decodes[0].url().to_owned(), decode_report(4, 0.60)),
        (decodes[1].url().to_owned(), decode_report(0, 0.0)),
        (decodes[2].url().to_owned(), decode_report(100, 0.10)),
    ]);

    let mut document = if encode {
        PolicySpec::epd_presets("random", "random", "least_load").expect("epd presets")
    } else {
        PolicySpec::pair_presets("random", "least_load").expect("pair presets")
    };
    document.generation = 1;
    let engine = hosted(engine_of(&document));
    let mut channel = None;
    let feed = TestFeed::attached_to(|loads| channel = loads);
    feed.publish_with_workers(&decodes, &reports);
    engine.set_loads(channel.expect("the feed's channel"));
    #[expect(
        clippy::disallowed_methods,
        reason = "the case holds the task's handle and ends the task"
    )]
    let task = tokio::spawn(engine.run());
    sleep(Duration::from_millis(1)).await;

    let id = |at: usize| worker_id(decodes[at].as_ref());
    let refused = id(2);
    let rule = |worker: &dyn Worker| worker_id(worker) != refused;
    let prefill_list = PublishedList::new(prefills);
    let decode_list = PublishedList::new(Arc::clone(&decodes));
    let narrowed_decodes = PublishedList::new(decodes[..2].iter().cloned().collect());
    let encode_list = PublishedList::new(encoders);
    let partner_slots: &[u32] = if ruled { &[0, 1, 2] } else { &[0, 1] };
    let classes = PartnerClasses::number(partner_slots.len(), [partner_slots]);
    let pair = PairLists::of(
        prefill_list.lent(),
        if ruled {
            decode_list.lent()
        } else {
            narrowed_decodes.lent()
        },
        &classes,
        &Open,
    );
    let keys = [Identity::plain("item")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let encoder_facts = [crate::engine::EncoderFacts {
        class: 1,
        ..crate::engine::EncoderFacts::default()
    }];
    let lists = if encode {
        WorkerLists::Encode(EncodeLists::of(
            pair,
            encode_list.lent(),
            &encoder_facts,
            &[1],
        ))
    } else {
        WorkerLists::Pair(pair)
    };
    let request = PlaceRequest {
        admits: ruled.then_some(&rule as &dyn Fn(&dyn Worker) -> bool),
        encode: encode.then_some(items),
        ..PlaceRequest::of(MODEL, lists)
    };
    let placed = engine
        .place(&request)
        .expect("a placement")
        .decode_id()
        .expect("a decode id");
    task.abort();
    (0..3)
        .find(|&at| id(at) == placed)
        .expect("a decode worker of the list")
}

#[tokio::test(start_paused = true)]
async fn a_refused_decoder_does_not_skew_active_kv_mean_in_pair_or_encode_placement() {
    for encode in [false, true] {
        let alone = decode_kv_sent_to(encode, false).await;
        let ruled = decode_kv_sent_to(encode, true).await;
        assert_eq!(
            (alone, ruled),
            (0, 0),
            "encode={encode}: rejected decoder must match absent decoder"
        );
    }
}

#[test]
fn stale_places_and_retry_exclusions_price_only_effective_kept_decoders() {
    use openai_protocol::model_card::ModelCard;
    use smg_worker::{
        load::state::LoadSnapshot,
        test_support::{no_health_check, BasicWorkerBuilder},
        worker::{SchedulerLoadSnapshot, WorkerLoadResponse, WorkerType},
    };

    use crate::engine::{view::Constraints, Request};

    let make = |url: &str, worker_type: WorkerType| -> Arc<dyn Worker> {
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(url)
                .models(vec![ModelCard::new(MODEL)])
                .worker_type(worker_type)
                .health_config(no_health_check())
                .build(),
        );
        worker.set_status(WorkerStatus::Ready);
        worker
    };
    let prefills: Arc<[Arc<dyn Worker>]> =
        Arc::from([make("http://rp0:8000", WorkerType::Prefill)]);
    let decodes: Arc<[Arc<dyn Worker>]> = Arc::from([
        make("http://rd0:8000", WorkerType::Decode),
        make("http://rd1:8000", WorkerType::Decode),
        make("http://rd2:8000", WorkerType::Decode),
    ]);
    for _ in 0..4 {
        decodes[0].increment_load();
    }
    for _ in 0..5 {
        decodes[1].increment_load();
    }
    for _ in 0..100 {
        decodes[2].increment_load();
    }
    let decode_report = |running: i32, active: f64| WorkerLoadResponse {
        dp_rank_count: 1,
        dp_rank_count_unverified: false,
        loads: vec![SchedulerLoadSnapshot {
            dp_rank: 0,
            num_running_reqs: running,
            max_total_num_tokens: 1_000_000,
            token_usage: active,
            active_token_usage: Some(active),
            ..Default::default()
        }],
        ..Default::default()
    };
    let loads = LoadSnapshot::from_loads_with_sources_for_test(
        vec![
            (decodes[0].url().to_owned(), decode_report(4, 0.60)),
            (decodes[1].url().to_owned(), decode_report(0, 0.0)),
            (decodes[2].url().to_owned(), decode_report(100, 0.10)),
        ],
        |url| decodes.iter().find(|w| w.url() == url).cloned(),
    );

    let mut document = PolicySpec::pair_presets("random", "least_load").expect("pair presets");
    document.generation = 1;
    let engine = engine_of(&document);
    let id = |at: usize| worker_id(decodes[at].as_ref());
    let prefill_list = PublishedList::new(prefills);
    let decode_list = PublishedList::new(Arc::clone(&decodes));
    let two_decodes = PublishedList::new(decodes[..2].iter().cloned().collect());
    let now = Instant::now();

    let decide = |decode_pool: &PublishedList,
                  decode_places: Option<&[u32]>,
                  excluded: &[WorkerId],
                  n_decodes: usize| {
        let slots: Vec<u32> = (0..n_decodes as u32).collect();
        let classes = PartnerClasses::number(n_decodes, [slots.as_slice()]);
        let mut lists = PairLists::of(prefill_list.lent(), decode_pool.lent(), &classes, &Open);
        lists.decode_places = decode_places;
        let mut request = Request {
            id: b"",
            facts: RequestFacts {
                model: MODEL,
                ..RequestFacts::default()
            },
            constraints: Constraints {
                excluded,
                ..Constraints::default()
            },
        };
        lists
            .decide(&engine, Some(&loads), now, &mut request, None)
            .pick()
            .expect("a pick")
            .targets
            .first()
            .expect("a target")
            .pair
            .expect("a pair")
            .decode_id
    };

    // Stale out-of-range place 9 must not cause equal-length shortcut to include decoder 2.
    assert_eq!(
        decide(&decode_list, Some(&[0, 1, 9]), &[], 3),
        id(0),
        "stale place ignores decoder 2 so 600k/4 beats 5 unaccounted requests"
    );

    // Effective retry exclusion via not-tried removes decoder 2 from the active KV mean.
    assert_eq!(
        decide(&decode_list, None, &[id(2)], 3),
        id(0),
        "excluded 100k/100 peer removed by not-tried must not lower mean to 6,731"
    );

    // When not-tried excludes every decoder, soft-filter fallback restores them with full mean.
    assert_eq!(
        decide(&two_decodes, None, &[id(0), id(1)], 2),
        id(0),
        "soft not-tried fallback keeps 150k active KV mean so 600k/4 beats 5 unaccounted requests"
    );
}

#[tokio::test(start_paused = true)]
async fn a_refused_decoder_does_not_skew_active_kv_mean_under_power_of_two() {
    use openai_protocol::model_card::ModelCard;
    use smg_worker::{
        test_support::{no_health_check, BasicWorkerBuilder},
        worker::{SchedulerLoadSnapshot, WorkerLoadResponse, WorkerType},
    };

    let make = |url: &str, worker_type: WorkerType| -> Arc<dyn Worker> {
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(url)
                .models(vec![ModelCard::new(MODEL)])
                .worker_type(worker_type)
                .health_config(no_health_check())
                .build(),
        );
        worker.set_status(WorkerStatus::Ready);
        worker
    };
    let decode_report = |running: i32, active: f64| WorkerLoadResponse {
        dp_rank_count: 1,
        dp_rank_count_unverified: false,
        loads: vec![SchedulerLoadSnapshot {
            dp_rank: 0,
            num_running_reqs: running,
            max_total_num_tokens: 1_000_000,
            token_usage: active,
            active_token_usage: Some(active),
            ..Default::default()
        }],
        ..Default::default()
    };

    let prefills: Arc<[Arc<dyn Worker>]> =
        Arc::from([make("http://p2p0:8000", WorkerType::Prefill)]);
    let decodes: Arc<[Arc<dyn Worker>]> = Arc::from([
        make("http://p2d0:8000", WorkerType::Decode),
        make("http://p2d1:8000", WorkerType::Decode),
        make("http://p2d2:8000", WorkerType::Decode),
        make("http://p2d3:8000", WorkerType::Decode),
    ]);
    for _ in 0..4 {
        decodes[0].increment_load();
        decodes[2].increment_load();
    }
    for _ in 0..5 {
        decodes[1].increment_load();
    }
    for _ in 0..100 {
        decodes[3].increment_load();
    }
    let reports = HashMap::from([
        (decodes[0].url().to_owned(), decode_report(4, 0.60)),
        (decodes[1].url().to_owned(), decode_report(0, 0.0)),
        (decodes[2].url().to_owned(), decode_report(4, 0.60)),
        (decodes[3].url().to_owned(), decode_report(100, 0.10)),
    ]);

    // Prefill's least_load holds the route rule ahead, narrowing decodes to [d0, d1, d2] before
    // decode's power_of_two narrows 3 -> 2 (the exact path that must not leak refused d3).
    let mut document =
        PolicySpec::pair_presets("least_load", "power_of_two").expect("pair presets");
    document.generation = 1;
    let engine = hosted(engine_of(&document));
    let mut channel = None;
    let feed = TestFeed::attached_to(|loads| channel = loads);
    feed.publish_with_workers(&decodes, &reports);
    engine.set_loads(channel.expect("the feed's channel"));
    #[expect(
        clippy::disallowed_methods,
        reason = "the case holds the task's handle and ends the task"
    )]
    let task = tokio::spawn(engine.run());
    sleep(Duration::from_millis(1)).await;

    let id = |at: usize| worker_id(decodes[at].as_ref());
    let refused = id(3);
    let rule = |worker: &dyn Worker| worker_id(worker) != refused;
    let prefill_list = PublishedList::new(prefills);
    let decode_list = PublishedList::new(Arc::clone(&decodes));
    let classes = PartnerClasses::number(4, [&[0, 1, 2, 3][..]]);
    let pair = PairLists::of(prefill_list.lent(), decode_list.lent(), &classes, &Open);
    for _ in 0..32 {
        let request = PlaceRequest {
            admits: Some(&rule),
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair))
        };
        let placed = engine
            .place(&request)
            .expect("a placement")
            .decode_id()
            .expect("a decode id");
        assert_ne!(
            placed,
            id(1),
            "refused 100k/100 decoder must not leak into narrowed power_of_two pair mean"
        );
        assert_ne!(placed, refused);
    }
    task.abort();
}

#[tokio::test(start_paused = true)]
async fn a_refused_decoder_does_not_skew_active_kv_mean_under_count_first() {
    use openai_protocol::model_card::ModelCard;
    use smg_worker::{
        test_support::{no_health_check, BasicWorkerBuilder},
        worker::{SchedulerLoadSnapshot, WorkerLoadResponse, WorkerType},
    };

    let make = |url: &str, worker_type: WorkerType| -> Arc<dyn Worker> {
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(url)
                .models(vec![ModelCard::new(MODEL)])
                .worker_type(worker_type)
                .health_config(no_health_check())
                .build(),
        );
        worker.set_status(WorkerStatus::Ready);
        worker
    };
    let decode_report = |running: i32, active: f64| WorkerLoadResponse {
        dp_rank_count: 1,
        dp_rank_count_unverified: false,
        loads: vec![SchedulerLoadSnapshot {
            dp_rank: 0,
            num_running_reqs: running,
            max_total_num_tokens: 1_000_000,
            token_usage: active,
            active_token_usage: Some(active),
            ..Default::default()
        }],
        ..Default::default()
    };

    let sent = |ruled: bool| async move {
        let prefills: Arc<[Arc<dyn Worker>]> =
            Arc::from([make("http://cfp0:8000", WorkerType::Prefill)]);
        let decodes: Arc<[Arc<dyn Worker>]> = Arc::from([
            make("http://cfd0:8000", WorkerType::Decode),
            make("http://cfd1:8000", WorkerType::Decode),
            make("http://cfd2:8000", WorkerType::Decode),
            make("http://cfd3:8000", WorkerType::Decode),
        ]);
        // d0: 300k/2 (load=2), d1: 200k/3 (load=3), d2: 0/0 (load=2), d3: 700k/1 (load=1, refused).
        for _ in 0..2 {
            decodes[0].increment_load();
            decodes[2].increment_load();
        }
        for _ in 0..3 {
            decodes[1].increment_load();
        }
        decodes[3].increment_load();
        let reports = HashMap::from([
            (decodes[0].url().to_owned(), decode_report(2, 0.30)),
            (decodes[1].url().to_owned(), decode_report(3, 0.20)),
            (decodes[2].url().to_owned(), decode_report(0, 0.0)),
            (decodes[3].url().to_owned(), decode_report(1, 0.70)),
        ]);

        let mut document = PolicySpec::pair_presets("random", "least_load").expect("pair presets");
        document.generation = 1;
        document
            .profiles
            .get_mut("decode")
            .expect("decode profile")
            .pick = "count-first".into();
        let engine = hosted(engine_of(&document));
        let mut channel = None;
        let feed = TestFeed::attached_to(|loads| channel = loads);
        feed.publish_with_workers(&decodes, &reports);
        engine.set_loads(channel.expect("the feed's channel"));
        #[expect(
            clippy::disallowed_methods,
            reason = "the case holds the task's handle and ends the task"
        )]
        let task = tokio::spawn(engine.run());
        sleep(Duration::from_millis(1)).await;

        let id = |at: usize| worker_id(decodes[at].as_ref());
        let refused = id(3);
        let rule = |worker: &dyn Worker| worker_id(worker) != refused;
        let prefill_list = PublishedList::new(prefills);
        let decode_list = PublishedList::new(Arc::clone(&decodes));
        let narrowed = PublishedList::new(decodes[..3].iter().cloned().collect());
        let slots: &[u32] = if ruled { &[0, 1, 2, 3] } else { &[0, 1, 2] };
        let classes = PartnerClasses::number(slots.len(), [slots]);
        let pair = PairLists::of(
            prefill_list.lent(),
            if ruled {
                decode_list.lent()
            } else {
                narrowed.lent()
            },
            &classes,
            &Open,
        );
        let request = PlaceRequest {
            admits: ruled.then_some(&rule as &dyn Fn(&dyn Worker) -> bool),
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair))
        };
        let placed = engine
            .place(&request)
            .expect("a placement")
            .decode_id()
            .expect("a decode id");
        task.abort();
        (0..4)
            .find(|&at| id(at) == placed)
            .expect("a decode worker of the list")
    };

    let (alone, ruled) = (sent(false).await, sent(true).await);
    assert_eq!(
        (alone, ruled),
        (2, 2),
        "count-first must exclude refused 700k/1 decoder from mean so d2 wins in both"
    );
}
