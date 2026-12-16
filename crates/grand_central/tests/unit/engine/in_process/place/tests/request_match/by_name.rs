//! `InProcess::place_overriding` reuses the binding lookup's uncached-token estimate
//! for placement. Recomputing after a cache event could switch to the locked binding.

use std::cell::Cell;

use super::{
    targets::{NUMBERED, TARGET},
    *,
};

const ALLOWED: &str = r#","override":"allowed""#;

const STOCK: [&str; 2] = [
    r#""filter":["healthy","not-tried"],"score":["least-requests"],"pick":"best""#,
    r#""filter":["healthy"],"pick":"round-robin""#,
];

/// Only the plain hash ring reads the target header here.
const RING: &str = r#""filter":["healthy"],"score":["consistent-hash"],"pick":"best""#;

fn named_by_estimate(cold: &str, warm: &str, key: &str) -> (&'static InProcess, Arc<ChainIndex>) {
    named_over(STOCK, [cold, warm], key)
}

/// `cold` and `warm` extend the bindings. No binding names `turns`, and neither matches `x-tier`.
fn named_over(
    [first, named]: [&str; 2],
    [cold, warm]: [&str; 2],
    key: &str,
) -> (&'static InProcess, Arc<ChainIndex>) {
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,"explain":{{"sample":1}},
        "view":{{"headers":["x-tier"]{key}}},
        "profiles":{{
          "cold":{{{first}}},
          "warm":{{"filter":["healthy","not-overloaded","not-tried"],"pick":"round-robin"}},
          "turns":{{{named}}}}},
        "bindings":[
          {{"match":{{"model":"*","uncached_tokens":{{"min":512}}}},"profile":"cold"{cold}}},
          {{"match":{{"model":"*"}},"profile":"warm"{warm}}}]}}"#
    );
    let document: PolicySpec = serde_json::from_str(&text).expect("a well-formed document");
    let catalog = StageRegistry::builtin()
        .asking_by_placing_calls()
        .naming_profiles();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    let engine = InProcess::new(applied.expect("the document validates"));
    let index = Arc::new(ChainIndex::new());
    let host = Hands(Arc::clone(&index));
    engine.affinity.set_indexes(Arc::new(host));
    (hosted(engine), index)
}

fn named(
    engine: &'static InProcess,
    members: &PublishedList,
    headers: Option<&dyn HeaderRead>,
    tokens: &[u32],
    id: &str,
) -> (&'static str, Option<u32>) {
    let mut request = PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()));
    request.prompt.tokens = Some(tokens);
    request.request_id = Some(id);
    if let Some(headers) = headers {
        request.headers = headers;
    }
    let placed = engine.place_overriding(&request, b"turns");
    let profile = placed.expect("a placement").profile;
    let record = engine.explained(id.as_bytes());
    (profile, record.expect("the decision is kept").binding)
}

/// A binding defaults to `locked`, so it ignores a request's profile name.
#[test]
fn a_named_request_is_decided_under_the_binding_its_estimate_names() {
    let long: Vec<u32> = (0..1_600).collect();
    let cases = [
        ((ALLOWED, ""), ("turns", Some(0)), ("warm", Some(1))),
        (("", ALLOWED), ("cold", Some(0)), ("turns", Some(1))),
    ];
    for ((cold, warm), unheld, held) in cases {
        let (engine, index) = named_by_estimate(cold, warm, "");
        let list = pool(4);
        let members = PublishedList::new(Arc::clone(&list));
        let named = |tokens: &[u32], id: &str| named(engine, &members, None, tokens, id);
        assert_eq!(named(&long, "whole"), unheld, "{cold:?}");
        assert_eq!(named(&long[..511], "under-the-bound"), held, "{cold:?}");
        prompt_entry::stores(engine, &index, list[2].as_ref(), &long);
        assert_eq!(named(&long, "held"), held, "{cold:?}");
        assert_eq!((engine.faults(), engine.unheard()), (0, 0));
    }
}

/// Preload another prompt so the holder appears in the list's table on both reads.
#[test]
fn one_estimate_stands_for_a_named_requests_call() {
    let (engine, index) = named_by_estimate(ALLOWED, "", "");
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let other: Vec<u32> = (50_000..50_160).collect();
    prompt_entry::stores(engine, &index, list[1].as_ref(), &other);
    let long: Vec<u32> = (0..1_600).collect();
    let headers = StoresAtItsSecondRead {
        engine,
        index: &index,
        holder: list[1].as_ref(),
        tokens: &long,
        reads: Cell::new(0),
    };
    let moved = named(engine, &members, Some(&headers), &long, "moved");
    assert_eq!(moved, ("turns", Some(0)));
    assert!(
        headers.reads.get() >= 2,
        "the placing read the headers behind the lookup"
    );
    assert_eq!(
        named(engine, &members, None, &long, "held"),
        ("warm", Some(1))
    );
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

/// The lookup reads `TARGET` once. The second read stores the prompt before placement.
struct StoresAtItsSecondNumber<'a>(StoresAtItsSecondRead<'a>);

impl HeaderRead for StoresAtItsSecondNumber<'_> {
    fn header(&self, name: &str) -> Option<&[u8]> {
        if name == TARGET {
            self.0.read();
        }
        None
    }
}

/// Both the cold and named profiles use the plain ring so both reads occur even without a number.
#[test]
fn one_estimate_stands_for_a_named_requests_call_beside_a_target_source() {
    let (engine, index) = named_over([RING; 2], [ALLOWED, ""], NUMBERED);
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let other: Vec<u32> = (50_000..50_160).collect();
    prompt_entry::stores(engine, &index, list[1].as_ref(), &other);
    let long: Vec<u32> = (0..1_600).collect();
    let headers = StoresAtItsSecondNumber(StoresAtItsSecondRead {
        engine,
        index: &index,
        holder: list[1].as_ref(),
        tokens: &long,
        reads: Cell::new(0),
    });
    let moved = named(engine, &members, Some(&headers), &long, "moved");
    assert_eq!(moved, ("turns", Some(0)));
    assert!(
        headers.0.reads.get() >= 2,
        "the placing read the target header behind the lookup"
    );
    assert_eq!(
        named(engine, &members, None, &long, "held"),
        ("warm", Some(1))
    );
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

/// Even an out-of-range target leaves the locked, non-ring `warm` rotation in force.
#[test]
fn a_named_request_with_the_target_header_follows_its_estimated_binding() {
    let (engine, index) = named_by_estimate(ALLOWED, "", NUMBERED);
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let long: Vec<u32> = (0..1_600).collect();
    prompt_entry::stores(engine, &index, list[2].as_ref(), &long);
    assert_eq!(
        named(engine, &members, None, &long, "held"),
        ("warm", Some(1))
    );
    let mut turns = Vec::new();
    for (turn, number) in ["3", "0", "1", "4"].into_iter().enumerate() {
        let id = format!("numbered-{turn}");
        let carried = [(TARGET, number)];
        let mut request = PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()));
        request.prompt.tokens = Some(&long);
        request.request_id = Some(&id);
        request.headers = &carried;
        let placed = engine.place_overriding(&request, b"turns");
        let (at, profile) = overriding::went(&list, placed);
        turns.push(at);
        let record = engine.explained(id.as_bytes());
        let binding = record.expect("the decision is kept").binding;
        assert_eq!((profile, binding), ("warm", Some(1)), "{number}");
    }
    assert!(overriding::rotates(&turns), "{turns:?}");
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

/// Without the tenant cap, both requests would bypass admission at their stated priority.
#[test]
fn a_named_request_its_estimate_placed_is_cut_to_its_tenants_band() {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,"explain":{"sample":1},
        "profiles":{
          "cold":{"filter":["healthy"],"pick":"round-robin"},
          "warm":{"filter":["healthy"],"pick":"round-robin"},
          "turns":{"filter":["healthy"],"pick":"round-robin"}},
        "admissions":{"batch":{
          "load_limits":{"single":[{"limit":1,"metrics":[{"name":"sent.requests"}]}]},
          "scheduler":{"mode":"enforce","retry_after_s":{"min":1,"max":2},
            "queues":[{"priority":-1,"size":8,"timeout_ms":1000}]}}},
        "tenants":{"acme":{"max_priority":-100}},
        "bindings":[
          {"match":{"model":"*","uncached_tokens":{"min":512}},"profile":"cold",
           "override":"allowed","admission":"batch"},
          {"match":{"model":"*"},"profile":"warm"}]}"#;
    let document: PolicySpec = serde_json::from_str(text).expect("a well-formed document");
    let catalog = StageRegistry::builtin()
        .asking_by_placing_calls()
        .naming_profiles()
        .stating_tenants()
        .holding_requests();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    let engine = InProcess::new(applied.expect("the document validates"));
    let host = Hands(Arc::new(ChainIndex::new()));
    engine.affinity.set_indexes(Arc::new(host));
    let engine = hosted(engine);
    // One worker of one send: the load limit's ceiling is one.
    let members = PublishedList::new(pool(1));
    let long: Vec<u32> = (0..1_600).collect();
    let named = |id: &'static str| {
        let mut request = PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()));
        request.prompt.tokens = Some(&long);
        request.request_id = Some(id);
        (request.tenant, request.priority) = (Some("acme"), 9);
        engine.place_overriding(&request, b"turns")
    };
    let cuts = || engine.band_cuts.load(atomic::Ordering::Relaxed);
    let fitted = named("fits").expect("room");
    let record = engine.explained(b"fits").expect("the decision is kept");
    assert_eq!((fitted.profile, record.binding), ("turns", Some(0)));
    assert_eq!(cuts(), 1, "cut at its first decision");
    let waits = named("waits").map(|_| ());
    assert!(
        matches!(waits, Err(Unplaced::Held(_))),
        "the load limit is full in the cut band: {waits:?}"
    );
    assert_eq!(cuts(), 2, "held at its first decision");
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}
