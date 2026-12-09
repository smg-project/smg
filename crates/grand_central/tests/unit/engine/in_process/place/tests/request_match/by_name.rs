//! The cases of a request that names its profile under a document one of
//! whose bindings matches by the request's estimated uncached tokens
//! ([`InProcess::place_overriding`]). The lookup of the binding whose word
//! counts takes the call's one estimate, and the placing behind the name
//! states its count.

use std::cell::Cell;

use super::{
    targets::{NUMBERED, TARGET},
    *,
};

/// The word of a binding that lets a request name its profile.
const ALLOWED: &str = r#","override":"allowed""#;

/// The stages of `cold` and of `turns` in the document of most cases
/// here: a scorer by load, and a rotation.
const STOCK: [&str; 2] = [
    r#""filter":["healthy","not-tried"],"score":["least-requests"],"pick":"best""#,
    r#""filter":["healthy"],"pick":"round-robin""#,
];

/// The stages of the plain hash ring: the one profile under which a
/// request reads the target header.
const RING: &str = r#""filter":["healthy"],"score":["consistent-hash"],"pick":"best""#;

/// Requests of 512 estimated uncached tokens or more under `cold`, every
/// other request under `warm`, each binding with the words `cold` and
/// `warm` add to it, and `turns`, a profile no binding names. The view
/// shows one header, which no binding reads. Every decision is kept as a
/// sample. The engine is that of a host of the placing calls that hands a
/// request's name, over an index of cache events its host hands.
fn named_by_estimate(cold: &str, warm: &str, key: &str) -> (&'static InProcess, Arc<ChainIndex>) {
    named_over(STOCK, [cold, warm], key)
}

/// [`named_by_estimate`] over a document whose profiles `cold` and `turns`
/// hold the stages `first` and `named` write.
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

/// What decided a request of the prompt `tokens` that names `turns` and is
/// kept under `id`: the label of the profile, and the binding its kept
/// record names. `headers` are the request's own, where the case hands
/// some.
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

/// A request that names its profile is decided under the binding its
/// estimated uncached tokens name, and that binding says whether the name
/// counts. Where the binding of cold prompts lets a request name its
/// profile and the other is locked, a prompt no worker holds is decided by
/// the profile it names, under the first binding. A prompt under the
/// bound, and one a worker's events store whole, are the locked binding's,
/// whatever they name. Where the two words stand the other way round, the
/// cold prompt's name counts for nothing and the other two take theirs.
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

/// One estimate stands for a named request's call. The lookup of the
/// binding whose word counts takes it, and the placing behind the name
/// states its count and takes none of its own. Here a worker's events
/// store the prompt between the two, at the second read of the request's
/// headers. The lookup found the first binding, which lets a request name
/// its profile, and the request is decided by the profile it names, under
/// that binding. A placing that took an estimate of its own would read the
/// prompt as held and decide under the locked binding. The next call of
/// the same prompt is the locked binding's, by both.
///
/// The worker whose events store the prompt holds another prompt from the
/// start, so the list's table speaks for it at its first read: a table
/// stands for its second.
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

/// A request's headers that carry none, and that have a worker's cache
/// events store a prompt at the second read of the target header: behind
/// the lookup of a name's binding, which reads that header once, and ahead
/// of the placing.
struct StoresAtItsSecondNumber<'a>(StoresAtItsSecondRead<'a>);

impl HeaderRead for StoresAtItsSecondNumber<'_> {
    fn header(&self, name: &str) -> Option<&[u8]> {
        if name == TARGET {
            self.0.header(name)
        } else {
            None
        }
    }
}

/// One estimate stands for a named request's call under a document that
/// names a target source too. Here the view names one, and the request
/// carries no number. A request reads the target header under the plain
/// hash ring alone, so the first binding's profile and the profile the
/// request names are that ring. The lookup of the binding whose word
/// counts reads the target header once and takes the estimate. A worker's
/// events store the prompt at the second read of that header, ahead of
/// the placing. The lookup found the first binding, and the request is
/// decided by the profile it names under that binding: the placing states
/// the lookup's count. A placing that took an estimate of its own would
/// read the prompt as held and decide under the locked binding, as the
/// next call does.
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

/// A target header leaves the estimate in force under a profile with no
/// ring. A worker holds the prompt whole. With or without the header the
/// estimate finds the locked warm binding. Its rotation places the
/// request even when the number is past the list.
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

/// A named request whose binding its estimate found is cut to its
/// tenant's highest band, as every placed request is. Here the binding of
/// cold prompts lets a request name its profile and names an admission in
/// `enforce`, which holds every band under zero and has room for one send.
/// The section `tenants` holds `acme` to such a band. A request of `acme`
/// states a band over zero and names its profile. The first takes the
/// room and the second is held: the admission judged each in the band it
/// was cut to. Left in the band it stated, neither would be judged. The
/// engine counts each once, at that first decision.
#[test]
fn a_named_request_its_estimate_placed_is_cut_to_its_tenants_band() {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,"explain":{"sample":1},
        "profiles":{
          "cold":{"filter":["healthy"],"pick":"round-robin"},
          "warm":{"filter":["healthy"],"pick":"round-robin"},
          "turns":{"filter":["healthy"],"pick":"round-robin"}},
        "admissions":{"batch":{
          "load_limits":[{"used":{"sent.requests":1},"capacity_per_worker":1}],
          "scheduler":{"mode":"enforce","retry_after_s":{"min":1,"max":2},
            "queues":[{"priority":{"max":-1},"size":8,"timeout_ms":1000}]}}},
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
        .stating_priorities()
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
