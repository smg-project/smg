//! The cases of a request that names its profile under a document one of
//! whose bindings matches by the request's estimated uncached tokens
//! ([`InProcess::place_overriding`]). The lookup of the binding whose word
//! counts takes the call's one estimate, and the placing behind the name
//! states its count.

use std::cell::Cell;

use super::*;

/// The word of a binding that lets a request name its profile.
const ALLOWED: &str = r#","override":"allowed""#;

/// Requests of 512 estimated uncached tokens or more under `cold`, every
/// other request under `warm`, each binding with the words `cold` and
/// `warm` add to it, and `turns`, a profile no binding names. The view
/// shows one header, which no binding reads. Every decision is kept as a
/// sample. The engine is that of a host of the placing calls that hands a
/// request's name, over an index of cache events its host hands.
fn named_by_estimate(cold: &str, warm: &str) -> (&'static InProcess, Arc<ChainIndex>) {
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,"explain":{{"sample":1}},
        "view":{{"headers":["x-tier"]}},
        "profiles":{{
          "cold":{{"filter":["healthy","not-tried"],"score":["least-requests"],"pick":"best"}},
          "warm":{{"filter":["healthy","not-overloaded","not-tried"],"pick":"round-robin"}},
          "turns":{{"filter":["healthy"],"pick":"round-robin"}}}},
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
        let (engine, index) = named_by_estimate(cold, warm);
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
    let (engine, index) = named_by_estimate(ALLOWED, "");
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
