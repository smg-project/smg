//! The cases of a request that names its profile under a spec one of whose
//! bindings matches by a fact of the request
//! ([`InProcess::place_overriding`]): the binding that takes the request
//! says whether its name counts.

use super::*;
use crate::engine::view::fingerprint;

/// A spec that matches by a prompt's size, with every decision kept as a
/// sample: prompts of eight tokens or more under the first binding, every
/// other request under the second, each written as its text says. `first`
/// takes the first worker of the list, `shade` is `first` under another
/// name, and `turns` takes the next worker in rotation.
fn by_size(long: &str, short: &str) -> PolicySpec {
    let text = format!(
        r#"{{
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "explain": {{ "sample": 1 }},
            "profiles": {{
                "first": {{ "filter": ["healthy"], "pick": "passthrough" }},
                "shade": {{ "filter": ["healthy"], "pick": "passthrough" }},
                "turns": {{ "filter": ["healthy"], "pick": "round-robin" }}
            }},
            "bindings": [
                {{ "match": {{ "model": "*", "prompt_tokens": {{ "min": 8 }} }}, {long} }},
                {{ "match": {{ "model": "*" }}, {short} }}
            ]
        }}"#
    );
    serde_json::from_str(&text).expect("the spec parses")
}

/// A binding of `first` that lets a request name its profile.
const FIRST_ALLOWED: &str = r#""profile": "first", "override": "allowed""#;

/// A binding of `shade` that says nothing of a name: it is locked.
const SHADE: &str = r#""profile": "shade""#;

/// What decided a request of `tokens` prompt tokens that names `name`, or
/// names none and takes the plain call: the label of the profile, and the
/// binding the kept record of its decision names.
fn asked(
    engine: &'static InProcess,
    members: &PublishedList,
    tokens: usize,
    name: Option<&str>,
    id: &str,
) -> Result<(&'static str, Option<u32>), Unplaced> {
    let ids = [7; 8];
    let request = PlaceRequest {
        prompt: Prompt {
            tokens: Some(&ids[..tokens]),
            ..Prompt::NONE
        },
        request_id: Some(id),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let placed = match name {
        Some(name) => engine.place_overriding(&request, name.as_bytes()),
        None => engine.place(&request),
    };
    let profile = placed?.profile;
    let record = engine.explained(id.as_bytes());
    Ok((profile, record.expect("the decision is kept").binding))
}

/// Under a spec that matches by a fact of the request, the binding whose
/// word counts is the one that takes the request: the first in the spec's
/// order whose every field holds for it. Here a long prompt's binding lets
/// a request name its profile and a short prompt's does not. A long prompt
/// that names `turns` is decided by `turns` under its own binding: the
/// call finds that binding by the request, and the decision finds the same
/// one again under the spec held for the name. A short prompt's name is
/// ignored, whatever it is. A request that names none is decided by its
/// binding's own profile.
#[test]
fn a_named_request_is_decided_under_the_binding_that_takes_it() {
    let engine = hosted(naming(&by_size(FIRST_ALLOWED, SHADE)));
    let members = PublishedList::new(pool(4));
    let asked = |tokens, name, id: &str| asked(engine, &members, tokens, name, id);
    assert_eq!(asked(8, None, "long"), Ok(("first", Some(0))));
    assert_eq!(asked(7, None, "short"), Ok(("shade", Some(1))));
    for turn in 0..4 {
        let long = asked(8, Some("turns"), &format!("long-{turn}"));
        assert_eq!(long, Ok(("turns", Some(0))), "turn {turn}");
        let short = asked(7, Some("turns"), &format!("short-{turn}"));
        assert_eq!(short, Ok(("shade", Some(1))), "turn {turn}");
    }
}

/// Where both bindings say the word, each request's name is taken under
/// its own binding. A name that is one binding's own profile names nothing
/// there, and names another profile under the other binding.
#[test]
fn each_binding_takes_a_name_for_the_requests_it_takes() {
    let short = r#""profile": "shade", "override": "allowed""#;
    let engine = hosted(naming(&by_size(FIRST_ALLOWED, short)));
    let members = PublishedList::new(pool(4));
    for name in ["turns", "shade", "first"] {
        let long = asked(engine, &members, 8, Some(name), &format!("long-{name}"));
        assert_eq!(long, Ok((name, Some(0))), "a long prompt names {name}");
        let short = asked(engine, &members, 7, Some(name), &format!("short-{name}"));
        assert_eq!(short, Ok((name, Some(1))), "a short prompt names {name}");
    }
}

/// A name the binding that takes the request cannot take declines it under
/// the engine's own name, and nothing is decided. Here that is a name no
/// profile of the spec bears. The rule on a hash ring beside a match holds
/// a profile bound or not: it refuses the spec itself, and no name's
/// alone. A request the locked binding takes is placed, whatever it names.
#[test]
fn a_name_the_taking_binding_cannot_take_declines_the_request() {
    let engine = hosted(naming(&by_size(FIRST_ALLOWED, SHADE)));
    let members = PublishedList::new(pool(4));
    let declined = asked(engine, &members, 8, Some("nobody"), "long");
    assert_eq!(declined.err(), Some(DECLINED));
    assert!(engine.explained(b"long").is_none(), "nothing was decided");
    let placed = asked(engine, &members, 7, Some("nobody"), "short");
    assert_eq!(placed, Ok(("shade", Some(1))));
}

/// The rule on a second profile that reads who holds a prompt is asked of
/// each name's spec: the spec in force with the taking binding's profile
/// written as the name. Here a long prompt's binding names the
/// `cache_aware` preset's profile and lets a request name its own. A
/// short prompt's binding names `alike`: that profile less its last
/// scorer, which is named the same rows. `apart` holds a naming to one
/// filter alone and no binding names it, so it counts for no model and
/// the spec stands. A long prompt that names `alike` or `turns` is
/// decided by that profile. One that names `apart` is declined, and
/// nothing is decided: under that name one model's requests would read
/// who holds a prompt by rows of two kinds. Where the short prompt's
/// binding reads no holder, `apart` would be the model's one such
/// profile, and the name is taken.
#[test]
fn a_name_that_would_read_the_holders_by_rows_of_its_own_declines_the_request() {
    // The preset's spec matched by size: long prompts under the preset's
    // own profile, whose binding says the word, and the rest under `short`.
    let matched = |short: &str| {
        let mut document = PolicySpec::preset("cache_aware").expect("a built-in preset");
        document.generation = 1;
        let Some(ProfileNames::One(own)) = document.bindings[0].profile.clone() else {
            panic!("expected one profile");
        };
        let held = document.profiles[&own].clone();
        let mut alike = held.clone();
        assert!(alike.score.pop().is_some());
        let mut apart = held;
        assert!(apart.filter.len() > 1);
        apart.filter.truncate(1);
        let long = format!(r#""profile": "{own}", "override": "allowed""#);
        let sized = by_size(&long, &format!(r#""profile": "{short}""#));
        document.explain = sized.explain;
        document.profiles.extend(sized.profiles);
        document.profiles.insert("alike".to_owned(), alike);
        document.profiles.insert("apart".to_owned(), apart);
        document.bindings = sized.bindings;
        (document, own)
    };

    let (document, own) = matched("alike");
    let engine = hosted(naming(&document));
    let members = PublishedList::new(pool(4));
    let long = |name, id: &str| asked(engine, &members, 8, name, id);
    assert_eq!(long(None, "own"), Ok((own.as_str(), Some(0))));
    assert_eq!(long(Some("alike"), "alike"), Ok(("alike", Some(0))));
    assert_eq!(long(Some("turns"), "turns"), Ok(("turns", Some(0))));
    assert_eq!(long(Some("apart"), "apart").err(), Some(DECLINED));
    assert!(engine.explained(b"apart").is_none(), "nothing was decided");
    // The locked binding ignores the name.
    let short = asked(engine, &members, 7, Some("apart"), "short");
    assert_eq!(short, Ok(("alike", Some(1))));

    let engine = hosted(naming(&matched("turns").0));
    let members = PublishedList::new(pool(4));
    let taken = asked(engine, &members, 8, Some("apart"), "apart");
    assert_eq!(taken, Ok(("apart", Some(0))));

    // A host of the placing calls reads holders by the profile, and its
    // catalog says so in their sum. There the name is taken beside
    // `alike`, and `apart` decides the long prompt over rows of its own.
    let catalog = StageRegistry::builtin()
        .naming_profiles()
        .asking_by_placing_calls();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]);
    let engine = hosted(InProcess::new(spec.expect("the document validates")));
    let members = PublishedList::new(pool(4));
    let taken = asked(engine, &members, 8, Some("apart"), "apart");
    assert_eq!(taken, Ok(("apart", Some(0))));
}

/// A binding beside a match may name a canary and say the word. Its canary
/// draws no request that names another profile: the spec held for a name
/// leaves the canary out, and the decision finds the request's binding
/// there with no canary to ask. A request that names none, or its
/// binding's own profile, is the canary's as any request is: here the
/// canary takes every one of them.
#[test]
fn a_canary_beside_a_match_draws_no_request_that_names_another_profile() {
    let long = r#""profile": "first", "override": "allowed",
        "canary": { "profile": "shade", "percent": 100 }"#;
    let engine = hosted(naming(&by_size(long, r#""profile": "turns""#)));
    let members = PublishedList::new(pool(4));
    let asked = |name, id: &str| asked(engine, &members, 8, name, id);
    assert_eq!(asked(None, "plain"), Ok(("shade", Some(0))));
    assert_eq!(asked(Some("first"), "own"), Ok(("shade", Some(0))));
    assert_eq!(asked(Some("turns"), "named"), Ok(("turns", Some(0))));
}

/// A header reader that panics while the call finds a named request's
/// binding costs that request alone. The call reads the request for that
/// lookup under the engine's catch, as its decision is made: it answers a
/// fault, the engine counts it as a decision's, and the next request is
/// placed. The spec's view shows a stage one header, so the lookup reads
/// it, as a match may ask it.
#[test]
fn a_header_reader_that_panics_in_the_lookup_costs_its_request_alone() {
    /// The header the spec's view shows.
    const SHOWN: &str = "x-tier";

    /// Headers whose read of the shown header panics.
    struct Panics;

    impl HeaderRead for Panics {
        fn header(&self, name: &str) -> Option<&[u8]> {
            assert_ne!(name, SHOWN, "the case's reader panics here");
            None
        }
    }

    let mut document = by_size(FIRST_ALLOWED, SHADE);
    document.view.headers = vec![SHOWN.to_owned()];
    let engine = hosted(naming(&document));
    let members = PublishedList::new(pool(4));
    let ids = [7; 8];
    let request = PlaceRequest {
        prompt: Prompt {
            tokens: Some(&ids),
            ..Prompt::NONE
        },
        headers: &Panics,
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let faults = engine.faults();
    let answer = engine.place_overriding(&request, b"turns").err();
    let faulted = Unplaced::Refused(DecisionRefused::Faulted);
    assert_eq!(answer, Some(faulted), "the reader's panic is caught");
    assert_eq!(engine.faults(), faults + 1, "counted as a decision's");
    let next = asked(engine, &members, 8, Some("turns"), "next");
    assert_eq!(next, Ok(("turns", Some(0))), "the next request is placed");
}

/// The call looks a named request's binding up only under a spec a binding
/// of which says the word. Under a spec that matches by a fact of the
/// request and says the word nowhere, a name is ignored whichever binding
/// takes the request, and the call asks the request nothing for it: a
/// header the spec's view shows is read as often as the plain call reads
/// it. Under the word the lookup reads that header too, so the reader's
/// count would show a lookup.
#[test]
fn a_name_under_a_spec_that_says_no_word_asks_the_request_nothing_more() {
    /// The header the spec's view shows.
    const SHOWN: &str = "x-tier";

    /// Headers that count the reads of the shown header.
    struct Counted(Cell<u32>);

    impl HeaderRead for Counted {
        fn header(&self, name: &str) -> Option<&[u8]> {
            if name == SHOWN {
                self.0.set(self.0.get() + 1);
            }
            None
        }
    }

    // What decided one long prompt under a spec whose first binding is
    // written as `long`, by the plain call or under the name `turns`, and
    // the reads of the shown header it cost.
    let reads = |long: &str, named: bool| {
        let mut document = by_size(long, SHADE);
        document.view.headers = vec![SHOWN.to_owned()];
        let engine = hosted(naming(&document));
        let members = PublishedList::new(pool(4));
        let (ids, headers) = ([7; 8], Counted(Cell::new(0)));
        let request = PlaceRequest {
            prompt: Prompt {
                tokens: Some(&ids),
                ..Prompt::NONE
            },
            headers: &headers,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let placed = if named {
            engine.place_overriding(&request, b"turns")
        } else {
            engine.place(&request)
        };
        let profile = placed.expect("a placement").profile;
        (profile, headers.0.get())
    };
    let locked = r#""profile": "first""#;
    let plain = reads(locked, false);
    assert_eq!(plain.0, "first");
    assert_eq!(reads(locked, true), plain, "nothing is asked for the name");
    let (profile, read) = reads(FIRST_ALLOWED, true);
    assert_eq!(profile, "turns");
    assert!(read > plain.1, "{read} reads under the word, {plain:?}");
}

/// The call finds a named request's binding by every fact a match reads,
/// as the request's host states each: its tenant, a header of the view,
/// its priority band and the size of a prompt, here one of text. Each of
/// the first four bindings asks one of them and says the word, and the
/// last takes the rest and is locked. A request one of the four takes is
/// decided by the profile it names, under that binding. A request that
/// states none of the four falls to the last, and its name is ignored.
/// The host is one that states a tenant and a band. A tenant it states by
/// the fingerprint alone finds the tenant's binding too.
#[test]
fn a_named_requests_binding_is_found_by_each_fact_a_match_reads() {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,"explain":{"sample":1},
        "view":{"headers":["x-tier"]},
        "profiles":{
          "first":{"filter":["healthy"],"pick":"passthrough"},
          "shade":{"filter":["healthy"],"pick":"passthrough"},
          "turns":{"filter":["healthy"],"pick":"round-robin"}},
        "tenants":{"acme":{}},
        "bindings":[
          {"match":{"model":"*","tenant":"acme"},"profile":"first","override":"allowed"},
          {"match":{"model":"*","header":{"name":"x-tier","values":["gold"]}},
           "profile":"first","override":"allowed"},
          {"match":{"model":"*","priority":{"min":10}},"profile":"first","override":"allowed"},
          {"match":{"model":"*","prompt_tokens":{"min":8}},
           "profile":"first","override":"allowed"},
          {"match":{"model":"*"},"profile":"shade"}]}"#;
    let document: PolicySpec = serde_json::from_str(text).expect("the spec parses");
    let catalog = StageRegistry::builtin()
        .naming_profiles()
        .stating_tenants()
        .stating_priorities();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    let engine = hosted(InProcess::new(applied.expect("the spec validates")));
    let members = PublishedList::new(pool(4));
    // What decided one request that names `turns`, and under which binding.
    let named = |tenant: Option<&str>,
                 priority: i32,
                 headers: &dyn HeaderRead,
                 text: Option<&str>,
                 id: &str| {
        let request = PlaceRequest {
            tenant,
            priority,
            headers,
            prompt: Prompt {
                text,
                ..Prompt::NONE
            },
            request_id: Some(id),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let placed = engine.place_overriding(&request, b"turns");
        let profile = placed.expect("a placement").profile;
        let record = engine.explained(id.as_bytes());
        (profile, record.expect("the decision is kept").binding)
    };
    let (gold, bronze) = ([("x-tier", "gold")], [("x-tier", "bronze")]);
    let (long, short) = ("x".repeat(32), "x".repeat(31));
    let by_tenant = named(Some("acme"), 0, &(), None, "tenant");
    assert_eq!(by_tenant, ("turns", Some(0)));
    let by_header = named(None, 0, &gold, None, "header");
    assert_eq!(by_header, ("turns", Some(1)));
    let by_band = named(None, 10, &(), None, "band");
    assert_eq!(by_band, ("turns", Some(2)));
    let by_size = named(None, 0, &(), Some(long.as_str()), "size");
    assert_eq!(by_size, ("turns", Some(3)));
    // None of the four takes this one: the locked binding ignores its name.
    let rest = named(Some("other"), 9, &bronze, Some(short.as_str()), "rest");
    assert_eq!(rest, ("shade", Some(4)));

    // A host that holds a tenant's fingerprint alone states that: the
    // lookup finds the tenant's binding by it, as the decision does.
    let request = PlaceRequest {
        tenant_hash: fingerprint(b"acme"),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let placed = engine.place_overriding(&request, b"turns");
    assert_eq!(placed.expect("a placement").profile, "turns");
}

/// The spec in force says what a named request reads, beside a match too.
/// No one binding answers for a model whose first binding asks a fact of
/// the request, so the engine answers for the model with the reads of
/// every binding its requests can take. Where one of them lets a request
/// name its profile, that answer holds every profile's needs. Here that is
/// the `cache_aware` preset's profile, which reads who holds a prompt and
/// which no binding names: the answer for the model holds what the spec
/// held for that name reads. The same spec with the binding locked says
/// its bindings' own profiles' needs alone.
#[test]
fn the_spec_in_force_says_what_a_named_request_reads_beside_a_match() {
    let document = |long: &str| {
        let mut document = PolicySpec::preset("cache_aware").expect("a built-in preset");
        document.generation = 1;
        let matched = by_size(long, SHADE);
        document.profiles.extend(matched.profiles);
        document.bindings = matched.bindings;
        naming(&document)
    };
    // What the spec in force answers for the model and for the phase, with
    // every profile's needs and what the spec held for a name answers.
    let said = |host: &InProcess| {
        let in_force = host.in_force();
        let engine = in_force.spec.engine();
        let profiles = engine.profiles().iter();
        let every = profiles.fold(Needs::default(), |all, profile| all.or(profile.needs()));
        let named = in_force.named(0, b"cache_aware").ok().flatten();
        let named = named.and_then(|(named, _)| named);
        let named = named.map(|named| named.spec.engine().needs_for(MODEL, Phase::Single));
        let answers = [
            engine.needs_for(MODEL, Phase::Single),
            engine.needs_for_phase(Phase::Single),
        ];
        (answers, every, named)
    };

    let (answers, every, named) = said(&document(FIRST_ALLOWED));
    let named = named.expect("the binding takes the name");
    assert!(every.affinity && named.affinity, "{every:?}, {named:?}");
    for answer in answers {
        assert_eq!(
            answer.or(every),
            answer,
            "every profile a request could name"
        );
        assert_eq!(answer.or(named), answer, "what the named decision reads");
    }

    let (answers, _, named) = said(&document(r#""profile": "first""#));
    assert!(named.is_none(), "a locked binding holds no spec for a name");
    assert!(answers.iter().all(|answer| !answer.affinity), "{answers:?}");
}
