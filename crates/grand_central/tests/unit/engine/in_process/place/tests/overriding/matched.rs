//! The first binding that matches every field decides whether `place_overriding` honors a name.
//! Overrides are locked by default. A locked binding ignores even an unknown name.
//! For an override, lookup and the decision under the named spec must find the same binding.

use super::*;
use crate::engine::view::fingerprint;

/// Sample every decision so `asked` can check the binding as well as the profile.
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

const FIRST_ALLOWED: &str = r#""profile": "first", "override": "allowed""#;

const SHADE: &str = r#""profile": "shade""#;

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

/// With both bindings unlocked, one binding's own profile can override the other's.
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

/// An unknown name declines the request before any decision when the binding allows overrides.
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

/// Recheck holder rows for the model after substituting the named profile in the matched binding.
#[test]
fn a_name_that_would_read_the_holders_by_rows_of_its_own_declines_the_request() {
    // Here removing the last scorer preserves holder rows. Changing filters gives `apart` its own.
    // Unbound `apart` counts for no model. Under `naming`, it can replace the long profile only
    // if the short profile needs no holders or uses the same rows.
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
    let short = asked(engine, &members, 7, Some("apart"), "short");
    assert_eq!(short, Ok(("alike", Some(1))));

    let engine = hosted(naming(&matched("turns").0));
    let members = PublishedList::new(pool(4));
    let taken = asked(engine, &members, 8, Some("apart"), "apart");
    assert_eq!(taken, Ok(("apart", Some(0))));

    // For these single requests, placing calls read holders per profile, so different rows work.
    let catalog = StageRegistry::builtin()
        .naming_profiles()
        .asking_by_placing_calls();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]);
    let engine = hosted(InProcess::new(spec.expect("the document validates")));
    let members = PublishedList::new(pool(4));
    let taken = asked(engine, &members, 8, Some("apart"), "apart");
    assert_eq!(taken, Ok(("apart", Some(0))));
}

/// An override omits the canary. Naming the binding's own profile still allows the draw.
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

/// The lookup reads headers in the view under the same panic protection as a decision.
#[test]
fn a_header_reader_that_panics_in_the_lookup_costs_its_request_alone() {
    const SHOWN: &str = "x-tier";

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

/// If all bindings are locked, a name must add no lookup. A view header exposes extra reads.
#[test]
fn a_name_under_a_spec_that_says_no_word_asks_the_request_nothing_more() {
    const SHOWN: &str = "x-tier";

    struct Counted(Cell<u32>);

    impl HeaderRead for Counted {
        fn header(&self, name: &str) -> Option<&[u8]> {
            if name == SHOWN {
                self.0.set(self.0.get() + 1);
            }
            None
        }
    }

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

/// The priority cap must let requests reach the binding at 10.
#[test]
fn a_named_requests_binding_is_found_by_each_fact_a_match_reads() {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,"explain":{"sample":1},
        "view":{"headers":["x-tier"]},
        "tenants":{"acme":{},"*":{"max_priority":10}},
        "profiles":{
          "first":{"filter":["healthy"],"pick":"passthrough"},
          "shade":{"filter":["healthy"],"pick":"passthrough"},
          "turns":{"filter":["healthy"],"pick":"round-robin"}},
        "bindings":[
          {"match":{"model":"*","tenant":"acme"},"profile":"first","override":"allowed"},
          {"match":{"model":"*","header":{"name":"x-tier","values":["gold"]}},
           "profile":"first","override":"allowed"},
          {"match":{"model":"*","priority":{"min":10}},"profile":"first","override":"allowed"},
          {"match":{"model":"*","prompt_tokens":{"min":8}},
           "profile":"first","override":"allowed"},
          {"match":{"model":"*"},"profile":"shade"}]}"#;
    let document: PolicySpec = serde_json::from_str(text).expect("the spec parses");
    let catalog = StageRegistry::builtin().naming_profiles().stating_tenants();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    let engine = hosted(InProcess::new(applied.expect("the spec validates")));
    let members = PublishedList::new(pool(4));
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
    let rest = named(Some("other"), 9, &bronze, Some(short.as_str()), "rest");
    assert_eq!(rest, ("shade", Some(4)));

    // Lookup and decision must agree even when the host supplies only a tenant fingerprint.
    let request = PlaceRequest {
        tenant_hash: fingerprint(b"acme"),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let placed = engine.place_overriding(&request, b"turns");
    assert_eq!(placed.expect("a placement").profile, "turns");
}

/// If the model's first binding tests request facts, combine needs across its possible bindings.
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
    // One allowed override includes all profiles. With both locked here, only bound profiles count.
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
