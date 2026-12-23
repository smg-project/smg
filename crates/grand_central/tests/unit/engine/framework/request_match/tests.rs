use super::{
    super::{DecisionScope, Engine, Filter, HoldersNamed, InTheWay, NotAlone, Place},
    HeaderAsked, RequestMatch, Tenant,
};
use crate::{
    document::spec::{KeySourceSpec, Needs, PolicySpec, ProfileSpec, RoutingKeySpec, SpecError},
    engine::{
        decision::{Decision, ShedReason, BINDING},
        view::{
            fingerprint, Candidate, Constraints, Header, Health, Identity, Phase, PoolFacts,
            RequestFacts, WorkerId,
        },
        Scratch,
    },
    stages::{lifecycle::Lifecycle, registry::StageRegistry},
};

mod holders;
mod pairs;
mod rings;
mod shadows;
#[cfg(feature = "in-process")]
mod tenant_bands;

/// Indices follow name order. `first` reads load reports. The other two need no host inputs.
fn document(bindings: &str) -> PolicySpec {
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","profiles":{{
            "first":{{"filter":["healthy","not-overloaded"],"score":["least-load"],"pick":"best"}},
            "second":{{"filter":["healthy","not-overloaded"],"pick":"passthrough"}},
            "third":{{"filter":["healthy","not-overloaded"],"pick":"random"}}}},
            "bindings":[{bindings}]}}"#
    );
    let mut document: PolicySpec = serde_json::from_str(&text).expect("a well-formed document");
    for binding in &document.bindings {
        let canary = binding.canary.iter().flat_map(|canary| &canary.tenants);
        for tenant in binding.matcher.tenant.iter().chain(canary) {
            document.tenants.entry(tenant.clone()).or_default();
        }
    }
    document
}

fn engine_of(bindings: &str) -> Engine {
    document(bindings)
        .validate()
        .expect("the document validates")
}

fn stating() -> StageRegistry {
    StageRegistry::builtin().stating_tenants()
}

fn engine_stating(bindings: &str) -> Engine {
    let document = document(bindings);
    let engine = document.validate_in(&stating(), &[]);
    engine.expect("the document validates")
}

#[cfg(feature = "in-process")]
fn uncapped(mut document: PolicySpec) -> PolicySpec {
    use crate::document::spec::TenantSpec;

    let highest = TenantSpec {
        max_priority: Some(i32::MAX),
        ..Default::default()
    };
    document.tenants.insert("*".to_owned(), highest);
    document
}

const BY_SIZE: &str = r#"
    {"match":{"model":"chat-*","prompt_tokens":{"min":4096}},"profile":"first"},
    {"match":{"model":"chat-*"},"profile":"second"},
    {"match":{"model":"*"},"profile":"third"}"#;

fn pool() -> [Candidate; 3] {
    [0, 1, 2].map(|position| Candidate {
        position,
        id: WorkerId(100 + u64::from(position)),
        key: 100 + position,
        health: Health {
            healthy: true,
            ..Health::default()
        },
        ..Candidate::default()
    })
}

fn decide(engine: &Engine, facts: &RequestFacts<'_>) -> Decision {
    let (pool, cx) = (pool(), Constraints::default());
    engine.decide(
        facts,
        &PoolFacts::default(),
        &pool,
        &cx,
        &mut Scratch::new(),
    )
}

fn decided_by(engine: &Engine, model: &str, tokens: u32) -> Option<u16> {
    let facts = RequestFacts {
        model,
        prompt_tokens: tokens,
        ..RequestFacts::default()
    };
    profile_of(engine, &facts)
}

fn profile_of(engine: &Engine, facts: &RequestFacts<'_>) -> Option<u16> {
    match decide(engine, facts) {
        Decision::Pick(pick) => Some(pick.trace.profile),
        Decision::Shed(shed) => {
            assert_eq!(
                (shed.reason, shed.emptied_by),
                (ShedReason::PolicyDeclined, BINDING)
            );
            None
        }
        Decision::Queue(queue) => panic!("neither a pick nor a shed: {queue:?}"),
    }
}

#[test]
fn a_binding_takes_the_requests_whose_prompt_size_lies_in_its_bounds() {
    let engine = engine_of(BY_SIZE);
    for (tokens, profile) in [(0, 1), (4095, 1), (4096, 0), (4097, 0), (u32::MAX, 0)] {
        assert_eq!(
            decided_by(&engine, "chat-1", tokens),
            Some(profile),
            "{tokens}"
        );
    }
    for tokens in [0, 4096] {
        assert_eq!(decided_by(&engine, "embed-1", tokens), Some(2), "{tokens}");
    }

    let both = engine_of(
        r#"{"match":{"prompt_tokens":{"min":100,"max":200}},"profile":"first"},
           {"match":{"prompt_tokens":{"max":0}},"profile":"second"}"#,
    );
    for (tokens, profile) in [
        (0, Some(1)),
        (1, None),
        (99, None),
        (100, Some(0)),
        (200, Some(0)),
        (201, None),
    ] {
        assert_eq!(decided_by(&both, "m", tokens), profile, "{tokens}");
    }
}

/// Stages and matchers use token count, bytes / 4 for text alone or zero for no prompt.
#[test]
fn a_request_of_text_is_sized_by_its_bytes_over_four() {
    let engine = engine_of(BY_SIZE);
    let by_bytes = |bytes: u32| {
        let facts = RequestFacts {
            model: "chat-1",
            prompt_bytes: bytes,
            ..RequestFacts::default()
        };
        assert_eq!(facts.prompt_size(), bytes / 4);
        decide(&engine, &facts)
            .pick()
            .map(|pick| pick.trace.profile)
    };
    assert_eq!(by_bytes(4 * 4096 - 1), Some(1));
    assert_eq!(by_bytes(4 * 4096), Some(0));
    assert_eq!(by_bytes(0), Some(1));
}

fn estimating() -> StageRegistry {
    StageRegistry::builtin().estimating_uncached_tokens()
}

/// Subtract the held prefix's tokens from prompt size, flooring at zero.
#[test]
fn a_binding_takes_the_requests_whose_estimate_lies_in_its_bounds() {
    let by_estimate = |bindings: &str| {
        let engine = document(bindings).validate_in(&estimating(), &[]);
        engine.expect("the document validates")
    };
    let decided = |engine: &Engine, model: &str, size: u32, uncached: u32| {
        let facts = RequestFacts {
            model,
            prompt_tokens: size,
            held_tokens: size - uncached,
            ..RequestFacts::default()
        };
        assert_eq!(facts.uncached_tokens(), uncached);
        profile_of(engine, &facts)
    };
    let engine = by_estimate(
        r#"{"match":{"model":"chat-*","uncached_tokens":{"min":4096}},"profile":"first"},
           {"match":{"model":"chat-*"},"profile":"second"},
           {"match":{"model":"*"},"profile":"third"}"#,
    );
    for (uncached, profile) in [(0, 1), (4095, 1), (4096, 0), (4097, 0), (8192, 0)] {
        let by = decided(&engine, "chat-1", 8192, uncached);
        assert_eq!(by, Some(profile), "{uncached}");
    }
    for uncached in [0, 8192] {
        let by = decided(&engine, "embed-1", 8192, uncached);
        assert_eq!(by, Some(2), "{uncached}");
    }
    // The block size is the stating call's own: the estimate reads none.
    let estimate = |size: u32, block_size: u32, held_tokens: u32| {
        let facts = RequestFacts {
            prompt_tokens: size,
            block_size,
            held_tokens,
            ..RequestFacts::default()
        };
        facts.uncached_tokens()
    };
    assert_eq!(estimate(4_000, 64, 3_840), 160);
    assert_eq!(estimate(4_000, 16, 3_840), 160);
    assert_eq!(estimate(4_000, 64, 0), 4_000);
    assert_eq!(estimate(4_000, 64, 4_032), 0);
    assert_eq!(engine.binding_position("chat-1", Phase::Single), None);
    let needs = engine.needs();
    assert!(
        needs.prompt_size && needs.token_hashes && needs.text_hashes,
        "{needs:?}"
    );
    let unread = engine_of(BY_SIZE).needs();
    assert!(!unread.token_hashes && !unread.text_hashes, "{unread:?}");

    let both = by_estimate(
        r#"{"match":{"uncached_tokens":{"min":100,"max":200}},"profile":"first"},
           {"match":{"uncached_tokens":{"max":0}},"profile":"second"},
           {"match":{"prompt_tokens":{"min":1000},"uncached_tokens":{"max":50}},
            "profile":"third"}"#,
    );
    for (size, uncached, profile) in [
        (300, 0, Some(1)),
        (300, 1, None),
        (300, 99, None),
        (300, 100, Some(0)),
        (300, 200, Some(0)),
        (300, 201, None),
        (1000, 50, Some(2)),
        (999, 50, None),
        (1000, 51, None),
    ] {
        let by = decided(&both, "m", size, uncached);
        assert_eq!(by, profile, "{size} tokens, {uncached} uncached");
    }
}

#[cfg(feature = "in-process")]
#[test]
fn the_engine_says_whether_a_binding_matches_by_the_estimate() {
    let estimated = document(
        r#"{"match":{"uncached_tokens":{"max":512}},"profile":"first"},
           {"match":{"model":"*"},"profile":"second"}"#,
    );
    let engine = estimated.validate_in(&estimating(), &[]);
    assert!(engine
        .expect("the document validates")
        .matches_by_estimate());
    for bindings in [BY_SIZE, r#"{"match":{"model":"*"},"profile":"first"}"#] {
        let engine = document(bindings).validate_in(&estimating(), &[]);
        let engine = engine.expect("the document validates");
        assert!(!engine.matches_by_estimate(), "{bindings}");
    }
}

fn estimate_field(at: usize) -> String {
    format!("bindings[{at}].match.uncached_tokens")
}

#[test]
fn a_match_by_the_estimate_is_refused_where_no_estimate_is_taken() {
    let estimated = r#"{"match":{"model":"m","uncached_tokens":{"min":1}},"profile":"first"}"#;
    let stock = StageRegistry::builtin();
    assert_eq!(
        lacks_in(&document(estimated), &stock),
        Some((estimate_field(0), "the uncached-tokens matcher"))
    );
    let said = document(estimated).validate().err();
    assert_eq!(
        said.map(|refusal| refusal.to_string()).as_deref(),
        Some("bindings[0].match.uncached_tokens: the uncached-tokens matcher is not in this build")
    );
    assert_eq!(lacks_in(&document(estimated), &estimating()), None);
    let second = format!(r#"{{"match":{{"model":"other"}},"profile":"second"}},{estimated}"#);
    assert_eq!(
        lacks_in(&document(&second), &stock),
        Some((estimate_field(1), "the uncached-tokens matcher"))
    );
    let pair = r#""plan":"pd-pair","profile":{"prefill":"first","decode":"second"}"#;
    let epd = r#""plan":"epd","profile":{"encode":"first","prefill":"second","decode":"third"}"#;
    let sided =
        |plan: &str| format!(r#"{{"match":{{"model":"m","uncached_tokens":{{"min":1}}}},{plan}}}"#);
    for plan in [pair, epd] {
        assert_eq!(lacks_in(&document(&sided(plan)), &estimating()), None);
    }
    // An unsupported estimate field does not enable request matching, so its error precedes
    // the earlier binding's match-specific shadow error.
    let shadowed = r#"{"match":{"model":"other"},"profile":"second","shadow":"held"}"#;
    let mut behind = document(&format!("{shadowed},{estimated}"));
    behind.profiles.insert("held".to_owned(), aware());
    assert_eq!(
        lacks_in(&behind, &stock),
        Some((estimate_field(1), "the uncached-tokens matcher"))
    );
    assert_eq!(
        lacks_in(&behind, &estimating()),
        Some((
            "bindings[0].shadow".to_owned(),
            "a shadow that reads who holds a prompt in a document that matches by a fact of the request"
        ))
    );
    // Check for crossed token bounds before checking host support for estimates.
    let crossed = |field: &str| {
        let binding = format!(r#"{{"match":{{"{field}":{{"min":2,"max":1}}}},"profile":"first"}}"#);
        document(&binding).validate_in(&estimating(), &[]).err()
    };
    let by_size = crossed("prompt_tokens").map(|refusal| refusal.to_string());
    let by_estimate = crossed("uncached_tokens").map(|refusal| refusal.to_string());
    let by_size = by_size.expect("crossed bounds are refused");
    assert_eq!(
        by_estimate,
        Some(by_size.replace("prompt_tokens", "uncached_tokens"))
    );
}

#[cfg(feature = "in-process")]
#[test]
fn a_match_by_the_estimate_stands_beside_a_hold_and_beside_a_named_profile() {
    let catalog = estimating().naming_profiles().holding_requests();
    let lacks = |mode: &str, bindings: &str| {
        let text = format!(
            r#"{{"apiVersion":"smg.policy/v1",
                "profiles":{{"first":{{"filter":["healthy"],"pick":"random"}},
                    "second":{{"filter":["healthy"],"pick":"passthrough"}}}},
                "admissions":{{"batch":{{
                    "load_limits":{{"single":[{{"limit":2,"metrics":[{{"name":"sent.requests"}}]}}]}},
                    "scheduler":{{{mode}"retry_after_s":{{"min":1,"max":2}},
                        "queues":[{{"priority":-1,"size":8,"timeout_ms":1000}}]}}}}}},
                "bindings":[{bindings}]}}"#
        );
        let document: PolicySpec = serde_json::from_str(&text).expect("a well-formed document");
        lacks_in(&document, &catalog)
    };
    let (enforce, count_only) = (r#""mode":"enforce","#, "");
    let estimated = r#"{"match":{"model":"m","uncached_tokens":{"min":1}},"profile":"first"}"#;

    let held = format!(
        r#"{estimated},{{"match":{{"model":"m"}},"profile":"second","admission":"batch"}}"#
    );
    let own = r#"{"match":{"model":"m","uncached_tokens":{"min":1}},"profile":"first",
        "admission":"batch"},{"match":{"model":"m"},"profile":"second"}"#;
    for mode in [enforce, count_only] {
        assert_eq!(lacks(mode, &held), None, "{mode}");
        assert_eq!(lacks(mode, own), None, "{mode}");
    }

    let naming = format!(
        r#"{estimated},{{"match":{{"model":"m"}},"profile":"second","override":"allowed"}}"#
    );
    assert_eq!(lacks(count_only, &naming), None);
    let own = r#"{"match":{"model":"m","uncached_tokens":{"min":1}},"profile":"first",
        "override":"allowed"},{"match":{"model":"m"},"profile":"second"}"#;
    assert_eq!(lacks(count_only, own), None);
    let apart = format!(
        r#"{estimated},{{"match":{{"model":"m"}},"profile":"second"}},
           {{"match":{{"model":"other"}},"profile":"second","override":"allowed"}}"#
    );
    assert_eq!(lacks(count_only, &apart), None);
    let both = format!(
        r#"{estimated},{{"match":{{"model":"m"}},"profile":"second","override":"allowed",
           "admission":"batch"}}"#
    );
    assert_eq!(lacks(enforce, &both), None);
}

#[test]
fn a_binding_takes_the_requests_of_its_tenant() {
    let engine = engine_stating(
        r#"{"match":{"model":"*","tenant":"acme"},"profile":"first"},
           {"match":{"model":"*"},"profile":"second"}"#,
    );
    let acme = fingerprint(b"acme");
    for (tenant, profile) in [
        (Identity::plain("acme"), 0),
        (Identity::hashed(acme), 0),
        (Identity::plain("acme-2"), 1),
        (Identity::plain("ACME"), 1),
        (Identity::hashed(acme ^ 1), 1),
        (Identity::NONE, 1),
        (
            Identity {
                hash: acme,
                plain: Some("other"),
            },
            1,
        ),
    ] {
        let facts = RequestFacts {
            model: "m",
            tenant,
            ..RequestFacts::default()
        };
        assert_eq!(profile_of(&engine, &facts), Some(profile), "{tenant:?}");
    }
    assert_eq!(engine.binding_position("m", Phase::Single), None);
    let needs = engine.needs_for("m", Phase::Single);
    assert!(!needs.prompt_size && !needs.headers, "{needs:?}");
    assert!(!engine.needs().prompt_size);
}

/// An unstated priority defaults to zero here.
#[cfg(feature = "in-process")]
#[test]
fn a_binding_takes_the_requests_whose_priority_lies_in_its_bounds() {
    let bindings = r#"{"match":{"priority":{"min":10}},"profile":"first"},
           {"match":{"priority":{"min":-5,"max":-1}},"profile":"second"},
           {"match":{"priority":{"max":-6}},"profile":"third"}"#;
    let engine = uncapped(document(bindings)).validate_in(&stating(), &[]);
    let engine = engine.expect("the document validates");
    for (priority, profile) in [
        (i32::MAX, Some(0)),
        (10, Some(0)),
        (9, None),
        (0, None),
        (-1, Some(1)),
        (-5, Some(1)),
        (-6, Some(2)),
        (i32::MIN, Some(2)),
    ] {
        let facts = RequestFacts {
            model: "m",
            priority,
            ..RequestFacts::default()
        };
        assert_eq!(profile_of(&engine, &facts), profile, "{priority}");
    }
    assert_eq!(profile_of(&engine, &RequestFacts::default()), None);
}

#[test]
fn the_engine_says_which_facts_of_a_caller_a_binding_asks() {
    for (bindings, asks) in [
        (
            r#"{"match":{"model":"*"},"profile":"first"}"#,
            (false, false),
        ),
        (BY_SIZE, (false, false)),
        (
            r#"{"match":{"model":"*"},"profile":"first",
                "canary":{"profile":"third","tenants":["acme"]}}"#,
            (true, false),
        ),
        (
            r#"{"match":{"model":"*"},"profile":"first",
                "canary":{"profile":"third","percent":5}}"#,
            (false, false),
        ),
        (
            r#"{"match":{"tenant":"acme"},"profile":"first"}"#,
            (true, false),
        ),
        (
            r#"{"match":{"priority":{"min":1}},"profile":"first"}"#,
            (false, true),
        ),
        (
            r#"{"match":{"model":"chat-*","priority":{"min":1}},"profile":"first"},
               {"match":{"model":"*","tenant":"acme"},"profile":"second"},
               {"match":{"model":"*"},"profile":"third"}"#,
            (true, true),
        ),
    ] {
        if !cfg!(feature = "in-process") && bindings.contains("priority") {
            continue;
        }
        let engine = engine_stating(bindings);
        assert_eq!(engine.asks_of_callers(), asks, "{bindings}");
    }
}

#[cfg(feature = "in-process")]
#[test]
fn the_engine_says_an_admission_that_is_on_reads_a_band() {
    let asks = |named: bool| {
        let name = if named { r#","admission":"batch""# } else { "" };
        let text = format!(
            r#"{{"apiVersion":"smg.policy/v1",
                "profiles":{{"first":{{"filter":["healthy"],"pick":"random"}}}},
                "admissions":{{"batch":{{
                    "load_limits":{{"single":[{{"limit":2,"metrics":[{{"name":"sent.requests"}}]}}]}},
                    "scheduler":{{"retry_after_s":{{"min":1,"max":2}},
                        "queues":[{{"priority":-1,"size":8,"timeout_ms":1000}}]}}}}}},
                "bindings":[{{"match":{{"model":"*"}},"profile":"first"{name}}}]}}"#
        );
        let document: PolicySpec = serde_json::from_str(&text).expect("a well-formed document");
        let engine = document.validate_in(&stating(), &[]);
        engine.expect("the document validates").asks_of_callers()
    };
    assert_eq!(asks(true), (false, true));
    assert_eq!(asks(false), (false, false));
}

fn with_headers(bindings: &str, catalog: &StageRegistry) -> Engine {
    let mut document = document(bindings);
    document.view.headers = vec!["x-other".to_owned(), "x-tier".to_owned()];
    let engine = document.validate_in(catalog, &[]);
    engine.expect("the document validates")
}

#[test]
fn a_binding_takes_the_requests_that_carry_its_header() {
    let engine = with_headers(
        r#"{"match":{"header":{"name":"x-tier","values":["silver","gold"]}},"profile":"first"},
           {"match":{"header":{"name":"x-tier"}},"profile":"second"},
           {"match":{"model":"*"},"profile":"third"}"#,
        &StageRegistry::builtin(),
    );
    let (other, tier) = (0, 1);
    let carried = |name: u8, value: &'static str| vec![Header { name, value }];
    for (headers, profile) in [
        (carried(tier, "gold"), 0),
        (carried(tier, "silver"), 0),
        (carried(tier, "bronze"), 1),
        (carried(tier, "Gold"), 1),
        (carried(tier, "gold "), 1),
        (carried(tier, ""), 1),
        (carried(other, "gold"), 2),
        (Vec::new(), 2),
        (
            vec![
                Header {
                    name: other,
                    value: "silver",
                },
                Header {
                    name: tier,
                    value: "silver",
                },
            ],
            0,
        ),
    ] {
        let facts = RequestFacts {
            model: "m",
            headers: &headers,
            ..RequestFacts::default()
        };
        assert_eq!(profile_of(&engine, &facts), Some(profile), "{headers:?}");
    }
    assert!(engine.needs_for("m", Phase::Single).headers);
    assert!(engine.needs_for_phase(Phase::Single).headers);
}

#[cfg(feature = "in-process")]
#[test]
fn every_field_a_binding_states_holds_for_a_request_it_takes() {
    let bindings = r#"{"match":{"model":"chat-*","tenant":"acme","priority":{"min":1,"max":3},
                     "prompt_tokens":{"max":100},
                     "header":{"name":"x-tier","values":["gold"]}},"profile":"first"},
           {"match":{"model":"*"},"profile":"second"}"#;
    let mut document = uncapped(document(bindings));
    document.view.headers = vec!["x-other".to_owned(), "x-tier".to_owned()];
    let engine = document.validate_in(&stating(), &[]);
    let engine = engine.expect("the document validates");
    let gold = [Header {
        name: 1,
        value: "gold",
    }];
    let silver = [Header {
        name: 1,
        value: "silver",
    }];
    let every = RequestFacts {
        model: "chat-1",
        tenant: Identity::plain("acme"),
        priority: 2,
        prompt_tokens: 100,
        headers: &gold,
        ..RequestFacts::default()
    };
    assert_eq!(profile_of(&engine, &every), Some(0));
    for (but_one, field) in [
        (
            RequestFacts {
                model: "embed-1",
                ..every
            },
            "model",
        ),
        (
            RequestFacts {
                tenant: Identity::plain("other"),
                ..every
            },
            "tenant",
        ),
        (
            RequestFacts {
                priority: 4,
                ..every
            },
            "priority",
        ),
        (
            RequestFacts {
                prompt_tokens: 101,
                ..every
            },
            "prompt_tokens",
        ),
        (
            RequestFacts {
                headers: &silver,
                ..every
            },
            "header",
        ),
    ] {
        assert_eq!(profile_of(&engine, &but_one), Some(1), "{field}");
    }
}

#[test]
fn the_first_binding_that_takes_a_request_decides_it() {
    let wide_first = engine_of(
        r#"{"match":{"model":"m","prompt_tokens":{"min":10}},"profile":"first"},
           {"match":{"model":"m","prompt_tokens":{"min":1000}},"profile":"second"},
           {"match":{"model":"m"},"profile":"third"}"#,
    );
    let narrow_first = engine_of(
        r#"{"match":{"model":"m","prompt_tokens":{"min":1000}},"profile":"second"},
           {"match":{"model":"m","prompt_tokens":{"min":10}},"profile":"first"},
           {"match":{"model":"m"},"profile":"third"}"#,
    );
    for (tokens, wide, narrow) in [(5, 2, 2), (500, 0, 0), (2000, 0, 1)] {
        assert_eq!(decided_by(&wide_first, "m", tokens), Some(wide), "{tokens}");
        assert_eq!(
            decided_by(&narrow_first, "m", tokens),
            Some(narrow),
            "{tokens}"
        );
    }

    let alone =
        engine_of(r#"{"match":{"model":"m","prompt_tokens":{"min":1000}},"profile":"first"}"#);
    assert_eq!(decided_by(&alone, "m", 1000), Some(0));
    assert_eq!(decided_by(&alone, "m", 999), None);
    assert_eq!(decided_by(&alone, "other", 1000), None);
}

#[test]
fn a_question_of_a_model_alone_is_answered_where_one_binding_takes_its_every_request() {
    let engine = engine_of(BY_SIZE);
    assert!(engine.binding("chat-1", Phase::Single).is_none());
    assert_eq!(engine.binding_position("chat-1", Phase::Single), None);
    assert_eq!(engine.binding_position("embed-1", Phase::Single), Some(2));
    assert_eq!(
        engine
            .profile_for("embed-1", Phase::Single)
            .map(|(at, _)| at),
        Some(2)
    );

    let chat = engine.needs_for("chat-1", Phase::Single);
    assert!(chat.prompt_size && chat.loads, "{chat:?}");
    let embed = engine.needs_for("embed-1", Phase::Single);
    assert!(!embed.prompt_size && !embed.loads, "{embed:?}");
    assert!(engine.needs().prompt_size);
    assert!(engine.needs_for_phase(Phase::Single).prompt_size);

    let plain = engine_of(
        r#"{"match":{"model":"chat-*"},"profile":"second"},
           {"match":{"model":"*"},"profile":"third"}"#,
    );
    assert!(!plain.needs().prompt_size);
    assert_eq!(plain.binding_position("chat-1", Phase::Single), Some(0));
}

#[test]
fn a_place_whose_binding_matches_by_the_request_is_not_one_picks() {
    let mut turns = PolicySpec::preset("round_robin").expect("a built-in preset");
    let mut sized = turns.bindings[0].clone();
    sized.matcher.model = "chat-*".to_owned();
    sized.matcher.prompt_tokens = serde_json::from_str(r#"{"min":4096}"#).ok();
    assert!(sized.matcher.prompt_tokens.is_some());
    turns.bindings.insert(0, sized);
    let engine = turns.validate().expect("the document validates");

    let in_the_way = InTheWay::RequestMatch;
    assert_eq!(
        engine.place_for("chat-1", Phase::Single),
        Place::NotAlone {
            profile: "round_robin",
            in_the_way
        }
    );
    let named = NotAlone {
        model: "chat-*",
        phase: Phase::Single,
        profile: "round_robin",
        in_the_way,
    };
    assert_eq!(engine.not_alone(), Some(named));
    assert_eq!(
        in_the_way.to_string(),
        "the binding's match on a fact of the request"
    );
    let other = engine.place_for("embed-1", Phase::Single);
    assert!(matches!(other, Place::Alone(_)), "{other:?}");
    assert_eq!(
        engine.place_for("chat-1", Phase::Single),
        engine.place_for("chat-2", Phase::Single)
    );
}

#[test]
fn a_document_that_states_no_request_field_keeps_its_lookup() {
    let asking = engine_of(BY_SIZE);
    let table = asking.by_model.as_deref().expect("a table");
    assert!(table.ids.is_empty() && table.places.is_empty() && table.patterns.is_empty());
    let asked: Vec<bool> = table
        .asked
        .iter()
        .map(|asks| !asks.asks_nothing())
        .collect();
    assert_eq!(asked, [true, false, false]);

    let walked = engine_of(r#"{"match":{"model":"*"},"profile":"third"}"#);
    assert!(walked.by_model.is_none());

    let ids = ["a", "b", "c", "d", "e"]
        .map(|id| format!(r#"{{"match":{{"model":"{id}"}},"profile":"second"}}"#))
        .join(",");
    let tabled = engine_of(&ids);
    let table = tabled.by_model.as_deref().expect("a table of ids");
    assert!(table.asked.is_empty() && table.ids.len() == 5);
    assert_eq!(tabled.binding_position("d", Phase::Single), Some(3));
    assert_eq!(tabled.binding_position("z", Phase::Single), None);
    assert_eq!(decided_by(&tabled, "d", 9), Some(1));
    assert_eq!(decided_by(&tabled, "z", 9), None);
}

#[test]
fn a_document_that_states_a_request_field_still_takes_its_bindings() {
    let places = |engine: &Engine, model: &str| -> Vec<usize> {
        engine.taker_places(model, Phase::Single).collect()
    };
    let asking = engine_of(BY_SIZE);
    assert_eq!(places(&asking, "chat-a"), [0, 1]);
    assert_eq!(places(&asking, "other"), [2]);
    let first = asking.takers("chat-a", Phase::Single).next();
    assert!(first.is_some_and(|(_, asks)| asks.is_some()), "it asks");

    let walked = engine_of(r#"{"match":{"model":"*"},"profile":"third"}"#);
    assert!(places(&walked, "chat-a").is_empty());
    assert_eq!(walked.binding_position("chat-a", Phase::Single), Some(0));

    let ids = ["a", "b", "c", "d", "e"]
        .map(|id| format!(r#"{{"match":{{"model":"{id}"}},"profile":"second"}}"#))
        .join(",");
    let tabled = engine_of(&ids);
    assert!(places(&tabled, "d").is_empty());
    assert_eq!(tabled.binding_position("d", Phase::Single), Some(3));
}

#[test]
fn a_first_binding_of_every_model_takes_its_requests_with_no_walk() {
    let phases = [Phase::Single, Phase::Prefill, Phase::Decode, Phase::Encode];
    let every = engine_of(r#"{"match":{"model":"*"},"profile":"third"}"#);
    assert_eq!(every.every_model, 0b1111);
    for phase in phases {
        assert_eq!(every.binding_position("any", phase), Some(0));
        assert_eq!(every.profile_for("any", phase).map(|(at, _)| at), Some(2));
    }

    let named = engine_of(
        r#"{"match":{"model":"a"},"profile":"second"},
           {"match":{"model":"*"},"profile":"third"}"#,
    );
    assert_eq!(named.every_model, 0);
    assert_eq!(named.binding_position("a", Phase::Single), Some(0));
    assert_eq!(named.binding_position("z", Phase::Single), Some(1));

    let paired = engine_of(
        r#"{"match":{"model":"*"},"plan":"pd-pair",
            "profile":{"prefill":"first","decode":"third"}},
           {"match":{"model":"*"},"profile":"second"}"#,
    );
    assert_eq!(paired.every_model, 0b0110);
    let places = phases.map(|phase| paired.binding_position("any", phase));
    assert_eq!(places, [Some(1), Some(0), Some(0), Some(1)]);
}

#[test]
fn what_is_not_built_beside_a_request_match_is_refused_by_its_path() {
    let sized = r#"{"match":{"model":"m","prompt_tokens":{"min":1}},"profile":"first"}"#;
    let refused = |bindings: &str| match document(bindings).validate() {
        Err(SpecError::NotInBuild { path, what }) => (path, what),
        other => panic!("validated as {other:?}"),
    };
    let beside = |binding: &str| refused(&format!("{sized},{binding}"));
    let taken = |bindings: &str| document(bindings).validate().map(|_| ());
    let canary = r#"{"profile":"second","canary":{"profile":"third","percent":5}}"#;
    assert_eq!(taken(&format!("{sized},{canary}")), Ok(()));
    let asking = concat!(
        r#"{"match":{"model":"m","prompt_tokens":{"min":1}},"profile":"first","#,
        r#""canary":{"profile":"third","percent":5}},{"profile":"second"}"#
    );
    assert_eq!(taken(asking), Ok(()));
    #[cfg(feature = "in-process")]
    for bindings in [format!("{sized},{canary}"), asking.to_owned()] {
        let engine = document(&bindings).validate();
        let engine = engine.expect("the document validates");
        let at = engine.binding_position("m", Phase::Single);
        let word = engine.list_word_at(at, "m", Phase::Single);
        assert_eq!(word, Some(Engine::SECOND_BY_REQUEST), "{bindings}");
    }
    let paired = concat!(
        r#"{"plan":"pd-pair","profile":{"prefill":"second","decode":"second"},"#,
        r#""canary":{"profile":"third","percent":5}}"#
    );
    assert_eq!(
        taken(&format!("{sized},{paired}")),
        Err(SpecError::CanaryProfiles {
            path: "bindings[1].canary".to_owned(),
            fault: Box::new(SpecError::ProfileUnderPlan {
                index: 1,
                plan: "pd-pair",
            }),
        })
    );
    // A pair canary needs the host to pass the first decision to decode even for prefill alone.
    let sided = concat!(
        r#"{"plan":"pd-pair","profile":{"prefill":"second","decode":"second"},"#,
        r#""canary":{"profile":{"decode":"third"},"percent":5}}"#
    );
    let says = StageRegistry::builtin().following_first_decisions();
    assert!(document(sided).validate_in(&says, &[]).is_ok());
    let sized_pair = concat!(
        r#"{"match":{"model":"m","prompt_tokens":{"min":1}},"#,
        r#""plan":"pd-pair","profile":{"prefill":"first","decode":"second"}}"#
    );
    let prefill_sided = concat!(
        r#"{"plan":"pd-pair","profile":{"prefill":"second","decode":"second"},"#,
        r#""canary":{"profile":{"prefill":"third"},"percent":5}}"#
    );
    let over = document(&format!("{sized_pair},{prefill_sided}")).validate_in(&says, &[]);
    assert!(over.is_ok(), "{:?}", over.err());
    assert_eq!(
        refused(&format!("{sized_pair},{prefill_sided}")),
        (
            "bindings[1].canary".to_owned(),
            "a canary under the pd-pair plan"
        )
    );
    assert_eq!(
        beside(sided),
        (
            "bindings[1].canary".to_owned(),
            "a canary under the pd-pair plan"
        )
    );
    let ruled = |bindings: &str, issues: bool| {
        let mut document = document(bindings);
        document.view.headers = vec!["x-session-id".to_owned()];
        document.view.routing_key = Some(RoutingKeySpec::of(vec![KeySourceSpec {
            header: Some("x-session-id".to_owned()),
            ..KeySourceSpec::default()
        }]));
        let rule = serde_json::from_str(&format!(r#"{{"issue_session_id":{issues}}}"#))
            .expect("a sessions rule");
        document.sessions.insert("sticky".to_owned(), rule);
        document
    };
    let sessions = r#"{"profile":"second","sessions":"sticky"}"#;
    let asking = concat!(
        r#"{"match":{"model":"m","prompt_tokens":{"min":1}},"profile":"first","#,
        r#""sessions":"sticky"},{"profile":"second"}"#
    );
    let by_binding = StageRegistry::builtin().keying_by_binding();
    for bindings in [format!("{sized},{sessions}"), asking.to_owned()] {
        assert!(ruled(&bindings, false).validate().is_ok(), "{bindings}");
        assert!(
            ruled(&bindings, false)
                .validate_in(&by_binding, &[])
                .is_ok(),
            "{bindings}"
        );
    }
    assert!(ruled(sessions, false).validate().is_ok());
    assert!(ruled(sessions, false).validate_in(&by_binding, &[]).is_ok());
    #[cfg(feature = "in-process")]
    {
        let issuing = StageRegistry::builtin().issuing_session_ids();
        let issuing_by_binding = StageRegistry::builtin()
            .issuing_session_ids()
            .keying_by_binding();
        for bindings in [format!("{sized},{sessions}"), asking.to_owned()] {
            let taken = ruled(&bindings, true).validate_in(&issuing_by_binding, &[]);
            assert!(taken.is_ok(), "{bindings}");
            assert_eq!(
                ruled(&bindings, true).validate_in(&issuing, &[]).err(),
                Some(SpecError::NotAlikeInBuild {
                    path: "bindings[1].sessions".to_owned(),
                    what: "a sessions key chosen by a fact of the request",
                    other: 0,
                }),
                "{bindings}"
            );
        }
        let refused = ruled(asking, true).validate_in(&issuing, &[]).err();
        assert_eq!(
            refused.map(|refusal| refusal.to_string()).as_deref(),
            Some(concat!(
                "bindings[1].sessions: a sessions key chosen by a fact of the request is not in ",
                "this build: it differs from that of bindings[0], which takes requests of the ",
                "same model"
            ))
        );
        for matcher in [
            r#""tenant":"acme""#,
            r#""priority":{"max":-1}"#,
            r#""header":{"name":"x-session-id"}"#,
        ] {
            let asking = format!(r#"{{"match":{{{matcher}}},"profile":"first"}},{sessions}"#);
            assert_eq!(
                ruled(&asking, true)
                    .validate_in(&stating().issuing_session_ids(), &[])
                    .err(),
                Some(SpecError::NotAlikeInBuild {
                    path: "bindings[1].sessions".to_owned(),
                    what: "a sessions key chosen by a fact of the request",
                    other: 0,
                }),
                "{matcher}"
            );
        }
    }
}

fn with_presets(bindings: &str, profiles: &[(&str, &str)]) -> PolicySpec {
    let mut document = document(bindings);
    for (name, preset) in profiles {
        let preset = PolicySpec::preset(preset).expect("a built-in preset");
        let profile = preset.profiles.into_values().next();
        let profile = profile.expect("its profile");
        document.profiles.insert((*name).to_owned(), profile);
    }
    document
}

fn lacks_in(document: &PolicySpec, catalog: &StageRegistry) -> Option<(String, &'static str)> {
    match document.validate_in(catalog, &[]) {
        Ok(_) => None,
        Err(SpecError::NotInBuild { path, what }) => Some((path, what)),
        Err(other) => panic!("refused as {other:?}"),
    }
}

#[test]
fn a_models_bindings_name_one_key_under_a_host_that_keys_by_the_model() {
    #[cfg(feature = "in-process")]
    const TWO_KEYS: &str = "a sessions key chosen by a fact of the request";
    const LONG: &str = r#""model":"m","prompt_tokens":{"min":8}"#;
    const REST: &str = r#""model":"m""#;
    let binding = |matcher: &str, profile: &str, name: Option<&str>| {
        let rule = name.map_or(String::new(), |name| format!(r#","sessions":"{name}""#));
        format!(r#"{{"match":{{{matcher}}},"profile":"{profile}"{rule}}}"#)
    };
    let ruled = |bindings: &str, rules: &str| {
        let mut document = document(bindings);
        document.view.headers = vec!["x-a".to_owned(), "x-b".to_owned()];
        document.view.routing_key = Some(RoutingKeySpec::of(vec![KeySourceSpec {
            header: Some("x-a".to_owned()),
            ..KeySourceSpec::default()
        }]));
        document.sessions = serde_json::from_str(rules).expect("the named rules");
        document
    };
    let a = r#"{"sticky":{}}"#;
    let b = r#"{"sticky":{"ttl_s":600}}"#;
    let both = r#"{"first":{},"second":{"ttl_s":600}}"#;
    let long = |name| binding(LONG, "first", name);
    let rest = |name| binding(REST, "second", name);
    let one = format!("{},{}", long(Some("sticky")), rest(Some("sticky")));
    let two = format!("{},{}", long(Some("first")), rest(Some("second")));
    let earlier = format!("{},{}", long(Some("sticky")), rest(None));
    let later = format!("{},{}", long(None), rest(Some("sticky")));
    let behind = format!("{},{two}", binding(REST, "third", None));
    let other = binding(r#""model":"other""#, "third", Some("second"));
    let other = format!("{},{},{other}", long(Some("first")), rest(Some("first")));
    let none = format!("{},{}", long(None), rest(None));
    for (bindings, rules) in [
        (&one, a),
        (&two, both),
        (&earlier, a),
        (&later, b),
        (&behind, both),
        (&other, both),
        (&none, "{}"),
    ] {
        let spec = ruled(bindings, rules);
        assert!(spec.validate().is_ok(), "{bindings}");
        let by_binding = StageRegistry::builtin().keying_by_binding();
        let taken = spec.validate_in(&by_binding, &[]);
        assert!(taken.is_ok(), "{bindings}: {:?}", taken.err());
    }

    #[cfg(feature = "in-process")]
    {
        let issuing = StageRegistry::builtin().issuing_session_ids();
        let issuing_by_binding = StageRegistry::builtin()
            .issuing_session_ids()
            .keying_by_binding();
        let issued = r#"{"sticky":{"issue_session_id":true}}"#;
        let mixed = r#"{"first":{"issue_session_id":true},"second":{}}"#;
        let apart = || Some(("bindings[1].sessions".to_owned(), TWO_KEYS, 0));
        let refused = |spec: &PolicySpec| match spec.validate_in(&issuing, &[]).err() {
            None => None,
            Some(SpecError::NotAlikeInBuild { path, what, other }) => Some((path, what, other)),
            Some(other) => panic!("refused as {other:?}"),
        };
        for (bindings, rules, lacks) in [
            (&one, issued, None),
            (&two, mixed, apart()),
            (&earlier, issued, apart()),
            (&later, issued, apart()),
            (&behind, mixed, None),
            (&other, mixed, None),
            (&none, "{}", None),
        ] {
            let spec = ruled(bindings, rules);
            assert_eq!(refused(&spec), lacks, "{bindings}");
            let taken = spec.validate_in(&issuing_by_binding, &[]);
            assert!(taken.is_ok(), "{bindings}: {:?}", taken.err());
        }
        for (long, rest, taken) in [
            (true, true, true),
            (false, false, true),
            (true, false, false),
        ] {
            let (bindings, rules) = if long == rest {
                (&one, a)
            } else {
                (&two, both)
            };
            let mut spec = ruled(bindings, rules);
            for (at, issues) in [long, rest].into_iter().enumerate() {
                let rule = spec.rule_mut(at).expect("the binding's rule");
                rule.issue_session_id = issues;
            }
            let refused = spec.validate_in(&issuing, &[]).err();
            let lacks = (!taken).then(|| SpecError::NotAlikeInBuild {
                path: "bindings[1].sessions".to_owned(),
                what: TWO_KEYS,
                other: 0,
            });
            assert_eq!(refused, lacks, "{bindings}");
        }
    }
}

#[test]
fn a_views_routing_key_is_taken_beside_a_request_match() {
    let stock = StageRegistry::builtin();
    let by_binding = StageRegistry::builtin().keying_by_binding();
    for bindings in [BY_SIZE, r#"{"profile":"second"}"#] {
        let mut document = document(bindings);
        for key in [
            r#"{"sources":[{"header":"x-routing-key"}]}"#,
            r#"{"sources":[{"rid":true}]}"#,
            r#"{"sources":[{"header":"x-routing-key"},{"header":"x-target","target":true}]}"#,
        ] {
            document.view.routing_key = Some(serde_json::from_str(key).expect("a routing key"));
            for catalog in [&stock, &by_binding] {
                let over = document.validate_in(catalog, &[]);
                assert!(over.is_ok(), "{bindings}: {key}: {:?}", over.err());
            }
            #[cfg(feature = "in-process")]
            {
                let placing = StageRegistry::builtin().asking_by_placing_calls();
                let over = document.validate_in(&placing, &[]);
                assert!(over.is_ok(), "{bindings}: {key}: {:?}", over.err());
            }
        }
    }
}

#[cfg(feature = "in-process")]
#[test]
fn a_target_source_beside_an_estimate_stands_where_the_whole_prompt_finds_it() {
    const CHOSEN: &str = "a target source chosen by a request's estimated uncached tokens";
    let placing = StageRegistry::builtin().asking_by_placing_calls();
    let numbered =
        r#"{"sources":[{"header":"x-routing-key"},{"header":"x-target","target":true}]}"#;
    let ring = r#"{"filter":["healthy"],"score":["consistent-hash"],"pick":"best"}"#;
    let refused = SpecError::NotInBuild {
        path: "view.routing_key.sources[1].target".to_owned(),
        what: CHOSEN,
    };
    let checked = |bindings: &str| {
        let mut spec = document(bindings);
        let ring = serde_json::from_str(ring).expect("a profile");
        spec.profiles.insert("ring".to_owned(), ring);
        spec.view.routing_key = Some(serde_json::from_str(numbered).expect("a routing key"));
        spec.validate_in(&placing, &[]).err()
    };
    let estimated = |bound: &str, profile: &str| {
        let asks = format!(r#"{{"model":"m","uncached_tokens":{{{bound}}}}}"#);
        format!(r#"{{"match":{asks},"profile":"{profile}"}}"#)
    };
    let (lower, upper, both) = (r#""min":8"#, r#""max":8"#, r#""min":4,"max":8"#);
    for (bound, first, second, lacks) in [
        (lower, "ring", "ring", false),
        (upper, "ring", "ring", false),
        (both, "ring", "ring", false),
        (both, "first", "second", false),
        (lower, "ring", "second", false),
        (lower, "first", "ring", true),
        (upper, "first", "ring", false),
        (upper, "ring", "second", true),
        (both, "ring", "second", true),
        (both, "first", "ring", true),
    ] {
        let behind = format!(r#"{{"profile":"{second}"}}"#);
        let bindings = format!("{},{behind}", estimated(bound, first));
        let expected = lacks.then_some(&refused);
        assert_eq!(checked(&bindings).as_ref(), expected, "{bindings}");
    }
    for (bound, profile, lacks) in [
        (upper, "ring", true),
        (both, "ring", true),
        (lower, "ring", false),
        (upper, "first", false),
    ] {
        let alone = estimated(bound, profile);
        let expected = lacks.then_some(&refused);
        assert_eq!(checked(&alone).as_ref(), expected, "{alone}");
    }
}

#[cfg(feature = "in-process")]
#[test]
fn a_target_source_beside_an_estimate_checks_canary_target_eligibility() {
    const CHOSEN: &str = "a target source chosen by a request's estimated uncached tokens";
    let placing = StageRegistry::builtin()
        .asking_by_placing_calls()
        .stating_tenants();
    let numbered =
        r#"{"sources":[{"header":"x-routing-key"},{"header":"x-target","target":true}]}"#;
    let ring = r#"{"filter":["healthy"],"score":["consistent-hash"],"pick":"best"}"#;
    let refused = SpecError::NotInBuild {
        path: "view.routing_key.sources[1].target".to_owned(),
        what: CHOSEN,
    };
    let checked = |bindings: &str| {
        let mut spec = document(bindings);
        spec.view.headers = vec!["x-can".to_owned(), "x-other".to_owned()];
        let ring = serde_json::from_str(ring).expect("a profile");
        spec.profiles.insert("ring".to_owned(), ring);
        spec.view.routing_key = Some(serde_json::from_str(numbered).expect("a routing key"));
        spec.validate_in(&placing, &[]).err()
    };
    let with_canary = |head: &str, canary: &str| {
        if canary.is_empty() {
            format!(r#"{{{head},"profile":"second"}}"#)
        } else {
            format!(r#"{{{head},"profile":"second","canary":{{"profile":"ring",{canary}}}}}"#)
        }
    };
    let min_head = r#""match":{"model":"m","uncached_tokens":{"min":64}}"#;
    let max_head = r#""match":{"model":"m","uncached_tokens":{"max":64}}"#;
    let fallback_head = r#""match":{"model":"m"}"#;
    let hdr_a = r#""header":{"name":"x-can","values":["a"]}"#;
    let hdr_b = r#""header":{"name":"x-can","values":["b"]}"#;
    let hdr_ab = r#""header":{"name":"x-can","values":["a","b"]}"#;
    let hdr_any = r#""header":{"name":"x-can"}"#;
    let hdr_other = r#""header":{"name":"x-other","values":["a"]}"#;
    let ten_a = r#""tenants":["t1"]"#;
    let ten_b = r#""tenants":["t2"]"#;
    let ten_ab = r#""tenants":["t1","t2"]"#;
    let share = r#""percent":50"#;
    for (first, second, lacks) in [
        (hdr_a, hdr_b, true),
        (hdr_a, hdr_a, false),
        (hdr_ab, hdr_a, false),
        (hdr_any, hdr_a, false),
        (hdr_a, hdr_any, true),
        (hdr_a, hdr_other, true),
        (ten_a, ten_b, true),
        (ten_ab, ten_a, false),
        (ten_a, ten_ab, true),
        (ten_a, hdr_a, true),
        (hdr_a, share, true),
        (share, hdr_a, false),
        (share, share, false),
        ("", hdr_a, true),
        (hdr_a, "", false),
    ] {
        let bindings = format!(
            "{},{}",
            with_canary(min_head, first),
            with_canary(fallback_head, second)
        );
        assert_eq!(
            checked(&bindings).as_ref(),
            lacks.then_some(&refused),
            "{bindings}"
        );
    }
    for canary in [hdr_a, share] {
        let alone = with_canary(max_head, canary);
        assert_eq!(checked(&alone).as_ref(), Some(&refused), "{alone}");
    }
}

#[cfg(feature = "in-process")]
#[test]
fn a_target_source_narrows_canary_coverage_to_shared_match_predicates() {
    const CHOSEN: &str = "a target source chosen by a request's estimated uncached tokens";
    let placing = StageRegistry::builtin()
        .asking_by_placing_calls()
        .stating_tenants();
    let numbered =
        r#"{"sources":[{"header":"x-routing-key"},{"header":"x-target","target":true}]}"#;
    let ring = r#"{"filter":["healthy"],"score":["consistent-hash"],"pick":"best"}"#;
    let refused = SpecError::NotInBuild {
        path: "view.routing_key.sources[1].target".to_owned(),
        what: CHOSEN,
    };
    let checked = |bindings: &str| {
        let mut spec = document(bindings);
        spec.view.headers = vec!["x-can".to_owned(), "x-other".to_owned()];
        let ring = serde_json::from_str(ring).expect("a profile");
        spec.profiles.insert("ring".to_owned(), ring);
        spec.view.routing_key = Some(serde_json::from_str(numbered).expect("a routing key"));
        spec.validate_in(&placing, &[]).err()
    };
    let binding = |matcher: &str, profile: &str, canary: &str| {
        if canary.is_empty() {
            format!(r#"{{"match":{matcher},"profile":"{profile}"}}"#)
        } else {
            format!(
                r#"{{"match":{matcher},"profile":"{profile}","canary":{{"profile":"ring",{canary}}}}}"#
            )
        }
    };
    let m_hdr_a =
        r#"{"model":"m","uncached_tokens":{"min":64},"header":{"name":"x-can","values":["a"]}}"#;
    let m_hdr_ab = r#"{"model":"m","uncached_tokens":{"min":64},"header":{"name":"x-can","values":["a","b"]}}"#;
    let m_hdr_ac = r#"{"model":"m","header":{"name":"x-can","values":["a","c"]}}"#;
    let m_ten_1 = r#"{"model":"m","uncached_tokens":{"min":64},"tenant":"t1"}"#;
    let m_any = r#"{"model":"m"}"#;
    let c_a = r#""header":{"name":"x-can","values":["a"]}"#;
    let c_b = r#""header":{"name":"x-can","values":["b"]}"#;
    let c_ab = r#""header":{"name":"x-can","values":["a","b"]}"#;
    let c_ac = r#""header":{"name":"x-can","values":["a","c"]}"#;
    let c_any = r#""header":{"name":"x-can"}"#;
    let c_t1 = r#""tenants":["t1"]"#;
    let c_t2 = r#""tenants":["t2"]"#;
    let c_t12 = r#""tenants":["t1","t2"]"#;
    for (b0, b1, lacks) in [
        (
            binding(m_hdr_a, "second", c_a),
            binding(m_any, "second", c_ab),
            false,
        ),
        (
            binding(m_hdr_ab, "second", c_a),
            binding(m_any, "second", c_ab),
            true,
        ),
        (
            binding(m_hdr_a, "second", c_a),
            binding(m_any, "second", c_any),
            false,
        ),
        (
            binding(m_hdr_ab, "second", c_a),
            binding(m_hdr_ac, "second", c_ac),
            false,
        ),
        (
            binding(m_hdr_ab, "second", c_a),
            binding(m_hdr_ac, "second", c_any),
            false,
        ),
        (
            binding(m_hdr_a, "second", ""),
            binding(m_any, "second", c_b),
            false,
        ),
        (
            binding(m_hdr_a, "second", c_a),
            binding(m_any, "ring", ""),
            false,
        ),
        (
            binding(m_hdr_ab, "second", c_a),
            binding(m_any, "ring", ""),
            true,
        ),
        (
            binding(m_ten_1, "second", c_t1),
            binding(m_any, "second", c_t12),
            false,
        ),
        (
            binding(m_ten_1, "second", c_t2),
            binding(m_any, "second", c_t12),
            true,
        ),
        (
            binding(m_ten_1, "second", ""),
            binding(m_any, "second", c_t2),
            false,
        ),
        (
            binding(m_ten_1, "second", c_t1),
            binding(m_any, "ring", ""),
            false,
        ),
    ] {
        let bindings = format!("{b0},{b1}");
        assert_eq!(
            checked(&bindings).as_ref(),
            lacks.then_some(&refused),
            "{bindings}"
        );
    }
    let max_a =
        r#"{"model":"m","uncached_tokens":{"max":64},"header":{"name":"x-can","values":["a"]}}"#;
    assert_eq!(checked(&binding(max_a, "second", c_b)), None);
    assert_eq!(
        checked(&binding(max_a, "second", c_a)).as_ref(),
        Some(&refused)
    );
}

#[cfg(feature = "in-process")]
#[test]
fn a_target_source_validates_large_header_lists_without_rescanning() {
    const CHOSEN: &str = "a target source chosen by a request's estimated uncached tokens";
    let placing = StageRegistry::builtin().asking_by_placing_calls();
    let numbered =
        r#"{"sources":[{"header":"x-routing-key"},{"header":"x-target","target":true}]}"#;
    let ring = r#"{"filter":["healthy"],"score":["consistent-hash"],"pick":"best"}"#;
    let refused = SpecError::NotInBuild {
        path: "view.routing_key.sources[1].target".to_owned(),
        what: CHOSEN,
    };
    let many = (0..10_000)
        .map(|i| format!("\"{i}\""))
        .collect::<Vec<_>>()
        .join(",");
    let unrelated = (0..300)
        .map(|i| format!(r#"{{"match":{{"model":"u{i}"}},"profile":"ring"}}"#))
        .collect::<Vec<_>>()
        .join(",");
    let other = (0..2_000)
        .map(|i| format!("\"other-{i}\""))
        .collect::<Vec<_>>()
        .join(",");
    let validate = |bindings: &str| {
        let mut spec = document(bindings);
        spec.view.headers = vec!["x-can".to_owned()];
        let ring = serde_json::from_str(ring).expect("a profile");
        spec.profiles.insert("ring".to_owned(), ring);
        spec.view.routing_key = Some(serde_json::from_str(numbered).expect("a routing key"));
        spec.validate_in(&placing, &[]).err()
    };
    let check = |canary: &str, shared: &str| {
        let first = format!(
            r#"{{"match":{{"model":"m","uncached_tokens":{{"min":64}},"header":{{"name":"x-can","values":[{many}]}}}},"profile":"second","canary":{{"profile":"ring","header":{{"name":"x-can"{canary}}}}}}}"#
        );
        let fallback = format!(
            r#"{{"match":{{"model":"m","header":{{"name":"x-can","values":[{shared},{other}]}}}},"profile":"second","canary":{{"profile":"ring","header":{{"name":"x-can"}}}}}}"#
        );
        validate(&format!("{first},{unrelated},{fallback}"))
    };
    assert_eq!(check("", "\"0\""), None);
    assert_eq!(check(r#","values":["0"]"#, "\"0\""), None);
    assert_eq!(
        check(r#","values":["0"]"#, "\"0\",\"1\"").as_ref(),
        Some(&refused)
    );
    let canary_many = (0..10_000)
        .map(|i| {
            if i == 0 {
                "\"a\"".to_owned()
            } else {
                format!("\"v{i}\"")
            }
        })
        .collect::<Vec<_>>()
        .join(",");
    let wildcard = format!(
        r#"{{"match":{{"model":"*","uncached_tokens":{{"min":64}}}},"profile":"second","canary":{{"profile":"ring","header":{{"name":"x-can","values":[{canary_many}]}}}}}}"#
    );
    let fallbacks = (0..300)
        .map(|i| {
            let vals = if i == 0 { r#""a","v2""# } else { r#""a""# };
            format!(
                r#"{{"match":{{"model":"m{i}","header":{{"name":"x-can","values":[{vals}]}}}},"profile":"second","canary":{{"profile":"ring","header":{{"name":"x-can"}}}}}}"#
            )
        })
        .collect::<Vec<_>>()
        .join(",");
    assert_eq!(validate(&format!("{wildcard},{fallbacks}")), None);
    let uncovered = r#"{"match":{"model":"m300","header":{"name":"x-can","values":["a","z"]}},"profile":"second","canary":{"profile":"ring","header":{"name":"x-can"}}}"#;
    assert_eq!(
        validate(&format!("{wildcard},{fallbacks},{uncovered}")).as_ref(),
        Some(&refused)
    );
}

#[cfg(feature = "in-process")]
#[test]
fn a_target_source_stands_over_two_bindings_that_share_no_request() {
    const CHOSEN: &str = "a target source chosen by a request's estimated uncached tokens";
    let placing = StageRegistry::builtin().asking_by_placing_calls();
    let numbered =
        r#"{"sources":[{"header":"x-routing-key"},{"header":"x-target","target":true}]}"#;
    let ring = r#"{"filter":["healthy"],"score":["consistent-hash"],"pick":"best"}"#;
    let refused = SpecError::NotInBuild {
        path: "view.routing_key.sources[1].target".to_owned(),
        what: CHOSEN,
    };
    let first = r#"{"model":"m","prompt_tokens":{"min":16},"uncached_tokens":{"min":8}}"#;
    for (most, lacks) in [(15, false), (16, true)] {
        let second = format!(r#"{{"model":"m","prompt_tokens":{{"max":{most}}}}}"#);
        let bindings = format!(
            r#"{{"match":{first},"profile":"first"}},{{"match":{second},"profile":"ring"}}"#
        );
        let mut spec = document(&bindings);
        let ring = serde_json::from_str(ring).expect("a profile");
        spec.profiles.insert("ring".to_owned(), ring);
        spec.view.routing_key = Some(serde_json::from_str(numbered).expect("a routing key"));
        let checked = spec.validate_in(&placing, &[]).err();
        assert_eq!(checked.as_ref(), lacks.then_some(&refused), "{bindings}");
    }
}

#[test]
fn two_matches_are_apart_where_no_request_holds_for_both() {
    let sized = |least, most| RequestMatch {
        prompt_size: Some((least, most)),
        ..RequestMatch::default()
    };
    let banded = |least, most| RequestMatch {
        priority: Some((least, most)),
        ..RequestMatch::default()
    };
    let of = |id: &str| RequestMatch {
        tenant: Some(Tenant::of(id)),
        ..RequestMatch::default()
    };
    let carrying = |at: u8, values: &[&str]| {
        let values: Vec<String> = values.iter().map(|value| (*value).to_owned()).collect();
        RequestMatch {
            header: Some(HeaderAsked::of(at, &values)),
            ..RequestMatch::default()
        }
    };
    let estimated = |least, most| RequestMatch {
        uncached: Some((least, most)),
        ..RequestMatch::default()
    };
    let whole = RequestMatch::default;
    for (one, other, apart) in [
        (sized(16, u32::MAX), sized(0, 15), true),
        (sized(16, u32::MAX), sized(0, 16), false),
        (sized(4, 8), whole(), false),
        (banded(5, 9), banded(-3, 4), true),
        (banded(5, 9), banded(9, 12), false),
        (of("acme"), of("other"), true),
        (of("acme"), of("acme"), false),
        (of("acme"), whole(), false),
        (
            carrying(0, &["gold"]),
            carrying(0, &["free", "trial"]),
            true,
        ),
        (
            carrying(0, &["gold"]),
            carrying(0, &["free", "gold"]),
            false,
        ),
        (carrying(0, &["gold"]), carrying(0, &[]), false),
        (carrying(0, &["gold"]), carrying(1, &["free"]), false),
        (estimated(8, u32::MAX), estimated(0, 7), false),
        (sized(16, u32::MAX), banded(5, 9), false),
    ] {
        assert_eq!(one.apart_from(&other), apart, "{one:?} and {other:?}");
        assert_eq!(other.apart_from(&one), apart, "{other:?} and {one:?}");
    }
    let long = |first: u32| {
        let values: Vec<String> = (first..first + 10_000).map(|n| n.to_string()).collect();
        RequestMatch {
            header: Some(HeaderAsked::of(0, &values)),
            ..RequestMatch::default()
        }
    };
    assert!(long(0).apart_from(&long(10_000)), "no value in common");
    assert!(!long(0).apart_from(&long(9_999)), "one value in common");
    // `9` precedes `10` numerically but follows it in byte order.
    let held = long(0);
    for (value, apart) in [
        ("0", false),
        ("10", false),
        ("9", false),
        ("9999", false),
        ("10000", true),
        ("x", true),
    ] {
        let short = carrying(0, &[value]);
        assert_eq!(held.apart_from(&short), apart, "the long list and {value}");
        assert_eq!(short.apart_from(&held), apart, "{value} and the long list");
    }
    let asked = held.header.as_ref().expect("the long list's header");
    for (value, carried) in [
        ("0", true),
        ("10", true),
        ("9", true),
        ("9999", true),
        ("10000", false),
        ("", false),
    ] {
        let headers = [Header { name: 0, value }];
        let facts = RequestFacts {
            headers: &headers,
            ..RequestFacts::default()
        };
        assert_eq!(asked.carried_by(&facts), carried, "{value:?}");
    }
}

fn aware() -> ProfileSpec {
    let preset = PolicySpec::preset("cache_aware").expect("a built-in preset");
    let mut profiles = preset.profiles.into_values();
    profiles.next().expect("its profile")
}

#[cfg(feature = "in-process")]
#[test]
fn a_models_bindings_are_kept_where_each_asks_a_size_or_a_band_alone() {
    fn engine(bindings: &str, more: &str) -> Engine {
        let text = format!(
            r#"{{"apiVersion":"smg.policy/v1","profiles":{{
                "first":{{"filter":["healthy"],"pick":"passthrough"}},
                "second":{{"filter":["healthy"],"pick":"random"}},
                "third":{{"filter":["healthy"],"pick":"random"}}}},
                "bindings":[{bindings}]{more}}}"#
        );
        let document: PolicySpec = serde_json::from_str(&text).expect("a well-formed document");
        let engine = document.validate_in(&stating(), &[]);
        engine.expect("the document validates")
    }
    const KEPT: &str = r#"
        {"match":{"model":"chat-a","priority":{"min":5}},"profile":"first"},
        {"match":{"model":"other"},"profile":"third"},
        {"match":{"model":"chat-*","prompt_tokens":{"min":8,"max":64}},"profile":"second"},
        {"match":{"model":"chat-a"},"profile":"third"}"#;
    let kept = engine(KEPT, r#","tenants":{"*":{"max_priority":9}}"#);
    let takers = kept.takers_of("chat-a", Phase::Single);
    let takers = takers.expect("sizes and bands alone");
    assert_eq!(takers.places(), [0, 2, 3], "its own and the pattern's");
    for size in [0, 7, 8, 64, 65] {
        for band in [-1, 4, 5, 9] {
            let facts = RequestFacts {
                model: "chat-a",
                prompt_tokens: size,
                priority: band,
                ..RequestFacts::default()
            };
            let looked = kept.drawn_profile_of(&facts);
            assert_eq!(takers.found(&facts), looked, "{size} tokens, band {band}");
        }
    }
    let pattern = kept.takers_of("chat-b", Phase::Single);
    let pattern = pattern.expect("sizes alone");
    assert_eq!(pattern.places(), [2]);
    let short = RequestFacts {
        model: "chat-b",
        prompt_tokens: 7,
        ..RequestFacts::default()
    };
    assert_eq!(pattern.found(&short), (None, Some(4)), "past the last");
    assert_eq!(pattern.found(&short), kept.drawn_profile_of(&short));

    const BY_TENANT: &str = r#"
        {"match":{"model":"chat-a","tenant":"acme"},"profile":"first"},
        {"match":{"model":"chat-a"},"profile":"second"},
        {"match":{"model":"other","prompt_tokens":{"min":8}},"profile":"first"},
        {"match":{"model":"other"},"profile":"third"}"#;
    let by_tenant = engine(BY_TENANT, r#","tenants":{"acme":{}}"#);
    let asked = by_tenant.takers_of("chat-a", Phase::Single);
    assert_eq!(asked, None, "a binding asks a tenant");
    let others = by_tenant.takers_of("other", Phase::Single);
    assert_eq!(others.expect("sizes alone").places(), [2, 3]);

    let cut = engine(KEPT, r#","tenants":{"acme":{"max_priority":4}}"#);
    let banded = cut.takers_of("chat-a", Phase::Single);
    let banded = banded.expect("sizes and bands alone");
    assert_eq!(banded.places(), [0, 2, 3]);
    for band in [-1, 0] {
        let facts = RequestFacts {
            model: "chat-a",
            prompt_tokens: 16,
            priority: band,
            ..RequestFacts::default()
        };
        let looked = cut.drawn_profile_of(&facts);
        assert_eq!(banded.found(&facts), looked, "band {band}");
    }
    let pattern = cut.takers_of("chat-b", Phase::Single);
    assert_eq!(pattern.expect("sizes alone").places(), [2]);

    let plain = engine(r#"{"match":{"model":"*"},"profile":"first"}"#, "");
    assert_eq!(plain.takers_of("chat-a", Phase::Single), None);
}

#[test]
fn an_uncached_tokens_match_declares_events_for_its_estimated_phases() {
    let phases = [Phase::Single, Phase::Prefill, Phase::Decode, Phase::Encode];
    let by_estimate = |bindings: &str| {
        document(bindings)
            .validate_in(&estimating(), &[])
            .expect("the document validates")
    };
    let row_events = |engine: &Engine, glob: &str| {
        let rows = engine.needs_rows();
        phases.map(|phase| {
            rows.iter()
                .find(|(model, at, _)| *model == glob && *at == phase)
                .is_some_and(|(_, _, needs)| needs.events)
        })
    };

    let single = by_estimate(
        r#"{"match":{"model":"chat-*","uncached_tokens":{"max":32}},"profile":"first"},
           {"match":{"model":"chat-*"},"profile":"second"},
           {"match":{"model":"*"},"profile":"third"}"#,
    );
    assert!(single.needs().events);
    assert_eq!(
        phases.map(|phase| single.needs_for("chat-1", phase).events),
        [true, true, false, false]
    );
    assert_eq!(
        phases.map(|phase| single.needs_for("embed-1", phase).events),
        [false; 4]
    );
    assert_eq!(
        phases.map(|phase| single.needs_for_phase(phase).events),
        [true, true, false, false]
    );
    assert_eq!(row_events(&single, "chat-*"), [true, true, false, false]);
    let without_events = Needs {
        events: false,
        ..single.needs()
    };
    assert!(!single.single_and_fed(without_events));
    assert!(single.single_and_fed(single.needs()));

    let pair = by_estimate(
        r#"{"match":{"model":"chat-*","uncached_tokens":{"max":32}},
            "plan":"pd-pair","profile":{"prefill":"first","decode":"third"}},
           {"match":{"model":"chat-*"},
            "plan":"pd-pair","profile":{"prefill":"second","decode":"third"}}"#,
    );
    assert!(pair.needs().events);
    assert_eq!(
        phases.map(|phase| pair.needs_for("chat-1", phase).events),
        [false, true, false, false]
    );
    assert_eq!(
        phases.map(|phase| pair.needs_for("embed-1", phase).events),
        [false; 4]
    );
    assert_eq!(
        phases.map(|phase| pair.needs_for_phase(phase).events),
        [false, true, false, false]
    );
    assert_eq!(row_events(&pair, "chat-*"), [false, true, false, false]);

    let epd = by_estimate(
        r#"{"match":{"model":"chat-*","uncached_tokens":{"max":32}},
            "plan":"epd","profile":{"encode":"second","prefill":"first","decode":"third"}},
           {"match":{"model":"chat-*"},
            "plan":"epd","profile":{"encode":"second","prefill":"second","decode":"third"}}"#,
    );
    assert!(epd.needs().events);
    assert_eq!(
        phases.map(|phase| epd.needs_for("chat-1", phase).events),
        [false, true, false, false]
    );
    assert_eq!(
        phases.map(|phase| epd.needs_for("embed-1", phase).events),
        [false; 4]
    );
    assert_eq!(
        phases.map(|phase| epd.needs_for_phase(phase).events),
        [false, true, false, false]
    );
    assert_eq!(row_events(&epd, "chat-*"), [false, true, false, false]);

    let behind = by_estimate(
        r#"{"match":{"model":"chat-a"},"profile":"second"},
           {"match":{"model":"chat-*","prompt_tokens":{"min":1000}},"profile":"third"},
           {"match":{"model":"chat-*","uncached_tokens":{"max":32}},"profile":"first"},
           {"match":{"model":"*"},"profile":"third"}"#,
    );
    assert!(!behind.needs_for("chat-a", Phase::Single).events);
    assert!(behind.needs_for("chat-b", Phase::Single).events);
    assert!(!behind.needs_for("embed-1", Phase::Single).events);

    let sized = engine_of(BY_SIZE);
    assert!(!sized.needs().events);
    assert_eq!(
        phases.map(|phase| sized.needs_for("chat-1", phase).events),
        [false; 4]
    );
    assert_eq!(
        phases.map(|phase| sized.needs_for_phase(phase).events),
        [false; 4]
    );
}
