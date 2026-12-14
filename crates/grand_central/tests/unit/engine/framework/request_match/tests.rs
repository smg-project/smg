//! The cases of a binding that asks a fact of the request beside its model
//! and its phase: which binding takes a request, what a question asked of
//! a model alone answers, and what a document that states no such field
//! keeps.

use super::{
    super::{DecisionScope, Engine, Filter, HoldersNamed, InTheWay, NotAlone, Place},
    HeaderAsked, RequestMatch, Tenant,
};
use crate::{
    document::spec::{PolicySpec, ProfileSpec, SpecError},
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

/// A document of the three profiles `first`, `second` and `third`, in
/// that order of their names, under `bindings`. `first` reads load
/// reports, and the others read nothing a host feeds.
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

/// The stock catalog of a host that states each request's tenant: a
/// binding matches by a tenant over it, and over no catalog that does not
/// say so. A binding matches by a priority band over every catalog.
fn stating() -> StageRegistry {
    StageRegistry::builtin().stating_tenants()
}

/// [`engine_of`] under a host that states a tenant ([`stating`]).
fn engine_stating(bindings: &str) -> Engine {
    let document = document(bindings);
    let engine = document.validate_in(&stating(), &[]);
    engine.expect("the document validates")
}

/// `document` with every tenant's cap at the highest band, so that a
/// request keeps the band its facts state: a document that writes no cap
/// holds each request at the table's default.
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

/// Long prompts of the `chat-` models under `first`, their other requests
/// under `second`, and every other model under `third`.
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

/// The position of the profile that decided a request of `tokens` token
/// ids for `model`, as [`profile_of`] says it.
fn decided_by(engine: &Engine, model: &str, tokens: u32) -> Option<u16> {
    let facts = RequestFacts {
        model,
        prompt_tokens: tokens,
        ..RequestFacts::default()
    };
    profile_of(engine, &facts)
}

/// The position of the profile that decided the request of `facts`:
/// `None` where no binding took it, which the decision says by its decline
/// under `binding`.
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

/// A binding that states `match.prompt_tokens` takes the requests of its
/// model whose prompt size lies in its bounds, both ends among them, and
/// no other: a request outside them falls to the next binding that takes
/// it. A bound left out stands at the end of the range. A request of
/// another model is the binding's of that model, whatever its size.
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

/// The size a binding reads is the one every stage reads: the count of
/// the request's token ids, and for a request of text alone its text's
/// bytes over four. A request that states no prompt reads zero.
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

/// The stock catalog of a host that takes the estimate of a request's
/// uncached tokens: a binding matches by the estimate over it, and over no
/// catalog that does not say so.
fn estimating() -> StageRegistry {
    StageRegistry::builtin().estimating_uncached_tokens()
}

/// A binding that states `match.uncached_tokens` takes the requests of its
/// model whose estimated uncached tokens lie in its bounds, both ends
/// among them, and no other: a request outside them falls to the next
/// binding that takes it. A bound left out stands at the end of the
/// range. The estimate is a fact apart from the prompt's size: a long
/// prompt that a worker holds most of reads as a short one, and a binding
/// that states both fields takes a request both hold for. The field makes
/// a host size a request and hash its prompt, of token ids and of text.
///
/// The facts state the estimate as what it takes off the prompt's size:
/// the leading blocks a worker holds, by the size they were counted with.
/// A request no block of which is held is estimated whole, and one held
/// past its end at nothing.
#[test]
fn a_binding_takes_the_requests_whose_estimate_lies_in_its_bounds() {
    let by_estimate = |bindings: &str| {
        let engine = document(bindings).validate_in(&estimating(), &[]);
        engine.expect("the document validates")
    };
    // A worker holds what the estimate leaves of the prompt, in blocks of
    // one token.
    let decided = |engine: &Engine, model: &str, size: u32, uncached: u32| {
        let facts = RequestFacts {
            model,
            prompt_tokens: size,
            block_size: 1,
            held_blocks: u16::try_from(size - uncached).expect("a count of blocks"),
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
    let estimate = |size: u32, block_size: u32, held_blocks: u16| {
        let facts = RequestFacts {
            prompt_tokens: size,
            block_size,
            held_blocks,
            ..RequestFacts::default()
        };
        facts.uncached_tokens()
    };
    assert_eq!(estimate(4_000, 64, 60), 160);
    assert_eq!(estimate(4_000, 64, 0), 4_000);
    assert_eq!(estimate(4_000, 64, 63), 0);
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

/// The engine says whether a binding of its document matches by the
/// estimate: a host in its own process takes one of each request under
/// such a document, and of none under any other.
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

/// The path of the estimate's field on the binding at `at`.
fn estimate_field(at: usize) -> String {
    format!("bindings[{at}].match.uncached_tokens")
}

/// A match by the estimate is refused by the field's own path where no
/// estimate is taken: over a catalog that does not say so, the stock one
/// among them. Over one that says so a binding of any plan takes the
/// field: a pair's and an encode request's, as a single's does. A field so
/// refused makes its document no matching one: the refusal read is the
/// field's own, ahead of what an earlier binding states that this build
/// lacks beside a match alone. Its bounds are held as a prompt size's are.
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
    // The second binding's field is refused by the second binding's path.
    let second = format!(r#"{{"match":{{"model":"other"}},"profile":"second"}},{estimated}"#);
    assert_eq!(
        lacks_in(&document(&second), &stock),
        Some((estimate_field(1), "the uncached-tokens matcher"))
    );
    // A pair's binding takes the field, and so does an encode request's.
    let pair = r#""plan":"pd-pair","profile":{"prefill":"first","decode":"second"}"#;
    let epd = r#""plan":"epd","profile":{"encode":"first","prefill":"second","decode":"third"}"#;
    let sided =
        |plan: &str| format!(r#"{{"match":{{"model":"m","uncached_tokens":{{"min":1}}}},{plan}}}"#);
    for plan in [pair, epd] {
        assert_eq!(lacks_in(&document(&sided(plan)), &estimating()), None);
    }
    // A field that is refused is no match of its document. So an earlier
    // binding's shadow that this build lacks beside a match is not asked,
    // and the refusal read is the field's own. Beside the field where it
    // is taken, that shadow is asked as beside any match.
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
    // Bounds that cross are refused as a prompt size's are, over either
    // catalog: the field's own check stands ahead of the build's word.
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

/// One estimate stands for a request, taken at its first statement. A
/// binding that lets the request name its profile has the name looked up
/// ahead of the decision, by a finding of the request's binding of its
/// own: that lookup takes the estimate, and the decision states its
/// number. So a match by the estimate stands beside such a binding: on the
/// estimate's own binding, on any binding a request of it can take, and
/// on one of a model the estimate's binding takes no request of.
///
/// An admission that may hold the request stands beside the match, under
/// `enforce` as under `count-only`, on the estimate's own binding and on a
/// later one of its model: the ask at a ticket's turn states the number
/// its ticket keeps of the first. The two stand together too.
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

    // An admission with a load limit, which holds requests under `enforce` and
    // none under `count-only`: on a later binding of the model, and on the
    // estimate's own.
    let held = format!(
        r#"{estimated},{{"match":{{"model":"m"}},"profile":"second","admission":"batch"}}"#
    );
    let own = r#"{"match":{"model":"m","uncached_tokens":{"min":1}},"profile":"first",
        "admission":"batch"},{"match":{"model":"m"},"profile":"second"}"#;
    for mode in [enforce, count_only] {
        assert_eq!(lacks(mode, &held), None, "{mode}");
        assert_eq!(lacks(mode, own), None, "{mode}");
    }

    // A binding that says `override: allowed`: on a later binding of the
    // model, on the estimate's own, and on one of another model.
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
    // The word stands beside an admission that holds requests too.
    let both = format!(
        r#"{estimated},{{"match":{{"model":"m"}},"profile":"second","override":"allowed",
           "admission":"batch"}}"#
    );
    assert_eq!(lacks(enforce, &both), None);
}

/// A binding that states `match.tenant` takes the requests of that tenant
/// and no other: by the tenant's text where the request holds it, byte for
/// byte, and by its fingerprint where the host holds that alone. A request
/// of no tenant is no such binding's. Neither field makes a host size a
/// request or read its headers.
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
        // A text that is another's under the tenant's own fingerprint.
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

/// A binding that states `match.priority` takes the requests whose band
/// lies in its bounds, both ends among them, and a bound left out stands
/// at the end of the bands. A request that states no band is in band
/// zero. The document caps no band ([`uncapped`]).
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

/// A host reads a request's caller only where the document asks it: the
/// engine says whether it reads a request's tenant and whether it reads a
/// priority band, each apart, on any binding of the document. A document
/// that states neither field says no twice, one that matches by a prompt
/// size among them. A canary that names its requests by their tenants
/// reads the tenant as a match by it does, and a canary by a share reads
/// neither.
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
        // A build without `in-process` refuses a match by priority.
        if !cfg!(feature = "in-process") && bindings.contains("priority") {
            continue;
        }
        let engine = engine_stating(bindings);
        assert_eq!(engine.asks_of_callers(), asks, "{bindings}");
    }
}

/// An admission that is on judges a request by its band, so its document
/// reads the band though no binding matches by one. The same admission
/// that no binding names is off, and reads nothing of a caller.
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

/// The headers `x-other` and `x-tier`, in that order, in the view of a
/// document under `bindings`, validated over `catalog`.
fn with_headers(bindings: &str, catalog: &StageRegistry) -> Engine {
    let mut document = document(bindings);
    document.view.headers = vec!["x-other".to_owned(), "x-tier".to_owned()];
    let engine = document.validate_in(catalog, &[]);
    engine.expect("the document validates")
}

/// A binding that states `match.header` takes the requests that carry the
/// header: with one of its values, byte for byte, where it names any, and
/// with any value where it names none. The header is the one the document
/// names, found by its place in the view's list. A document that matches
/// by a header has its host read a request's headers. The stock catalog
/// takes the field: every host hands a request's headers. A value is found
/// wherever the document wrote it: the first binding writes its two out
/// of the order of their bytes.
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

/// A binding that states several fields takes a request for which every
/// one of them holds: a request that fails one alone falls to the next
/// binding.
#[cfg(feature = "in-process")]
#[test]
fn every_field_a_binding_states_holds_for_a_request_it_takes() {
    let bindings = r#"{"match":{"model":"chat-*","tenant":"acme","priority":{"min":1,"max":3},
                     "prompt_tokens":{"max":100},
                     "header":{"name":"x-tier","values":["gold"]}},"profile":"first"},
           {"match":{"model":"*"},"profile":"second"}"#;
    // The headers of [`with_headers`], and no cap: the band 2 stands.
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

/// Where two bindings take a request, the earlier one in the document's
/// order decides it, and the later one is not asked: no binding is the
/// more specific. A request that no binding takes is declined under
/// `binding`, as a request of a model no binding names is.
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

/// A question asked of a model alone is answered where one binding takes
/// the model's every request, and as for a model no binding names where
/// the first binding that names it asks a fact of the request. What a
/// host feeds such a model is the union over the bindings its requests
/// can take, with the prompt's size the field reads. The document's own
/// summaries hold the size too, so a host that reads a prompt only where
/// a document sizes requests reads it.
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

    // The same three profiles under bindings that state no request field
    // size no request.
    let plain = engine_of(
        r#"{"match":{"model":"chat-*"},"profile":"second"},
           {"match":{"model":"*"},"profile":"third"}"#,
    );
    assert!(!plain.needs().prompt_size);
    assert_eq!(plain.binding_position("chat-1", Phase::Single), Some(0));
}

/// No pick alone decides a place whose first binding asks a fact of the
/// request: a pick reads no request. The place's answer names that
/// binding's profile and the match, and the document's first such place
/// is named the same way. A place of the same document whose one binding
/// takes every request is still one pick's.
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

/// The engine of a document that states a request field holds a table
/// with no place in it, and what each binding asks beside it. The engine
/// of a document that states none holds what it held: no table where it
/// walks its bindings, and a table that asks nothing where more of them
/// name an id.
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

/// The bindings a model's requests can take, by their places. Under a
/// document that states a request field they run from the first binding
/// that matches the model to the first that asks nothing. A document
/// that states none has no taker, whether the engine walks its bindings
/// or holds a table of them: the lookup's own binding takes every
/// request there, and the takers' walk asks no binding.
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

/// One test stands ahead of a walk. A document's first binding of every
/// model takes each request of a phase that its plan has a profile for,
/// and no binding is passed for it. A phase that its plan has none for
/// is walked, and so is a document whose first binding names an id.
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

/// What this build lacks beside a binding that matches by a fact of the
/// request is refused by its own path, on whichever binding states it. A
/// profile that reads a hash ring has its own cases ([`rings`]). Each of the
/// four request fields is such a match, a tenant under a host that
/// states tenants. A canary is taken beside such a match. A pair's
/// canary must name its profiles by side.
/// A pair's that names its sides is taken beside such a match over a
/// catalog that says a later decode's word, and refused by the canary's
/// own word over any other. A sessions rule is taken
/// beside such a match over a catalog that says its host keys a request by
/// the request's own binding, and refused by its path over any other. A
/// routing key has its own cases below, a shadow its own ([`shadows`]),
/// and so has a plan of several sides ([`pairs`]).
#[test]
fn what_is_not_built_beside_a_request_match_is_refused_by_its_path() {
    let sized = r#"{"match":{"model":"m","prompt_tokens":{"min":1}},"profile":"first"}"#;
    let refused = |bindings: &str| match document(bindings).validate() {
        Err(SpecError::NotInBuild { path, what }) => (path, what),
        other => panic!("validated as {other:?}"),
    };
    let beside = |binding: &str| refused(&format!("{sized},{binding}"));
    // A canary is taken beside a request match, on a binding that asks
    // nothing and on the one that asks: the engine asks it of a request
    // where the decision finds the request's binding.
    let taken = |bindings: &str| document(bindings).validate().map(|_| ());
    let canary = r#"{"profile":"second","canary":{"profile":"third","percent":5}}"#;
    assert_eq!(taken(&format!("{sized},{canary}")), Ok(()));
    let asking = concat!(
        r#"{"match":{"model":"m","prompt_tokens":{"min":1}},"profile":"first","#,
        r#""canary":{"profile":"third","percent":5}},{"profile":"second"}"#
    );
    assert_eq!(taken(asking), Ok(()));
    // A list keeps the second word of such a model, on whichever of its
    // bindings the canary stands: each request of it asks the canary of
    // its own binding.
    #[cfg(feature = "in-process")]
    for bindings in [format!("{sized},{canary}"), asking.to_owned()] {
        let engine = document(&bindings).validate();
        let engine = engine.expect("the document validates");
        let at = engine.binding_position("m", Phase::Single);
        let word = engine.list_word_at(at, "m", Phase::Single);
        assert_eq!(word, Some(Engine::SECOND_BY_REQUEST), "{bindings}");
    }
    // A pair's canary must name its profiles by side.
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
    // A pair's canary that names its sides is taken under `pd-pair` over a
    // catalog that says a later decode's word, and beside a pair's binding
    // that asks the size too: a pair's first decision asks the canary of
    // its request's own binding, and its later decode follows what the pair
    // says. That other binding names no canary, so the canary there names
    // a prefill profile alone ([`pairs`] holds that rule). Over a catalog
    // that does not say the word it is refused by the canary's own word,
    // there as elsewhere.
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
    let ruled = |bindings: &str| {
        let mut document = document(bindings);
        document.view.headers = vec!["x-session-id".to_owned()];
        let rule =
            serde_json::from_str(r#"{"sticky_header":"x-session-id"}"#).expect("a sessions rule");
        document.sessions.insert("sticky".to_owned(), rule);
        document
    };
    // A sessions rule beside a request match, on a binding that asks
    // nothing and on the one that asks, where the other binding the
    // model's requests can take states none. A host that does not say it
    // keys a request by the request's own binding may key it by its model
    // alone, and is answered no key where a model's bindings name two
    // things. So the stock catalog refuses the two, by the later binding's
    // rule and with the place of the earlier one, whichever of them states
    // the rule, and a catalog that says the word takes it. The stock
    // catalog takes the rule in a document that states no request field.
    let sessions = r#"{"profile":"second","sessions":"sticky"}"#;
    let asking = concat!(
        r#"{"match":{"model":"m","prompt_tokens":{"min":1}},"profile":"first","#,
        r#""sessions":"sticky"},{"profile":"second"}"#
    );
    let by_binding = StageRegistry::builtin().keying_by_binding();
    for bindings in [format!("{sized},{sessions}"), asking.to_owned()] {
        let taken = ruled(&bindings).validate_in(&by_binding, &[]);
        assert!(taken.is_ok(), "{bindings}");
        assert_eq!(
            ruled(&bindings).validate().err(),
            Some(SpecError::NotAlikeInBuild {
                path: "bindings[1].sessions".to_owned(),
                what: "a sessions key chosen by a fact of the request",
                other: 0,
            }),
            "{bindings}"
        );
    }
    let refused = ruled(asking).validate().err();
    assert_eq!(
        refused.map(|refusal| refusal.to_string()).as_deref(),
        Some(concat!(
            "bindings[1].sessions: a sessions key chosen by a fact of the request is not in ",
            "this build: it differs from that of bindings[0], which takes requests of the ",
            "same model"
        ))
    );
    assert!(ruled(sessions).validate().is_ok());
    assert!(ruled(sessions).validate_in(&by_binding, &[]).is_ok());
    // By whichever of the four fields the document matches: here the same
    // rule behind a tenant, a band and a header, over a catalog that
    // states a tenant and a band and does not say that its host keys a
    // request by the request's own binding.
    for matcher in [
        r#""tenant":"acme""#,
        r#""priority":{"max":-1}"#,
        r#""header":{"name":"x-session-id"}"#,
    ] {
        // A build without `in-process` refuses a match by priority.
        if !cfg!(feature = "in-process") && matcher.contains("priority") {
            continue;
        }
        let asking = format!(r#"{{"match":{{{matcher}}},"profile":"first"}},{sessions}"#);
        assert_eq!(
            ruled(&asking).validate_in(&stating(), &[]).err(),
            Some(SpecError::NotAlikeInBuild {
                path: "bindings[1].sessions".to_owned(),
                what: "a sessions key chosen by a fact of the request",
                other: 0,
            }),
            "{matcher}"
        );
    }
}

/// The document of `bindings` with each of `profiles` beside its three: a
/// name, and the stock preset whose profile stands under it.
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

/// What this build lacks in `document`, with its path, over `catalog`:
/// `None` where the document validates.
fn lacks_in(document: &PolicySpec, catalog: &StageRegistry) -> Option<(String, &'static str)> {
    match document.validate_in(catalog, &[]) {
        Ok(_) => None,
        Err(SpecError::NotInBuild { path, what }) => Some((path, what)),
        Err(other) => panic!("refused as {other:?}"),
    }
}

/// Under a host that may key a request by its model alone, the bindings
/// one request can be taken by name one key. The stock catalog says no
/// word of keying by the binding, so it holds them to that. Two bindings
/// of a model that state rules of one header are taken. Two that state
/// rules of two headers are refused by the later binding's rule, with the
/// place of the earlier binding, and so is a rule one of the two states
/// alone: the earlier or the later. Behind a binding that asks
/// nothing and names the model the two share no request, and the document
/// stands. A rule on another model's binding is no second key. Two
/// bindings that name no rule are taken, as before. A catalog that says
/// the word takes each of these documents. An id a rule issues is one
/// source more of its key: under a host that issues ids, two rules of one
/// header are one key where both issue an id or neither does.
#[test]
fn a_models_bindings_name_one_key_under_a_host_that_keys_by_the_model() {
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
        document.sessions = serde_json::from_str(rules).expect("the named rules");
        document
    };
    let refused = |spec: &PolicySpec| match spec.validate().err() {
        None => None,
        Some(SpecError::NotAlikeInBuild { path, what, other }) => Some((path, what, other)),
        Some(other) => panic!("refused as {other:?}"),
    };
    let a = r#"{"sticky":{"sticky_header":"x-a"}}"#;
    let b = r#"{"sticky":{"sticky_header":"x-b"}}"#;
    let both = r#"{"first":{"sticky_header":"x-a"},"second":{"sticky_header":"x-b"}}"#;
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
    // The later binding's rule, and the place of the earlier binding.
    let apart = || Some(("bindings[1].sessions".to_owned(), TWO_KEYS, 0));
    for (bindings, rules, lacks) in [
        (&one, a, None),
        (&two, both, apart()),
        (&earlier, a, apart()),
        (&later, b, apart()),
        (&behind, both, None),
        (&other, both, None),
        (&none, "{}", None),
    ] {
        let spec = ruled(bindings, rules);
        assert_eq!(refused(&spec), lacks, "{bindings}");
        let by_binding = StageRegistry::builtin().keying_by_binding();
        let taken = spec.validate_in(&by_binding, &[]);
        assert!(taken.is_ok(), "{bindings}: {:?}", taken.err());
    }

    // A rule that issues an id names one source more. Under a host that
    // issues ids, two rules of one header name one key where both issue
    // an id or neither does, and two keys where one alone does.
    #[cfg(feature = "in-process")]
    {
        let issuing = StageRegistry::builtin().issuing_session_ids();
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
                rule.sticky_header = "x-a".to_owned();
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

/// The view's routing key and its target source are taken under a match
/// by prompt size and under a match by model alone. A host that keys by
/// model reads the same block as one that keys by binding.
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

/// The view's target source beside a match by a request's estimated
/// uncached tokens, over a catalog whose host takes the estimate. The
/// number is read off the binding that a request's whole prompt finds,
/// where that binding's profile is the hash ring keyed by no prefix, and
/// a request that names its worker so takes no estimate. So the source
/// stands where each binding that the estimate can give a request reads
/// the number only if the binding that the whole prompt finds reads it.
///
/// The first binding matches by the estimate, and the second takes what it
/// leaves. Under a lower end the whole prompt finds the first, and the
/// estimate may go on to the second: a ring on the second alone is refused
/// by the source's path. Under an upper end the estimate may give the
/// first a request whose whole prompt goes on to the second: a ring on the
/// first alone is refused. With both ends stated each of the two is
/// refused so. Where no binding takes what the first leaves, a whole
/// prompt over its upper end finds none: a ring there is refused too, and
/// a profile that reads no number stands.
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
    // What refuses the document of `bindings` with the profile `ring`,
    // the hash ring keyed by no prefix, under the view's key.
    let checked = |bindings: &str| {
        let mut spec = document(bindings);
        let ring = serde_json::from_str(ring).expect("a profile");
        spec.profiles.insert("ring".to_owned(), ring);
        spec.view.routing_key = Some(serde_json::from_str(numbered).expect("a routing key"));
        spec.validate_in(&placing, &[]).err()
    };
    // The first binding, within `bound`, under `profile`.
    let estimated = |bound: &str, profile: &str| {
        let asks = format!(r#"{{"model":"m","uncached_tokens":{{{bound}}}}}"#);
        format!(r#"{{"match":{asks},"profile":"{profile}"}}"#)
    };
    let (lower, upper, both) = (r#""min":8"#, r#""max":8"#, r#""min":4,"max":8"#);
    for (bound, first, second, lacks) in [
        // Both read the number, or neither: whichever the estimate gives.
        (lower, "ring", "ring", false),
        (upper, "ring", "ring", false),
        (both, "ring", "ring", false),
        (both, "first", "second", false),
        // A lower end: the whole prompt finds the first.
        (lower, "ring", "second", false),
        (lower, "first", "ring", true),
        // An upper end: the whole prompt goes on to the second.
        (upper, "first", "ring", false),
        (upper, "ring", "second", true),
        // Both ends: each binding is the estimate's for some request.
        (both, "ring", "second", true),
        (both, "first", "ring", true),
    ] {
        let behind = format!(r#"{{"profile":"{second}"}}"#);
        let bindings = format!("{},{behind}", estimated(bound, first));
        let expected = lacks.then_some(&refused);
        assert_eq!(checked(&bindings).as_ref(), expected, "{bindings}");
    }
    // No binding takes what the first leaves.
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

/// The estimate moves no request between two bindings that no one request
/// can be taken by, so the view's target source stands over them. A
/// binding of the prompts of sixteen tokens and more matches by the
/// estimate under a profile that reads no number, and the hash ring takes
/// the prompts of fifteen tokens at the most. The estimate changes no
/// prompt's size, so no request of the first goes on to the ring. Where
/// the ring takes a prompt of sixteen tokens too, such a request could:
/// the source is refused by its path, as over two bindings that state no
/// size.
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

/// Two matches are apart where no one request holds for both, by a fact
/// that an estimate leaves as it is: two ranges of prompt sizes or of
/// priority bands that share no number, two tenants, or two lists of
/// values for one header that share none. Two ranges that meet at one
/// number part no two matches. Neither does a match that states no such
/// fact, a header asked for with no value, or two headers. Neither do two
/// ranges of estimated uncached tokens: the estimate is what moves. Two
/// lists of ten thousand values are told in one pass each.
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
    // Ten thousand values from `first` on, under one header.
    let long = |first: u32| {
        let values: Vec<String> = (first..first + 10_000).map(|n| n.to_string()).collect();
        RequestMatch {
            header: Some(HeaderAsked::of(0, &values)),
            ..RequestMatch::default()
        }
    };
    assert!(long(0).apart_from(&long(10_000)), "no value in common");
    assert!(!long(0).apart_from(&long(9_999)), "one value in common");
    // The long list against a short one, each way round. A document
    // writes its values in any order: `10` stands ahead of `9` by its
    // bytes and behind it in the list as written.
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
    // A request's value is searched among the long list's too: found
    // wherever the document wrote it, the last value as the first.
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

/// The profile of the `cache_aware` preset: its stages read who holds a
/// prompt.
fn aware() -> ProfileSpec {
    let preset = PolicySpec::preset("cache_aware").expect("a built-in preset");
    let mut profiles = preset.profiles.into_values();
    profiles.next().expect("its profile")
}

/// A list keeps the bindings its model's requests can take where each
/// asks a size or a band alone: its own and the patterns', in the
/// document's order, each with the sizes and the bands it takes. A
/// request is found among them what the lookup of every binding finds
/// it, at each bound of a size and of a band, and a request none takes
/// is lent the place past the last binding. The engine of a document
/// that asks a band makes each request's band, and asks the kept bindings
/// with the made one: a band at or under its tenant's cap, which the
/// lookup cuts no lower. Nothing is kept of a model one of whose bindings
/// asks a tenant, and nothing under a document that states no request
/// field.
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
    // The pattern's binding alone takes `chat-b`: its short prompt finds none.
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

    // A lower cap keeps them as well: a made band stands at or under it.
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
