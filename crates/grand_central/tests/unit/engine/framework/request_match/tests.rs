//! The cases of a binding that asks a fact of the request beside its model
//! and its phase: which binding takes a request, what a question asked of
//! a model alone answers, and what a document that states no such field
//! keeps.

use super::{
    super::{DecisionScope, Engine, Filter, InTheWay, NotAlone, Place},
    HoldersNamed,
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

mod pairs;

/// A document of the three profiles `first`, `second` and `third`, in
/// that order of their names, under `bindings`. `first` reads load
/// reports, and the others read nothing a host feeds.
fn document(bindings: &str) -> PolicySpec {
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","profiles":{{
            "first":{{"filter":["healthy"],"score":["least-load"],"pick":"best"}},
            "second":{{"filter":["healthy"],"pick":"passthrough"}},
            "third":{{"filter":["healthy"],"pick":"random"}}}},
            "bindings":[{bindings}]}}"#
    );
    serde_json::from_str(&text).expect("a well-formed document")
}

fn engine_of(bindings: &str) -> Engine {
    document(bindings)
        .validate()
        .expect("the document validates")
}

/// The stock catalog of a host that states each request's tenant and its
/// priority band: a binding matches by either one over it, and over no
/// catalog that does not say so.
fn stating() -> StageRegistry {
    StageRegistry::builtin()
        .stating_tenants()
        .stating_priorities()
}

/// [`engine_of`] under a host that states a tenant and a band
/// ([`stating`]).
fn engine_stating(bindings: &str) -> Engine {
    let document = document(bindings);
    let engine = document.validate_in(&stating(), &[]);
    engine.expect("the document validates")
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
/// among them, and on a binding of a plan of several sides, in words that
/// name the plan. A field so refused makes its document no matching one:
/// the refusal read is the field's own, ahead of a rule of an earlier
/// binding that stands beside a match alone. Its bounds are held as a
/// prompt size's are.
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
    for (plan, what) in [
        (
            r#""plan":"pd-pair","profiles":{"prefill":"first","decode":"second"}"#,
            "a match by a request's estimated uncached tokens on a binding of the pd-pair plan",
        ),
        (
            r#""plan":"epd","profiles":{"encode":"first","prefill":"second","decode":"third"}"#,
            "a match by a request's estimated uncached tokens on a binding of the epd plan",
        ),
    ] {
        let sided = format!(r#"{{"match":{{"model":"m","uncached_tokens":{{"min":1}}}},{plan}}}"#);
        assert_eq!(
            lacks_in(&document(&sided), &estimating()),
            Some((estimate_field(0), what)),
            "{plan}"
        );
    }
    // The field on a pair's binding is no match of its document. So an
    // earlier binding's rule that stands beside a match is not asked, and
    // the refusal read is the field's own. Beside the field where it is
    // taken, that rule is asked as beside any match.
    let keyed = r#"{"match":{"model":"other"},"profile":"second",
        "routing_key":{"sources":[{"header":"x-key"}]}}"#;
    let pair = r#""plan":"pd-pair","profiles":{"prefill":"first","decode":"second"}"#;
    let sided =
        format!(r#"{keyed},{{"match":{{"model":"m","uncached_tokens":{{"min":1}}}},{pair}}}"#);
    assert_eq!(
        lacks_in(&document(&sided), &estimating()),
        Some((
            estimate_field(1),
            "a match by a request's estimated uncached tokens on a binding of the pd-pair plan"
        ))
    );
    let taken = format!("{keyed},{estimated}");
    assert_eq!(
        lacks_in(&document(&taken), &estimating()),
        Some((
            "bindings[0].routing_key".to_owned(),
            "a routing key in a document that matches by a fact of the request"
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

/// One estimate stands for a request, taken at its first statement. So a
/// match by it is refused, by the field's own path, beside a binding that
/// lets the request name its profile: the name is looked up ahead of the
/// decision, by a second finding of the request's binding that holds no
/// number of the first. It is refused on the estimate's own binding and
/// on any binding a request of it can take, and stands beside such a
/// binding of a model the estimate's binding takes no request of.
///
/// An admission that may hold the request stands beside the match, under
/// `enforce` as under `log-only`, on the estimate's own binding and on a
/// later one of its model: the ask at a ticket's turn states the number
/// its ticket keeps of the first.
#[cfg(feature = "in-process")]
#[test]
fn a_match_by_the_estimate_stands_beside_a_hold_and_not_beside_a_named_profile() {
    let catalog = estimating()
        .naming_profiles()
        .stating_priorities()
        .holding_requests();
    let lacks = |mode: &str, bindings: &str| {
        let text = format!(
            r#"{{"apiVersion":"smg.policy/v1",
                "profiles":{{"first":{{"filter":["healthy"],"pick":"random"}},
                    "second":{{"filter":["healthy"],"pick":"passthrough"}}}},
                "admissions":{{"batch":{{"enabled":true,{mode}
                    "lines":[{{"used":{{"sent.requests":1}},"capacity":2}}],
                    "queue_timeout_ms":1000,"queue_size":8,
                    "retry_after_s":{{"min":1,"max":2}}}}}},
                "bindings":[{bindings}]}}"#
        );
        let document: PolicySpec = serde_json::from_str(&text).expect("a well-formed document");
        lacks_in(&document, &catalog)
    };
    let (enforce, log_only) = (r#""mode":"enforce","#, "");
    let estimated = r#"{"match":{"model":"m","uncached_tokens":{"min":1}},"profile":"first"}"#;
    let named = "a match by a request's estimated uncached tokens beside a binding that lets a request name its profile";
    let refused = |what: &'static str| Some((estimate_field(0), what));

    // An admission with a line, which holds requests under `enforce` and
    // none under `log-only`: on a later binding of the model, and on the
    // estimate's own.
    let held = format!(
        r#"{estimated},{{"match":{{"model":"m"}},"profile":"second","admission":"batch"}}"#
    );
    let own = r#"{"match":{"model":"m","uncached_tokens":{"min":1}},"profile":"first",
        "admission":"batch"},{"match":{"model":"m"},"profile":"second"}"#;
    for mode in [enforce, log_only] {
        assert_eq!(lacks(mode, &held), None, "{mode}");
        assert_eq!(lacks(mode, own), None, "{mode}");
    }

    // A binding that says `override: allowed`: on a later binding of the
    // model, on the estimate's own, and on one of another model.
    let naming = format!(
        r#"{estimated},{{"match":{{"model":"m"}},"profile":"second","override":"allowed"}}"#
    );
    assert_eq!(lacks(log_only, &naming), refused(named));
    let own = r#"{"match":{"model":"m","uncached_tokens":{"min":1}},"profile":"first",
        "override":"allowed"},{"match":{"model":"m"},"profile":"second"}"#;
    assert_eq!(lacks(log_only, own), refused(named));
    let apart = format!(
        r#"{estimated},{{"match":{{"model":"m"}},"profile":"second"}},
           {{"match":{{"model":"other"}},"profile":"second","override":"allowed"}}"#
    );
    assert_eq!(lacks(log_only, &apart), None);
    // The word refuses beside an admission that holds requests too.
    let both = format!(
        r#"{estimated},{{"match":{{"model":"m"}},"profile":"second","override":"allowed",
           "admission":"batch"}}"#
    );
    assert_eq!(lacks(enforce, &both), refused(named));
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
           {"match":{"model":"*","priority":{"min":0}},"profile":"second"}"#,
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
/// zero.
#[test]
fn a_binding_takes_the_requests_whose_priority_lies_in_its_bounds() {
    let engine = engine_stating(
        r#"{"match":{"priority":{"min":10}},"profile":"first"},
           {"match":{"priority":{"min":-5,"max":-1}},"profile":"second"},
           {"match":{"priority":{"max":-6}},"profile":"third"}"#,
    );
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

/// A host reads a request's caller only where a binding asks it: the
/// engine says whether one matches by a tenant and whether one matches by
/// a priority band, each apart, on any binding of the document. A document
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
        let engine = engine_stating(bindings);
        assert_eq!(engine.asks_of_callers(), asks, "{bindings}");
    }
}

/// An admission that is on judges a request by its band, so its document
/// reads the band though no binding matches by one. The same admission
/// turned off reads nothing of a caller.
#[cfg(feature = "in-process")]
#[test]
fn the_engine_says_an_admission_that_is_on_reads_a_band() {
    let asks = |enabled: bool| {
        let text = format!(
            r#"{{"apiVersion":"smg.policy/v1",
                "profiles":{{"first":{{"filter":["healthy"],"pick":"random"}}}},
                "admissions":{{"batch":{{"enabled":{enabled},
                    "lines":[{{"used":{{"sent.requests":1}},"capacity":2}}],
                    "queue_timeout_ms":1000,"queue_size":8,
                    "retry_after_s":{{"min":1,"max":2}}}}}},
                "bindings":[{{"match":{{"model":"*"}},"profile":"first",
                    "admission":"batch"}}]}}"#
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
/// takes the field: every host hands a request's headers.
#[test]
fn a_binding_takes_the_requests_that_carry_its_header() {
    let engine = with_headers(
        r#"{"match":{"header":{"name":"x-tier","values":["gold","silver"]}},"profile":"first"},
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
#[test]
fn every_field_a_binding_states_holds_for_a_request_it_takes() {
    let engine = with_headers(
        r#"{"match":{"model":"chat-*","tenant":"acme","priority":{"min":1,"max":3},
                     "prompt_tokens":{"max":100},
                     "header":{"name":"x-tier","values":["gold"]}},"profile":"first"},
           {"match":{"model":"*"},"profile":"second"}"#,
        &stating(),
    );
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

/// What this build lacks beside a binding that matches by a fact of the
/// request is refused by its own path, on whichever binding states it. A
/// profile that reads a hash ring has its own cases below. Each of the
/// four request fields is such a match, a tenant and a band under a host
/// that states them. A canary is taken beside such a match. One of one
/// profile under a pair's plan is still refused by the canary's own word.
/// A pair's that names its sides is taken beside such a match over a
/// catalog that says a later decode's word, and refused by the canary's
/// own word over any other. A sessions rule is taken
/// beside such a match over a catalog that says its host keys a request by
/// the request's own binding, and refused by its path over any other. A
/// routing key and a shadow have their own cases below, and so has a plan
/// of several sides ([`pairs`]).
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
    // A canary of one profile under a pair's plan beside the size is
    // refused by the canary's own word, the first one noted of its binding.
    let paired = concat!(
        r#"{"plan":"pd-pair","profiles":{"prefill":"second","decode":"second"},"#,
        r#""canary":{"profile":"third","percent":5}}"#
    );
    assert_eq!(
        beside(paired),
        (
            "bindings[1].canary".to_owned(),
            "a canary of one profile under a pair plan"
        )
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
        r#"{"plan":"pd-pair","profiles":{"prefill":"second","decode":"second"},"#,
        r#""canary":{"profiles":{"decode":"third"},"percent":5}}"#
    );
    let says = StageRegistry::builtin().following_first_decisions();
    assert!(document(sided).validate_in(&says, &[]).is_ok());
    let sized_pair = concat!(
        r#"{"match":{"model":"m","prompt_tokens":{"min":1}},"#,
        r#""plan":"pd-pair","profiles":{"prefill":"first","decode":"second"}}"#
    );
    let prefill_sided = concat!(
        r#"{"plan":"pd-pair","profiles":{"prefill":"second","decode":"second"},"#,
        r#""canary":{"profiles":{"prefill":"third"},"percent":5}}"#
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
    // By whichever of the four fields the document matches: here a routing
    // key, over a catalog that states a tenant and a band and does not say
    // that its host keys a request by the request's own binding.
    let keyed = r#"{"profile":"second","routing_key":{"sources":[{"rid":true}]}}"#;
    for matcher in [
        r#""tenant":"acme""#,
        r#""priority":{"max":-1}"#,
        r#""header":{"name":"x-session-id"}"#,
    ] {
        let asking = format!(r#"{{"match":{{{matcher}}},"profile":"first"}},{keyed}"#);
        let mut document = document(&asking);
        document.view.headers = vec!["x-session-id".to_owned()];
        assert_eq!(
            document.validate_in(&stating(), &[]).err(),
            Some(SpecError::NotInBuild {
                path: "bindings[1].routing_key".to_owned(),
                what: "a routing key in a document that matches by a fact of the request",
            }),
            "{matcher}"
        );
    }

    let ruled = |bindings: &str| {
        let mut document = document(bindings);
        document.view.headers = vec!["x-session-id".to_owned()];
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
    let sessions = r#"{"profile":"second","sessions":{"sticky_header":"x-session-id"}}"#;
    let asking = concat!(
        r#"{"match":{"model":"m","prompt_tokens":{"min":1}},"profile":"first","#,
        r#""sessions":{"sticky_header":"x-session-id"}},{"profile":"second"}"#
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

/// What a second profile that reads a hash ring by another rule for one
/// model's requests is refused in, beside a match on the request.
const SECOND_RING_RULE: &str = concat!(
    "a second profile that reads a hash ring by a rule of its own for one model's ",
    "requests in a document that matches by a fact of the request"
);

/// Beside a match on the request, a host that lends its ring by a maker of
/// its own states a request the places of its model's first profile that
/// reads a ring. Under it the profiles one model's requests can be decided
/// or asked by read a hash ring alike: by a request's heads cut under one
/// rule, or by the routing key's own text. Two models may read two rules,
/// and one model's bindings may name two profiles of one rule. A second
/// profile of another rule for one model's requests is refused by its own
/// path, the later of the two in the names' order, in words of its own: a
/// binding's own profile, its shadow's, one a request may name, and a
/// side's of a pair or of an `epd` binding beside its other side's.
///
/// A host whose requests state the places of the profile that decides them
/// takes each of those but the last: one that lends no ring, as the stock
/// table, and one that says so, as the placing calls' sum. The two sides
/// of one binding stay refused there, the later side by its own path, in
/// words that name the plan: one request has one list.
///
/// A canary's profile of another rule is refused by the canary's own
/// path, as it was, over each catalog of this case: the stock table, the
/// lender with a maker of its own, and the placing calls' sum. A catalog
/// of frames is none of them: it refuses a canary's own ring place ahead
/// of this, beside a match or not. So is a side's shadow that reads the
/// ring, by its own path under the shadow: its note stands ahead of what
/// a lender says of a second rule.
#[test]
fn the_profiles_one_models_requests_reach_read_a_ring_alike_beside_a_request_match() {
    let (heads, key) = ("prefix_hash", "consistent_hashing");
    // A profile that cuts a prompt at another depth than the preset's.
    let deep = |mut document: PolicySpec, name: &str| {
        let profile = serde_json::json!({
            "score": [{ "consistent-hash": { "prefix_tokens": 512 } }],
            "pick": "best",
        });
        let profile = serde_json::from_value(profile).expect("a profile");
        document.profiles.insert(name.to_owned(), profile);
        document
    };
    // The stock table lends no ring: its requests are stated no place, and
    // each ring stage places by its own ring. A lender with a maker of its
    // own states a request its model's first ring profile's places.
    let stock = StageRegistry::builtin();
    let lender = StageRegistry::builtin().lending_rings();
    let over = |catalog: &StageRegistry, bindings: &str, profiles: &[(&str, &str)]| {
        lacks_in(&with_presets(bindings, profiles), catalog)
    };
    let lacks = |bindings: &str, profiles: &[(&str, &str)]| over(&stock, bindings, profiles);
    let lent = |bindings: &str, profiles: &[(&str, &str)]| over(&lender, bindings, profiles);
    let refused = |name: &str| Some((format!("profiles.{name}"), SECOND_RING_RULE));
    // Two models, a ring profile each: of one rule, and of two.
    let two_models = r#"{"match":{"model":"m","prompt_tokens":{"min":1}},"profile":"ring"},
        {"match":{"model":"m"},"profile":"first"},
        {"match":{"model":"n"},"profile":"zone"}"#;
    for host in [&stock, &lender] {
        let alike = [("ring", heads), ("zone", heads)];
        assert_eq!(over(host, two_models, &alike), None);
        assert_eq!(
            over(host, two_models, &[("ring", heads), ("zone", key)]),
            None
        );
    }
    let apart = deep(with_presets(two_models, &[("ring", heads)]), "zone");
    assert_eq!(lacks_in(&apart, &stock), None);
    assert_eq!(lacks_in(&apart, &lender), None);
    // One model, two bindings told apart by the prompt's size: one rule
    // of heads or the key's text for both stands under either host. Of two
    // rules the lender refuses the later name, and a host that states a
    // request its own profile's places takes both.
    let one_model = r#"{"match":{"model":"m","prompt_tokens":{"min":1}},"profile":"ring"},
        {"match":{"model":"m"},"profile":"zone"}"#;
    for host in [&stock, &lender] {
        let by_heads = [("ring", heads), ("zone", heads)];
        assert_eq!(over(host, one_model, &by_heads), None);
        assert_eq!(over(host, one_model, &[("ring", key), ("zone", key)]), None);
    }
    for two in [
        [("ring", heads), ("zone", key)],
        [("ring", key), ("zone", heads)],
    ] {
        assert_eq!(lent(one_model, &two), refused("zone"), "{two:?}");
        assert_eq!(lacks(one_model, &two), None, "{two:?}");
    }
    let apart = deep(with_presets(one_model, &[("ring", heads)]), "zone");
    assert_eq!(lacks_in(&apart, &lender), refused("zone"));
    assert_eq!(lacks_in(&apart, &stock), None);
    // A binding's shadow reads the place its live profile states. One of
    // another rule is refused by the lender, and stands where no place is
    // stated for it.
    let shadowed = r#"{"match":{"model":"m","prompt_tokens":{"min":1}},"profile":"ring",
          "shadow":"zone"},
        {"match":{"model":"m"},"profile":"first"}"#;
    assert_eq!(lacks(shadowed, &[("ring", heads), ("zone", heads)]), None);
    let other = [("ring", heads), ("zone", key)];
    assert_eq!(lent(shadowed, &other), refused("zone"));
    assert_eq!(lacks(shadowed, &other), None);
    // A request may name any profile: every one counts for its model. A
    // build without the engine over worker lists has no catalog that
    // hands names, and none that says the placing calls' sum.
    #[cfg(feature = "in-process")]
    {
        let names = StageRegistry::builtin().naming_profiles();
        let names_lent = StageRegistry::builtin().naming_profiles().lending_rings();
        let named = r#"{"match":{"model":"m","prompt_tokens":{"min":1}},"profile":"ring",
              "override":"allowed"},
            {"match":{"model":"m"},"profile":"first"}"#;
        let taken = with_presets(named, &[("ring", heads), ("zone", heads)]);
        assert_eq!(lacks_in(&taken, &names), None);
        let other = with_presets(named, &[("ring", heads), ("zone", key)]);
        assert_eq!(lacks_in(&other, &names_lent), refused("zone"));
        assert_eq!(lacks_in(&other, &names), None);
        // A lender whose requests the placing calls make says their sum:
        // each request is stated the places of the profile that decides
        // it, and two rules stand on two bindings.
        let by_calls = StageRegistry::builtin()
            .lending_rings()
            .asking_by_placing_calls();
        for two in [
            [("ring", heads), ("zone", key)],
            [("ring", key), ("zone", heads)],
        ] {
            let document = with_presets(one_model, &two);
            assert_eq!(lacks_in(&document, &by_calls), None, "{two:?}");
        }
        let apart = deep(with_presets(one_model, &[("ring", heads)]), "zone");
        assert_eq!(lacks_in(&apart, &by_calls), None);
    }
    // A canary's profile of the binding's own rule stands. One of another
    // rule is refused by the canary's own path, in the canary's words,
    // over each catalog here: the stock table, which is asked nothing of
    // two rules, the lender with a maker of its own, and the placing
    // calls' sum. A catalog of frames is none of these: it refuses a
    // canary's own ring place ahead of this, beside a match or not.
    let canary = r#"{"match":{"model":"m","prompt_tokens":{"min":1}},"profile":"ring",
          "canary":{"profile":"zone","percent":5}},
        {"match":{"model":"m"},"profile":"first"}"#;
    assert_eq!(lacks(canary, &[("ring", heads), ("zone", heads)]), None);
    let other = [("ring", heads), ("zone", key)];
    let by_canary = lacks(canary, &other);
    let own = "a canary profile that reads a hash ring by a place of its own";
    assert_eq!(
        by_canary,
        Some(("bindings[0].canary.profile".to_owned(), own))
    );
    assert_eq!(lent(canary, &other), by_canary, "the lender");
    // And so is one that cuts a prompt at another depth.
    let deeper = deep(with_presets(canary, &[("ring", heads)]), "zone");
    assert_eq!(lacks_in(&deeper, &stock), by_canary);
    assert_eq!(lacks_in(&deeper, &lender), by_canary, "the lender");
    #[cfg(feature = "in-process")]
    {
        let by_calls = StageRegistry::builtin()
            .lending_rings()
            .asking_by_placing_calls();
        assert_eq!(over(&by_calls, canary, &other), by_canary, "the sum");
        assert_eq!(lacks_in(&deeper, &by_calls), by_canary, "the sum");
    }
    // A pair's two sides, and two of an `epd` binding's three, may each
    // name one where the binding names no canary: of one rule they stand.
    // Of two, a host that states a request its own profile's places
    // refuses the later side by its own path, in the plan's words, and a
    // lender with a maker of its own refuses the later name.
    const PAIRS: &str = concat!(
        "a pair's side whose profile reads a hash ring by another rule than its other ",
        "side's in a document that matches by a fact of the request"
    );
    const EPDS: &str = concat!(
        "a side of the epd plan whose profile reads a hash ring by another rule than ",
        "another side's in a document that matches by a fact of the request"
    );
    let says = StageRegistry::builtin().following_first_decisions();
    let lends = StageRegistry::builtin()
        .following_first_decisions()
        .lending_rings();
    let sides = |plan: &str, sides: &str| {
        format!(
            r#"{{"match":{{"model":"m","prompt_tokens":{{"min":1}}}},"plan":"{plan}",
                "profiles":{{{sides}}}}},
               {{"plan":"{plan}","profiles":{{{sides}}}}}"#
        )
    };
    let pair = sides("pd-pair", r#""prefill":"ring","decode":"zone""#);
    let epd = sides(
        "epd",
        r#""encode":"first","prefill":"ring","decode":"zone""#,
    );
    for (bindings, words) in [(&pair, PAIRS), (&epd, EPDS)] {
        let lacks = |host: &StageRegistry, profiles: &[(&str, &str)]| {
            lacks_in(&with_presets(bindings, profiles), host)
        };
        for host in [&says, &lends] {
            let by_heads = [("ring", heads), ("zone", heads)];
            assert_eq!(lacks(host, &by_heads), None, "{bindings}");
            let by_key = [("ring", key), ("zone", key)];
            assert_eq!(lacks(host, &by_key), None, "{bindings}");
        }
        // The sides stand in the names' order: `decode` ahead of `prefill`.
        let side = Some(("bindings[0].profiles.prefill".to_owned(), words));
        let two = [("ring", heads), ("zone", key)];
        assert_eq!(lacks(&says, &two), side, "{bindings}");
        assert_eq!(lacks(&lends, &two), refused("zone"), "{bindings}");
        let apart = deep(with_presets(bindings, &[("ring", heads)]), "zone");
        assert_eq!(lacks_in(&apart, &says), side, "{bindings}");
        assert_eq!(lacks_in(&apart, &lends), refused("zone"), "{bindings}");
    }
    // Two sides that name ONE profile read the ring by one rule, whatever
    // the profile's word. A profile of two depths states no one list, and
    // each of its stages places by its own ring on either side: neither
    // side is refused, under either host.
    let both = |mut document: PolicySpec| {
        let profile = serde_json::json!({
            "score": [
                { "consistent-hash": { "prefix_tokens": 256 } },
                { "consistent-hash": { "prefix_tokens": 512 } },
            ],
            "pick": "best",
        });
        let profile = serde_json::from_value(profile).expect("a profile");
        document.profiles.insert("both".to_owned(), profile);
        document
    };
    let pair = sides("pd-pair", r#""prefill":"both","decode":"both""#);
    let epd = sides(
        "epd",
        r#""encode":"first","prefill":"both","decode":"both""#,
    );
    for bindings in [&pair, &epd] {
        let one = both(with_presets(bindings, &[]));
        assert_eq!(lacks_in(&one, &says), None, "{bindings}");
        assert_eq!(lacks_in(&one, &lends), None, "{bindings}");
    }
    // A side's shadow that reads the ring is refused by its own path under
    // the shadow, beside a ring profile that the binding's own side names:
    // of one rule or of two, under either host. Its note stands ahead of
    // what the lender says of a second rule.
    const SHADOWED: &str = concat!(
        "a pair's side whose shadow reads a hash ring in a document that matches by a ",
        "fact of the request"
    );
    let own = r#""prefill":"ring","decode":"second""#;
    let shadowed = format!(
        r#"{{"match":{{"model":"m","prompt_tokens":{{"min":1}}}},"plan":"pd-pair",
            "profiles":{{{own}}},"shadow":{{"decode":"zone"}}}},
           {{"plan":"pd-pair","profiles":{{{own}}}}}"#
    );
    let path = Some(("bindings[0].shadow.decode".to_owned(), SHADOWED));
    for host in [&says, &lends] {
        for zone in [heads, key] {
            let document = with_presets(&shadowed, &[("ring", heads), ("zone", zone)]);
            assert_eq!(lacks_in(&document, host), path, "{zone}");
        }
    }
}

/// A document of several hundred models, each under a profile of its own
/// that reads a hash ring, two rules by turns, is taken beside a match on
/// the request: no two of its bindings share a request. Where two bindings
/// of two rules name one model, a lender with a maker of its own refuses
/// the later of their two names. Of two such pairs it is the name that
/// stands first, whichever pair the bindings' order meets first. The stock
/// table, which lends no ring, takes each of those documents: the walk
/// runs there too, for the word the engine is told. The check asks two
/// bindings at a time. One that asked every two profiles over every two
/// bindings would not come back from a document of this size.
#[test]
fn several_hundred_models_read_a_ring_by_a_profile_each_beside_a_request_match() {
    const MODELS: usize = 512;
    // The document's three profiles, and a profile each for the models:
    // `ring-000` onward, cut at 256 and at 512 tokens by turns.
    let with_rings = |bindings: &[String]| {
        let mut document = document(&bindings.join(","));
        for at in 0..MODELS {
            let depth = if at % 2 == 0 { 256 } else { 512 };
            let profile = serde_json::json!({
                "score": [{ "consistent-hash": { "prefix_tokens": depth } }],
                "pick": "best",
            });
            let profile = serde_json::from_value(profile).expect("a profile");
            document.profiles.insert(format!("ring-{at:03}"), profile);
        }
        document
    };
    let lender = StageRegistry::builtin().lending_rings();
    let stock = StageRegistry::builtin();
    let lacks = |bindings: &[String]| lacks_in(&with_rings(bindings), &lender);
    let stated = |bindings: &[String]| lacks_in(&with_rings(bindings), &stock);
    let refused = |name: &str| Some((format!("profiles.{name}"), SECOND_RING_RULE));
    // A model's sized requests, and the rest of a model's.
    let sized = |model: usize, profile: usize| {
        format!(
            r#"{{"match":{{"model":"m-{model:03}","prompt_tokens":{{"min":1}}}},
                "profile":"ring-{profile:03}"}}"#
        )
    };
    let rest = |model: usize, profile: usize| {
        format!(r#"{{"match":{{"model":"m-{model:03}"}},"profile":"ring-{profile:03}"}}"#)
    };
    // Each model under a profile of its own: the bindings' order runs
    // against the names'.
    let apart: Vec<String> = (0..MODELS).map(|at| sized(at, MODELS - 1 - at)).collect();
    assert_eq!(lacks(&apart), None);
    assert_eq!(stated(&apart), None);
    // The first two bindings name one model: the later of their names.
    let mut first = apart.clone();
    first[1] = rest(0, MODELS - 2);
    assert_eq!(lacks(&first), refused("ring-511"));
    assert_eq!(stated(&first), None);
    // So do the last two.
    let mut last = apart;
    last[MODELS - 1] = rest(MODELS - 2, 0);
    assert_eq!(lacks(&last), refused("ring-001"));
    // Both pairs: the name that stands first, of the pair met last.
    last[1] = rest(0, MODELS - 2);
    assert_eq!(lacks(&last), refused("ring-001"));
    assert_eq!(stated(&last), None);
}

/// A second profile that reads a hash ring and that no request can be
/// decided or asked by stays refused beside a match on the request, by its
/// own path and in the words it always was: no binding names it, and no
/// binding lets a request name its profile. So is a profile behind such a
/// one in the names' order. The profile's ring places by a request's heads
/// (`consistent-hash` with `prefix_tokens`), or by the routing key's own
/// text, and each form is refused beside each. One profile that reads a
/// ring stands beside one that reads who holds a prompt. A document that
/// states no request field takes every one of them.
#[test]
fn one_profile_that_reads_a_ring_stands_beside_a_request_match() {
    const SECOND: &str =
        "a second profile that reads a hash ring in a document that matches by a fact of the request";
    let stock = StageRegistry::builtin();
    let lacks = |bindings: &str, profiles: &[(&str, &str)]| {
        lacks_in(&with_presets(bindings, profiles), &stock)
    };
    let sized = r#"{"match":{"model":"m","prompt_tokens":{"min":1}},"profile":"first"}"#;
    let bound = format!(r#"{sized},{{"profile":"ring"}}"#);
    let by_heads = ("ring", "prefix_hash");
    assert_eq!(lacks(sized, &[by_heads]), None);
    assert_eq!(lacks(&bound, &[by_heads]), None);
    // A second by heads, bound or not, in the names' order.
    let second = Some(("profiles.zone".to_owned(), SECOND));
    assert_eq!(lacks(sized, &[by_heads, ("zone", "prefix_hash")]), second);
    assert_eq!(lacks(&bound, &[by_heads, ("zone", "prefix_hash")]), second);
    // One that places by the routing key's text is the one too, bound or
    // not: over the stock catalog, over one that keys a request by the
    // request's own binding, and over one that lends its ring.
    let by_key = ("ring", "consistent_hashing");
    let others = [
        StageRegistry::builtin().keying_by_binding(),
        StageRegistry::builtin().lending_rings(),
    ];
    for bindings in [sized, bound.as_str()] {
        assert_eq!(lacks(bindings, &[by_key]), None, "{bindings}");
        let document = with_presets(bindings, &[by_key]);
        for catalog in &others {
            assert_eq!(lacks_in(&document, catalog), None, "{bindings}");
        }
    }
    // Beside the one by heads it is the second, behind it and ahead of
    // it, and so is a second of its own form.
    let second_at = |name: &str| Some((format!("profiles.{name}"), SECOND));
    let behind = [by_heads, ("zone", "consistent_hashing")];
    assert_eq!(lacks(&bound, &behind), second_at("zone"));
    let ahead = [("key", "consistent_hashing"), by_heads];
    assert_eq!(lacks(&bound, &ahead), second_at("ring"));
    let twice = [by_key, ("zone", "consistent_hashing")];
    assert_eq!(lacks(&bound, &twice), second_at("zone"));
    // A shadow's profile counts: the one may be a binding's shadow, and a
    // second beside it is refused.
    let shadowed = format!(r#"{},"shadow":"ring"}}"#, &sized[..sized.len() - 1]);
    assert_eq!(lacks(&shadowed, &[by_heads]), None);
    assert_eq!(
        lacks(&shadowed, &[by_heads, ("zone", "prefix_hash")]),
        second
    );
    // Beside a profile that reads who holds a prompt.
    assert_eq!(lacks(&bound, &[by_heads, ("aware", "cache_aware")]), None);
    // A document that states no request field.
    let every = [
        by_heads,
        ("zone", "prefix_hash"),
        ("key", "consistent_hashing"),
    ];
    assert_eq!(lacks(r#"{"profile":"first"}"#, &every), None);
}

/// A pair's side may name the profile that reads a hash ring beside a
/// match on the request, where its binding names no canary: the prefill
/// side, the decode side or both, whichever way the ring places. What
/// answers for a model's place on a lent ring names that profile on a
/// side too. Beside a canary the side stands refused, by the side's own
/// path: the binding's own side, and its canary's. The catalog is one that
/// takes a pair's canary beside such a match, so the canary's side is
/// refused where the canary itself stands. The rule is the binding's own:
/// beside another binding's canary a binding that names none reads the
/// ring on its prefill side, and on its decode side too: beside a canary
/// the bindings one model's requests can take may name a decode profile
/// each.
#[test]
fn a_pairs_side_reads_the_ring_beside_a_request_match_where_no_canary_is_named() {
    const SIDE: &str = "a pair's side whose profile reads a hash ring on a binding that names a canary in a document that matches by a fact of the request";
    let says = StageRegistry::builtin().following_first_decisions();
    let sized = |sides: &str, more: &str| {
        format!(
            r#"{{"match":{{"model":"m","prompt_tokens":{{"min":1}}}},"plan":"pd-pair",
                "profiles":{{{sides}}}{more}}},
               {{"plan":"pd-pair","profiles":{{{sides}}}}}"#
        )
    };
    for ring in ["prefix_hash", "consistent_hashing"] {
        let lacks = |bindings: &str| {
            let document = with_presets(bindings, &[("ring", ring)]);
            lacks_in(&document, &says)
        };
        // The binding's own sides: neither, each, and both.
        let plain = r#""prefill":"second","decode":"third""#;
        for sides in [
            plain,
            r#""prefill":"ring","decode":"third""#,
            r#""prefill":"second","decode":"ring""#,
            r#""prefill":"ring","decode":"ring""#,
        ] {
            assert_eq!(lacks(&sized(sides, "")), None, "{ring}: {sides}");
        }
        // Beside a canary: the binding's own side.
        let own = r#""prefill":"second","decode":"ring""#;
        let canary = r#","canary":{"profiles":{"prefill":"second"},"percent":5}"#;
        let refused = Some(("bindings[0].profiles.decode".to_owned(), SIDE));
        assert_eq!(lacks(&sized(own, canary)), refused, "{ring}");
        // And its canary's side, where the canary itself stands.
        let canary = r#","canary":{"profiles":{"decode":"ring"},"percent":5}"#;
        let refused = Some(("bindings[0].canary.profiles.decode".to_owned(), SIDE));
        assert_eq!(lacks(&sized(plain, canary)), refused, "{ring}");
        // Beside another binding's canary: the prefill side of a binding
        // that names none.
        let apart = |sides: &str| {
            format!(
                r#"{{"match":{{"model":"m","prompt_tokens":{{"min":1}}}},"plan":"pd-pair",
                    "profiles":{{{sides}}}}},
                   {{"plan":"pd-pair","profiles":{{{plain}}},
                    "canary":{{"profiles":{{"prefill":"second"}},"percent":5}}}}"#
            )
        };
        let prefill = r#""prefill":"ring","decode":"third""#;
        assert_eq!(lacks(&apart(prefill)), None, "{ring}: {prefill}");
        // Its decode side too: it differs from the decode profile of the
        // canary's binding, and a decode profile each stands beside a
        // canary.
        assert_eq!(lacks(&apart(own)), None, "{ring}: {own}");
    }
}

/// A side of an `epd` binding may name that profile beside a match on the
/// request too: the encode side, the prefill's and the decode's, whichever
/// way the ring places. Beside a canary the side stands refused by its
/// own path, in words that name the plan, ahead of the canary's own
/// refusal.
#[test]
fn an_epd_bindings_sides_read_the_ring_beside_a_request_match() {
    const SIDE: &str = "a side of the epd plan whose profile reads a hash ring on a binding that names a canary in a document that matches by a fact of the request";
    let says = StageRegistry::builtin().following_first_decisions();
    let sized = |sides: &str, more: &str| {
        format!(
            r#"{{"match":{{"model":"m","prompt_tokens":{{"min":1}}}},"plan":"epd",
                "profiles":{{{sides}}}{more}}},
               {{"plan":"epd","profiles":{{{sides}}}}}"#
        )
    };
    for ring in ["prefix_hash", "consistent_hashing"] {
        let lacks = |bindings: &str| {
            let document = with_presets(bindings, &[("ring", ring)]);
            lacks_in(&document, &says)
        };
        for sides in [
            r#""encode":"first","prefill":"second","decode":"third""#,
            r#""encode":"ring","prefill":"second","decode":"third""#,
            r#""encode":"first","prefill":"ring","decode":"third""#,
            r#""encode":"first","prefill":"second","decode":"ring""#,
        ] {
            assert_eq!(lacks(&sized(sides, "")), None, "{ring}: {sides}");
        }
        // Beside a canary: the binding's own side.
        let own = r#""encode":"first","prefill":"second","decode":"ring""#;
        let canary = r#","canary":{"profiles":{"prefill":"second"},"percent":5}"#;
        let refused = Some(("bindings[0].profiles.decode".to_owned(), SIDE));
        assert_eq!(lacks(&sized(own, canary)), refused, "{ring}");
    }
}

/// What answers for a matched model's place on a lent ring is the model's
/// own: the rule of the first profile that reads a ring among the bindings
/// its requests can take, whichever of them names it and whichever takes
/// a request. So a host states every request of the model its heads'
/// places, and a request another profile decides reads none. A matched
/// model none of whose bindings reads the ring is stated none, and so is
/// every matched model of a document that holds no such profile. The word
/// of the routing key's own place is false for them all. A model one
/// binding takes whole keeps its lookup.
#[test]
fn a_matched_model_is_stated_the_heads_of_its_one_ring_profile() {
    let sized = |model: &str, long: &str, rest: &str| {
        format!(
            r#"{{"match":{{"model":"{model}","prompt_tokens":{{"min":4096}}}},"profile":"{long}"}},
               {{"match":{{"model":"{model}"}},"profile":"{rest}"}}"#
        )
    };
    let bindings = [
        sized("ahead-*", "ring", "second"),
        sized("behind-*", "second", "ring"),
        sized("other-*", "first", "third"),
        r#"{"match":{"model":"*"},"profile":"ring"}"#.to_owned(),
    ];
    let document = with_presets(&bindings.join(","), &[("ring", "prefix_hash")]);
    let engine = document.validate().expect("the document validates");
    let depth = |model: &str| {
        let rule = engine.states_head_places(model, Phase::Single);
        rule.map(|rule| rule.depth)
    };
    for model in ["ahead-1", "behind-1", "other-1", "whole-1"] {
        assert!(!engine.states_key_place(model, Phase::Single), "{model}");
    }
    assert_eq!(depth("ahead-1"), Some(256));
    assert_eq!(depth("behind-1"), Some(256));
    assert_eq!(depth("other-1"), None);
    assert_eq!(depth("whole-1"), Some(256));
    // A document that holds no profile that reads a ring.
    let none = engine_of(&sized("ahead-*", "first", "second"));
    assert!(none.states_head_places("ahead-1", Phase::Single).is_none());
}

/// A profile that reads a ring beside a request match may place by the
/// routing key's own text. Then the model's answer is the word of the
/// key's place: a host states every request of the model where its key
/// stands on the lent ring, whichever binding names the profile and
/// whichever takes a request, and no head's place. A matched model none of
/// whose bindings reads the ring is stated neither.
#[test]
fn a_matched_model_is_stated_the_key_place_of_its_one_ring_profile() {
    let sized = |model: &str, long: &str, rest: &str| {
        format!(
            r#"{{"match":{{"model":"{model}","prompt_tokens":{{"min":4096}}}},"profile":"{long}"}},
               {{"match":{{"model":"{model}"}},"profile":"{rest}"}}"#
        )
    };
    let bindings = [
        sized("ahead-*", "ring", "second"),
        sized("behind-*", "second", "ring"),
        sized("other-*", "first", "third"),
        r#"{"match":{"model":"*"},"profile":"ring"}"#.to_owned(),
    ];
    let document = with_presets(&bindings.join(","), &[("ring", "consistent_hashing")]);
    let engine = document.validate().expect("the document validates");
    for (model, keyed) in [
        ("ahead-1", true),
        ("behind-1", true),
        ("other-1", false),
        ("whole-1", true),
    ] {
        assert_eq!(
            engine.states_key_place(model, Phase::Single),
            keyed,
            "{model}"
        );
        let rule = engine.states_head_places(model, Phase::Single);
        assert!(rule.is_none(), "{model}");
    }
}

/// A pair asked at its prefill is placed by its decode profile too: what
/// answers for a matched model's place on a lent ring names the decode
/// profile of a pair whose decode side reads the ring. Each binding's word
/// of the document's build says so of its own pair. So under one document
/// a model whose pairs read the ring on their decode side is stated its
/// place at the prefill ask, and so is a model whose pairs read it on
/// their prefill side. A third matched model, none of whose bindings
/// reads a ring, is stated none, and neither is a model no binding names.
/// Whichever way the ring places.
#[test]
fn a_pairs_decode_ring_answers_for_its_own_models_prefill_ask() {
    let sized = |model: &str, sides: &str| {
        format!(
            r#"{{"match":{{"model":"{model}","prompt_tokens":{{"min":4096}}}},"plan":"pd-pair",
                "profiles":{{{sides}}}}},
               {{"match":{{"model":"{model}"}},"plan":"pd-pair","profiles":{{{sides}}}}}"#
        )
    };
    let bindings = [
        sized("decode-*", r#""prefill":"second","decode":"ring""#),
        sized("prefill-*", r#""prefill":"ring","decode":"third""#),
        sized("other-*", r#""prefill":"second","decode":"third""#),
    ];
    for ring in ["consistent_hashing", "prefix_hash"] {
        let document = with_presets(&bindings.join(","), &[("ring", ring)]);
        let engine = document.validate().expect("the document validates");
        let stated = |model: &str| {
            engine.states_key_place(model, Phase::Prefill)
                || engine.states_head_places(model, Phase::Prefill).is_some()
        };
        for (model, placed) in [
            ("decode-1", true),
            ("prefill-1", true),
            ("other-1", false),
            ("unnamed", false),
        ] {
            assert_eq!(stated(model), placed, "{ring}: {model}");
        }
    }
}

/// Over the catalog of a host that lends its ring, the one profile that
/// reads a ring beside a request match is held to no block of the view,
/// as under one binding: what makes a request states its heads' places for
/// every request of the model. The stock catalog holds its depth to the
/// blocks. Named as a shadow there, the profile is held to them over
/// either catalog, as a shadow is under one binding.
#[test]
fn the_lent_ring_places_a_matched_models_one_ring_profile() {
    let lending = StageRegistry::builtin().lending_rings();
    let spec = |ahead: &str| -> PolicySpec {
        let text = format!(
            r#"{{"apiVersion":"smg.policy/v1","view":{{"block_size":512}},
                "profiles":{{
                  "plain":{{"filter":["healthy"],"pick":"random"}},
                  "ring":{{"score":[{{"consistent-hash":{{"prefix_tokens":256}}}}],"pick":"best"}}}},
                "bindings":[
                  {{"match":{{"model":"m","prompt_tokens":{{"min":8}}}},{ahead}}},
                  {{"profile":"plain"}}]}}"#
        );
        serde_json::from_str(&text).expect("a well-formed document")
    };
    let held = |document: &PolicySpec, catalog: &StageRegistry| {
        let refusal = document.validate_in(catalog, &[]).err();
        refusal.map(|refusal| matches!(refusal, SpecError::BadField { .. }))
    };
    let live = spec(r#""profile":"ring""#);
    assert_eq!(held(&live, &lending), None);
    assert_eq!(held(&live, &StageRegistry::builtin()), Some(true));
    let shadow = spec(r#""profile":"plain","shadow":"ring""#);
    assert_eq!(held(&shadow, &lending), Some(true));
    assert_eq!(held(&shadow, &StageRegistry::builtin()), Some(true));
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
/// bindings that state no rule are taken, as before. A catalog that says
/// the word takes each of these documents. An id a rule issues is one
/// source more of its key: under a host that issues ids, two rules of one
/// header are one key where both issue an id or neither does.
#[test]
fn a_models_bindings_name_one_key_under_a_host_that_keys_by_the_model() {
    const TWO_KEYS: &str = "a sessions key chosen by a fact of the request";
    const LONG: &str = r#""model":"m","prompt_tokens":{"min":8}"#;
    const REST: &str = r#""model":"m""#;
    let binding = |matcher: &str, profile: &str, header: Option<&str>| {
        let rule = header.map_or(String::new(), |name| {
            format!(r#","sessions":{{"sticky_header":"{name}"}}"#)
        });
        format!(r#"{{"match":{{{matcher}}},"profile":"{profile}"{rule}}}"#)
    };
    let ruled = |bindings: &str| {
        let mut document = document(bindings);
        document.view.headers = vec!["x-a".to_owned(), "x-b".to_owned()];
        document
    };
    let refused = |bindings: &str| match ruled(bindings).validate().err() {
        None => None,
        Some(SpecError::NotAlikeInBuild { path, what, other }) => Some((path, what, other)),
        Some(other) => panic!("{bindings}: refused as {other:?}"),
    };
    let long = |header| binding(LONG, "first", header);
    let rest = |header| binding(REST, "second", header);
    let one = format!("{},{}", long(Some("x-a")), rest(Some("x-a")));
    let two = format!("{},{}", long(Some("x-a")), rest(Some("x-b")));
    let earlier = format!("{},{}", long(Some("x-a")), rest(None));
    let later = format!("{},{}", long(None), rest(Some("x-b")));
    let behind = format!("{},{two}", binding(REST, "third", None));
    let other = binding(r#""model":"other""#, "third", Some("x-b"));
    let other = format!("{one},{other}");
    let none = format!("{},{}", long(None), rest(None));
    // The later binding's rule, and the place of the earlier binding.
    let apart = || Some(("bindings[1].sessions".to_owned(), TWO_KEYS, 0));
    for (bindings, lacks) in [
        (&one, None),
        (&two, apart()),
        (&earlier, apart()),
        (&later, apart()),
        (&behind, None),
        (&other, None),
        (&none, None),
    ] {
        assert_eq!(refused(bindings), lacks, "{bindings}");
        let by_binding = StageRegistry::builtin().keying_by_binding();
        let taken = ruled(bindings).validate_in(&by_binding, &[]);
        assert!(taken.is_ok(), "{bindings}: {:?}", taken.err());
    }

    // A rule that issues an id names one source more. Under a host that
    // issues ids, two rules of one header name one key where both issue
    // an id or neither does, and two keys where one alone does.
    #[cfg(feature = "in-process")]
    {
        let issuing = StageRegistry::builtin().issuing_session_ids();
        let issues = |matcher: &str, profile: &str, issue: bool| {
            let rule = format!(r#""sticky_header":"x-a","issue_session_id":{issue}"#);
            format!(r#"{{"match":{{{matcher}}},"profile":"{profile}","sessions":{{{rule}}}}}"#)
        };
        for (long, rest, taken) in [
            (true, true, true),
            (false, false, true),
            (true, false, false),
        ] {
            let bindings = format!(
                "{},{}",
                issues(LONG, "first", long),
                issues(REST, "second", rest)
            );
            let refused = ruled(&bindings).validate_in(&issuing, &[]).err();
            let lacks = (!taken).then(|| SpecError::NotAlikeInBuild {
                path: "bindings[1].sessions".to_owned(),
                what: TWO_KEYS,
                other: 0,
            });
            assert_eq!(refused, lacks, "{bindings}");
        }
    }
}

/// A routing key is taken beside a match on the request over a catalog
/// that says its host keys a request by the request's own binding, on a
/// binding that asks nothing and on the one that asks. A host that does
/// not say the word may key a request by its model alone, and this build
/// holds such a host's bindings to one key by their rules alone. So the
/// stock catalog refuses the key, by the path of the binding that states
/// it. It takes the key in a document that states no request field.
#[test]
fn a_routing_key_beside_a_request_match_is_taken_where_its_host_keys_by_the_binding() {
    const KEY: &str = "a routing key in a document that matches by a fact of the request";
    let sized = r#"{"match":{"model":"m","prompt_tokens":{"min":1}},"profile":"first"}"#;
    let keyed = r#"{"profile":"second","routing_key":{"sources":[{"header":"x-routing-key"}]}}"#;
    let asking = concat!(
        r#"{"match":{"model":"m","prompt_tokens":{"min":1}},"profile":"first","#,
        r#""routing_key":{"sources":[{"rid":true}]}},{"profile":"second"}"#
    );
    let by_binding = StageRegistry::builtin().keying_by_binding();
    for (bindings, path) in [
        (format!("{sized},{keyed}"), "bindings[1].routing_key"),
        (asking.to_owned(), "bindings[0].routing_key"),
    ] {
        let over = document(&bindings).validate_in(&by_binding, &[]);
        assert!(over.is_ok(), "{bindings}: {:?}", over.err());
        assert_eq!(
            document(&bindings).validate().err(),
            Some(SpecError::NotInBuild {
                path: path.to_owned(),
                what: KEY,
            }),
            "{bindings}"
        );
    }
    assert!(document(keyed).validate().is_ok());
    // A host that asks by the placing calls alone says the word in their
    // sum: the key is taken there.
    #[cfg(feature = "in-process")]
    {
        let placing = StageRegistry::builtin().asking_by_placing_calls();
        let over = document(asking).validate_in(&placing, &[]);
        assert!(over.is_ok(), "{:?}", over.err());
    }
    // A target source stays refused in a key that is taken, by its own
    // path: the number a request names its worker by is read of the model
    // alone. The same key validates under a match by the model alone.
    let named = concat!(
        r#"{"profile":"second","routing_key":{"sources":["#,
        r#"{"header":"x-routing-key"},{"header":"x-target","target":true}]}}"#
    );
    let beside = document(&format!("{sized},{named}")).validate_in(&by_binding, &[]);
    assert_eq!(
        beside.err(),
        Some(SpecError::NotInBuild {
            path: "bindings[1].routing_key.sources[1].target".to_owned(),
            what: "a target source in a document that matches by a fact of the request",
        })
    );
    for catalog in [&by_binding, &StageRegistry::builtin()] {
        let alone = document(named).validate_in(catalog, &[]);
        assert!(alone.is_ok(), "{:?}", alone.err());
    }
}

/// The shadow of a binding of one profile is taken beside a match on the
/// request, over the stock catalog, on a binding that asks nothing and on
/// the one that asks: the engine asks it of a request behind the decision
/// that finds the request's binding. A list keeps the third word of such
/// a model, with a canary on another of its bindings or with none, and
/// the request's own binding says its shadow's word. A shadow whose
/// profile reads who holds a prompt is refused by the shadow's path: no
/// caller names such a shadow rows of its own there. A document that
/// states no request field takes it as before.
#[test]
fn a_shadow_beside_a_request_match_is_taken_where_it_reads_no_holder() {
    let sized = r#"{"match":{"model":"m","prompt_tokens":{"min":8}},"profile":"first"}"#;
    let shadowed = r#"{"profile":"second","shadow":"third"}"#;
    let asking = concat!(
        r#"{"match":{"model":"m","prompt_tokens":{"min":8}},"profile":"first","#,
        r#""shadow":"third"},{"profile":"second"}"#
    );
    // A fourth profile, for a canary. The catalog is one whose host states
    // a tenant: a canary names its requests by their tenants over it.
    let built = |bindings: &str| {
        let mut document = document(bindings);
        let fourth = r#"{"filter":["healthy"],"pick":"random"}"#;
        let fourth = serde_json::from_str(fourth).expect("a profile");
        document.profiles.insert("fourth".to_owned(), fourth);
        document.validate_in(&stating(), &[])
    };
    for bindings in [format!("{sized},{shadowed}"), asking.to_owned()] {
        assert!(built(&bindings).is_ok(), "{bindings}");
    }
    assert!(built(shadowed).is_ok());
    #[cfg(feature = "in-process")]
    {
        let sized_request = |tokens| RequestFacts {
            model: "m",
            prompt_tokens: tokens,
            ..RequestFacts::default()
        };
        // What one request's decisions say: the profile its live decision
        // ran under, the place that decision kept where the binding there
        // names a shadow, and the profile the shadow ran under, read at
        // that place. The profiles stand in their names' order: `first`,
        // `fourth`, `second`, `third`.
        let said = |engine: &Engine, facts: &RequestFacts<'_>| {
            let (rows, cx, of_pool) = (pool(), Constraints::default(), PoolFacts::default());
            let mut scratch = Scratch::new();
            let under = |decision: &Decision| decision.pick().map(|pick| pick.trace.profile);
            let live = engine.decide_keeping_by_request(facts, &of_pool, &rows, &cx, &mut scratch);
            let found = engine.shadow_found(&scratch).map(|(at, _)| at);
            let shadow = engine.shadow_kept(facts, &of_pool, &rows, &cx, &mut scratch);
            (under(&live), found, shadow.as_ref().and_then(under))
        };
        let shadowed_at = |at: u32| (Some(2_u16), Some(at), Some(3_u16));
        let unshadowed = (Some(0_u16), None, None);
        // The shadow on the binding that asks nothing: a short prompt's
        // own binding names it, and a long prompt's names none.
        let engine = built(&format!("{sized},{shadowed}")).expect("the document validates");
        let at = engine.binding_position("m", Phase::Single);
        assert_eq!(at, None);
        let word = engine.list_word_at(at, "m", Phase::Single);
        assert_eq!(word, Some(Engine::SHADOW_BY_REQUEST));
        assert_eq!(said(&engine, &sized_request(7)), shadowed_at(1));
        assert_eq!(said(&engine, &sized_request(8)), unshadowed);
        // On the binding that asks.
        let engine = built(asking).expect("the document validates");
        let word = engine.list_word_at(None, "m", Phase::Single);
        assert_eq!(word, Some(Engine::SHADOW_BY_REQUEST));
        assert_eq!(
            said(&engine, &sized_request(8)),
            (Some(0), Some(0), Some(3))
        );
        assert_eq!(said(&engine, &sized_request(7)), (Some(2), None, None));
        // A canary beside the shadow, which takes one tenant's requests:
        // the model keeps the shadow's word, a request the canary decides
        // asks no shadow, and every other request of the binding asks it.
        let with_canary = concat!(
            r#"{"match":{"model":"m","prompt_tokens":{"min":8}},"profile":"first"},"#,
            r#"{"profile":"second","shadow":"third","#,
            r#""canary":{"profile":"fourth","tenants":["acme"]}}"#
        );
        let engine = built(with_canary).expect("the document validates");
        let word = engine.list_word_at(None, "m", Phase::Single);
        assert_eq!(word, Some(Engine::SHADOW_BY_REQUEST));
        let of_tenant = |tenant| RequestFacts {
            tenant: Identity::plain(tenant),
            ..sized_request(7)
        };
        assert_eq!(said(&engine, &of_tenant("acme")), (Some(1), None, None));
        assert_eq!(said(&engine, &of_tenant("other")), shadowed_at(1));
        assert_eq!(said(&engine, &sized_request(7)), shadowed_at(1));
        assert_eq!(said(&engine, &sized_request(8)), unshadowed);
        // The shadow asked with no keeping decision by a request ahead of
        // it finds no place, and the entry of a model alone answers none
        // for such a model.
        let (rows, cx, of_pool) = (pool(), Constraints::default(), PoolFacts::default());
        let mut scratch = Scratch::new();
        let short = sized_request(7);
        assert!(engine
            .shadow_kept(&short, &of_pool, &rows, &cx, &mut scratch)
            .is_none());
        assert!(engine
            .shadow(&short, &of_pool, &rows, &cx, &mut scratch)
            .is_none());
    }
    // A shadow that reads who holds a prompt.
    let holding = |bindings: &str| {
        let mut document = document(bindings);
        document.profiles.insert("aware".to_owned(), aware());
        document.validate().map(|_| ())
    };
    let by_holders = r#"{"profile":"second","shadow":"aware"}"#;
    assert_eq!(
        holding(&format!("{sized},{by_holders}")).err(),
        Some(SpecError::NotInBuild {
            path: "bindings[1].shadow".to_owned(),
            what: concat!(
                "a shadow that reads who holds a prompt in a document that matches by a fact ",
                "of the request"
            ),
        })
    );
    assert_eq!(holding(by_holders), Ok(()));
}

/// A keeping decision by a request that answers before it reads its key
/// leaves no reading of an earlier one, as the keeping entry of a model
/// alone leaves none. Here a long prompt's binding pins a session and
/// names a shadow. The first decision reads the key, and its commit pins
/// a worker. The same request is decided again over a pool every worker
/// of which is overloaded: the live filters keep nobody, and the decision
/// answers before it reads its key. Its shadow, whose filters keep the
/// pool, reads the pins as they stand: the pinned worker, where its own
/// stages would place another.
#[cfg(feature = "in-process")]
#[test]
fn a_keeping_decision_by_a_request_that_read_no_key_leaves_no_earlier_reading() {
    use crate::tracking::lease::{Lease, Side};

    let text = r#"{"apiVersion":"smg.policy/v1","view":{"headers":["x-talk"]},
        "profiles":{
          "guarded":{"filter":["healthy","not-overloaded"],
                     "score":["least-requests"],"pick":"best"},
          "open":{"filter":["healthy"],"score":["least-requests"],"pick":"best"},
          "rest":{"filter":["healthy"],"pick":"random"}},
        "bindings":[
          {"match":{"model":"m","prompt_tokens":{"min":8}},"profile":"guarded",
           "shadow":"open","sessions":{"sticky_header":"x-talk"}},
          {"match":{"model":"m"},"profile":"rest"}]}"#;
    let document: PolicySpec = serde_json::from_str(text).expect("a well-formed document");
    let by_binding = StageRegistry::builtin().keying_by_binding();
    let engine = document.validate_in(&by_binding, &[]);
    let engine = engine.expect("the document validates");
    let facts = RequestFacts {
        model: "m",
        prompt_tokens: 8,
        session_key: Identity::hashed(61),
        now_micros: 71,
        ..RequestFacts::default()
    };
    let mut rows = pool();
    for (row, in_flight) in rows.iter_mut().zip([1, 3, 5]) {
        row.in_flight = in_flight;
    }
    let (of_pool, cx) = (PoolFacts::default(), Constraints::default());
    let mut scratch = Scratch::new();
    let live = engine.decide_keeping_by_request(&facts, &of_pool, &rows, &cx, &mut scratch);
    let pick = live.pick().expect("a pick");
    let target = pick.targets.as_slice()[0];
    assert_eq!(target.id, rows[0].id);
    let lease = Lease {
        session: facts.session(),
        session_verdict: pick.session_verdict,
        issued_micros: facts.now_micros,
        ..Lease::default()
    };
    engine.on_dispatched(&lease, &target, Side::Single, 0);
    rows[0].in_flight = 9;
    for row in &mut rows {
        row.health.overloaded = true;
    }
    let _ = engine.decide_keeping_by_request(&facts, &of_pool, &rows, &cx, &mut scratch);
    assert!(!scratch.sessions_found.is_of(facts.session().get(), &facts));
    let shadow = engine
        .shadow_kept(&facts, &of_pool, &rows, &cx, &mut scratch)
        .expect("a shadow decision");
    let first = shadow.pick().and_then(|pick| pick.targets.first());
    assert_eq!(first.map(|target| target.id), Some(rows[0].id));
}

/// A filter of a host's own build that opens a scope over the rows, as a
/// plugin's stage does. It keeps every row.
#[derive(Debug)]
struct Shown;

impl Lifecycle for Shown {}

impl DecisionScope for Shown {
    fn open(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &PoolFacts<'_>) {}

    fn close(&self) {}
}

impl Filter for Shown {
    fn name(&self) -> &'static str {
        "shown"
    }

    fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
        true
    }

    fn scope(&self) -> Option<&dyn DecisionScope> {
        Some(self)
    }
}

/// A shadow profile that shows its rows to a plugin gives a matched model
/// the word that its rows are written, as it gives the model of one
/// binding. A shadow reads the rows its live decision read, and the engine
/// declines a profile that shows its rows over a veto stated beside them.
/// The word is the model's, over the bindings a request of it can take:
/// the binding that asks names the shadow, or the one behind it does.
#[test]
fn a_shadow_that_shows_its_rows_gives_a_matched_model_its_word() {
    const SHADOW: &str = r#","shadow":"seen""#;
    let mut catalog = StageRegistry::builtin();
    catalog
        .filter("shown", || Box::new(Shown))
        .expect("a free name");
    let written = |long: &str, rest: &str| {
        let sized = r#"{"match":{"model":"m","prompt_tokens":{"min":8}},"profile":"first""#;
        let bindings = format!(r#"{sized}{long}}},{{"profile":"second"{rest}}}"#);
        let mut document = document(&bindings);
        let seen = r#"{"filter":["healthy","shown"],"pick":"random"}"#;
        let seen = serde_json::from_str(seen).expect("a profile");
        document.profiles.insert("seen".to_owned(), seen);
        let engine = document.validate_in(&catalog, &[]);
        let engine = engine.expect("the document validates");
        engine.reads_for("m", Phase::Single).1
    };
    assert!(!written("", ""));
    assert!(written(SHADOW, ""));
    assert!(written("", SHADOW));
}

/// The profile of the `cache_aware` preset: its stages read who holds a
/// prompt.
fn aware() -> ProfileSpec {
    let preset = PolicySpec::preset("cache_aware").expect("a built-in preset");
    let mut profiles = preset.profiles.into_values();
    profiles.next().expect("its profile")
}

/// Over a catalog that says its host reads holders by the profile, the
/// later of two profiles that read rows of their own is taken, and the
/// engine is told the rows each profile reads. The first such profile of
/// a model's bindings reads the table a list keeps by its model. Each
/// profile that a binding ahead reads apart from has a later set, and
/// later profiles that are named alike share one. A request states the
/// word of the profile that decides it, and zero where that profile
/// reads no holder.
#[test]
fn profiles_that_read_rows_of_their_own_are_told_their_sets() {
    let sized = |least: u32, profile: &str| {
        format!(
            r#"{{"match":{{"model":"m","prompt_tokens":{{"min":{least}}}}},"profile":"{profile}"}}"#
        )
    };
    let bindings = [
        sized(9, "held"),
        sized(5, "apart"),
        sized(3, "twin"),
        sized(1, "unruled"),
        r#"{"match":{"model":"m"},"profile":"first"}"#.to_owned(),
    ];
    let mut spec = document(&bindings.join(","));
    let mut apart = aware();
    apart.filter.truncate(1);
    let mut unruled = aware();
    unruled.score.remove(0);
    for (name, profile) in [
        ("held", aware()),
        ("apart", apart.clone()),
        ("twin", apart),
        ("unruled", unruled),
    ] {
        spec.profiles.insert(name.to_owned(), profile);
    }
    let by_profile = StageRegistry::builtin().reading_holders_by_profile();
    let engine = spec.validate_in(&by_profile, &[]).expect("taken");
    let rows = |tokens: u32| {
        engine.names_holders(&RequestFacts {
            model: "m",
            prompt_tokens: tokens,
            ..RequestFacts::default()
        })
    };
    assert_eq!(
        [rows(9), rows(5), rows(3), rows(1), rows(0)],
        [1, 2, 2, 3, 0]
    );
}

/// A document that matches by a fact of the request holds its profiles
/// that read who holds a prompt by model: a host keeps one table of a
/// list's holders, read by one profile's words. Two bindings that one
/// model's requests can take name two such profiles only where the two
/// are named alike. Where they are not, the later binding is refused, by
/// the field the document names its profile in. Bindings whose models
/// share none hold a profile each, and so do two that a binding between
/// them keeps every request from reaching both. A profile no binding
/// names counts for no model. A document that states no request field is
/// never asked. Two that are named alike are held to one test of a row
/// under any cap and to one accounting time, and stand under the key's
/// mark both or neither. The refusal stands ahead of what a model's pair
/// bindings are held to.
#[test]
fn a_matched_models_profiles_that_read_the_holders_are_named_alike() {
    const SECOND: &str = "a second profile that reads who holds a prompt by rows of its own for one model's requests in a document that matches by a fact of the request";
    // `alike` is `held` less its last scorer, which reads no holder.
    // `apart` holds a naming to another test of a row: one filter of
    // `held`'s alone. `unruled` is `held` less its first scorer, the
    // warm-up slice: the same filters, and no ruling of the warming rows.
    let with = |bindings: &str| {
        let mut document = document(bindings);
        let mut alike = aware();
        assert!(alike.score.pop().is_some());
        let mut apart = aware();
        assert!(apart.filter.len() > 1);
        apart.filter.truncate(1);
        let mut unruled = aware();
        unruled.score.remove(0);
        for (name, profile) in [
            ("held", aware()),
            ("alike", alike),
            ("apart", apart),
            ("unruled", unruled),
        ] {
            document.profiles.insert(name.to_owned(), profile);
        }
        document.validate().map(|_| ())
    };
    let refused = |at: usize, field: &str| {
        Err(SpecError::NotInBuild {
            path: format!("bindings[{at}].{field}"),
            what: SECOND,
        })
    };
    let sized = r#"{"match":{"model":"m","prompt_tokens":{"min":1}},"profile":"held"}"#;
    let then = |later: &str| with(&format!("{sized},{later}"));

    // The three are in the document, and no binding names two of them.
    assert_eq!(with(sized), Ok(()));
    assert_eq!(then(r#"{"match":{"model":"m"},"profile":"first"}"#), Ok(()));
    // One model's requests take both, and the two are named alike.
    assert_eq!(then(r#"{"match":{"model":"m"},"profile":"alike"}"#), Ok(()));
    // Not alike: the later binding, by the field that names its profile.
    for (later, field) in [
        (r#"{"match":{"model":"m"},"profile":"apart"}"#, "profile"),
        (r#"{"match":{"model":"m"},"profile":"unruled"}"#, "profile"),
        (
            r#"{"match":{"model":"m"},"profiles":{"single":"apart"}}"#,
            "profiles.single",
        ),
        (r#"{"match":{"model":"*"},"profile":"apart"}"#, "profile"),
        (
            r#"{"match":{"model":"m","prompt_tokens":{"min":9}},"profile":"apart"}"#,
            "profile",
        ),
    ] {
        assert_eq!(then(later), refused(1, field), "{later}");
    }
    // One profile under both bindings is one naming.
    assert_eq!(then(r#"{"match":{"model":"m"},"profile":"held"}"#), Ok(()));
    // A binding between the two that asks nothing takes each request of
    // the models it names. Where it names every model of one of the two,
    // no request reaches both, and the later one stands.
    let of_m = r#"{"match":{"model":"m"},"profile":"apart"}"#;
    let of_any = r#"{"match":{"model":"*"},"profile":"apart"}"#;
    for (between, later) in [
        (r#"{"match":{"model":"m"},"profile":"first"}"#, of_m),
        (r#"{"match":{"model":"*"},"profile":"first"}"#, of_m),
        (r#"{"match":{"model":"m"},"profile":"first"}"#, of_any),
    ] {
        let taken = then(&format!("{between},{later}"));
        assert_eq!(taken, Ok(()), "{between},{later}");
    }
    // One that covers another phase, or names not every model of either,
    // leaves requests that reach both: the later one is refused.
    for between in [
        r#"{"match":{"model":"m","phase":["encode"]},"profile":"first"}"#,
        r#"{"match":{"model":"m-*"},"profile":"first"}"#,
    ] {
        let shared = then(&format!("{between},{of_any}"));
        assert_eq!(shared, refused(2, "profile"), "{between}");
    }
    // The refusal stands ahead of what a model's pair bindings are held
    // to: a document that states both faults is refused as not in this
    // build, and one that states the pairs' alone as not alike. The pairs'
    // fault is two overload blocks: their decode profiles may differ.
    let pairs = concat!(
        r#"{"match":{"model":"p","prompt_tokens":{"min":9}},"plan":"pd-pair","#,
        r#""profiles":{"prefill":"second","decode":"third"}},"#,
        r#"{"match":{"model":"p"},"plan":"pd-pair","#,
        r#""profiles":{"prefill":"second","decode":"first"},"#,
        r#""overload":{"shed_when_all_vetoed":true}}"#
    );
    assert_eq!(then(&format!("{of_m},{pairs}")), refused(1, "profile"));
    let alone = with(pairs);
    assert!(
        matches!(alone, Err(SpecError::NotAlikeInBuild { other: 0, .. })),
        "{alone:?}"
    );
    // Models that share none: each keeps its own table.
    for later in [
        r#"{"match":{"model":"n"},"profile":"apart"}"#,
        r#"{"match":{"model":"n-*"},"profile":"apart"}"#,
    ] {
        assert_eq!(then(later), Ok(()), "{later}");
    }
    // Phases that share none.
    let phased =
        r#"{"match":{"model":"m","phase":["single"],"prompt_tokens":{"min":1}},"profile":"held"}"#;
    let encode = r#"{"match":{"model":"m","phase":["encode"]},"profile":"apart"}"#;
    assert_eq!(with(&format!("{phased},{encode}")), Ok(()));
    // The earlier binding asks nothing: no request of its model reaches
    // the later one.
    let unasked = concat!(
        r#"{"match":{"model":"m"},"profile":"held"},"#,
        r#"{"match":{"model":"m","prompt_tokens":{"min":1}},"profile":"apart"}"#
    );
    assert_eq!(with(unasked), Ok(()));
    // A document that states no request field holds as many as it writes.
    let plain = concat!(
        r#"{"match":{"model":"m","phase":["single"]},"profile":"held"},"#,
        r#"{"match":{"model":"m"},"profile":"apart"}"#
    );
    assert_eq!(with(plain), Ok(()));

    // Two profiles that take no sample are named every holder, and no cap
    // fills. A host may hold a naming to its profile's test of a row
    // under any cap, so the two are held to one test there too.
    let whole = |filters: &str, scorers: &str| -> ProfileSpec {
        let text = format!(r#"{{"filter":[{filters}],"score":[{scorers}],"pick":"best"}}"#);
        serde_json::from_str(&text).expect("a profile")
    };
    let both = r#""healthy","not-tried""#;
    let timed = |ms: u32| format!(r#"{{"prefix-affinity":{{"accounting_ttl_ms":{ms}}}}}"#);
    let uncapped = |first: &str, later: &str| {
        let sized = format!(
            r#"{{"match":{{"model":"m","prompt_tokens":{{"min":1}}}},"profile":"{first}"}}"#
        );
        let later = format!(r#"{{"match":{{"model":"m"}},"profile":"{later}"}}"#);
        let mut document = document(&format!("{sized},{later}"));
        for (name, profile) in [
            ("whole", whole(both, r#""prefix-affinity""#)),
            (
                "whole-too",
                whole(both, r#""prefix-affinity","least-load""#),
            ),
            ("narrow", whole(r#""healthy""#, r#""prefix-affinity""#)),
            ("timed", whole(both, &timed(200))),
            (
                "timed-too",
                whole(both, &format!(r#"{},"least-load""#, timed(200))),
            ),
            ("timed-longer", whole(both, &timed(300))),
        ] {
            document.profiles.insert(name.to_owned(), profile);
        }
        document.validate()
    };
    let engine = uncapped("whole", "whole-too").expect("the document validates");
    assert_eq!(engine.affinity_rows_cap("m", Phase::Single), u32::MAX);
    assert_eq!(
        uncapped("whole", "narrow").map(|_| ()),
        refused(1, "profile")
    );
    // The accounting time is a word of the naming: the validator hands
    // each profile's own, as it tells the engine behind the build.
    assert_eq!(uncapped("timed", "timed-too").map(|_| ()), Ok(()));
    assert_eq!(
        uncapped("timed", "timed-longer").map(|_| ()),
        refused(1, "profile")
    );

    // Two profiles that draw a sample are named the sample's rows. What a
    // stage weighs its rows by is no word of the naming: a weight, the
    // match threshold, the spill gate, the slice's share, another scorer
    // that answers row by row. What turns the naming is: the sample's
    // size, a stage that weighs every holder, a gate that reads every
    // row, the source of the holders and the ruling of the warming rows.
    let drawn = |slice: &str, prefix: &str, gate: &str, last: &str, sample: u32| {
        let score = format!(
            r#"{{"warmup-slice":{{{slice}}}}},{{"prefix-affinity":{{{prefix}}}}},{{"kv-pressure":{{{gate}}}}},"{last}""#
        );
        let pick = format!(r#"{{"best":{{"sample":{sample}}}}}"#);
        let text = format!(r#"{{"filter":[{both}],"score":[{score}],"pick":{pick}}}"#);
        serde_json::from_str::<ProfileSpec>(&text).expect("a profile")
    };
    let sampled = |first: &str, later: &str| {
        let sized = format!(
            r#"{{"match":{{"model":"m","prompt_tokens":{{"min":1}}}},"profile":"{first}"}}"#
        );
        let later = format!(r#"{{"match":{{"model":"m"}},"profile":"{later}"}}"#);
        let mut document = document(&format!("{sized},{later}"));
        let slice = r#""weight":2.0,"share":0.5,"divert_every":4,"miss_share":0.2"#;
        let prefix = concat!(
            r#""weight":3.0,"threshold":0.5,"#,
            r#""spill":{"abs":8,"rel":2.0,"prefix_margin_tokens":64}"#
        );
        for (name, profile) in [
            ("drawn", drawn("", "", "", "least-load", 16)),
            ("weighed", drawn(slice, prefix, "", "least-requests", 16)),
            (
                "tempered",
                drawn("", r#""temperature":0.5"#, "", "least-load", 16),
            ),
            ("decayed", drawn("", r#""decay":0.5"#, "", "least-load", 16)),
            ("narrower", drawn("", "", "", "least-load", 8)),
            (
                "indexed",
                drawn("", r#""source":"index""#, "", "least-load", 16),
            ),
            ("younger", drawn(r#""secs":30"#, "", "", "least-load", 16)),
            ("gated", drawn("", "", r#""spread":0.5"#, "least-load", 16)),
            (
                "timed-plain",
                drawn("", r#""accounting_ttl_ms":200"#, "", "least-load", 16),
            ),
            (
                "timed-tempered",
                drawn(
                    "",
                    r#""accounting_ttl_ms":200,"temperature":0.5"#,
                    "",
                    "least-load",
                    16,
                ),
            ),
            (
                "indexed-timed",
                drawn(
                    "",
                    r#""source":"index","accounting_ttl_ms":200"#,
                    "",
                    "least-load",
                    16,
                ),
            ),
            (
                "indexed-timed-tempered",
                drawn(
                    "",
                    r#""source":"index","accounting_ttl_ms":200,"temperature":0.5"#,
                    "",
                    "least-load",
                    16,
                ),
            ),
        ] {
            document.profiles.insert(name.to_owned(), profile);
        }
        document.validate()
    };
    let engine = sampled("drawn", "weighed").expect("the document validates");
    assert_eq!(engine.affinity_rows_cap("m", Phase::Single), 16);
    // Each of the two weighs every holder, one by a temperature and one
    // by a decay: both are named every holder.
    let engine = sampled("tempered", "decayed").expect("the document validates");
    assert_eq!(engine.affinity_rows_cap("m", Phase::Single), u32::MAX);
    // So does each of two under one accounting time, whatever temperature
    // either writes.
    let engine = sampled("timed-plain", "timed-tempered").expect("the document validates");
    assert_eq!(engine.affinity_rows_cap("m", Phase::Single), u32::MAX);
    // A source that reads no time keeps a profile on its sample, whatever
    // time it writes: the time is no word of the naming there, and a
    // temperature beside it still parts the two.
    let engine = sampled("indexed", "indexed-timed").expect("the document validates");
    assert_eq!(engine.affinity_rows_cap("m", Phase::Single), 16);
    assert_eq!(
        sampled("indexed-timed", "indexed-timed-tempered").map(|_| ()),
        refused(1, "profile")
    );
    for later in [
        "tempered", "decayed", "narrower", "indexed", "younger", "gated",
    ] {
        let apart = sampled("drawn", later).map(|_| ());
        assert_eq!(apart, refused(1, "profile"), "{later}");
    }

    // A rule of the document is a stage of its own, asked by a call: no
    // two profiles that hold one are known to refuse the same rows. One
    // such profile under both bindings is still one naming.
    let ruled = |later: &str| {
        let sized = r#"{"match":{"model":"m","prompt_tokens":{"min":1}},"profile":"ruled"}"#;
        let later = format!(r#"{{"match":{{"model":"m"}},"profile":"{later}"}}"#);
        let mut document = document(&format!("{sized},{later}"));
        let rule = r#"{"has-room":{"used":{"candidate.in_flight":1},"capacity":8}}"#;
        let mut ruled = aware();
        ruled
            .filter
            .push(serde_json::from_str(rule).expect("a rule"));
        for name in ["ruled", "ruled-too"] {
            document.profiles.insert(name.to_owned(), ruled.clone());
        }
        document.validate().map(|_| ())
    };
    assert_eq!(ruled("ruled"), Ok(()));
    assert_eq!(ruled("ruled-too"), refused(1, "profile"));

    // The key's mark is a part of the test, and no document reaches it
    // beside a request field. The words are made here by hand, as the
    // validator makes them: two profiles named alike stand with both
    // under the mark or neither, and under one accounting time.
    let built = {
        let later = r#"{"match":{"model":"m"},"profile":"alike"}"#;
        let mut document = document(&format!("{sized},{later}"));
        let mut alike = aware();
        assert!(alike.score.pop().is_some());
        document.profiles.insert("held".to_owned(), aware());
        document.profiles.insert("alike".to_owned(), alike);
        document.validate().expect("the document validates")
    };
    let named = |name: &str, within: u32, keyed: bool| {
        let mut profiles = built.profiles().iter();
        let profile = profiles.find(|profile| profile.name == name);
        HoldersNamed::of(profile.expect("a profile of the document"), within, keyed)
    };
    let held = |within: u32, keyed: bool| named("held", within, keyed);
    assert!(held(0, false).alike(&named("alike", 0, false)));
    assert!(
        !held(0, true).alike(&named("alike", 0, false)),
        "one marked"
    );
    assert!(held(0, true).alike(&named("alike", 0, true)), "both marked");
    assert!(
        !held(9, false).alike(&named("alike", 0, false)),
        "one timed"
    );
}

/// A canary's profile counts for no model in that walk: the engine takes
/// a canary only where its profile reads the rows named for its own
/// binding's profile. So a canary that reads who holds a prompt stands
/// beside a second binding of its model whose profile reads them too,
/// where the three are named alike, and the model's list is named by the
/// first taker's words. A canary held to another test of a row is
/// refused by the canary's own path.
#[test]
fn a_canary_that_reads_the_holders_stands_beside_a_second_binding_named_alike() {
    let with = |canary: &str| {
        let sized = r#"{"match":{"model":"m","prompt_tokens":{"min":1}},"profile":"held""#;
        let canary = format!(r#""canary":{{"profile":"{canary}","percent":5}}"#);
        let rest = r#"{"match":{"model":"m"},"profile":"alike"}"#;
        let mut document = document(&format!("{sized},{canary}}},{rest}"));
        let mut alike = aware();
        assert!(alike.score.pop().is_some());
        let mut apart = aware();
        apart.filter.truncate(1);
        for (name, profile) in [
            ("held", aware()),
            ("alike", alike.clone()),
            ("zz-alike", alike),
            ("apart", apart),
        ] {
            document.profiles.insert(name.to_owned(), profile);
        }
        document.validate()
    };
    let engine = with("zz-alike").expect("the document validates");
    let mut alone = document(r#"{"match":{"model":"*"},"profile":"held"}"#);
    alone.profiles.insert("held".to_owned(), aware());
    let alone = alone.validate().expect("the document validates");
    let cap = alone.affinity_rows_cap("m", Phase::Single);
    assert_ne!(cap, 0);
    assert!(engine.binding("m", Phase::Single).is_none());
    assert_eq!(engine.affinity_rows_cap("m", Phase::Single), cap);
    assert_eq!(
        engine.warm_up_rule_for("m", Phase::Single),
        alone.warm_up_rule_for("m", Phase::Single)
    );
    assert_eq!(
        with("apart").err(),
        Some(SpecError::NotInBuild {
            path: "bindings[0].canary.profile".to_owned(),
            what: "a canary profile that reads affinity rows of its own",
        })
    );
}

/// The holders' questions a host asks of a model alone answer by the one
/// profile of the document that reads who holds a prompt, where a binding
/// the model's requests can take names it: the host reads one table of a
/// list's holders by that profile's cap and ruling. A request is named its
/// holders where the profile that decides it reads them, and no other
/// request of the model is. A model none of whose bindings names that
/// profile has no holders' profile, and none of its requests is named any.
#[test]
fn the_holders_of_a_matched_model_are_asked_of_its_one_profile_that_reads_them() {
    let bound = |bindings: &str| {
        let mut document = document(bindings);
        document.profiles.insert("held".to_owned(), aware());
        document.validate().expect("the document validates")
    };
    let engine = bound(
        r#"{"match":{"model":"chat-*","prompt_tokens":{"max":99}},"profile":"second"},
           {"match":{"model":"chat-*","prompt_tokens":{"min":4096}},"profile":"held"},
           {"match":{"model":"chat-*"},"profile":"second"},
           {"match":{"model":"embed-*","prompt_tokens":{"min":1}},"profile":"second"},
           {"match":{"model":"*"},"profile":"held"}"#,
    );
    // The same profile where one binding takes a model's every request.
    let alone = bound(r#"{"match":{"model":"*"},"profile":"held"}"#);
    let (cap, rule) = (
        alone.affinity_rows_cap("m", Phase::Single),
        alone.warm_up_rule_for("m", Phase::Single),
    );
    assert_ne!(cap, 0);

    assert!(engine.binding("chat-1", Phase::Single).is_none());
    assert_eq!(engine.affinity_rows_cap("chat-1", Phase::Single), cap);
    assert_eq!(engine.warm_up_rule_for("chat-1", Phase::Single), rule);
    assert!(engine.needs_for("chat-1", Phase::Single).affinity);
    // A model whose requests fall to the last binding whatever they state.
    assert_eq!(engine.affinity_rows_cap("other", Phase::Single), cap);
    // No binding a request of this model can take names the profile: the
    // one behind its last is never reached.
    let embed = bound(
        r#"{"match":{"model":"embed-*","prompt_tokens":{"min":1}},"profile":"second"},
           {"match":{"model":"embed-*"},"profile":"third"},
           {"match":{"model":"*"},"profile":"held"}"#,
    );
    assert_eq!(embed.affinity_rows_cap("embed-1", Phase::Single), 0);
    assert_eq!(embed.warm_up_rule_for("embed-1", Phase::Single), None);
    assert!(!embed.needs_for("embed-1", Phase::Single).affinity);
    assert!(embed.needs_for_phase(Phase::Single).affinity);

    let named = |engine: &Engine, model: &'static str, tokens: u32| {
        engine.names_holders(&RequestFacts {
            model,
            prompt_tokens: tokens,
            ..RequestFacts::default()
        }) != 0
    };
    for (model, tokens, holders) in [
        ("chat-1", 4096, true),
        ("chat-1", 4095, false),
        ("chat-1", 99, false),
        ("chat-1", 0, false),
        ("embed-1", 4096, false),
        // The size zero falls past the binding that asks one token.
        ("embed-1", 0, true),
        ("other", 0, true),
    ] {
        assert_eq!(named(&engine, model, tokens), holders, "{model} {tokens}");
    }
    assert!(!named(&embed, "embed-1", 4096) && !named(&embed, "embed-1", 0));
    assert!(named(&embed, "other", 0));

    // A host asks the request's word of the lists of a model whose first
    // binding asks a fact of the request, where a binding its requests
    // can take names the holders' profile, and of no other list: a model
    // one binding takes whole is named its holders by its list's table.
    let by_request = |engine: &Engine, model| engine.names_by_request(model, Phase::Single);
    assert!(by_request(&engine, "chat-1") && by_request(&engine, "embed-1"));
    assert!(!by_request(&engine, "other") && !by_request(&embed, "embed-1"));
    // A list keeps that word of such a model in its shadow word's place.
    #[cfg(feature = "in-process")]
    {
        let word = |engine: &Engine, model| {
            engine.list_word_at(
                engine.binding_position(model, Phase::Single),
                model,
                Phase::Single,
            )
        };
        assert_eq!(word(&engine, "chat-1"), Some(Engine::BY_REQUEST));
        assert_eq!(word(&engine, "embed-1"), Some(Engine::BY_REQUEST));
        assert_eq!(word(&engine, "other"), None);
        assert_eq!(word(&embed, "embed-1"), None);
    }

    // Under a document that states no request field no list asks the
    // request's word. It answers by the request's own profile all the
    // same. A document no profile of which reads the holders names none.
    let plain = bound(
        r#"{"match":{"model":"chat-*"},"profile":"held"},
           {"match":{"model":"*"},"profile":"third"}"#,
    );
    assert!(!by_request(&plain, "chat-1") && !by_request(&plain, "embed-1"));
    assert!(named(&plain, "chat-1", 0) && !named(&plain, "embed-1", 0));
    assert!(!named(&engine_of(BY_SIZE), "chat-1", 4096));
    assert!(!named(
        &bound(r#"{"match":{"model":"*"},"profile":"third"}"#),
        "m",
        0
    ));
}
