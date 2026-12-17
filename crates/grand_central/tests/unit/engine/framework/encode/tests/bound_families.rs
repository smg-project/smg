//! The families a document binds ([`PolicySpec::binds`]), held to the
//! engine's own answer: a request of a family the document binds is one
//! the engine finds a binding for, and no other.

use super::*;
use crate::document::{
    spec::{PlanName, PRESETS},
    ConnectionModeSetting,
};

/// Whether the engine declined the decision for its binding: under its
/// own name and ahead of either side. A host answers such a request that
/// no plan is bound for its model.
fn unbound(decision: &Decision) -> bool {
    let Decision::Shed(shed) = decision else {
        return false;
    };
    let said = (shed.reason, shed.emptied_by, shed.trace.made_under());
    said == (ShedReason::PolicyDeclined, "binding", None)
}

/// Whether the engine of `document` finds a binding for a single
/// request, for a pair and for an encode request, over one bed. `None`
/// for a document the check refuses.
fn engine_binds(document: &PolicySpec) -> Option<[bool; 3]> {
    let engine = document.validate().ok()?;
    let bed = Bed::new();
    let (facts, pool) = bed.asked();
    let cx = Constraints::default();
    let single = engine.decide(&facts, &pool, &bed.prefills, &cx, &mut Scratch::new());
    let decisions = [single, bed.pair(&engine), bed.decide_with(&engine).0];
    Some(decisions.map(|decision| !unbound(&decision)))
}

/// A build without the in-process engine refuses admissions.
fn unlimited() -> RoutingSettings {
    RoutingSettings {
        worker_overload_protection: false,
        ..RoutingSettings::default()
    }
}

/// What the document's own rule says of the same three families.
fn document_binds(document: &PolicySpec) -> [bool; 3] {
    [PlanName::Single, PlanName::PdPair, PlanName::Epd].map(|family| document.binds(family))
}

/// The rule the document module reads off a document's bindings is the
/// engine's, family by family. It is held over a document with no
/// binding, over three documents of one plan each, and over the document
/// of every stock policy in each mode,
/// over each connection mode, of one router and of many. A binding of
/// three sides binds pairs too, and no single request. A pair's own
/// document, which a pair mode keeps where its main policy has no
/// document, binds neither a single request nor an encode request.
#[test]
fn a_document_binds_the_families_the_engine_finds_a_binding_for() {
    let preset = |document: Result<PolicySpec, spec::SpecError>| document.expect("the presets");
    let turns = "round_robin";
    // A document with no binding: its one profile takes every request
    // under the `single` plan.
    let mut bare = preset(PolicySpec::preset(turns));
    bare.bindings.clear();
    for (document, binds) in [
        (bare, [true, false, false]),
        (preset(PolicySpec::preset(turns)), [true, false, false]),
        (
            preset(PolicySpec::pair_presets(turns, turns)),
            [false, true, false],
        ),
        (
            preset(PolicySpec::epd_presets(turns, turns, turns)),
            [false, true, true],
        ),
    ] {
        assert_eq!(document_binds(&document), binds);
        assert_eq!(engine_binds(&document), Some(binds));
    }

    let unnamed = || ModeSettings::PrefillDecode {
        prefill_policy: None,
        decode_policy: None,
    };
    let mut held = 0;
    for name in PRESETS {
        let main = PolicySettings::of_label(name).expect("a policy of the preset's name");
        let modes = [
            ModeSettings::Regular,
            unnamed(),
            ModeSettings::PrefillDecode {
                prefill_policy: Some(main.clone()),
                decode_policy: Some(PolicySettings::RoundRobin),
            },
            ModeSettings::EncodePrefillDecode {
                encode_policy: None,
                prefill_policy: None,
                decode_policy: None,
            },
        ];
        for mode in modes {
            for connection_mode in [
                ConnectionModeSetting::Http,
                ConnectionModeSetting::Grpc,
                ConnectionModeSetting::Zmq,
            ] {
                for enable_igw in [false, true] {
                    let settings = RoutingSettings {
                        mode: mode.clone(),
                        policy: main.clone(),
                        connection_mode,
                        enable_igw,
                        ..unlimited()
                    };
                    let row = format!("{name}, {mode:?}, {connection_mode:?}, many {enable_igw}");
                    let document = settings.policy_document();
                    let document = document.unwrap_or_else(|refusal| panic!("{row}: {refusal}"));
                    let engine = engine_binds(&document);
                    let engine = engine.unwrap_or_else(|| panic!("{row}: the check's refusal"));
                    assert_eq!(document_binds(&document), engine, "{row}");
                    held += 1;
                }
            }
        }
    }
    assert_eq!(held, 240, "documents were held to the engine");

    // The pair's own document, where the main policy reads a setting no
    // document says: of one router, and of many.
    let mut unsaid = PolicySettings::of_label("cache_aware").expect("the policy");
    if let PolicySettings::CacheAware {
        selection_policy, ..
    } = &mut unsaid
    {
        *selection_policy = Some("another".to_owned());
    }
    for enable_igw in [false, true] {
        let settings = RoutingSettings {
            mode: unnamed_hashed(),
            policy: unsaid.clone(),
            enable_igw,
            ..unlimited()
        };
        let document = settings.policy_document().expect("the pair's own document");
        assert_eq!(document_binds(&document), [false, true, false]);
        assert_eq!(engine_binds(&document), Some([false, true, false]));
    }
}

/// A binding that takes some requests of its models alone, by a fact of
/// the request, does not end the walk: a request it leaves is the next
/// binding's. One that lists labels and no fact of a request ends it: its
/// labels choose no request, so it takes them all. Here a binding of the
/// single plan stands ahead of a pair's. Narrowed by a tenant, the
/// document binds pairs. With labels in the tenant's place it binds none,
/// as with neither, and the engine of a host that holds a binding's labels
/// declines its pair. The narrowed document is held on its own text: this
/// build's check refuses a plan of several sides beside a match on a fact
/// of the request.
#[cfg(feature = "in-process")]
#[test]
fn a_binding_narrowed_by_a_request_fact_does_not_end_the_walk() {
    use crate::stages::registry::StageRegistry;

    let ahead_of_a_pair = |narrowed: &str, labels: &str| -> PolicySpec {
        let text = format!(
            r#"{{"apiVersion":"smg.policy/v1",
                "view":{{"labels":["tier=gold"]}},
                "tenants":{{"acme":{{}}}},
                "profiles":{{"turns":{{"filter":["healthy"],"pick":"round-robin"}}}},
                "bindings":[
                  {{"match":{{"model":"*"{narrowed}}}{labels},"profile":"turns"}},
                  {{"match":{{"model":"*"}},"plan":"pd-pair",
                    "profile":{{"prefill":"turns","decode":"turns"}}}}]}}"#
        );
        serde_json::from_str(&text).expect("a well-formed document")
    };
    let by_tenant = ahead_of_a_pair(r#","tenant":"acme""#, "");
    assert_eq!(document_binds(&by_tenant), [true, true, false]);
    let catalog = StageRegistry::builtin().holding_labels();
    for labels in ["", r#","labels":["tier=gold"]"#] {
        let document = ahead_of_a_pair("", labels);
        let binds = document_binds(&document);
        assert_eq!(binds, [true, false, false], "{labels}");
        let engine = document.validate_in(&catalog, &[]);
        let pair = Bed::new().pair(&engine.expect("the document validates"));
        assert!(unbound(&pair), "{labels}: {pair:?}");
    }
}

/// A pair mode with the hash ring on both sides.
fn unnamed_hashed() -> ModeSettings {
    ModeSettings::PrefillDecode {
        prefill_policy: Some(PolicySettings::ConsistentHashing),
        decode_policy: Some(PolicySettings::ConsistentHashing),
    }
}
