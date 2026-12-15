//! An `epd` canary can replace just the encode profile. Its choice must agree with the pair's.

use super::{by_request::place_of, *};
use crate::{engine::view::Header, stages::StageRegistry};

/// This hard filter declares a text requirement even though it checks only the encoder ID.
#[derive(Debug)]
pub(super) struct RefusesFirst;

impl framework::Filter for RefusesFirst {
    fn name(&self) -> &'static str {
        "refuses-first"
    }

    fn needs(&self) -> spec::Needs {
        spec::Needs {
            text: true,
            ..spec::Needs::default()
        }
    }

    fn keep(&self, _: &RequestFacts<'_>, row: &Candidate, _: &Constraints<'_>) -> bool {
        row.id != WorkerId(3_000)
    }
}

/// `by` selects requests for `next-encode`. Header index 0 must match `CARRIED`.
fn canaried(by: &str, refuses: bool) -> PolicySpec {
    let mut spec = document();
    let mut next = spec.profiles["encode"].clone();
    if refuses {
        next.filter.push("refuses-first".into());
    }
    spec.profiles.insert("next-encode".to_owned(), next);
    spec.view.headers.insert(0, "x-canary".to_owned());
    let canary = format!(r#"{{"profile":{{"encode":"next-encode"}},{by}}}"#);
    spec.bindings[0].canary = serde_json::from_str(&canary).ok();
    assert!(spec.bindings[0].canary.is_some(), "{canary}");
    spec
}

/// The host passes the pair's first decision to a later decode.
fn built(spec: &PolicySpec) -> Engine {
    let mut catalog = StageRegistry::builtin().following_first_decisions();
    let added = catalog.filter("refuses-first", || Box::new(RefusesFirst));
    added.expect("a free name");
    spec.validate_in(&catalog, &[])
        .expect("the document validates")
}

/// The canary's header, carried.
pub(super) const CARRIED: [Header<'static>; 1] = [Header {
    name: 0,
    value: "on",
}];

/// Whether the pair took the canary and which encoder got the single item.
fn shown(decision: &Decision, placed: &EncodePlaced) -> (bool, u32) {
    let pick = decision.pick().expect("a pair");
    let pair = pick.targets.first().and_then(|target| target.pair);
    let taken = pair.expect("a pair").decode_placing.under_canary();
    let [encoder] = placed.encoders() else {
        panic!("an encoder an item, not {:?}", placed.encoders());
    };
    (taken, encoder.position)
}

/// Refusing the idle encoder makes the canary's choice visible in the pick.
fn two_encoders() -> Bed {
    let mut bed = Bed::new();
    bed.encoders = vec![row(0, Role::Encode, 0, 0), row(1, Role::Encode, 0, 3)];
    bed.facts = vec![pushing(1), pushing(1)];
    bed
}

/// The share uses the request key or, if absent, its seed. Item keys and seeds play no part.
#[test]
fn an_item_is_its_canarys_where_its_pair_is_by_the_requests_own_facts() {
    let engine = built(&canaried(r#""percent":50"#, true));
    let bed = two_encoders();
    let (facts, pool) = bed.asked();
    let seeded = (0..64).map(|seed| RequestFacts { seed, ..facts });
    let keyed = (1..=64).map(|key| RequestFacts {
        session_key: Identity::hashed(key),
        ..facts
    });
    let asked: [(&str, Vec<RequestFacts<'_>>); 2] =
        [("seed", seeded.collect()), ("key", keyed.collect())];
    for (by, requests) in asked {
        let mut taken = 0;
        for facts in &requests {
            let (decision, placed) = bed.decide_asked(&engine, facts, &pool);
            let (canarys, encoder) = shown(&decision, &placed);
            let stated = (facts.seed, facts.session_key.hash);
            assert_eq!(encoder, u32::from(canarys), "by its {by}: {stated:?}");
            taken += usize::from(canarys);
        }
        assert!((12..=52).contains(&taken), "{taken} of 64 by their {by}");
    }
}

/// With items, the selected encode profile must open a prefill's class before it can pair.
#[test]
fn a_class_opens_by_the_encode_profile_that_decides() {
    let engine = built(&canaried(r#""header":{"name":"x-canary"}"#, true));
    let mut bed = Bed::new();
    bed.prefills = vec![row(0, Role::Prefill, 1, 0), row(1, Role::Prefill, 1, 5)];
    bed.prefill_classes = vec![1, 2];
    bed.encoders = vec![row(0, Role::Encode, 0, 0), row(1, Role::Encode, 0, 0)];
    bed.facts = vec![pushing(1), pushing(2)];
    let (facts, pool) = bed.asked();
    for (headers, stands) in [(&CARRIED[..], (true, 1, 1)), (&[][..], (false, 0, 0))] {
        let facts = RequestFacts { headers, ..facts };
        let (decision, placed) = bed.decide_asked(&engine, &facts, &pool);
        let (canarys, encoder) = shown(&decision, &placed);
        assert_eq!((canarys, pair_of(&decision).0, encoder), stands);
    }
}

#[test]
fn a_shed_of_the_encode_side_names_the_profile_that_decides() {
    let spec = canaried(r#""header":{"name":"x-canary"}"#, false);
    let engine = built(&spec);
    let mut bed = Bed::new();
    bed.encoders = vec![unready(row(0, Role::Encode, 0, 0))];
    let (facts, pool) = bed.asked();
    for (headers, profile) in [(&CARRIED[..], "next-encode"), (&[][..], "encode")] {
        let facts = RequestFacts { headers, ..facts };
        let (decision, _) = bed.decide_asked(&engine, &facts, &pool);
        let no_encoder = (ShedReason::NoEndpoints, "encoders");
        assert_eq!(shed_of(&decision), no_encoder, "{profile}");
        let at = place_of(&spec, profile);
        assert_eq!(decision.trace().profile, at, "{profile}");
    }
}

/// Copying the base encode profile adds no new requirements to the decision, phase or model row.
#[test]
fn an_encode_decision_reads_its_canarys_encode_profile() {
    let reads = |refuses: bool| {
        let engine = built(&canaried(r#""percent":5"#, refuses));
        let (needs, _, by_reports) = engine.reads_for("m", Phase::Encode);
        let of_phase = engine.needs_for_phase(Phase::Encode);
        let rows = engine.needs_rows();
        let row = rows.iter().find(|(_, phase, _)| *phase == Phase::Encode);
        let row = row.is_some_and(|(_, _, needs)| needs.text);
        [needs.text, by_reports, of_phase.text, row]
    };
    assert_eq!(reads(false), [false; 4], "a copy of the binding's own");
    assert_eq!(reads(true), [true; 4], "with a stage of the host's own");
}
