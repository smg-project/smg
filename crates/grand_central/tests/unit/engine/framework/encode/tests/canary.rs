//! The cases of an encode request under an `epd` binding whose canary names
//! a profile for the encode side: which profile the pass runs the items
//! under, what the canary is asked by, and what the engine says a decision
//! of the binding reads.

use super::{by_request::place_of, *};
use crate::{engine::view::Header, stages::StageRegistry};

/// A hard filter of a host's own. It refuses the first encoder of a bed,
/// and it says that it reads the request's text.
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

/// The document of [`engine`] whose binding names a canary for the encode
/// side alone: `next-encode`, a copy of the binding's own encode profile,
/// with [`RefusesFirst`] where `refuses` is set. The canary decides the
/// requests `by` names, and its header stands first in the view's list.
fn canaried(by: &str, refuses: bool) -> PolicySpec {
    let mut spec = document();
    let mut next = spec.profiles["encode"].clone();
    if refuses {
        next.filter.push("refuses-first".into());
    }
    spec.profiles.insert("next-encode".to_owned(), next);
    spec.view.headers.insert(0, "x-canary".to_owned());
    let canary = format!(r#"{{"profiles":{{"encode":"next-encode"}},{by}}}"#);
    spec.bindings[0].canary = serde_json::from_str(&canary).ok();
    assert!(spec.bindings[0].canary.is_some(), "{canary}");
    spec
}

/// The engine of `spec` in a host that hands a later decode its pair's
/// first decision, over a catalog that holds [`RefusesFirst`].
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

/// What a pick shows of the canary: whether its pair says that the canary
/// took it, and the row of its one item's encoder.
fn shown(decision: &Decision, placed: &EncodePlaced) -> (bool, u32) {
    let pick = decision.pick().expect("a pair");
    let pair = pick.targets.first().and_then(|target| target.pair);
    let taken = pair.expect("a pair").decode_placing.under_canary();
    let [encoder] = placed.encoders() else {
        panic!("an encoder an item, not {:?}", placed.encoders());
    };
    (taken, encoder.position)
}

/// A bed of two encoders of one class. The first holds no request and the
/// second three: the binding's own encode profile takes the first, and
/// the canary's, which refuses the first, the second.
fn two_encoders() -> Bed {
    let mut bed = Bed::new();
    bed.encoders = vec![row(0, Role::Encode, 0, 0), row(1, Role::Encode, 0, 3)];
    bed.facts = vec![pushing(1), pushing(1)];
    bed
}

/// A canary is asked of the request's own facts, the ones its pair's
/// decision asks it by: the request's key where it carries one, and its
/// seed where it carries none. An item's own key, and the seed its run
/// draws by, are the encode side's: they name no side of the canary. So
/// over requests of one item, each request's item is placed by the
/// canary's encode profile exactly where its pair says that the canary
/// took it. About half of the seeds fall to a share of fifty, and about
/// half of the keys.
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

/// The pass reads the encode profile ahead of the pair: a prefill whose
/// class holds no open encoder is no candidate of the pair. So a class
/// opens by the profile that decides the request's items. Here the
/// canary's encode profile refuses the one encoder of the first class. A
/// request the canary takes pairs under the prefill of the second class,
/// though the first holds fewer requests, and its item goes to the second
/// class's encoder. A request the canary leaves takes the first of each.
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

/// A shed of the encode side is made under the profile that decides the
/// request's items, and its trace names that profile: the canary's encode
/// profile for a request the canary takes, and the binding's own for
/// every other. Here no encoder is ready.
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

/// What the engine says an encode decision of the binding reads holds the
/// canary's encode profile: that profile's needs, in the decision's reads,
/// in the encode phase's needs and in the model's encode row, and its word
/// of a stage that may refuse by a late report. A copy of the binding's
/// own encode profile adds nothing to them.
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
