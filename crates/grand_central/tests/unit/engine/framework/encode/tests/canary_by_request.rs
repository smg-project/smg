//! Only the matching `epd` binding's canary can take a request. Model-wide encode reads
//! include each possible binding's canary needs and whether a stage may refuse by late report.

use super::{
    by_request::{place_of, RefusesFirstDecode},
    canary::{RefusesFirst, CARRIED},
    *,
};
#[cfg(feature = "in-process")]
use crate::engine::framework::FollowsBy;
use crate::stages::StageRegistry;

const BY_HEADER: &str = r#""header":{"name":"x-canary"}"#;
const EVERY: &str = r#""percent":100"#;

/// `long` applies at 4,096 prompt tokens or more, `rest` below that. An empty string
/// omits that binding's canary. Only the first binding tests size, so reversing the
/// order must also reverse the bounds.
fn canaried(long: &str, rest: &str, long_first: bool) -> PolicySpec {
    let mut stated = document();
    for (name, own, refuses) in [
        ("next-encode", "encode", Some("refuses-first")),
        ("next-prefill", "prefill", None),
        ("next-decode", "decode", Some("refuses-first-decode")),
    ] {
        let mut next = stated.profiles[own].clone();
        next.filter.extend(refuses.map(Into::into));
        stated.profiles.insert(name.to_owned(), next);
    }
    stated.view.headers.insert(0, "x-canary".to_owned());
    let named = |fields: &str| -> Option<spec::CanarySpec> {
        if fields.is_empty() {
            return None;
        }
        let canary = serde_json::from_str(&format!("{{{fields}}}"));
        Some(canary.expect("a canary reads"))
    };
    let (asked, bounds) = if long_first {
        let bounds = spec::Bounds {
            min: Some(4096),
            max: None,
        };
        ([long, rest], bounds)
    } else {
        let bounds = spec::Bounds {
            min: None,
            max: Some(4095),
        };
        ([rest, long], bounds)
    };
    let mut first = stated.bindings[0].clone();
    first.matcher.prompt_tokens = Some(bounds);
    first.canary = named(asked[0]);
    stated.bindings[0].canary = named(asked[1]);
    stated.bindings.insert(0, first);
    stated
}

fn built(spec: &PolicySpec) -> Engine {
    let mut catalog = StageRegistry::builtin().following_first_decisions();
    let added = catalog.filter("refuses-first", || Box::new(RefusesFirst));
    added.expect("a free name");
    let added = catalog.filter("refuses-first-decode", || Box::new(RefusesFirstDecode));
    added.expect("a free name");
    spec.validate_in(&catalog, &[])
        .expect("the document validates")
}

/// On either side the base profile picks row 0 and the copy that refuses it picks row 1.
fn two_of_each() -> Bed {
    let mut bed = Bed::new();
    bed.encoders = vec![row(0, Role::Encode, 0, 0), row(1, Role::Encode, 0, 3)];
    bed.facts = vec![pushing(1), pushing(1)];
    bed.decodes = vec![row(0, Role::Decode, 1, 0), row(1, Role::Decode, 1, 3)];
    bed
}

/// Canary choice, prefill profile index, decode position and the single item's encoder position.
fn shown(decision: &Decision, placed: &EncodePlaced) -> (bool, u16, u32, u32) {
    let pick = decision.pick().expect("a pair");
    let pair = pick.targets.first().and_then(|target| target.pair);
    let pair = pair.expect("a pair");
    let [encoder] = placed.encoders() else {
        panic!("an encoder an item, not {:?}", placed.encoders());
    };
    let taken = pair.decode_placing.under_canary();
    (
        taken,
        pick.trace.profile,
        pair.decode_position,
        encoder.position,
    )
}

/// A canary that replaces only prefill leaves item placement to its binding's encode profile.
#[test]
fn an_encode_request_is_asked_the_canary_of_the_binding_it_takes() {
    let encodes = format!(r#""profile":{{"encode":"next-encode"}},{BY_HEADER}"#);
    let prefills = format!(r#""profile":{{"prefill":"next-prefill"}},{EVERY}"#);
    let bed = two_of_each();
    let (facts, pool) = bed.asked();
    // (prompt tokens, header present) → (canary took the pair, prefill profile, encoder row).
    let beside_none = [
        ((4096, true), (true, "prefill", 1)),
        ((4096, false), (false, "prefill", 0)),
        ((9, true), (false, "prefill", 0)),
        ((9, false), (false, "prefill", 0)),
    ];
    let beside_one = [
        ((4096, true), (true, "prefill", 1)),
        ((4096, false), (false, "prefill", 0)),
        ((9, true), (true, "next-prefill", 0)),
        ((9, false), (true, "next-prefill", 0)),
    ];
    for (rest, stands) in [("", beside_none), (prefills.as_str(), beside_one)] {
        for long_first in [true, false] {
            let spec = canaried(&encodes, rest, long_first);
            let engine = built(&spec);
            for ((tokens, carried), (under, prefill, encoder)) in stands {
                let headers = if carried { &CARRIED[..] } else { &[][..] };
                let facts = RequestFacts {
                    prompt_tokens: tokens,
                    headers,
                    ..facts
                };
                let (decision, placed) = bed.decide_asked(&engine, &facts, &pool);
                let (taken, ran, _, placed_at) = shown(&decision, &placed);
                let row = format!("long first {long_first}: {tokens} token ids, carried {carried}");
                let said = (under, place_of(&spec, prefill), encoder);
                assert_eq!((taken, ran, placed_at), said, "{row}");
            }
        }
    }
}

/// A caller holding the pair passes its canary choice. The decode does not ask the canary again.
#[cfg(feature = "in-process")]
#[test]
fn a_held_encode_requests_later_decode_follows_its_pair_under_each_binding() {
    let decodes = format!(r#""profile":{{"decode":"next-decode"}},{EVERY}"#);
    let bed = two_of_each();
    let (facts, pool) = bed.asked();
    let sized = |tokens| RequestFacts {
        prompt_tokens: tokens,
        ..facts
    };
    let cx = Constraints::default();
    for long_first in [true, false] {
        let spec = canaried(&decodes, "", long_first);
        let engine = built(&spec);
        for (first, under) in [(4096, true), (9, false)] {
            let mut scratch = Scratch::new();
            let (decision, placed) =
                bed.decide_asked_in(&engine, &sized(first), &pool, &mut scratch);
            let (taken, _, decode, _) = shown(&decision, &placed);
            let row = format!("long first {long_first}: {first} token ids");
            assert_eq!((taken, decode), (under, u32::from(under)), "{row}");
            let held = (
                (bed.prefills[0].id, bed.prefills[0].position),
                None,
                FollowsBy::Pair(under),
            );
            for again in [4096, 9] {
                let called =
                    engine.decode_again(&sized(again), &pool, bed.pools(), held, &cx, &mut scratch);
                let pick = called.pick().expect("a decode");
                // The later request selects the binding. Here only the long binding has a canary.
                let canarys = under && again == 4096;
                let profile = if canarys { "next-decode" } else { "decode" };
                let at = place_of(&spec, profile);
                assert_eq!(pick.trace.profile, at, "{row}, then {again}");
                let pair = pick.targets.first().and_then(|target| target.pair);
                let pair = pair.expect("a pair's target");
                let said = (pair.decode_position, pair.decode_placing.under_canary());
                assert_eq!(said, (u32::from(canarys), canarys), "{row}, then {again}");
            }
        }
    }
}

/// Without a held pair, a keyless decode needs the first decision's seed even for a 100% share.
#[test]
fn a_call_that_holds_no_pair_asks_the_canary_of_the_epd_binding_its_request_finds() {
    let every = format!(r#""profile":{{"decode":"next-decode"}},{EVERY}"#);
    let by_header = format!(r#""profile":{{"decode":"next-decode"}},{BY_HEADER}"#);
    let bed = two_of_each();
    let (facts, pool) = bed.asked();
    let sized = |tokens| RequestFacts {
        prompt_tokens: tokens,
        ..facts
    };
    let cx = Constraints::default();
    for long_first in [true, false] {
        let spec = canaried(&every, &by_header, long_first);
        let engine = built(&spec);
        let mut scratch = Scratch::new();
        let (decision, _) = bed.decide_asked_in(&engine, &sized(4096), &pool, &mut scratch);
        let pick = decision.pick().expect("a pair");
        let target = pick.targets.first().expect("a target");
        let held = (target.id, target.position);
        let seed = pick.trace.seed;
        for (again, profile) in [(4096, "next-decode"), (9, "decode")] {
            let at = place_of(&spec, profile);
            let row = format!("long first {long_first}: {again} token ids");
            let called = engine.decide_decode_held(
                &sized(again),
                &pool,
                bed.pools(),
                held,
                None,
                seed,
                &cx,
                &mut scratch,
            );
            let pick = called.pick().expect("a decode by the seed");
            assert_eq!(pick.trace.profile, at, "{row}, by the seed");

            let keyed = RequestFacts {
                session_key: Identity::hashed(7),
                ..sized(again)
            };
            let called =
                engine.decide_decode(&keyed, &pool, bed.pools(), held, None, &cx, &mut scratch);
            let pick = called.pick().expect("a decode by the key");
            assert_eq!(pick.trace.profile, at, "{row}, by the key");
        }
        let called = engine.decide_decode(
            &sized(4096),
            &pool,
            bed.pools(),
            held,
            None,
            &cx,
            &mut scratch,
        );
        let pick = called.pick().expect("a decode with no key");
        let own = place_of(&spec, "decode");
        assert_eq!(pick.trace.profile, own, "no key and no seed");
    }
}

#[test]
fn a_models_encode_reads_hold_what_each_epd_bindings_canary_reads() {
    let encodes = format!(r#""profile":{{"encode":"next-encode"}},{EVERY}"#);
    let reads = |long: &str, rest: &str, long_first: bool| {
        let engine = built(&canaried(long, rest, long_first));
        assert!(engine.binding("m", Phase::Prefill).is_none());
        let (needs, _, by_reports) = engine.reads_for("m", Phase::Encode);
        let fed = engine.needs_for("m", Phase::Encode);
        [needs.text, by_reports, fed.text]
    };
    for long_first in [true, false] {
        assert_eq!(reads("", "", long_first), [false; 3], "no canary");
        assert_eq!(reads(&encodes, "", long_first), [true; 3], "long's");
        assert_eq!(reads("", &encodes, long_first), [true; 3], "the rest's");
    }
}
