//! The cases of an encode request under a document whose `epd` bindings ask
//! a fact of the request and name a canary. Each binding's canary takes its
//! own requests alone: the pass and the pair's decision ask the canary of
//! the binding the request takes. A decode decided again follows its pair,
//! and reads the canary of the binding its own call's request finds. What
//! the engine says a decision of the model reads holds each canary's
//! profiles.

use super::{
    by_request::{place_of, RefusesFirstDecode},
    canary::{RefusesFirst, CARRIED},
    *,
};
#[cfg(feature = "in-process")]
use crate::engine::framework::FollowsBy;
use crate::stages::StageRegistry;

/// The requests a canary of these cases decides: the ones that carry the
/// header `x-canary`, or every request of its binding.
const BY_HEADER: &str = r#""header":{"name":"x-canary"}"#;
const EVERY: &str = r#""percent":100"#;

/// The document of [`engine`] with its binding stated twice, and a copy of
/// each of its profiles for a canary to name: `next-encode`, with
/// [`RefusesFirst`], `next-prefill`, and `next-decode`, with
/// [`RefusesFirstDecode`]. One binding takes a prompt of 4,096 token ids or
/// more and names the canary `long`. The other takes every other request
/// and names the canary `rest`. Each is a canary's fields, or nothing for a
/// binding that names none. `long_first` says which stands first: the first
/// binding asks its sizes, and the second takes what the first leaves.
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

/// The engine of `spec` in a host that hands a later decode its pair's
/// first decision, over a catalog that holds the two filters.
fn built(spec: &PolicySpec) -> Engine {
    let mut catalog = StageRegistry::builtin().following_first_decisions();
    let added = catalog.filter("refuses-first", || Box::new(RefusesFirst));
    added.expect("a free name");
    let added = catalog.filter("refuses-first-decode", || Box::new(RefusesFirstDecode));
    added.expect("a free name");
    spec.validate_in(&catalog, &[])
        .expect("the document validates")
}

/// A bed of two encoders of one class and two decodes of one pair class.
/// The first of each holds no request and the second three: a side's own
/// profile takes the first, and a copy that refuses the first the second.
fn two_of_each() -> Bed {
    let mut bed = Bed::new();
    bed.encoders = vec![row(0, Role::Encode, 0, 0), row(1, Role::Encode, 0, 3)];
    bed.facts = vec![pushing(1), pushing(1)];
    bed.decodes = vec![row(0, Role::Decode, 1, 0), row(1, Role::Decode, 1, 3)];
    bed
}

/// What a pick shows: whether its pair says that a canary took it, the
/// place of the profile that ran its prefill side, the row of its decode
/// and the row of its one item's encoder.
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

/// An encode request is asked the canary of the binding it takes, and no
/// other binding's. Here long prompts fall to a canary by a header that
/// names a profile for the encode side, which takes the second encoder
/// where the bindings' own takes the first. A long prompt that carries the
/// header is the canary's: its pair says so, and its item goes to the
/// second encoder. A long prompt that does not is the binding's own. Every
/// other request is its own binding's: where that binding names no canary,
/// the header takes none of them. Where it names a canary that takes every
/// request of its own and names a prefill profile, each of them runs that
/// prefill profile and the binding's own encode profile, and no long
/// prompt runs it. The two bindings stand in either order.
#[test]
fn an_encode_request_is_asked_the_canary_of_the_binding_it_takes() {
    let encodes = format!(r#""profiles":{{"encode":"next-encode"}},{BY_HEADER}"#);
    let prefills = format!(r#""profiles":{{"prefill":"next-prefill"}},{EVERY}"#);
    let bed = two_of_each();
    let (facts, pool) = bed.asked();
    // A prompt's size and whether it carries the header, then whether a
    // canary took its pair, its prefill profile and its encoder's row.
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

/// A caller that holds the pair of an encode request hands what the pair
/// says, and the decode decided again asks no canary. Here long prompts
/// fall to a canary that takes every pair of its binding and names a decode
/// profile, which takes the second decode where the bindings' own takes the
/// first. The binding of every other request names no canary. A pair the
/// canary took runs the canary's decode profile where its later call
/// states a long prompt too, and the other binding's own where that call
/// states another size: that binding names no canary. A pair the canary
/// left runs the bindings' own decode profile, whatever size its later
/// call states.
#[cfg(feature = "in-process")]
#[test]
fn a_held_encode_requests_later_decode_follows_its_pair_under_each_binding() {
    let decodes = format!(r#""profiles":{{"decode":"next-decode"}},{EVERY}"#);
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
            let held = (bed.prefills[0].id, None, FollowsBy::Pair(under));
            for again in [4096, 9] {
                let called =
                    engine.decode_again(&sized(again), &pool, bed.pools(), held, &cx, &mut scratch);
                let pick = called.pick().expect("a decode");
                // The binding the later call's request finds names the
                // canary, or none.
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

/// The engine's two entries hold no pair. They find their binding by the
/// call's own request and ask that binding's canary again, for the pair of
/// an encode request as for any pair. Here long prompts fall to a canary
/// that takes every pair of its binding, and every other request to a
/// canary by a header that no call here carries. A call that states a long
/// prompt is the first canary's, by the first decision's seed or by its own
/// key. A call that states another size asks the other canary and is that
/// binding's own. A call with no key and no seed is its binding's own.
#[test]
fn a_call_that_holds_no_pair_asks_the_canary_of_the_epd_binding_its_request_finds() {
    let every = format!(r#""profiles":{{"decode":"next-decode"}},{EVERY}"#);
    let by_header = format!(r#""profiles":{{"decode":"next-decode"}},{BY_HEADER}"#);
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
        let held = pick.targets.first().expect("a target").id;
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

/// What the engine says an encode decision of the model reads holds the
/// encode profile of each binding's canary, whichever of the model's `epd`
/// bindings names it: that profile's needs, in the decision's reads and in
/// what a host feeds the model's encoders, and its word of a stage that may
/// refuse by a late report. Here a canary's encode profile holds a stage of
/// the host's own that reads the request's text. No one binding is the
/// model's: the answer is the union over the bindings its requests can
/// take, each with its canary.
#[test]
fn a_models_encode_reads_hold_what_each_epd_bindings_canary_reads() {
    let encodes = format!(r#""profiles":{{"encode":"next-encode"}},{EVERY}"#);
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
