//! The classic router has no canary. Here the first decision fixes whether the pair follows
//! the canary, even if the tenant changes on the later decode call. For a request it takes,
//! the canary chooses profiles only for sides it names, possibly just encode. The binding's
//! own profiles cover omitted sides and all sides of requests the canary leaves.
//! Placement labels identify the profiles that ran prefill and decode.

use super::{
    super::pair::canary::{canaried_under, taking, CARRIED, NEXT, OWN},
    *,
};
use crate::engine::{
    framework::DecisionScope,
    view::{fingerprint, PoolFacts},
};

const NEXT_ENCODE: &str = "next-encode";

fn canaried(named: [bool; 2], by: &str) -> &'static InProcess {
    canaried_on(named, false, by)
}

/// The binding picks encoder 1. Its optional canary encode profile picks encoder 0.
fn canaried_on(named: [bool; 2], encode: bool, by: &str) -> &'static InProcess {
    let mut catalog = StageRegistry::builtin();
    let added = catalog.picker("takes-encode", taking("takes-encode", 1));
    added.expect("a free name");
    let mut document = fewest(DecodePick::AfterPrefill);
    let own = document.profiles.get_mut("encode");
    let own = own.expect("the encode profile");
    own.filter.clear();
    own.pick = "takes-encode".into();
    if encode {
        let added = catalog.picker(NEXT_ENCODE, taking(NEXT_ENCODE, 0));
        added.expect("a free name");
        let mut twin = own.clone();
        twin.pick = NEXT_ENCODE.into();
        document.profiles.insert(NEXT_ENCODE.to_owned(), twin);
        // `canaried_under` keeps the encode side and replaces the placeholder percentage with `by`.
        let side = serde_json::json!({ "profile": { "encode": NEXT_ENCODE }, "percent": 1 });
        document.bindings[0].canary = serde_json::from_value(side).ok();
        assert!(document.bindings[0].canary.is_some(), "the canary reads");
    }
    canaried_under(document, catalog, named, by)
}

/// Pair labels and the positions of prefill, decode and each item's encoder.
type Shown = ([Option<&'static str>; 2], (usize, usize, Vec<usize>));

fn shown(three: &Three, placement: &Placement<'_>) -> Shown {
    let labels = [Some(placement.profile), placement.decode_profile];
    (labels, three.places(placement))
}

#[test]
fn an_encode_requests_pair_is_its_canarys_at_both_decisions_or_at_neither() {
    let (carried, bare): (&dyn HeaderRead, &dyn HeaderRead) = (&CARRIED, &());
    let cases = [
        ([true, true], NEXT, (1, 1)),
        ([false, true], [OWN[0], NEXT[1]], (0, 1)),
        ([true, false], [NEXT[0], OWN[1]], (1, 0)),
    ];
    let keys = [Identity::plain("item-a")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    for (named, taken, places) in cases {
        let engine = canaried(named, r#""header": { "name": "x-canary" }"#);
        let three = Three::of([2, 2, 2], |_, _| false);
        let said: Said<'_> = (&[PLAIN; 2], &[1; 2]);
        for (headers, labels, at) in [(carried, taken, places), (bare, OWN, (0, 0))] {
            let request = PlaceRequest {
                decode_again: true,
                headers,
                ..asking(three.lists(said), items)
            };
            let mut placement = engine.place(&request).expect("a placement");
            let stands = (labels.map(Some), (at.0, at.1, vec![1]));
            assert_eq!(shown(&three, &placement), stands, "{named:?}");
            placement.sent(Side::Prefill);
            assert_eq!(placement.decode_again(&request), Ok(()));
            assert_eq!(shown(&three, &placement), stands, "{named:?}, again");
        }
        assert_eq!((engine.faults(), engine.unheard()), (0, 0));
    }
}

#[test]
fn an_encode_requests_item_is_its_canarys_where_the_canary_names_that_side() {
    let (carried, bare): (&dyn HeaderRead, &dyn HeaderRead) = (&CARRIED, &());
    let cases = [
        ([true, true], NEXT, (1, 1)),
        ([false, true], [OWN[0], NEXT[1]], (0, 1)),
        ([true, false], [NEXT[0], OWN[1]], (1, 0)),
        ([false, false], OWN, (0, 0)),
    ];
    let keys = [Identity::plain("item-a")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    for (named, taken, places) in cases {
        let engine = canaried_on(named, true, r#""header": { "name": "x-canary" }"#);
        let three = Three::of([2, 2, 2], |_, _| false);
        let said: Said<'_> = (&[PLAIN; 2], &[1; 2]);
        let asked = [(carried, taken, places, 0), (bare, OWN, (0, 0), 1)];
        for (headers, labels, at, encoder) in asked {
            let request = PlaceRequest {
                decode_again: true,
                headers,
                ..asking(three.lists(said), items)
            };
            let mut placement = engine.place(&request).expect("a placement");
            let stands = (labels.map(Some), (at.0, at.1, vec![encoder]));
            assert_eq!(shown(&three, &placement), stands, "{named:?}");
            placement.sent(Side::Prefill);
            assert_eq!(placement.decode_again(&request), Ok(()));
            assert_eq!(shown(&three, &placement), stands, "{named:?}, again");
        }
        assert_eq!((engine.faults(), engine.unheard()), (0, 0));
    }
}

/// For an unkeyed request the placement guard keeps the first decision's seed for the split.
#[test]
fn an_encode_requests_later_decode_follows_its_first_decision_under_a_share() {
    let engine = canaried([true; 2], r#""percent": 50"#);
    let three = Three::of([2, 2, 2], |_, _| false);
    let said: Said<'_> = (&[PLAIN; 2], &[1; 2]);
    let keys = [Identity::plain("item-a")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let request = PlaceRequest {
        decode_again: true,
        ..asking(three.lists(said), items)
    };
    let mut taken = 0;
    for turn in 0..64 {
        let mut placement = engine.place(&request).expect("a placement");
        let side = usize::from(placement.profile == NEXT[0]);
        let stands = ([OWN, NEXT][side].map(Some), (side, side, vec![1]));
        assert_eq!(shown(&three, &placement), stands, "turn {turn}");
        placement.sent(Side::Prefill);
        assert_eq!(placement.decode_again(&request), Ok(()));
        assert_eq!(shown(&three, &placement), stands, "turn {turn}, again");
        taken += side;
    }
    assert!(
        (12..=52).contains(&taken),
        "{taken} of 64 requests at a share of 50"
    );
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

#[test]
fn a_canary_by_tenants_takes_the_encode_requests_of_its_tenants() {
    let engine = canaried([true; 2], r#""tenants": ["gold"]"#);
    let three = Three::of([2, 2, 2], |_, _| false);
    let said: Said<'_> = (&[PLAIN; 2], &[1; 2]);
    let keys = [Identity::plain("item-a")];
    let pictured = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let listed = fingerprint(b"gold");
    let cases = [
        (listed, NEXT, 1),
        (fingerprint(b"silver"), OWN, 0),
        (0, OWN, 0),
    ];
    for (items, encoders) in [(pictured, vec![1]), (EncodeItems::default(), vec![])] {
        for (tenant_hash, labels, side) in cases {
            let request = PlaceRequest {
                decode_again: true,
                tenant_hash,
                ..asking(three.lists(said), items)
            };
            let later = PlaceRequest {
                decode_again: true,
                tenant_hash: if tenant_hash == listed { 0 } else { listed },
                ..asking(three.lists(said), items)
            };
            let row = format!("{tenant_hash:#x}, {} item(s)", encoders.len());
            let mut placement = engine.place(&request).expect("a placement");
            let stands = (labels.map(Some), (side, side, encoders.clone()));
            assert_eq!(shown(&three, &placement), stands, "{row}");
            placement.sent(Side::Prefill);
            assert_eq!(placement.decode_again(&later), Ok(()));
            assert_eq!(shown(&three, &placement), stands, "{row}, again");
        }
    }
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

/// A decode that must take images is booked with prefill even when `decode_again` is set.
/// Every decode and encoder here takes images.
#[test]
fn an_encode_request_of_one_decision_is_its_canarys_on_both_sides() {
    let (carried, bare): (&dyn HeaderRead, &dyn HeaderRead) = (&CARRIED, &());
    let engine = canaried([true; 2], r#""header": { "name": "x-canary" }"#);
    let three = Three::of([2, 2, 2], |list, _| list != 0);
    let said: Said<'_> = (&[PLAIN; 2], &[1; 2]);
    let keys = [Identity::plain("item-a")];
    let items = EncodeItems {
        keys: &keys,
        decode_images: true,
        ..EncodeItems::default()
    };
    for (headers, labels, side) in [(carried, NEXT, 1), (bare, OWN, 0)] {
        let request = PlaceRequest {
            decode_again: true,
            headers,
            ..asking(three.lists(said), items)
        };
        let mut placement = engine.place(&request).expect("a placement");
        let stands = (labels.map(Some), (side, side, vec![1]));
        assert_eq!(shown(&three, &placement), stands);
        placement.sent(Side::Prefill);
        assert!(!placement.decode_chosen(), "a decode held to images");
        let never_chosen = Unplaced::Refused(DecisionRefused::Decode(DecodeRefused::NotChosen));
        assert_eq!(placement.decode_again(&request), Err(never_chosen));
        assert_eq!(shown(&three, &placement), stands);
    }
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

/// Models a plugin that sees all rows in its scope without filtering any out.
#[derive(Debug)]
struct Opens(Arc<AtomicU32>);

impl DecisionScope for Opens {
    fn open(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &PoolFacts<'_>) {
        self.0.fetch_add(1, atomic::Ordering::Relaxed);
    }

    fn close(&self) {}
}

impl Filter for Opens {
    fn name(&self) -> &'static str {
        "opens"
    }

    fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
        true
    }

    fn scope(&self) -> Option<&dyn DecisionScope> {
        Some(self)
    }
}

/// Only the canary profile on `OWN[side]` opens the counted scope.
fn showing(side: usize) -> (&'static InProcess, Arc<AtomicU32>) {
    let opened = Arc::<AtomicU32>::default();
    let counted = Arc::clone(&opened);
    let mut catalog = StageRegistry::builtin().following_first_decisions();
    let added = catalog.filter("opens", move || Box::new(Opens(Arc::clone(&counted))));
    added.expect("a free name");
    let mut document = fewest(DecodePick::AfterPrefill);
    document.generation = 1;
    document.view.headers.insert(0, "x-canary".to_owned());
    let (own, next) = (OWN[side], NEXT[side]);
    let mut twin = document.profiles[own].clone();
    twin.filter.push("opens".into());
    document.profiles.insert(next.to_owned(), twin);
    let canary = serde_json::json!({
        "profile": { own: next },
        "header": { "name": "x-canary" },
    });
    document.bindings[0].canary = serde_json::from_value(canary).ok();
    assert!(document.bindings[0].canary.is_some(), "{own}");
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]);
    (
        hosted(InProcess::new(spec.expect("a valid document"))),
        opened,
    )
}

/// For a request the canary takes, its scope reopens only on decode. Prefill has run.
#[test]
fn an_encode_request_its_canary_takes_opens_the_scope_of_a_profile_that_shows_its_rows() {
    let (carried, bare): (&dyn HeaderRead, &dyn HeaderRead) = (&CARRIED, &());
    let keys = [Identity::plain("item-a")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    for side in 0..2 {
        let (engine, opened) = showing(side);
        let opened = || opened.swap(0, atomic::Ordering::Relaxed);
        let three = Three::of([2, 2, 2], |_, _| false);
        let said: Said<'_> = (&[PLAIN; 2], &[1; 2]);
        for (headers, first) in [(carried, 1), (bare, 0)] {
            let request = PlaceRequest {
                decode_again: true,
                headers,
                ..asking(three.lists(said), items)
            };
            let mut placement = engine.place(&request).expect("a placement");
            assert_eq!(opened(), first, "side {side}");
            placement.sent(Side::Prefill);
            assert_eq!(placement.decode_again(&request), Ok(()));
            let again = if side == 1 { first } else { 0 };
            assert_eq!(opened(), again, "side {side}, again");
        }
        // The first encode decision writes no veto into a row. A veto on a side whose chosen
        // profile exposes rows causes a `written-rows` refusal without opening the scope.
        for (headers, declined) in [(carried, true), (bare, false)] {
            let mut lists = three.lists(said);
            if side == 0 {
                lists.pair.prefill_stalled = &[0];
            } else {
                lists.pair.decode_stalled = &[0];
            }
            let request = PlaceRequest {
                decode_again: true,
                headers,
                ..asking(lists, items)
            };
            let answered = match engine.place(&request) {
                Ok(_) => None,
                Err(Unplaced::Shed {
                    reason, emptied_by, ..
                }) => Some((reason, emptied_by)),
                Err(other) => panic!("side {side}: refused as {other:?}"),
            };
            let stands = declined.then_some((ShedReason::PolicyDeclined, "written-rows"));
            assert_eq!(answered, stands, "side {side}");
            assert_eq!(opened(), 0, "side {side}, beside a veto");
        }
        assert_eq!((engine.faults(), engine.unheard()), (0, 0));
    }
}
