//! The cases of an encode request placed under its `epd` binding's canary.
//! The canary is its pair's: it decides the request's pair at both of its
//! decisions or at neither, and the placement names the pair's two sides by
//! the profiles that ran them ([`Placement::profile`],
//! [`Placement::decode_profile`]). Each item's encoder is placed by the
//! binding's own encode profile, whichever profile decides the pair: but
//! where the canary names a profile for the encode side, by that profile
//! for a request the canary takes.
//!
//! The classic router holds no canary, so every answer here is the
//! engine's own.

use super::{
    super::pair::canary::{canaried_under, taking, CARRIED, NEXT, OWN},
    *,
};
use crate::engine::{
    framework::DecisionScope,
    view::{fingerprint, PoolFacts},
};

/// The canary's profile of the encode side, where it names one.
const NEXT_ENCODE: &str = "next-encode";

/// An engine under the encode document of [`fewest`], whose caller asks a
/// pair's decode again behind its prefill, with a canary on its binding
/// ([`canaried_under`]). The binding's encode profile takes the second
/// encoder of its list, and the canary names no profile for that side.
fn canaried(named: [bool; 2], by: &str) -> &'static InProcess {
    canaried_on(named, false, by)
}

/// [`canaried`], and where `encode` is set the canary names a profile for
/// the encode side too: a copy of the binding's own that takes the first
/// encoder of its list.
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
        // The side stands; the requests it decides are written with the
        // canary's other sides ([`canaried_under`]).
        let side = serde_json::json!({ "profiles": { "encode": NEXT_ENCODE }, "percent": 1 });
        document.bindings[0].canary = serde_json::from_value(side).ok();
        assert!(document.bindings[0].canary.is_some(), "the canary reads");
    }
    canaried_under(document, catalog, named, by)
}

/// What a placement shows: the labels of its pair's two sides, and the
/// places in `three` of its prefill, its decode and each item's encoder.
type Shown = ([Option<&'static str>; 2], (usize, usize, Vec<usize>));

fn shown(three: &Three, placement: &Placement<'_>) -> Shown {
    let labels = [Some(placement.profile), placement.decode_profile];
    (labels, three.places(placement))
}

/// An encode request's pair is its binding's canary's at both of its
/// decisions, or the binding's own at both. The placement names each side
/// by the label of the profile that ran it: for a request the canary takes,
/// the canary's profile of a side the canary names and the binding's own
/// of a side it leaves out. A request the canary leaves bears the binding's
/// own two. A decode decided again follows its first decision, so the
/// labels the first call wrote name the profile that ran it too. The item's
/// encoder is the one the binding's own encode profile takes, under either
/// pair.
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

/// A canary that names a profile for the encode side decides each item's
/// encoder of a request it takes by that profile: here the first encoder
/// of the list, where the binding's own encode profile takes the second.
/// The canary is asked of the request's own facts, so the item falls on
/// the side its pair falls on, whichever sides of the pair the canary
/// names, and where it names neither. The placement's labels, its pair and
/// its encoder say so at the first call, and behind the decode decided
/// again. A request the canary leaves is the binding's own on its three
/// sides.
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

/// A canary by a share takes an encode request with no key by its first
/// decision's seed, which the placement's guard holds, as it takes a pair:
/// the decode decided again follows that decision through the placing call.
/// So each placement's pair is the canary's at both calls, labels and
/// workers, or the binding's own at both. About half of the requests fall
/// to a share of fifty.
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

/// A canary by `tenants` takes the encode requests of its tenants, with an
/// item and with none: an encode request states its tenant as a pair does,
/// here by its fingerprint alone ([`PlaceRequest::tenant_hash`]). The pair
/// of a listed tenant's request is the canary's at its first decision. Its
/// decode decided again follows that decision, whatever the later call
/// states: here the later call states no tenant, and the labels and the
/// workers stand. A request of another tenant is the binding's own at both
/// calls, and so is one that states none, though its later call states the
/// listed tenant. An item's encoder is the one the binding's own encode
/// profile takes, under either pair.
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

/// A request that asks images of its decode books its decode with its
/// prefill, whatever its caller states: it has one decision. The canary
/// that takes it decides both sides there, and the placement names both by
/// the canary's profiles. Its decode never stood chosen, so no decode is
/// decided again. A request the canary leaves is booked the same way under
/// the binding's own two profiles.
#[test]
fn an_encode_request_of_one_decision_is_its_canarys_on_both_sides() {
    let (carried, bare): (&dyn HeaderRead, &dyn HeaderRead) = (&CARRIED, &());
    let engine = canaried([true; 2], r#""header": { "name": "x-canary" }"#);
    // Every decode and every encoder takes images.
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

/// A filter of a host's own build that opens a scope over its rows, as a
/// plugin's stage does. It keeps every row and counts the decisions that
/// open its scope.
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

/// An engine under the encode document of [`fewest`], whose caller asks a
/// pair's decode again behind its prefill. Its binding's canary takes the
/// pairs that carry its header and names one profile, for the side at
/// `side` of [`OWN`]: a copy of that side's own with the stage `opens`,
/// which is shown its rows. Beside the engine, how many decisions opened
/// that stage's scope.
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
        "profiles": { own: next },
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

/// A canary profile of an `epd` binding may show its rows to a plugin, as
/// a pair's may. An encode request the canary takes opens that profile's
/// scope once at its first decision, over its side's list. Its decode
/// decided again opens the scope of the canary's decode profile, and none
/// of its prefill profile: that side ran. A request the canary leaves
/// opens none at either call: the binding's own profiles decide it.
///
/// An encode request's first decision writes no veto into a row. So
/// beside a veto on the list of such a profile's side, a request the
/// canary takes is declined there under `written-rows`, as under a
/// binding's own profile that shows its rows, and no scope opens. A
/// request the canary leaves is placed beside that veto.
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
        // The first worker of that side's list is masked.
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
