//! The case of an encode request that names its profile
//! ([`InProcess::place_overriding`]): the name speaks for its pair's two
//! sides, and the encode side stays the binding's.

use super::*;

/// An encode request that names its profile is decided by that profile on
/// its pair's two sides. Its encoders are picked by the binding's own
/// encode side: one name says nothing of a request's items. Here each of
/// the binding's three sides takes the first worker of its list, and the
/// named profile takes turns. The named request's pair moves with the
/// turns, and each of its items stays on the first encoder. So does a
/// request of the same lists that carries no item.
#[test]
fn an_encode_request_that_names_its_profile_keeps_the_bindings_encode_side() {
    let text = r#"{
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "first": { "filter": ["healthy"], "pick": "passthrough" },
            "turns": { "filter": ["healthy"], "pick": "round-robin" }
        },
        "bindings": [{
            "plan": "epd",
            "profiles": { "encode": "first", "prefill": "first", "decode": "first" },
            "override": "allowed"
        }]
    }"#;
    let document: PolicySpec = serde_json::from_str(text).expect("the spec parses");
    let catalog = StageRegistry::builtin().naming_profiles();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]);
    let engine = hosted(InProcess::new(spec.expect("the document validates")));
    let three = Three::of([3, 3, 3], |_, _| false);
    let keys = ["a", "b"].map(Identity::plain);
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let said: Said<'_> = (&[PLAIN; 3], &[1; 3]);
    // A named request that is the first to ask three lists reads each
    // under the spec in force first, the encoders' too: that spec's value
    // is the first a list's cell took.
    let fresh = Three::of([3, 3, 3], |_, _| false);
    let first = engine.place_overriding(&asking(fresh.lists(said), items), b"turns");
    assert!(first.is_ok(), "a placement under the name");
    let in_force = engine.in_force().applied;
    for (list, side) in fresh.published.iter().zip(["prefill", "decode", "encoder"]) {
        let first = list.lent().cell.first_under(in_force);
        assert!(first.is_some(), "{side}: the spec in force's value first");
    }

    let request = asking(three.lists(said), items);
    let bare = PlaceRequest::of(MODEL, WorkerLists::Encode(three.lists(said)));
    let (mut pairs, mut bare_pairs) = (Vec::new(), Vec::new());
    for turn in 0..6 {
        let own = engine.place(&request).expect("a placement");
        assert_eq!(three.places(&own), (0, 0, vec![0, 0]), "turn {turn}");
        let named = engine.place_overriding(&request, b"turns");
        let named = named.expect("a placement under the name");
        let labels = (named.profile, named.decode_profile);
        assert_eq!(labels, ("turns", Some("turns")), "turn {turn}");
        let (prefill, decode, encoders) = three.places(&named);
        assert_eq!(encoders, [0, 0], "turn {turn}: the binding's encode side");
        pairs.push((prefill, decode));

        let named = engine.place_overriding(&bare, b"turns");
        let named = named.expect("a placement with no item");
        let (prefill, decode, encoders) = three.places(&named);
        assert!(encoders.is_empty(), "turn {turn}: no item, no encoder");
        bare_pairs.push((prefill, decode));
    }
    for went in [&pairs, &bare_pairs] {
        let moved =
            |side: fn(&(usize, usize)) -> usize| went.iter().any(|at| side(at) != side(&went[0]));
        assert!(
            moved(|at| at.0) && moved(|at| at.1),
            "{went:?}: both sides take turns"
        );
    }
}
