//! In `by_ring`, a pair side using `ring` takes the first worker in its list reached on
//! the caller's ring, even with the loads here. An allowed `ring` override applies to
//! both pair sides by prompt prefix or key. Items still use the binding's encode profile,
//! walking from each item's text when that profile reads the ring.

use super::{
    super::{
        lent_ring_shadows::Walked,
        overriding::naming,
        pair::ring_by_request::{by_ring, owned_by, walks, ALLOWED, BY_HEADS, BY_KEY, BY_TALK},
    },
    *,
};

const UNREAD: &str = r#""encode":"turns","prefill":"turns","decode":"idle""#;

/// The labels of the profiles that decided a pair's two sides.
type Labels = (&'static str, Option<&'static str>);

/// Returns prefill and decode positions and labels for lists of two workers each.
fn asked(
    engine: &'static InProcess,
    three: &Three,
    ring: Option<&Walked>,
    tokens: u32,
    headers: &dyn HeaderRead,
    name: Option<&str>,
) -> ((usize, usize), Labels) {
    let keys = [Identity::plain("item-a")];
    let items = EncodeItems {
        keys: &keys,
        ..EncodeItems::default()
    };
    let ids: Vec<u32> = (0..tokens).collect();
    let lent: Option<&dyn LentRing> = match ring {
        Some(ring) => Some(ring),
        None => None,
    };
    let request = PlaceRequest {
        prompt: Prompt {
            tokens: Some(&ids),
            ..Prompt::NONE
        },
        headers,
        ring: lent,
        ..asking(three.lists((&[PLAIN; 2], &[1; 2])), items)
    };
    let placement = match name {
        Some(name) => engine.place_overriding(&request, name.as_bytes()),
        None => engine.place(&request),
    };
    let placement = placement.expect("a placement");
    let (prefill, decode, encoders) = three.places(&placement);
    assert_eq!(encoders.len(), 1, "the item's encoder");
    let labels = (placement.profile, placement.decode_profile);
    ((prefill, decode), labels)
}

#[test]
fn an_encode_requests_pair_walks_the_lent_ring_on_the_side_that_names_its_profile() {
    for (list, sides) in [
        (1, r#""encode":"turns","prefill":"turns","decode":"ring""#),
        (0, r#""encode":"turns","prefill":"ring","decode":"idle""#),
    ] {
        let document = by_ring("epd", BY_HEADS, [sides, UNREAD], "");
        let engine = hosted(engine_of(&document));
        let three = Three::of([2, 2, 2], |_, _| false);
        let owner = &three.workers[list][1];
        let ring = owned_by(&[owner]);
        owner.increment_load();
        owner.increment_load();
        let (pair, _) = asked(engine, &three, Some(&ring), 1024, &(), None);
        assert_eq!([pair.0, pair.1][list], 1, "{sides}: the ring's owner");
        let walked = walks(&ring);
        assert!(walked > 0, "{sides}: the side walks the ring");
        asked(engine, &three, Some(&ring), 64, &(), None);
        assert_eq!(walks(&ring), walked, "{sides}: a short prompt walks none");
    }
}

#[test]
fn an_encode_requests_items_are_lent_the_ring_by_their_bindings_encode_profile() {
    let sides = r#""encode":"ring","prefill":"turns","decode":"idle""#;
    let document = by_ring("epd", BY_KEY, [sides, UNREAD], "");
    let engine = hosted(engine_of(&document));
    let three = Three::of([1, 1, 8], |_, _| false);
    let order = [6usize, 1, 4, 0, 7, 2, 5, 3];
    let owners = order.map(|at| &three.workers[2][at]);
    let ring = owned_by(&owners);
    // The low fingerprint bits give these six texts distinct positions on this eight-place ring.
    let texts = ["a0", "a1", "a2", "a3", "a4", "a5"];
    let keys = texts.map(Identity::plain);
    let encoders = |tokens: u32| {
        let items = EncodeItems {
            keys: &keys,
            ..EncodeItems::default()
        };
        let ids: Vec<u32> = (0..tokens).collect();
        let request = PlaceRequest {
            prompt: Prompt {
                tokens: Some(&ids),
                ..Prompt::NONE
            },
            ring: Some(&ring),
            ..asking(three.lists((&[PLAIN; 8], &[1])), items)
        };
        let placement = engine.place(&request).expect("a placement");
        three.places(&placement).2
    };
    let first = |text: &&str| order[(ring.0.position(text) % 8) as usize];
    let homes: Vec<usize> = texts.iter().map(first).collect();
    assert_eq!(encoders(1024), homes, "a long prompt's items");
    let walked = walks(&ring);
    assert!(walked > 0, "a long prompt's items walk the ring");
    assert_eq!(encoders(64).len(), 6, "a short prompt's items are placed");
    assert_eq!(walks(&ring), walked, "a short prompt's items walk none");
}

const LONG: &[u32] = &[7; 1024];
const SHORT: &[u32] = &[7; 64];

/// Only prefill is pinned. Each decode walk starts at the key from that call's binding.
#[test]
fn an_encode_requests_decode_side_walks_the_lent_ring_from_its_sessions_key() {
    let sides = r#""encode":"turns","prefill":"turns","decode":"ring""#;
    let mut document = by_ring("epd", BY_KEY, [sides, sides], "");
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    document.view.headers.push("x-chat".to_owned());
    for (at, header) in ["x-talk", "x-chat"].into_iter().enumerate() {
        let rule = format!(r#"{{"sticky_header":"{header}","sides":["prefill"]}}"#);
        let rule = serde_json::from_str(&rule).expect("a sessions rule");
        document.set_rule(at, Some(rule));
    }
    let catalog = StageRegistry::builtin().asking_by_placing_calls();
    let spec = AppliedSpec::validate_in(&document, &catalog, &[]);
    let engine = hosted(InProcess::new(spec.expect("a valid document")));
    let three = Three::of([2, 3, 2], |_, _| false);
    let order = [2, 0, 1];
    let ring = owned_by(&order.map(|at| &three.workers[1][at]));
    let home = |key: &str| order[(ring.0.position(key) % 3) as usize];
    let lent: &dyn LentRing = &ring;
    let item = [Identity::plain("item-a")];
    let items = EncodeItems {
        keys: &item,
        ..EncodeItems::default()
    };
    let mut homes = BTreeSet::new();
    for turn in 1..=8 {
        let (talk, chat) = (format!("t-{turn}"), format!("c-{turn}"));
        let (talk, chat) = (talk.as_str(), chat.as_str());
        let headers = [("x-talk", talk), ("x-chat", chat)];
        let sized = |tokens: &'static [u32]| PlaceRequest {
            prompt: Prompt {
                tokens: Some(tokens),
                ..Prompt::NONE
            },
            headers: &headers,
            ring: Some(lent),
            decode_again: true,
            ..asking(three.lists((&[PLAIN; 2], &[1; 2])), items)
        };
        for (first, again, keys) in [
            (LONG, LONG, [talk, talk]),
            (SHORT, SHORT, [chat, chat]),
            (LONG, SHORT, [talk, chat]),
            (SHORT, LONG, [chat, talk]),
        ] {
            let sizes = (first.len(), again.len());
            let mut placement = engine.place(&sized(first)).expect("a placement");
            let decode = three.places(&placement).1;
            assert_eq!(decode, home(keys[0]), "turn {turn}, {sizes:?}: the first");
            placement.sent(Side::Prefill);
            assert_eq!(placement.decode_again(&sized(again)), Ok(()), "{sizes:?}");
            let decode = three.places(&placement).1;
            assert_eq!(decode, home(keys[1]), "turn {turn}, {sizes:?}: the later");
            homes.insert(decode);
        }
    }
    assert!(homes.len() > 1, "sixteen keys on one decode: {homes:?}");
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

#[test]
fn an_encode_request_that_names_the_ring_profile_is_placed_by_it_on_its_pairs_sides() {
    for (form, rule) in [
        (BY_HEADS, ALLOWED.to_owned()),
        (BY_KEY, format!("{ALLOWED}{BY_TALK}")),
    ] {
        let document = by_ring("epd", form, [UNREAD, UNREAD], &rule);
        let engine = hosted(naming(&document));
        let three = Three::of([2, 2, 2], |_, _| false);
        let owners = [&three.workers[0][1], &three.workers[1][1]];
        let ring = owned_by(&owners);
        for owner in owners {
            owner.increment_load();
        }
        let talk = [("x-talk", "t-1")];
        let ringed: Labels = ("ring", Some("ring"));
        let named = asked(engine, &three, Some(&ring), 1024, &talk, Some("ring"));
        assert_eq!(named, ((1, 1), ringed), "{form}: over the lent ring");
        let walked = walks(&ring);
        assert!(walked > 0, "{form}: the named pair's sides walk the ring");
        // A key keeps its pin under either profile: this request states none.
        let (pair, labels) = asked(engine, &three, Some(&ring), 1024, &(), None);
        assert_eq!(labels, ("turns", Some("idle")), "{form}: no name");
        assert_eq!(pair.1, 0, "{form}: the idle decode");
        assert_eq!(walks(&ring), walked, "{form}: no name walks no ring");
        // A fresh key avoids an existing pin when each stage falls back to its own ring.
        let other = [("x-talk", "t-2")];
        let own = asked(engine, &three, None, 1024, &other, Some("ring"));
        assert_eq!(own.1, ringed, "{form}: the stage's own ring");
        let again = asked(engine, &three, None, 1024, &other, Some("ring"));
        assert_eq!(again, own, "{form}: one request, one pair");
        assert_eq!(walks(&ring), walked, "{form}: the lent ring stays unwalked");
    }
}
