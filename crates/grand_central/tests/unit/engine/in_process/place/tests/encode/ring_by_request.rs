//! The cases of a hash ring on a side of an `epd` binding whose document
//! asks a fact of the request. The document holds one profile that reads
//! a ring. An encode request's pair is placed as a pair is: the side that
//! names the profile walks the ring its caller lends. Its items are lent
//! that ring by the word of the encode profile of the binding that takes
//! the request. A request may name the profile too, under a binding that
//! lets it: the ring then places its pair's two sides. Under a host that
//! keys a request by the request's own binding, a side that reads the ring
//! by the routing key walks it from the key of that binding.

use super::{
    super::{
        lent_ring_shadows::Walked,
        overriding::naming,
        pair::ring_by_request::{by_ring, owned_by, walks, ALLOWED, BY_HEADS, BY_KEY, BY_TALK},
    },
    *,
};

/// The sides of an `epd` binding that read no ring: its encoders and its
/// prefill by `turns`, its decode by `idle`.
const UNREAD: &str = r#""encode":"turns","prefill":"turns","decode":"idle""#;

/// The labels of the profiles that decided a pair's two sides.
type Labels = (&'static str, Option<&'static str>);

/// What an encode request of one item and a prompt of `tokens` token ids
/// is placed on, by its places in `three`'s lists of two workers each:
/// its prefill and its decode, with the labels of the profiles that
/// decided them. `ring` is lent, `headers` are stated, and the request
/// names the profile `name`, or none.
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

/// An encode request's pair is placed as a pair is beside a match on the
/// request: the side of its `epd` binding that names the profile that
/// reads the ring walks the ring the request's caller lends. Here a long
/// prompt's decode, and then a long prompt's prefill, is the lent ring's
/// owner, though that worker holds two requests. A short prompt takes the
/// other binding: neither side of its pair reads the places, and the ring
/// is walked no more.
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

/// An encode request's items are lent the ring its request states by the
/// word of the encode profile of the binding that takes the request. A
/// long prompt's binding names the profile that reads the ring on its
/// encode side: each of its items goes to the encoder the lent ring's
/// walk reaches from where the item's text stands. A short prompt's
/// binding places its items by `turns`, and they walk no ring.
#[test]
fn an_encode_requests_items_are_lent_the_ring_by_their_bindings_encode_profile() {
    let sides = r#""encode":"ring","prefill":"turns","decode":"idle""#;
    let document = by_ring("epd", BY_KEY, [sides, UNREAD], "");
    let engine = hosted(engine_of(&document));
    let three = Three::of([1, 1, 8], |_, _| false);
    let order = [6usize, 1, 4, 0, 7, 2, 5, 3];
    let owners = order.map(|at| &three.workers[2][at]);
    let ring = owned_by(&owners);
    // Six texts at six places of the ring's eight: the case's ring places
    // a text by its fingerprint, whose last bits read each byte's alone.
    let texts = ["a0", "a1", "a2", "a3", "a4", "a5"];
    let keys = texts.map(Identity::plain);
    // Each item's encoder for a prompt of `tokens` token ids.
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
    // The encoder the ring's walk reaches first from each text's place.
    let first = |text: &&str| order[(ring.0.position(text) % 8) as usize];
    let homes: Vec<usize> = texts.iter().map(first).collect();
    assert_eq!(encoders(1024), homes, "a long prompt's items");
    let walked = walks(&ring);
    assert!(walked > 0, "a long prompt's items walk the ring");
    assert_eq!(encoders(64).len(), 6, "a short prompt's items are placed");
    assert_eq!(walks(&ring), walked, "a short prompt's items walk none");
}

/// A prompt the first binding of [`by_ring`] takes, and one it leaves to
/// the second.
const LONG: &[u32] = &[7; 1024];
const SHORT: &[u32] = &[7; 64];

/// A routing key that an `epd` binding states beside a match on the
/// request places the ring side of its pair, under a host that keys a
/// request by the request's own binding, as a pair's binding's does. Here
/// the decode side of both bindings reads the ring by the key's own text.
/// A long prompt's key is the value of `x-talk`, and every other
/// request's the value of `x-chat`. An encode request's decode is the
/// first decode the ring's walk reaches from where its own binding's key
/// stands, at its first decision and where its decode is decided again. A
/// decode call that states a prompt of the other binding walks from that
/// binding's key. The keys spread over the decodes.
#[test]
fn an_encode_requests_decode_side_walks_the_lent_ring_from_its_own_bindings_routing_key() {
    let sides = r#""encode":"turns","prefill":"turns","decode":"ring""#;
    let mut document = by_ring("epd", BY_KEY, [sides, sides], "");
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    document.view.headers.push("x-chat".to_owned());
    for (binding, header) in document.bindings.iter_mut().zip(["x-talk", "x-chat"]) {
        let block = format!(r#"{{"sources":[{{"header":"{header}"}}]}}"#);
        let block = serde_json::from_str(&block).expect("a routing key");
        binding.routing_key = Some(block);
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
        // The prompt each call states, and the key each call reads.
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

/// An encode request may name the profile that reads the ring, under an
/// `epd` binding that says `override: allowed`: the document held for the
/// name writes the profile on the binding's prefill and decode sides, and
/// it stands beside the match. A long prompt that names `ring` is placed
/// by the ring on its pair's two sides, by its heads or from where its key
/// stands, and its item's encoder stays the binding's own encode side's.
/// Over a lent ring each side takes the first worker of its own list that
/// the walk reaches, though those two hold a request each. With no ring
/// lent each side's stage places by its own ring, and one request keeps
/// one pair. A long prompt that names no profile is placed by the
/// binding's own sides, and walks no ring.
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
        // With no ring lent each side's stage places by its own ring: a key
        // that holds no pin yet.
        let other = [("x-talk", "t-2")];
        let own = asked(engine, &three, None, 1024, &other, Some("ring"));
        assert_eq!(own.1, ringed, "{form}: the stage's own ring");
        let again = asked(engine, &three, None, 1024, &other, Some("ring"));
        assert_eq!(again, own, "{form}: one request, one pair");
        assert_eq!(walks(&ring), walked, "{form}: the lent ring stays unwalked");
    }
}
