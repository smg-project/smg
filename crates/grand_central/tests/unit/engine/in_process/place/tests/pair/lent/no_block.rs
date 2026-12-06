//! The cases of a pair made with no block hashed. Under a document whose
//! prefix rings alone read a request's block hashes, a ring its caller
//! lends places a pair by its heads, and no stage reads a block of it. A
//! pair each side of which states a place there is made with none hashed.
//! A pair one side of which states no place is hashed at its making: that
//! side's ring keys the request by its blocks.

use super::{
    super::{lent_ring::stated_of, prompt_entry::Entry},
    ring_words::{pair, two_depths, Told},
    *,
};

/// The six workers of two lists of three in the order a ring names them,
/// the two lists mixed: a prefill or a decode, by its place in its list.
const ORDER: [(bool, usize); 6] = [
    (false, 1),
    (true, 2),
    (false, 0),
    (true, 0),
    (true, 1),
    (false, 2),
];

/// The ring of the workers of `lists`, in [`ORDER`].
fn ring_of(lists: &Lists) -> Lent {
    let address = |&(prefill, at): &(bool, usize)| {
        let list = if prefill {
            &lists.prefills
        } else {
            &lists.decodes
        };
        list[at].url().to_owned()
    };
    Lent(ORDER.iter().map(address).collect())
}

/// The first worker of a side that the walk of [`ring_of`] reaches from
/// `start`, by its place in that side's list.
fn reached(start: u64, prefill: bool) -> usize {
    let walk = ORDER.iter().cycle().skip((start % 6) as usize);
    let mut side = walk.filter(|side| side.0 == prefill);
    side.next().expect("a worker of the side").1
}

/// A pair under the prefix form on both sides, or on one beside a side
/// that reads no ring, states one list of places for its two sides. On a
/// ring that places its heads no stage reads a block of it, so the call
/// makes it with none hashed, of token ids and of text. It states the size
/// the same pair states hashed, and each side that reads the ring goes
/// where the ring's walk reaches from the first place.
///
/// With no ring lent the pair is keyed by its blocks on each stage's own
/// ring, and so it is where the lender places no head: both are hashed at
/// their making.
#[test]
fn a_pair_a_lent_ring_places_on_both_sides_is_made_with_no_block_hashed() {
    let lists = Lists::of(3, 3);
    let classes = lists.every();
    let ring = ring_of(&lists);
    let ids: Vec<u32> = (500..800).collect();
    let text: String = (0..300).map(|at| format!("{at:04}")).collect();
    let prompts = [(Some(&ids[..]), None), (None, Some(text.as_str()))];
    let (prefixed, plain) = ("prefix_hash", "round_robin");
    for (prefill, decode) in [(prefixed, prefixed), (prefixed, plain), (plain, prefixed)] {
        let engine = hosted(engine_of(&pair(prefill, decode)));
        assert!(engine.standing_spec().hashes_keyed_on_rings_alone());
        for (tokens, text) in prompts {
            let request = |ring: Option<&'static dyn LentRing>| PlaceRequest {
                prompt: Prompt {
                    tokens,
                    text,
                    ..Prompt::NONE
                },
                ring,
                ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
            };
            let lent = PlaceRequest {
                ring: Some(&ring),
                ..request(None)
            };
            let (hashed, size, places) = stated_of(engine, &lent);
            assert_eq!(places, 1, "the one head of the form's depth");
            assert_eq!(hashed, 0, "{prefill}, {decode}: no stage reads a block");
            let (own, own_size, no_place) = stated_of(engine, &request(None));
            assert!(
                own > 0 && no_place == 0,
                "the stages' own rings key by them"
            );
            assert_eq!(size, own_size, "its size stays");
            let (headless, _, no_place) = stated_of(engine, &request(Some(&Headless)));
            assert_eq!((headless, no_place), (own, 0), "no head placed");

            let made = Made::new(engine, &lent, &[]);
            let first = made.make(engine.standing_spec()).facts.ring_positions[0];
            let placement = engine.place(&lent).expect("a placement");
            let (prefill_at, decode_at) = lists.places(&placement);
            if prefill == prefixed {
                assert_eq!(prefill_at, reached(first, true), "{prefill}, {decode}");
            }
            if decode == prefixed {
                assert_eq!(decode_at, reached(first, false), "{prefill}, {decode}");
            }
        }
    }
}

/// A pair whose two sides read the lent ring by two words is made with no
/// block hashed where each side states a place. A routing value gives the
/// plain ring's side the place of its own text and the prefix form's side
/// its place as a head. A client's value places the plain ring's side
/// beside the prompt's head. Two depths cut one prompt into a head a side.
/// Each side goes where the ring's walk reaches from its own place.
#[test]
fn a_pair_of_two_ring_words_is_made_with_no_block_hashed_where_each_side_states_a_place() {
    let lists = Lists::of(3, 3);
    let classes = lists.every();
    let ring = ring_of(&lists);
    let ids: Vec<u32> = (0..300).collect();
    let keyed = [("x-smg-routing-key", "conv-1")];
    let client = [("x-forwarded-for", "10.0.0.1")];
    let (ringed, prefixed) = ("consistent_hashing", "prefix_hash");
    let rows: [(PolicySpec, &dyn HeaderRead); 5] = [
        (pair(ringed, prefixed), &keyed),
        (pair(prefixed, ringed), &keyed),
        (pair(ringed, prefixed), &client),
        (pair(prefixed, ringed), &client),
        (two_depths(), &()),
    ];
    for (at, (document, headers)) in rows.into_iter().enumerate() {
        let engine = hosted(engine_of(&document));
        assert!(engine.standing_spec().hashes_keyed_on_rings_alone());
        let request = |ring: Option<&'static dyn LentRing>| PlaceRequest {
            headers,
            prompt: Prompt {
                tokens: Some(&ids),
                ..Prompt::NONE
            },
            ring,
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
        };
        let lent = PlaceRequest {
            ring: Some(&ring),
            ..request(None)
        };
        let made = Made::new(engine, &lent, &[]);
        let facts = made.make(engine.standing_spec()).facts;
        let decode = facts.decode_ring_positions.expect("each side its own");
        let (own, decode) = (facts.ring_positions.to_vec(), decode.to_vec());
        assert!(
            !own.is_empty() && !decode.is_empty(),
            "row {at}: a place a side"
        );

        let (hashed, size, _) = stated_of(engine, &lent);
        assert_eq!(hashed, 0, "row {at}: no stage reads a block");
        let (unlent, unlent_size, _) = stated_of(engine, &request(None));
        assert!(unlent > 0, "row {at}: hashed with no ring lent");
        assert_eq!(size, unlent_size, "row {at}: its size stays");

        let placement = engine.place(&lent).expect("a placement");
        let went = (reached(own[0], true), reached(decode[0], false));
        assert_eq!(lists.places(&placement), went, "row {at}");
    }
}

/// A pair one side of which states no place on the lent ring is hashed at
/// its making, as it is with no ring lent: that side's ring keys the
/// request by its blocks, on the stage's own ring. Here the lender places a
/// key's own text and no head, under a client's value. The plain ring's
/// side states the value's place and the prefix form's side states none:
/// that side goes where the same request goes with no ring lent.
///
/// The rule reads the two lists of places and asks no stage what it reads.
/// So a pair with no key at all is hashed too, on a ring that places its
/// head: the plain ring's side states nothing there.
#[test]
fn a_pair_one_side_of_which_states_no_place_is_hashed_at_its_making() {
    let lists = Lists::of(3, 3);
    let classes = lists.every();
    let ids: Vec<u32> = (0..300).collect();
    let client = [("x-forwarded-for", "10.0.0.1")];
    let (ringed, prefixed) = ("consistent_hashing", "prefix_hash");
    // The pair's two profiles, the request's headers, whether the lender
    // places heads, and which side states no place: the decode's or not.
    let rows: [(&str, &str, &dyn HeaderRead, bool, bool); 3] = [
        (ringed, prefixed, &client, false, true),
        (prefixed, ringed, &client, false, false),
        (prefixed, ringed, &(), true, true),
    ];
    for (prefill, decode, headers, heads, decode_unplaced) in rows {
        let engine = hosted(engine_of(&pair(prefill, decode)));
        assert!(engine.standing_spec().hashes_keyed_on_rings_alone());
        let ring = Told {
            ring: ring_of(&lists),
            heads,
            asked: Mutex::default(),
        };
        let request = |ring: Option<&'static dyn LentRing>| PlaceRequest {
            headers,
            prompt: Prompt {
                tokens: Some(&ids),
                ..Prompt::NONE
            },
            ring,
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
        };
        let lent = PlaceRequest {
            ring: Some(&ring),
            ..request(None)
        };
        let made = Made::new(engine, &lent, &[]);
        let facts = made.make(engine.standing_spec()).facts;
        assert!(facts.ring.is_some(), "a side states a place");
        let stated = facts.decode_ring_positions.expect("each side its own");
        let unplaced = (facts.ring_positions.is_empty(), stated.is_empty());
        assert_eq!(unplaced, (!decode_unplaced, decode_unplaced));

        let (hashed, size, _) = stated_of(engine, &lent);
        let (unlent, unlent_size, _) = stated_of(engine, &request(None));
        assert!(unlent > 0, "hashed with no ring lent");
        assert_eq!((hashed, size), (unlent, unlent_size), "{prefill}, {decode}");

        // The side of the prefix form that states no place keys the
        // request on its stage's own ring, as with no ring lent.
        let went = |request: &PlaceRequest<'_>| {
            let placement = engine.place(request).expect("a placement");
            lists.places(&placement)
        };
        let (on_lent, on_own) = (went(&lent), went(&request(None)));
        match (prefill == prefixed, decode_unplaced) {
            (false, true) => assert_eq!(on_lent.1, on_own.1, "the decode's own ring"),
            (true, false) => assert_eq!(on_lent.0, on_own.0, "the prefill's own ring"),
            _ => {}
        }
    }
}

/// A pair that states an entry for its prompt is hashed at its making
/// under a document whose lookup names a request's holders. The making
/// leaves the list to that lookup for a request over one list alone: a
/// pair's sides read the list in their columns.
#[test]
fn a_pair_that_states_an_entry_is_hashed_at_its_making_under_a_lookup_of_holders() {
    let engine = hosted(engine_of(&pair("cache_aware", "cache_aware")));
    assert!(engine.standing_spec().hashes_named_alone());
    let lists = Lists::of(2, 2);
    let classes = lists.every();
    let ids: Vec<u32> = (0..1_600).collect();
    let entry = Entry::of(&ids);
    let prompt = Prompt {
        tokens: Some(&ids),
        entry: Some(&entry),
        ..Prompt::NONE
    };
    let request = PlaceRequest {
        prompt,
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(lists.under(&classes, &Open)))
    };
    let (hashed, _, _) = stated_of(engine, &request);
    assert!(hashed > 0, "a pair's sides read the list in their columns");
    // The same prompt over one list leaves its list to the lookup.
    let alone = PlaceRequest {
        prompt,
        ..PlaceRequest::of(MODEL, WorkerLists::Single(lists.published[0].lent()))
    };
    assert_eq!(stated_of(engine, &alone).0, 0, "hashed where it is read");
}
