//! When only prefix rings read block hashes, a pair can skip hashing if the prompt length
//! fits `u32` (token count, otherwise text bytes) and the lent ring supplies a start for
//! each position list. The pair uses one list for equal prefix depths or a single ring side.
//! With two lists, even a missing plain key forces hashing because the check sees only
//! positions. A prefix stage without a lent position keys by blocks on its own ring.

use super::{
    super::{lent_ring::stated_of, prompt_entry::Entry},
    ring_words::{pair, two_depths, Told},
    *,
};

/// Interleaved ring order as (is prefill, index within that side).
const ORDER: [(bool, usize); 6] = [
    (false, 1),
    (true, 2),
    (false, 0),
    (true, 0),
    (true, 1),
    (false, 2),
];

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

fn reached(start: u64, prefill: bool) -> usize {
    let walk = ORDER.iter().cycle().skip((start % 6) as usize);
    let mut side = walk.filter(|side| side.0 == prefill);
    side.next().expect("a worker of the side").1
}

/// Skipping hashes must preserve prompt size for both text and token IDs.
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

#[test]
fn a_pair_one_side_of_which_states_no_place_is_hashed_at_its_making() {
    let lists = Lists::of(3, 3);
    let classes = lists.every();
    let ids: Vec<u32> = (0..300).collect();
    let client = [("x-forwarded-for", "10.0.0.1")];
    let (ringed, prefixed) = ("consistent_hashing", "prefix_hash");
    // The last flags indicate head support and whether the missing position is the decode's.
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

/// Both sides need hashes here. A single list can defer with this entry and a `u32` length.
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
    let alone = PlaceRequest {
        prompt,
        ..PlaceRequest::of(MODEL, WorkerLists::Single(lists.published[0].lent()))
    };
    assert_eq!(stated_of(engine, &alone).0, 0, "hashed where it is read");
}
