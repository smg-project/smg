//! A class that takes a prepared input: the load bound an item is placed
//! under, held against the gateway's own bounded pick written out apart
//! from the code under test, and what a request of several items reads.

use super::{
    lent_rings::{addressed, encoding_by, reaches, TEXTS},
    *,
};

/// The order the cases' ring reaches four encoders in.
const ORDER: [u32; 4] = [2, 0, 3, 1];

/// Four encoders of one class that takes a prepared input, each carrying
/// its address's id and holding `counts` requests, each held to `limits`,
/// under a ring lent for the items that reaches them in [`ORDER`]. The
/// request carries one item of the text `text`.
fn fleet(counts: [u32; 4], limits: [Option<u32>; 4], text: &'static str) -> Bed {
    let mut bed = Bed::new();
    bed.encoders = addressed(4);
    for (row, held) in bed.encoders.iter_mut().zip(counts) {
        row.in_flight = held;
    }
    bed.facts = vec![prepared(1); 4];
    bed.limits = limits.map(|limit| limit.unwrap_or(u32::MAX)).to_vec();
    bed.keys = vec![Identity::plain(text)];
    bed.ring = Some(Box::new(reaches(&ORDER)));
    bed
}

/// The encoder of the bed's one item under `engine`.
fn encoder_of(bed: &Bed, engine: &Engine) -> u32 {
    let (decision, placed) = bed.decide_with(engine);
    assert!(matches!(decision, Decision::Pick(_)), "{decision:?}");
    let [encoder] = placed.encoders() else {
        panic!("one encoder, not {:?}", placed.encoders());
    };
    encoder.position
}

/// The gateway's bounded pick of a key, written out apart from the code
/// under test (`model_gateway/src/policies/consistent_hashing.rs`,
/// `bounded_load_cap` and `find_by_bounded_hash`). The ceiling is 1 while
/// the counts sum under the number of encoders, else five fourths of the
/// sum plus one over that number, rounded up. An encoder's cap is the
/// lesser of the ceiling and its limit. The key takes the first encoder
/// under its cap that the ring's walk reaches from the key's place. With
/// none, it takes the first of the least loaded in the list's order from
/// that place, one under its limit ahead of one at it.
fn classic(counts: [u32; 4], limits: [Option<u32>; 4], place: u64) -> u32 {
    let from = (place % 4) as usize;
    let total: u64 = counts.iter().map(|&held| u64::from(held)).sum();
    let ceiling = if total < 4 {
        1
    } else {
        ((total + 1) * 5).div_ceil(4 * 4)
    };
    let cap = |at: usize| limits[at].map_or(ceiling, |limit| ceiling.min(u64::from(limit)));
    let mut walk = (0..4).map(|step| ORDER[(from + step) % 4] as usize);
    if let Some(at) = walk.find(|&at| u64::from(counts[at]) < cap(at)) {
        return at as u32;
    }
    let full = |at: usize| limits[at].is_some_and(|limit| counts[at] >= limit);
    let listed = (0..4).map(|step| (from + step) % 4);
    let least = listed.min_by_key(|&at| (full(at), counts[at]));
    least.expect("four encoders") as u32
}

/// One item of a class that takes a prepared input, under a profile that
/// places a key by its text, goes where the gateway's bounded pick puts
/// it: over fleets that hold each rule of the bound, and over eight texts
/// that stand at every place of the ring.
#[test]
fn one_item_of_a_prepared_input_is_placed_under_the_load_bound() {
    let engine = encoding_by("consistent_hashing");
    let ring = reaches(&ORDER);
    let none = [None; 4];
    let fleets = [
        // Every encoder idle: the ceiling is 1 and the ring's owner keeps
        // its key.
        ([0, 0, 0, 0], none),
        // One encoder holds a request while the others are idle: the
        // ceiling is 1 and that encoder is passed.
        ([0, 0, 1, 0], none),
        // The counts sum to thirteen: the ceiling is five, and an encoder
        // that holds four keeps its key.
        ([4, 3, 3, 3], none),
        // They sum to fourteen: the ceiling is five still, and the encoder
        // that holds five is passed.
        ([5, 3, 3, 3], none),
        // Under the ceiling of three, an encoder at its own limit of two
        // is passed.
        ([2, 2, 2, 2], [Some(2), None, None, None]),
        // No encoder under its cap, every one at its limit: the least
        // loaded, the first of them in the list's order from the key's
        // place.
        ([2, 1, 1, 2], [Some(2), Some(1), Some(1), Some(2)]),
        // No encoder under its cap: one under its limit stands ahead of
        // those at theirs, whatever it holds.
        ([9, 1, 1, 1], [None, Some(1), Some(1), Some(1)]),
        // Every encoder at its limit with equal counts: the encoder at the
        // key's place.
        ([1, 1, 1, 1], [Some(1); 4]),
    ];
    let mut places = [false; 4];
    for (counts, limits) in fleets {
        for text in TEXTS {
            let place = ring.position(text);
            places[(place % 4) as usize] = true;
            let bed = fleet(counts, limits, text);
            assert_eq!(
                encoder_of(&bed, &engine),
                classic(counts, limits, place),
                "{counts:?} under {limits:?}, the key at {}",
                place % 4
            );
        }
    }
    assert_eq!(places, [true; 4], "the texts stand at every place");
    // The bound's two edges and its limit, by their numbers: the key whose
    // walk starts at encoder 0.
    let at_zero = TEXTS
        .into_iter()
        .find(|text| ORDER[(ring.position(text) % 4) as usize] == 0);
    let text = at_zero.expect("a text whose walk starts at encoder 0");
    let placed = |counts, limits| encoder_of(&fleet(counts, limits, text), &engine);
    assert_eq!(
        placed([4, 3, 3, 3], none),
        0,
        "four under a ceiling of five"
    );
    assert_eq!(placed([5, 3, 3, 3], none), 3, "five at a ceiling of five");
    let limited = [Some(2), None, None, None];
    assert_eq!(placed([2, 2, 2, 2], limited), 3, "two at a limit of two");
    assert_eq!(
        placed([2, 2, 2, 2], none),
        0,
        "two under a ceiling of three"
    );
}

/// The bound is the form's: a class that pushes places the same key over
/// the same counts on the ring's owner, whatever the owner holds.
#[test]
fn a_class_of_another_form_reads_no_bound() {
    let engine = encoding_by("consistent_hashing");
    let ring = reaches(&ORDER);
    let limits = [Some(1); 4];
    for text in TEXTS {
        let mut bed = fleet([5, 5, 5, 5], limits, text);
        bed.facts = vec![pushing(1); 4];
        let owner = ORDER[(ring.position(text) % 4) as usize];
        assert_eq!(encoder_of(&bed, &engine), owner, "{text}");
    }
}

/// A profile that places a key by no text runs over the encoders offered
/// with no bound, as the gateway's own lines ask any policy but the ring's
/// for its plain pick: the encoder that holds the fewest requests takes
/// the item at its limit, where the ring's profile passes it.
#[test]
fn a_profile_that_places_by_no_text_reads_no_bound() {
    let counts = [1, 2, 2, 2];
    let limits = [Some(1), None, None, None];
    for text in TEXTS {
        let bed = fleet(counts, limits, text);
        assert_eq!(encoder_of(&bed, &engine()), 0, "{text}");
        let bounded = encoder_of(&bed, &encoding_by("consistent_hashing"));
        assert_ne!(bounded, 0, "{text}");
    }
}

/// With no ring lent the stage's own ring places a key among the encoders
/// under the bound, and a key no encoder is under the bound for goes to
/// the least loaded from its own fingerprint's place.
#[test]
fn a_key_with_no_place_on_a_lent_ring_is_held_to_the_bound_too() {
    let engine = encoding_by("consistent_hashing");
    for key in 0..8 {
        // One encoder idle under a ceiling of 1: every key takes it.
        let mut bed = fleet([1, 1, 0, 1], [None; 4], "unread");
        bed.ring = None;
        bed.keys = vec![Identity::hashed(key)];
        assert_eq!(encoder_of(&bed, &engine), 2, "the key {key}");
        // Every encoder at its limit with equal counts.
        let mut bed = fleet([1, 1, 1, 1], [Some(1); 4], "unread");
        bed.ring = None;
        bed.keys = vec![Identity::hashed(key)];
        assert_eq!(encoder_of(&bed, &engine), (key % 4) as u32, "the key {key}");
    }
}

/// The pass places one item of a prepared input. No encoder of that form
/// takes a request that carries several: where no other encoder takes it,
/// it is declined under the items' name, and no item is placed on an
/// encoder.
#[test]
fn several_items_of_a_prepared_input_are_declined_under_the_items_name() {
    let mut bed = fleet([0; 4], [None; 4], TEXTS[0]);
    bed.keys = TEXTS[..2]
        .iter()
        .map(|text| Identity::plain(text))
        .collect();
    for engine in [engine(), encoding_by("consistent_hashing")] {
        let (decision, placed) = bed.decide_with(&engine);
        let declined = (ShedReason::PolicyDeclined, "encode-items");
        assert_eq!(shed_of(&decision), declined);
        assert!(placed.encoders().is_empty(), "no key stays placed");
    }
}
