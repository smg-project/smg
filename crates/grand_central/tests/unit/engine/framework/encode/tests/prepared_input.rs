//! A class that takes a prepared input: the load bound an item is placed
//! under and the spread of several items, each held against the gateway's
//! own lines written out apart from the code under test, and the runs of
//! items an answer names for its encoders.

use super::{
    lent_rings::{addressed, encoders_of, encoding_by, reaches, TEXTS},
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
    let [encoder] = encoders_of(bed, engine)[..] else {
        panic!("one encoder for one item");
    };
    encoder
}

/// Every encoder of a case's fleet, by its place.
const ALL: [usize; 4] = [0, 1, 2, 3];

/// The gateway's bounded pick of a key over the encoders `among` names,
/// written out apart from the code under test
/// (`model_gateway/src/policies/consistent_hashing.rs`, `bounded_load_cap`
/// and `find_by_bounded_hash`). The ceiling is 1 while those encoders'
/// counts sum under their number, else five fourths of the sum plus one
/// over that number, rounded up. An encoder's cap is the lesser of the
/// ceiling and its limit. The key takes the first of them under its cap
/// that the ring's walk reaches from the key's place. With none, it takes
/// the first of the least loaded in their order from that place, one
/// under its limit ahead of one at it.
fn classic(counts: [u32; 4], limits: [Option<u32>; 4], among: &[usize], place: u64) -> u32 {
    let n = among.len();
    let total: u64 = among.iter().map(|&at| u64::from(counts[at])).sum();
    let ceiling = if total < n as u64 {
        1
    } else {
        ((total + 1) * 5).div_ceil(n as u64 * 4)
    };
    let cap = |at: usize| limits[at].map_or(ceiling, |limit| ceiling.min(u64::from(limit)));
    let reached = (0..4).map(|step| ORDER[((place % 4) as usize + step) % 4] as usize);
    let mut walk = reached.filter(|at| among.contains(at));
    if let Some(at) = walk.find(|&at| u64::from(counts[at]) < cap(at)) {
        return at as u32;
    }
    let full = |at: usize| limits[at].is_some_and(|limit| counts[at] >= limit);
    let listed = (0..n).map(|step| among[((place % n as u64) as usize + step) % n]);
    let least = listed.min_by_key(|&at| (full(at), counts[at]));
    least.expect("an encoder") as u32
}

/// The gateway's spread of several items, written out apart from the code
/// under test
/// (`model_gateway/src/routers/grpc/common/stages/worker_selection.rs`,
/// `assign_prepared_encode_workers` and `chunk_anchor_indices`). `places`
/// holds each item's place on the ring. The light encoders hold fewer
/// than two requests and fewer than their limit. One light encoder takes
/// the request, and with none one encoder of all does: either way by the
/// first item's bounded pick. Two or more take as many contiguous chunks
/// as the lesser of the items and their number, the longer first. Each
/// chunk goes by its first item's bounded pick over the light encoders no
/// earlier chunk took.
fn classic_spread(counts: [u32; 4], limits: [Option<u32>; 4], places: &[u64]) -> Vec<u32> {
    let is_light =
        |&at: &usize| counts[at] < 2 && limits[at].is_none_or(|limit| counts[at] < limit);
    let mut light: Vec<usize> = ALL.into_iter().filter(is_light).collect();
    match light.len() {
        0 => return vec![classic(counts, limits, &ALL, places[0])],
        1 => return vec![classic(counts, limits, &light, places[0])],
        _ => {}
    }
    let chunks = places.len().min(light.len());
    let (base, rest) = (places.len() / chunks, places.len() % chunks);
    let mut taken = Vec::new();
    for chunk in 0..chunks {
        let first = chunk * base + chunk.min(rest);
        let encoder = classic(counts, limits, &light, places[first]);
        light.retain(|&at| at as u32 != encoder);
        taken.push(encoder);
    }
    taken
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
                classic(counts, limits, &ALL, place),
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

/// Several items of a class that takes a prepared input go where the
/// gateway's spread puts them, under a profile that places a key by its
/// text. The fleets hold each rule of the spread, a request carries two
/// items to five, and its first item stands at every place of the ring.
#[test]
fn several_items_of_a_prepared_input_are_spread_as_the_gateway_spreads_them() {
    let engine = encoding_by("consistent_hashing");
    let ring = reaches(&ORDER);
    let none = [None; 4];
    let fleets = [
        // Every encoder idle: a chunk each, to four chunks.
        ([0, 0, 0, 0], none),
        // Light encoders that hold a request beside idle ones: the ceiling
        // over the ones that remain is 1 while an idle one remains.
        ([1, 0, 1, 0], none),
        // Every light encoder holds a request: the ceiling over them is 2.
        ([1, 1, 1, 1], none),
        // Two light encoders: two chunks, whatever the items.
        ([2, 0, 1, 5], none),
        // An encoder at its own limit is not light.
        ([1, 0, 0, 1], [Some(1), None, None, Some(2)]),
        // One light encoder takes the whole request.
        ([2, 1, 2, 2], none),
        // No light encoder: one encoder of all takes it, under the bound.
        ([2, 2, 3, 2], none),
        ([2, 1, 1, 2], [Some(2), Some(1), Some(1), Some(2)]),
    ];
    let mut spreads = [0; 5];
    for (counts, limits) in fleets {
        for first in 0..TEXTS.len() {
            for items in 2..=5 {
                // Texts three apart: no two items of a request are one.
                let texts = (0..items).map(|item| TEXTS[(first + item * 3) % TEXTS.len()]);
                let texts: Vec<&str> = texts.collect();
                let mut bed = fleet(counts, limits, texts[0]);
                bed.keys = texts.iter().copied().map(Identity::plain).collect();
                let places: Vec<u64> = texts.iter().map(|text| ring.position(text)).collect();
                let spread = classic_spread(counts, limits, &places);
                assert_eq!(
                    encoders_of(&bed, &engine),
                    spread,
                    "{counts:?} under {limits:?}, the items {texts:?}"
                );
                spreads[spread.len()] += 1;
            }
        }
    }
    // The fleets hold something: answers of one encoder, and of two, three
    // and four chunks.
    assert!(
        spreads[1..].iter().all(|&answers| answers > 0),
        "{spreads:?}"
    );
}

/// Each chunk the pass places is keyed by the first item of the run the
/// answer names for its encoder ([`EncodePlaced::runs`]). Seven items
/// over four idle encoders are four runs, the longer first. Each run's
/// encoder is the first one left that the ring's walk reaches from where
/// the run's first item stands.
#[test]
fn a_chunk_is_keyed_by_the_first_item_of_its_run() {
    let engine = encoding_by("consistent_hashing");
    let ring = reaches(&ORDER);
    for first in 0..TEXTS.len() {
        let texts: Vec<&str> = (0..7).map(|item| TEXTS[(first + item) % 8]).collect();
        let mut bed = fleet([0; 4], [None; 4], texts[0]);
        bed.keys = texts.iter().copied().map(Identity::plain).collect();
        let (decision, placed) = bed.decide_with(&engine);
        assert!(matches!(decision, Decision::Pick(_)), "{decision:?}");
        let runs: Vec<_> = placed.runs(texts.len()).collect();
        let cut: Vec<_> = runs.iter().map(|(_, run)| run.clone()).collect();
        assert_eq!(cut, [0..2, 2..4, 4..6, 6..7]);
        let mut left = ALL.to_vec();
        for (encoder, run) in runs {
            let place = ring.position(texts[run.start]);
            let keyed = classic([0; 4], [None; 4], &left, place);
            assert_eq!(encoder.position, keyed, "the run {run:?} of {texts:?}");
            left.retain(|&at| at as u32 != keyed);
        }
    }
}

/// A profile that places a key by no text places each chunk by its plain
/// pick over the light encoders that remain, as the gateway's own lines
/// ask any policy but the ring's. An encoder at its limit is not light,
/// though it holds the fewest requests.
#[test]
fn a_profile_that_places_by_no_text_spreads_over_the_light_encoders_too() {
    let engine = engine();
    let three = |counts, limits| {
        let mut bed = fleet(counts, limits, TEXTS[0]);
        bed.keys = TEXTS[..3]
            .iter()
            .map(|text| Identity::plain(text))
            .collect();
        encoders_of(&bed, &engine)
    };
    let at_its_limit = [None, None, Some(0), None];
    // Two light encoders: the idle one, then the one that remains.
    assert_eq!(three([1, 0, 0, 2], at_its_limit), [1, 0]);
    // One light encoder takes the whole request.
    assert_eq!(three([2, 1, 0, 2], at_its_limit), [1]);
    // No light encoder: the one that holds the fewest takes it, of all.
    assert_eq!(three([3, 2, 4, 5], [None; 4]), [1]);
}

/// A chunk whose key is turned away drops every chunk's encoder: the
/// whole request then goes to one encoder of all the offered, by its
/// first item. Where that item is turned away too, its answer is the
/// request's and nothing stays placed.
#[test]
#[expect(clippy::single_range_in_vec_init, reason = "a list of the one run")]
fn a_chunk_that_is_turned_away_leaves_the_request_to_one_encoder() {
    for mut engine in [engine(), encoding_by("consistent_hashing")] {
        for profile in engine.profiles.iter_mut().map(own) {
            profile.filters.push(Box::new(RefusesTheKey));
        }
        let mut bed = fleet([0; 4], [None; 4], "unread");
        bed.ring = None;
        // The second chunk's key is the one the engine refuses.
        bed.keys = vec![Identity::hashed(11), Identity::hashed(12)];
        let (decision, placed) = bed.decide_with(&engine);
        assert!(matches!(decision, Decision::Pick(_)), "{decision:?}");
        let runs: Vec<_> = placed.runs(2).map(|(_, run)| run).collect();
        assert_eq!(runs, [0..2], "one encoder takes both items");
        // The first item's key is.
        bed.keys.reverse();
        let (decision, placed) = bed.decide_with(&engine);
        assert_eq!(shed_of(&decision).1, "refuses-the-key");
        assert!(placed.encoders().is_empty(), "no key stays placed");
    }
}

/// The runs of items an answer names for its encoders, in its three
/// forms: one encoder an item, the one key's encoder, and chunks. An
/// answer that is no pick names none. A count that is not the request's
/// is cut as that count: an encoder past the last item takes an empty
/// run, and the greatest count overflows nothing.
#[test]
#[expect(clippy::single_range_in_vec_init, reason = "a list of the one run")]
fn an_answer_names_the_run_of_items_each_encoder_takes() {
    let runs_of = |placed: &EncodePlaced, items: usize| -> Vec<Range<usize>> {
        placed.runs(items).map(|(_, run)| run).collect()
    };
    // One encoder an item: three items of a class that pushes.
    let mut bed = Bed::new();
    bed.keys = (0..3).map(|item| Identity::hashed(100 + item)).collect();
    let (decision, placed) = bed.decide();
    assert!(matches!(decision, Decision::Pick(_)), "{decision:?}");
    assert_eq!(runs_of(&placed, 3), [0..1, 1..2, 2..3]);
    // The one key in the items' stead: its encoder takes every item, and
    // none of a request it is asked for with no item.
    bed.one = Some(Identity::hashed(12));
    let (_, placed) = bed.decide();
    assert!(placed.one());
    assert_eq!(runs_of(&placed, 3), [0..3]);
    assert_eq!(runs_of(&placed, 0), [0..0]);
    // Chunks: seven items of a prepared input over three light encoders.
    let mut bed = fleet([0, 0, 2, 0], [None; 4], TEXTS[0]);
    bed.keys = TEXTS[..7]
        .iter()
        .map(|text| Identity::plain(text))
        .collect();
    let (decision, placed) = bed.decide();
    assert!(matches!(decision, Decision::Pick(_)), "{decision:?}");
    assert_eq!(runs_of(&placed, 7), [0..3, 3..5, 5..7]);
    // A count below the encoders named, no item, and the greatest count.
    assert_eq!(runs_of(&placed, 2), [0..1, 1..2, 2..2]);
    assert_eq!(runs_of(&placed, 0), [0..0, 0..0, 0..0]);
    let most = runs_of(&placed, usize::MAX);
    assert_eq!(most.last().map(|run| run.end), Some(usize::MAX));
    // No pick: every encoder is down, and the answer names no run.
    bed.encoders = bed.encoders.into_iter().map(unready).collect();
    let (decision, placed) = bed.decide();
    assert!(decision.pick().is_none(), "a shed, not {decision:?}");
    assert_eq!(placed.runs(7).count(), 0);
}
