//! Independent checks of prepared-input placement against the gateway's load and chunk rules.
//! `counts` measure requests in flight. `limits` cap running requests.

use super::{
    lent_rings::{addressed, encoders_of, encoding_by, reaches, TEXTS},
    *,
};

/// The order the cases' ring reaches four encoders in.
const ORDER: [u32; 4] = [2, 0, 3, 1];

/// One item on a lent ring. `None` means the encoder has no stated limit.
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

fn encoder_of(bed: &Bed, engine: &Engine) -> u32 {
    let [encoder] = encoders_of(bed, engine)[..] else {
        panic!("one encoder for one item");
    };
    encoder
}

const ALL: [usize; 4] = [0, 1, 2, 3];

/// Reference for the gateway's `bounded_load_cap` and `find_by_bounded_hash` on this ring.
/// Walk from the key's position to the first encoder below the ceiling and any limit.
/// If none qualifies, prefer encoders below their limit or without one, then lower load.
/// Break ties in list order starting at `place` modulo the number of candidates.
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

/// Reference for the gateway's `assign_prepared_encode_workers` and `chunk_anchor_indices`.
/// Light encoders hold fewer than two requests and have room under any limit.
/// The first item's bounded pick uses the sole light encoder or, with none, all encoders.
/// With multiple light encoders, split into contiguous chunks, longer ones first. Each chunk's
/// first item makes a bounded pick among light encoders unused by earlier chunks.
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

#[test]
fn one_item_of_a_prepared_input_is_placed_under_the_load_bound() {
    let engine = encoding_by("consistent_hashing");
    let ring = reaches(&ORDER);
    let none = [None; 4];
    let fleets = [
        // A mean below one gives a ceiling of one, even with a busy encoder.
        ([0, 0, 0, 0], none),
        ([0, 0, 1, 0], none),
        // The next two fleets share a ceiling of five. Only the second has an owner at the cap.
        ([4, 3, 3, 3], none),
        ([5, 3, 3, 3], none),
        ([2, 2, 2, 2], [Some(2), None, None, None]),
        ([2, 1, 1, 2], [Some(2), Some(1), Some(1), Some(2)]),
        // With none under cap, the unlimited encoder wins despite having the highest load.
        ([9, 1, 1, 1], [None, Some(1), Some(1), Some(1)]),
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

/// Push keeps the ring owner even when it exceeds its running request limit.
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

/// As in the gateway, a policy without a load bound uses its plain pick, even at the limit.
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

/// With no lent ring and no encoder under cap, fallback order starts at the key's fingerprint.
#[test]
fn a_key_with_no_place_on_a_lent_ring_is_held_to_the_bound_too() {
    let engine = encoding_by("consistent_hashing");
    for key in 0..8 {
        // One encoder idle under a ceiling of 1: every key takes it.
        let mut bed = fleet([1, 1, 0, 1], [None; 4], "unread");
        bed.ring = None;
        bed.keys = vec![Identity::hashed(key)];
        assert_eq!(encoder_of(&bed, &engine), 2, "the key {key}");
        let mut bed = fleet([1, 1, 1, 1], [Some(1); 4], "unread");
        bed.ring = None;
        bed.keys = vec![Identity::hashed(key)];
        assert_eq!(encoder_of(&bed, &engine), (key % 4) as u32, "the key {key}");
    }
}

#[test]
fn several_items_of_a_prepared_input_are_spread_as_the_gateway_spreads_them() {
    let engine = encoding_by("consistent_hashing");
    let ring = reaches(&ORDER);
    let none = [None; 4];
    let fleets = [
        ([0, 0, 0, 0], none),
        // The ceiling stays at one while any remaining light encoder is idle.
        ([1, 0, 1, 0], none),
        ([1, 1, 1, 1], none),
        ([2, 0, 1, 5], none),
        ([1, 0, 0, 1], [Some(1), None, None, Some(2)]),
        ([2, 1, 2, 2], none),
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
    assert!(
        spreads[1..].iter().all(|&answers| answers > 0),
        "{spreads:?}"
    );
}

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

/// Plain picks spread chunks over unused light encoders. Even an idle encoder may be at its limit.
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
    assert_eq!(three([1, 0, 0, 2], at_its_limit), [1, 0]);
    assert_eq!(three([2, 1, 0, 2], at_its_limit), [1]);
    assert_eq!(three([3, 2, 4, 5], [None; 4]), [1]);
}

/// If a chunk key is refused, drop all chunks and retry the first item over all offered encoders.
#[test]
#[expect(clippy::single_range_in_vec_init, reason = "a list of the one run")]
fn a_chunk_that_is_turned_away_leaves_the_request_to_one_encoder() {
    for mut engine in [engine(), encoding_by("consistent_hashing")] {
        for profile in engine.profiles.iter_mut().map(own) {
            profile.filters.push(Box::new(RefusesTheKey));
        }
        refold(&mut engine);
        let mut bed = fleet([0; 4], [None; 4], "unread");
        bed.ring = None;
        bed.keys = vec![Identity::hashed(11), Identity::hashed(12)];
        let (decision, placed) = bed.decide_with(&engine);
        assert!(matches!(decision, Decision::Pick(_)), "{decision:?}");
        let runs: Vec<_> = placed.runs(2).map(|(_, run)| run).collect();
        assert_eq!(runs, [0..2], "one encoder takes both items");
        // If the first key is also refused on retry, the whole request gets that refusal.
        bed.keys.reverse();
        let (decision, placed) = bed.decide_with(&engine);
        assert_eq!(shed_of(&decision).1, "refuses-the-key");
        assert!(placed.encoders().is_empty(), "no key stays placed");
    }
}

/// `runs` uses the supplied item count, leaving empty runs for any excess encoders.
#[test]
#[expect(clippy::single_range_in_vec_init, reason = "a list of the one run")]
fn an_answer_names_the_run_of_items_each_encoder_takes() {
    let runs_of = |placed: &EncodePlaced, items: usize| -> Vec<Range<usize>> {
        placed.runs(items).map(|(_, run)| run).collect()
    };
    let mut bed = Bed::new();
    bed.keys = (0..3).map(|item| Identity::hashed(100 + item)).collect();
    let (decision, placed) = bed.decide();
    assert!(matches!(decision, Decision::Pick(_)), "{decision:?}");
    assert_eq!(runs_of(&placed, 3), [0..1, 1..2, 2..3]);
    bed.one = Some(Identity::hashed(12));
    let (_, placed) = bed.decide();
    assert!(placed.one());
    assert_eq!(runs_of(&placed, 3), [0..3]);
    assert_eq!(runs_of(&placed, 0), [0..0]);
    let mut bed = fleet([0, 0, 2, 0], [None; 4], TEXTS[0]);
    bed.keys = TEXTS[..7]
        .iter()
        .map(|text| Identity::plain(text))
        .collect();
    let (decision, placed) = bed.decide();
    assert!(matches!(decision, Decision::Pick(_)), "{decision:?}");
    assert_eq!(runs_of(&placed, 7), [0..3, 3..5, 5..7]);
    assert_eq!(runs_of(&placed, 2), [0..1, 1..2, 2..2]);
    assert_eq!(runs_of(&placed, 0), [0..0, 0..0, 0..0]);
    let most = runs_of(&placed, usize::MAX);
    assert_eq!(most.last().map(|run| run.end), Some(usize::MAX));
    bed.encoders = bed.encoders.into_iter().map(unready).collect();
    let (decision, placed) = bed.decide();
    assert!(decision.pick().is_none(), "a shed, not {decision:?}");
    assert_eq!(placed.runs(7).count(), 0);
}
