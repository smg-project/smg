//! A list's places by id against a binary search of its ids sorted.

use super::*;

/// The next draw of a xorshift stream.
fn next(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

/// The ids in rising order with their places, or none where two rows carry
/// one id.
fn sorted(ids: &[WorkerId]) -> Vec<(WorkerId, u32)> {
    let mut sorted: Vec<(WorkerId, u32)> = ids.iter().copied().zip(0u32..).collect();
    sorted.sort_unstable();
    if sorted
        .windows(2)
        .any(|pair| matches!(pair, [a, b] if a.0 == b.0))
    {
        sorted.clear();
    }
    sorted
}

#[test]
fn a_place_read_by_id_is_the_place_a_search_of_the_sorted_ids_finds() {
    let (mut twice, mut once) = (0, 0);
    for seed in 1..=400u64 {
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let len = next(&mut state) % 48;
        // Half the lists draw ids from a span about their size, so some carry one id twice.
        let span = if seed % 2 == 0 { 2 * len + 1 } else { u64::MAX };
        let ids: Vec<WorkerId> = (0..len)
            .map(|_| WorkerId(next(&mut state) % span))
            .collect();
        let sorted = sorted(&ids);
        let places = Places::of(&ids);
        let drawn = (0..8).map(|_| WorkerId(next(&mut state) % span));
        for id in ids.iter().copied().chain(drawn) {
            let searched = sorted.binary_search_by_key(&id, |&(listed, _)| listed).ok();
            let place = searched
                .and_then(|at| sorted.get(at))
                .map(|&(_, place)| place);
            assert_eq!(places.of_id(id), place, "seed {seed}, {id:?}");
            let first = ids
                .iter()
                .position(|&listed| listed == id)
                .map(|at| at as u32);
            assert_eq!(places.first_of_id(id), first, "seed {seed}, {id:?}");
        }
        assert_eq!(places.is_empty(), sorted.is_empty(), "seed {seed}");
        if sorted.len() < ids.len() {
            assert!(places.by_id().is_none(), "seed {seed}");
        } else {
            let map = places.by_id().expect("unique ids expose map");
            assert_eq!(map.len(), ids.len(), "seed {seed}");
            for (&id, place) in ids.iter().zip(0u32..) {
                assert_eq!(map.get(&id), Some(&place), "seed {seed}, {id:?}");
            }
        }
        #[cfg(feature = "controller")]
        assert_eq!(places.ascending(), &sorted[..], "seed {seed}");
        if sorted.len() < ids.len() {
            twice += 1;
        } else {
            once += 1;
        }
    }
    assert!(
        twice > 50 && once > 50,
        "{twice} lists carry an id twice, {once} none"
    );
}
