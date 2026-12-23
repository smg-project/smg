use crate::engine::view::{Candidate, Constraints};

/// With stated places, whole-pool filter tests, draws other than a picker's `draws_places` draw,
/// scorers' engine walks and keyed pin or ring lookups defer to the staged pass.
#[inline]
pub(super) const fn stated(cx: &Constraints<'_>) -> bool {
    cx.places.is_some()
}

#[inline]
pub(super) fn contains(cx: &Constraints<'_>, place: u32) -> bool {
    cx.places
        .is_none_or(|places| places.binary_search(&place).is_ok())
}

#[inline]
pub(super) fn count(cx: &Constraints<'_>) -> usize {
    cx.places.map_or(0, <[u32]>::len)
}

pub(super) fn rows<'a>(
    candidates: &'a [Candidate],
    cx: &Constraints<'a>,
) -> impl Iterator<Item = &'a Candidate> {
    let (every, held): (&[Candidate], &[u32]) = match cx.places {
        None => (candidates, &[]),
        Some(places) => (&[], places),
    };
    every.iter().chain(
        held.iter()
            .filter_map(move |&at| candidates.get(at as usize)),
    )
}

#[inline]
pub(super) fn held<'a>(
    candidates: &'a [Candidate],
    cx: &Constraints<'a>,
) -> impl Iterator<Item = (u32, &'a Candidate)> {
    let places = cx.places.unwrap_or_default();
    debug_assert_ascending(places);
    places
        .iter()
        .filter_map(move |&at| Some((at, candidates.get(at as usize)?)))
}

#[inline]
pub(super) fn open(kept: &mut Vec<u32>, rows: usize, cx: &Constraints<'_>) {
    match cx.places {
        None => kept.extend(0..rows as u32),
        Some(places) => among(kept, rows, places),
    }
}

#[cold]
#[inline(never)]
fn among(kept: &mut Vec<u32>, rows: usize, places: &[u32]) {
    debug_assert_ascending(places);
    kept.extend(places.iter().copied().filter(|&at| (at as usize) < rows));
}

/// Hosts must supply strictly ascending places ([`Constraints::places`]). A lockstep walk
/// with another sorted list can silently miss rows otherwise.
#[inline]
pub(super) fn debug_assert_ascending(places: &[u32]) {
    debug_assert!(
        places.windows(2).all(|pair| pair[0] < pair[1]),
        "the places are ascending, each once"
    );
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/framework/places/tests/mod.rs"]
mod tests;
