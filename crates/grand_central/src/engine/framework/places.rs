use crate::engine::view::{Candidate, Constraints, HardExclusions};

/// With stated places or hard exclusions, whole-pool filter tests, draws, scorers' engine walks
/// and keyed pin or ring lookups defer to the staged pass.
#[inline]
pub(super) const fn stated(cx: &Constraints<'_>) -> bool {
    cx.is_restricted()
}

#[inline]
pub(super) fn count(cx: &Constraints<'_>) -> usize {
    cx.places.map_or(0, <[u32]>::len)
}

pub(super) fn rows<'a>(
    candidates: &'a [Candidate],
    cx: &Constraints<'a>,
) -> impl Iterator<Item = &'a Candidate> {
    let excluded = cx.hard_excluded.copied();
    debug_assert_exclusions(excluded);
    let (every, held): (&[Candidate], &[u32]) = match cx.places {
        None => (candidates, &[]),
        Some(places) => (&[], places),
    };
    every
        .iter()
        .enumerate()
        .map(|(at, c)| (at as u32, c))
        .chain(
            held.iter()
                .filter_map(move |&at| Some((at, candidates.get(at as usize)?))),
        )
        .filter_map(move |(at, c)| {
            excluded
                .is_none_or(|ex| ex.admits(at, c.engine))
                .then_some(c)
        })
}

#[inline]
pub(super) fn held<'a>(
    candidates: &'a [Candidate],
    cx: &Constraints<'a>,
) -> impl Iterator<Item = (u32, &'a Candidate)> {
    let excluded = cx.hard_excluded.copied();
    debug_assert_exclusions(excluded);
    let (all_end, places): (u32, &[u32]) = match cx.places {
        None if excluded.is_some() => (candidates.len() as u32, &[]),
        None => (0, &[]),
        Some(places) => {
            debug_assert_ascending(places);
            (0, places)
        }
    };
    (0..all_end)
        .chain(places.iter().copied())
        .filter_map(move |at| {
            let c = candidates.get(at as usize)?;
            excluded
                .is_none_or(|ex| ex.admits(at, c.engine))
                .then_some((at, c))
        })
}

#[inline]
pub(super) fn open(kept: &mut Vec<u32>, candidates: &[Candidate], cx: &Constraints<'_>) {
    match (cx.places, cx.hard_excluded) {
        (None, None) => kept.extend(0..candidates.len() as u32),
        (None, Some(excluded)) => open_unexcluded(kept, candidates, *excluded),
        (Some(places), excluded) => among(kept, candidates, places, excluded.copied()),
    }
}

#[cold]
#[inline(never)]
fn open_unexcluded(kept: &mut Vec<u32>, candidates: &[Candidate], excluded: HardExclusions<'_>) {
    debug_assert_exclusions(Some(excluded));
    kept.extend(
        (0_u32..)
            .zip(candidates)
            .filter_map(|(at, c)| excluded.admits(at, c.engine).then_some(at)),
    );
}

#[cold]
#[inline(never)]
fn among(
    kept: &mut Vec<u32>,
    candidates: &[Candidate],
    places: &[u32],
    excluded: Option<HardExclusions<'_>>,
) {
    debug_assert_ascending(places);
    debug_assert_exclusions(excluded);
    kept.extend(places.iter().copied().filter(|&at| {
        candidates
            .get(at as usize)
            .is_some_and(|c| excluded.is_none_or(|ex| ex.admits(at, c.engine)))
    }));
}

#[inline]
fn debug_assert_exclusions(excluded: Option<HardExclusions<'_>>) {
    if let Some(ex) = excluded {
        debug_assert_ascending(ex.places);
        debug_assert_ascending(ex.engines);
    }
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
