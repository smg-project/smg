use std::{ops::Range, slice};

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

enum Rows<'a> {
    Every(slice::Iter<'a, Candidate>),
    Held {
        places: slice::Iter<'a, u32>,
        candidates: &'a [Candidate],
    },
    Filtered {
        all: Range<u32>,
        places: slice::Iter<'a, u32>,
        candidates: &'a [Candidate],
        excluded: &'a HardExclusions<'a>,
    },
}

impl<'a> Iterator for Rows<'a> {
    type Item = &'a Candidate;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Every(iter) => iter.next(),
            Self::Held { places, candidates } => places.find_map(|&at| candidates.get(at as usize)),
            Self::Filtered {
                all,
                places,
                candidates,
                excluded,
            } => {
                while let Some(at) = all.next().or_else(|| places.next().copied()) {
                    if let Some(c) = candidates.get(at as usize) {
                        if excluded.admits(at, c.engine) {
                            return Some(c);
                        }
                    }
                }
                None
            }
        }
    }

    #[inline]
    fn fold<B, F>(self, init: B, f: F) -> B
    where
        F: FnMut(B, Self::Item) -> B,
    {
        match self {
            Self::Every(iter) => iter.fold(init, f),
            Self::Held { places, candidates } => places
                .filter_map(|&at| candidates.get(at as usize))
                .fold(init, f),
            Self::Filtered {
                all,
                places,
                candidates,
                excluded,
            } => all
                .chain(places.copied())
                .filter_map(|at| {
                    let c = candidates.get(at as usize)?;
                    excluded.admits(at, c.engine).then_some(c)
                })
                .fold(init, f),
        }
    }
}

#[inline]
pub(super) fn rows<'a>(
    candidates: &'a [Candidate],
    cx: &Constraints<'a>,
) -> impl Iterator<Item = &'a Candidate> {
    match (cx.places, cx.hard_excluded) {
        (None, None) => Rows::Every(candidates.iter()),
        (Some(places), None) => Rows::Held {
            places: places.iter(),
            candidates,
        },
        (places, Some(excluded)) => {
            debug_assert_exclusions(Some(*excluded));
            let (all, places): (Range<u32>, &[u32]) = match places {
                None => (0..candidates.len() as u32, &[]),
                Some(places) => (0..0, places),
            };
            Rows::Filtered {
                all,
                places: places.iter(),
                candidates,
                excluded,
            }
        }
    }
}

#[inline]
pub(super) fn held<'a>(
    candidates: &'a [Candidate],
    cx: &Constraints<'a>,
) -> impl Iterator<Item = (u32, &'a Candidate)> {
    debug_assert!(
        !cx.has_hard_exclusions(),
        "hard exclusions defer held folds to the staged pass"
    );
    let places = cx.places.unwrap_or_default();
    debug_assert_ascending(places);
    places
        .iter()
        .filter_map(move |&at| Some((at, candidates.get(at as usize)?)))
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
