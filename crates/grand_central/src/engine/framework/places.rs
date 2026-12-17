//! A host can restrict a request to a named worker or to workers matching a route.
//! The spec weighs health separately. The engine over worker lists uses only binding
//! `labels` to narrow [`Constraints::places`] for the spec. No health bit records this
//! restriction and no profile stage can widen it. Retry history is separate. The filter
//! for tried workers steps aside if it would leave nobody, allowing a retry among them.
//!
//! Places index one list. The host supplies separate constraints for each side of a pair.
//! The engine over worker lists declines a pair request that states its own places.
//! The controller leaves places unset on the pair request itself.
//! A decode outside its side's places cannot partner a prefill.
//!
//! - [`open`] restricts staged passes for single requests, including sessions, assignments,
//!   ranks and each all-vetoed pass, even with a veto lifted.
//!   [`held`] restricts combined row tests.
//! - [`stated`] rules out shortcuts that bypass those restrictions. A plain pick reads
//!   no constraints, so a request stating places cannot be plain.
//! - [`rows`] restricts scans that open no set.
//!
//! Sessions treat a pin outside the places like a filtered pin. A routable pin inside
//! is followed below its in-flight cap. At the cap, placement runs again.
//! With no pin inside, live recovery claims the worker picked among the places.
//! Dispatch to that worker confirms the claim. A single existing pin stays.
//! `original` appends the claim and drops the first pin if there are two.
//! `latest` puts the claim first and drops the second pin if there are two.

use crate::engine::view::{Candidate, Constraints};

/// With stated places, whole-pool filter tests, draws (including engine draws),
/// scorers' engine walks and keyed pin or ring lookups defer to the staged pass,
/// just as a draw does below its floor or when it keeps nobody.
#[inline]
pub(super) const fn stated(cx: &Constraints<'_>) -> bool {
    cx.places.is_some()
}

/// Upper bound on rows [`held`] can keep, zero if no places were stated.
#[inline]
pub(super) fn count(cx: &Constraints<'_>) -> usize {
    cx.places.map_or(0, <[u32]>::len)
}

/// Scan in pool order, using every row if places are absent. Pairing uses this for open
/// decodes, all-vetoed decode classes and prefill sheds. Outside rows must neither trigger
/// a pass to lift a veto nor force a ranked decision to run a full pass on report age.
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

/// Yield valid pool indices in host order, or none if places are absent (unlike [`rows`]).
/// Combined filter tests use these indices on a pair side or when supplied at the
/// opening of a single request's staged pass.
/// If any row survives, the survivors match the staged result. Otherwise the stages decide.
/// A numbered decode stays staged, counting from the opening rows ([`Constraints::target_worker`]).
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

/// Append all indices if places are absent. Like [`held`], skip out-of-range places.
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
