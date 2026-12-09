//! A request held to places of its pool.
//!
//! A request's host can hold it to a part of its pool: the one worker a
//! request names, the workers that meet its route's rule. The engine over
//! worker lists holds a request so itself, to the workers that carry the
//! labels its binding lists (`match.labels`). A retry's
//! history is not stated so: it is the workers the request tried. The
//! places are the request's own fact
//! ([`Constraints::places`]) and no veto of a worker. A document chooses
//! how a worker's health is weighed. Of the workers a request can be sent
//! to it chooses by its binding's labels alone, which the engine states
//! as places: no stage of a profile widens them. So the rule is the
//! engine's own, whatever a profile lists, and no health bit of a record
//! says a narrowing.
//!
//! Every way a decision opens a set or reads a row holds the rule, in one
//! of three forms:
//!
//! - **The filter half opens with the places** ([`open`]). Every staged
//!   pass of a single request goes through it: the whole pass's stages,
//!   the sessions rule and the placing assignment, the walk under a lifted
//!   veto, each pass of the all-vetoed rule and the ranks. So the rule for
//!   a pool whose every worker is vetoed steers among the places. The pass
//!   that asks a profile's filters as one test of a row opens with them
//!   too ([`held`]): over a pair's side, and at the opening of a single
//!   request's stages where a whole pass handed them that test. It reads
//!   the rows at the places and no other, and where it keeps one they are
//!   the rows the stages leave. Where it keeps none, the stages decide. A
//!   side that names its decode by number stays the staged pass's, which
//!   counts the number among the rows it opens with.
//! - **What opens a set of its own, or reads a row by its place, steps
//!   aside** ([`stated`]): the pass that asks a profile's filters as one
//!   test of a row over a whole pool, the draw, the
//!   draw over a pool's engines, a scorer's own walk over them, and the
//!   keyed decision, which reads a key's pin and the workers of a ring's
//!   walk by their places. Each says nothing of such a request, the first
//!   ahead of its rows and the others inside themselves, and the staged
//!   pass decides, as it does under the draw's floor and behind a draw
//!   that keeps nobody.
//! - **A look at a list's rows that opens no set reads the places' rows**
//!   ([`rows`]): a pair's list of open decodes, the decodes whose classes
//!   its all-vetoed rule opens, and what its prefill side's shed says of
//!   the prefills. So do the two looks ahead of a pass: whether a row
//!   carries a veto the all-vetoed rule lifts, and whether every report
//!   is current under an age limit, where a decision is taken by rank. A
//!   row at no place opens no pass of that rule and sends no request to
//!   the whole pass.
//!
//! **A pin outside the places.** A sessions rule reads a pin whose worker
//! is outside the places as it reads a pin whose worker a filter refuses.
//! A pin inside the places is followed, as over the whole list: one at
//! its rule's cap is placed again. Where no pin is inside them, the
//! rule's recovery places the key among the places and claims the worker
//! picked, and a dispatch to that worker confirms the claim. A key's one
//! pin stands in the table, the claim behind it under `original` and
//! ahead of it under `latest`. Of two pins one leaves for the claim: the
//! first under `original`, the second under `latest`.
//!
//! Not held to the places: the pick of a plain request, which reads no
//! constraint. So a request that states places is not plain.
//!
//! The places are those of the one list a set is opened over. A pair's
//! host states each side's places beside its two lists, and the pair's
//! entry is handed one set of constraints a side: each side opens with its
//! own, and a decode outside its side's places partners no prefill. One
//! set of places cannot hold a pair's two lists: a pair's request that
//! states places of its own is declined by the engine over worker lists,
//! and the served controller states none.
//!
//! **Places a request already tried.** A request held to places whose
//! every worker it tried is handed one of them again, as over a list of
//! those workers alone: the filter of tried workers is soft and steps
//! aside where it would leave nobody.

use crate::engine::view::{Candidate, Constraints};

/// Whether the request's host holds it to places of its pool: the one test
/// of a pass that opens a set of its own or reads a row by its place, which
/// then steps aside.
#[inline]
pub(super) const fn stated(cx: &Constraints<'_>) -> bool {
    cx.places.is_some()
}

/// How many places the request's host states: the most rows a pass over
/// the rows at them ([`held`]) can keep. None where it states no places.
#[inline]
pub(super) fn count(cx: &Constraints<'_>) -> usize {
    cx.places.map_or(0, <[u32]>::len)
}

/// The rows the request may take, in the pool's order: every row, or the
/// rows at the places it is held to. The form of a look at a list's rows
/// that opens no set: a pair's list of open decodes, the decodes whose
/// classes its all-vetoed rule opens, what its prefill side's shed says
/// of the prefills, and the two looks ahead of a pass, of the all-vetoed
/// rule's vetoes and of the reports' age.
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

/// The rows of `candidates` at the places the request is held to, each
/// with its place in the list: what the one test of a row is asked about
/// for a single request held to places, and over a pair's side held to
/// them. They come as a set opens with them
/// ([`open`]): in the order their host states them, ascending, each once,
/// and a place past the list's end names no row. No row where the
/// request states no places.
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

/// Opens a decision's set over a pool of `rows` rows, into `kept`: every
/// row, or the places the request is held to and no other row.
#[inline]
pub(super) fn open(kept: &mut Vec<u32>, rows: usize, cx: &Constraints<'_>) {
    match cx.places {
        None => kept.extend(0..rows as u32),
        Some(places) => among(kept, rows, places),
    }
}

/// The places below the pool's end, into `kept`, in the order its host
/// states them: ascending, each once ([`Constraints::places`]). Out of
/// line: a set opened over every row keeps the code it had.
#[cold]
#[inline(never)]
fn among(kept: &mut Vec<u32>, rows: usize, places: &[u32]) {
    debug_assert_ascending(places);
    kept.extend(places.iter().copied().filter(|&at| (at as usize) < rows));
}

/// A debug build refuses places that do not ascend, each once, as their
/// host states them ([`Constraints::places`]): wherever a pass reads them
/// by one walk beside a list that ascends, another order reads as a
/// shorter list and says nothing.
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
