//! [`Call`] is one placing call's state. An ask is one decision and a walk of its targets;
//! later asks stay within the route's rule when one applies, and the `not-tried` filter skips
//! missed workers while another remains.
//!
//! [`ASKED_AGAIN`] prevents a second admission charge ([`super::made::first_ask`]). It is set
//! for later asks and after a charged pick that found nobody or could not be noted, so the
//! next decision uses no short first ask.
//!
//! A pair with a named target sheds on [`Call::unsent`] at a final `NoWorkers`; an encode
//! request can instead fail on an encoder alone ([`Call::past_encoder`]). The order matches the
//! gateway's `pair_pass`: a named prefill failing the hash policy's health and eligibility
//! recheck in `target_among` misses before any decode pick; after a prefill pick, a recheck
//! finding no open partner, or a target number reaching none of them, is a decode miss.

use std::{
    cell::{Cell, OnceCell},
    time::Instant,
};

use super::{request::PlaceRequest, unplaced::Unplaced};
use crate::{
    engine::{
        decision::{PairSide, ShedReason, BUDGET, MAX_TARGETS},
        prompt_hashes::PromptHashes,
        records::HeldPlaces,
        view::WorkerId,
    },
    tracking::Placement,
};

/// Normal ask limit; [`Call::again`] adds one for a short first ask.
pub(super) const ASKS: usize = 3;

/// Above every ask count. Overwriting [`Call::spent`] clears this bit unless preserved, so
/// preset counts only before the first ask.
pub(super) const ASKED_AGAIN: usize = 1 << (usize::BITS - 1);

/// Pair holds set before the first ask, including the pair of an encode request.
/// The engine books a named decode with its prefill, even when only the decode is named.
/// This overrides `AfterPrefill` because a separate decision would lose the target number.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum Named {
    /// No pair hold, including single requests and a decode named alone
    /// ([`Call::named_decode`]).
    #[default]
    Neither,
    /// Retry with the same prefill, picking the decode each time. If the rule takes nobody
    /// from a list, the shed names that side, checking the named prefill first.
    Prefill,
    /// Neither worker may move. A failed send to either ends the asks; an encoder failure
    /// alone still allows a retry with the same pair.
    Both,
    /// A profile that may decide a side holds an unnamed pair to the workers the rule took
    /// from both lists before the first ask. A shed or wait ends the call.
    ByRule,
}

/// One placing call's state. Pair holds travel with both lists; the call can borrow
/// single-request places for the list's lifetime `'l`. A rule normally sets [`Self::admitted`]
/// after the first decision with no sendable target. Holds before the first ask include:
/// - a target that reaches a worker fixes one place: the rule is not rerun on the list;
/// - for turn-taking pickers or row-ordering scorers, the rule's places are kept when it
///   accepts some workers and refuses others;
/// - without a rule, the crate's rotation can hold a first attempt to places meeting a hard
///   demand when a worker fails it (`held_to_demand`).
#[derive(Default)]
pub(super) struct Call<'l> {
    /// Distinct missed IDs from the list records, each side of a pair separately, for
    /// [`crate::engine::view::Constraints::excluded`].
    pub(super) missed: Vec<WorkerId>,
    /// Hashed at most once per call; the first build keeps only the block count if it defers
    /// hashes to the lookup ([`Self::whole`]) or no stage reads them.
    pub(super) hashes: OnceCell<PromptHashes>,
    /// Last failed pair walk: decode if any target lost only its decode, else prefill. Unset
    /// before such a walk, for singles and for encode requests with items.
    pub(super) unsent: Option<PairSide>,
    /// Deferred hashes, built at the first lookup that needs them; `None` if the spec reads no
    /// blocks ([`super::made::Made::hashed_whole`]).
    pub(super) whole: OnceCell<Option<PromptHashes>>,
    /// Failed asks plus [`ASKED_AGAIN`]; a named target can spend asks before its first
    /// decision. A `Cell`, so the pass marks a charge through the request's shared borrow.
    pub(super) spent: Cell<usize>,
    /// [`super::made::Made::names_first_target_alone`] permits a short first ask.
    /// [`Self::again`] checks how many targets it actually missed.
    pub(super) alone: Cell<bool>,
    /// Restrict later asks to these unique ascending places. For a hard demand met by one
    /// kind, [`HeldPlaces`] can borrow its slice without allocation, copies or writes.
    pub(super) admitted: Option<HeldPlaces<'l>>,
    /// Only the crate's own rotation can use [`super::made::Made::held`] for an otherwise
    /// plain first ask; host rotations and row-ordering scorers need whole decisions.
    pub(super) held_by_rotation: bool,
    /// When a single request names a worker but none can be sent to, omit routing and
    /// client keys: the named worker has priority, so no routing key overrides a veto.
    pub(super) unkeyed: bool,
    /// Set once before the first ask; [`Named`] gives the retry rules.
    pub(super) named: Named,
    /// The last ask could send to both sides but failed on an item's encoder alone.
    /// The number names no encoder, so an encoder failure is no miss of the pair.
    pub(super) past_encoder: bool,
    /// Only for a decode named alone: on each ask, the count among the chosen prefill's
    /// partners. Nonnumeric text reaches no decode.
    pub(super) named_decode: Option<u32>,
    pub(super) began: Option<Instant>,
}

impl Call<'_> {
    /// Start the budget before checking the route's rule on a list or both sides of a pair, and
    /// before finding a ruled request's binding by facts when its model alone gives none.
    /// Repeated calls keep the first start time.
    pub(super) fn begin(&mut self, request: &PlaceRequest<'_>) {
        if request.budget_micros != 0 && self.began.is_none() {
            self.began = Some(Instant::now());
        }
    }

    /// The first decision gets the full budget in microseconds unless timing started earlier
    /// ([`Self::begin`]); later ones get the remainder. A zero request budget means no limit
    /// and reads no clock.
    ///
    /// # Errors
    ///
    /// An exhausted budget sheds with [`ShedReason::Deadline`] under `budget`.
    /// Make no further decision.
    pub(super) fn left(&mut self, request: &PlaceRequest<'_>) -> Result<u32, Unplaced> {
        let budget = request.budget_micros;
        if budget == 0 {
            return Ok(0);
        }
        let Some(began) = self.began else {
            self.began = Some(Instant::now());
            return Ok(budget);
        };
        let spent = u32::try_from(began.elapsed().as_micros()).unwrap_or(u32::MAX);
        match budget.saturating_sub(spent) {
            0 => Err(Unplaced::Shed {
                reason: ShedReason::Deadline,
                emptied_by: BUDGET,
                retry_after_secs: 1,
                side: None,
            }),
            left => Ok(left),
        }
    }

    /// Leading blocks held for the uncached-token estimate on a pair or encode lease.
    #[cold]
    #[inline(never)]
    pub(super) fn held_taken(&self) -> u16 {
        let hashes = self.hashes.get();
        let blocks = hashes.and_then(|made| Some(made.held_tokens()? / made.block_size().max(1)));
        blocks.map_or(0, |blocks| u16::try_from(blocks).unwrap_or(u16::MAX))
    }

    /// If no target was sendable, return the next ask's answer, or [`Unplaced::NoWorkers`] if
    /// no asks remain. A first ask marked [`Self::alone`] that missed fewer than four workers
    /// leaves all three asks: a ring may name just its first target, or a rank leave one to
    /// three rows in front, for at most fifteen workers across four asks. A fallback to the
    /// whole decision, or a rank leaving four rows or none, counts if four were named; a
    /// marked, short whole decision naming all available workers still gets the extra ask.
    #[cold]
    pub(super) fn again<'a>(
        &mut self,
        ask: impl FnOnce(&mut Self) -> Result<Placement<'a>, Unplaced>,
    ) -> Result<Placement<'a>, Unplaced> {
        // At the first miss, `missed` contains exactly the workers that ask named.
        if self.spent.get() == 0 && self.missed.len() >= MAX_TARGETS {
            self.alone.set(false);
        }
        let spent = self.spent.get() + 1;
        self.spent.set(spent);
        if (spent & !ASKED_AGAIN) < ASKS + usize::from(self.alone.get()) {
            self.spent.set(spent | ASKED_AGAIN);
            ask(self)
        } else {
            Err(Unplaced::NoWorkers)
        }
    }
}
