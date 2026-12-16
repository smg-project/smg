//! One placing call lends [`Call`] to each request it makes. An ask is one decision
//! and a walk of its targets. Later asks stay within the route's rule when one
//! applies. The `not-tried` filter skips missed workers while another remains.
//!
//! [`ASKED_AGAIN`] prevents a second admission charge ([`super::made::first_ask`]).
//! Set it for later asks and after a charged pick that found nobody or could not
//! be noted. The next decision cannot use a short first ask.
//!
//! For a pair with a named target, a final `NoWorkers` sheds on [`Call::unsent`].
//! An encode request can instead fail on an encoder alone ([`Call::past_encoder`]).
//! Match the gateway's `pair_pass` order. If the named prefill fails the hash policy's
//! health and eligibility recheck in `target_among`, the prefill misses before any decode
//! pick. After a prefill pick, a recheck finding no open partner or a target number
//! reaching none of them is a decode miss.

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

/// Normal ask limit. See [`Call::again`] for the short first ask exception.
pub(super) const ASKS: usize = 3;

/// Above every ask count. Overwriting [`Call::spent`] clears this bit unless
/// explicitly preserved, so preset counts only before the first ask.
pub(super) const ASKED_AGAIN: usize = 1 << (usize::BITS - 1);

/// Pair holds set before the first ask, including the pair of an encode request.
/// The engine books a named decode with its prefill, even when only the decode is named.
/// This overrides `AfterPrefill` because a separate decision would lose the target number.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum Named {
    /// No pair hold here. This includes single requests and a decode named alone
    /// ([`Call::named_decode`]).
    #[default]
    Neither,
    /// Retry with the same prefill and pick the decode each time. If the rule takes
    /// nobody from a list, the shed names that side, checking the named prefill first.
    Prefill,
    /// Neither worker may move. A failed send to either ends the asks. An encoder
    /// failure alone still allows a retry with the same pair.
    Both,
    /// A profile that may decide a side holds an unnamed pair to the workers the rule
    /// took from both lists before the first ask. A shed or wait ends the call.
    ByRule,
}

/// Pair holds travel with both lists. A call can borrow single-request places for
/// the list's lifetime `'l`. A rule normally sets [`Self::admitted`] after the first
/// decision with no sendable target. Holds before the first ask include these cases.
/// - A target that reaches a worker fixes one place. Do not rerun the rule on the list.
/// - For turn-taking pickers or row-ordering scorers, keep the rule's places
///   when the rule accepts some workers and refuses others.
/// - Without a rule, the crate's rotation can hold a first attempt to places
///   meeting a hard demand when a worker fails it (`held_to_demand`).
#[derive(Default)]
pub(super) struct Call<'l> {
    /// Distinct missed IDs from the list records, recording each side of a pair
    /// separately for [`crate::engine::view::Constraints::excluded`].
    pub(super) missed: Vec<WorkerId>,
    /// Hash at most once per call. The first build keeps only the block count if
    /// it defers hashes to the lookup ([`Self::whole`]) or no stage reads them.
    pub(super) hashes: OnceCell<PromptHashes>,
    /// Last failed pair walk. Decode if any target lost only its decode, else prefill.
    /// Unset before such a walk, for singles and for encode requests with items.
    pub(super) unsent: Option<PairSide>,
    /// Deferred hashes at the first lookup that needs them. [`super::made::Made::hashed_whole`]
    /// returns `None` if the spec reads no blocks.
    pub(super) whole: OnceCell<Option<PromptHashes>>,
    /// Failed asks plus [`ASKED_AGAIN`]. A named target can spend asks before its first
    /// decision. A `Cell` lets the pass mark a charge through the request's shared borrow.
    pub(super) spent: Cell<usize>,
    /// [`super::made::Made::names_first_target_alone`] permits a short first ask.
    /// [`Self::again`] checks how many targets it actually missed.
    pub(super) alone: Cell<bool>,
    /// Restrict later asks to these unique ascending places. For a hard demand met by
    /// one kind, [`HeldPlaces`] can borrow its slice without allocation, copies or writes.
    pub(super) admitted: Option<HeldPlaces<'l>>,
    /// Only the crate's own rotation can use [`super::made::Made::held`] for an otherwise
    /// plain first ask. Host rotations and row-ordering scorers need whole decisions.
    pub(super) held_by_rotation: bool,
    /// When a single request names a worker but none can be sent to, omit routing and
    /// client keys. The named worker takes priority, so no routing key overrides a veto.
    pub(super) unkeyed: bool,
    /// Set once before the first ask. See [`Named`] for the retry rules.
    pub(super) named: Named,
    /// The last ask could send to both sides but failed on an item's encoder alone.
    /// The number names no encoder, so an encoder failure is no miss of the pair.
    pub(super) past_encoder: bool,
    /// Only for a decode named alone. On each ask, count among the chosen prefill's
    /// partners. Nonnumeric text reaches no decode. All other calls leave this unset.
    pub(super) named_decode: Option<u32>,
    pub(super) began: Option<Instant>,
}

impl Call<'_> {
    /// Start the budget before checking the route's rule on one list or both sides of
    /// a pair, and before finding a ruled request's binding by facts when its model
    /// alone gives none. Repeated calls keep the first start time.
    pub(super) fn begin(&mut self, request: &PlaceRequest<'_>) {
        if request.budget_micros != 0 && self.began.is_none() {
            self.began = Some(Instant::now());
        }
    }

    /// The first decision gets the full budget in microseconds unless timing started
    /// earlier, as in [`Self::begin`]. Later decisions get the remainder. A zero request
    /// budget means no limit and requires no budget clock read.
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
    /// Zero if no estimate recorded a count.
    #[cold]
    #[inline(never)]
    pub(super) fn held_taken(&self) -> u16 {
        let taken = self.hashes.get().and_then(PromptHashes::held_blocks);
        taken.unwrap_or(0)
    }

    /// If no target was sendable, return the next ask's answer or [`Unplaced::NoWorkers`]
    /// if no asks remain. A first ask marked [`Self::alone`] leaves all three asks
    /// available if it missed fewer than four workers, preserving their full reach.
    ///
    /// A ring may name just its first target, or a rank may leave one to three rows
    /// in front, for at most fifteen workers across four asks. A fallback to the whole
    /// decision or a rank leaving four rows or none counts if four workers were named.
    /// Even a whole decision naming all available workers gets the extra ask if marked
    /// and short, though no other worker remains to name.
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
