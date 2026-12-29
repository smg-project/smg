//! [`ASKED_AGAIN`] prevents a second admission charge; it is also set after a charged pick that
//! found nobody or could not be noted.

use std::{
    cell::{Cell, OnceCell},
    time::Instant,
};

use super::{request::PlaceRequest, unplaced::Unplaced};
use crate::{
    engine::{
        decision::{PairSide, ShedReason, BUDGET, MAX_TARGETS},
        framework::ShedOver,
        prompt_hashes::PromptHashes,
        records::HeldPlaces,
        view::WorkerId,
    },
    tracking::Placement,
};

pub(super) const ASKS: usize = 3;

/// Above every ask count. Overwriting [`Call::spent`] clears this bit unless preserved, so
/// preset counts only before the first ask.
pub(super) const ASKED_AGAIN: usize = 1 << (usize::BITS - 1);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum Named {
    #[default]
    Neither,
    Prefill,
    Both,
    ByRule,
}

#[derive(Default)]
pub(super) struct Call<'l> {
    pub(super) missed: Vec<WorkerId>,
    pub(super) hashes: OnceCell<PromptHashes>,
    pub(super) unsent: Option<PairSide>,
    pub(super) whole: OnceCell<Option<PromptHashes>>,
    pub(super) spent: Cell<usize>,
    pub(super) alone: Cell<bool>,
    pub(super) shed_over: Cell<Option<ShedOver>>,
    pub(super) admitted: Option<HeldPlaces<'l>>,
    pub(super) held_by_rotation: bool,
    pub(super) unkeyed: bool,
    pub(super) named: Named,
    pub(super) past_encoder: bool,
    pub(super) named_decode: NamedDecode,
    pub(super) began: Option<Instant>,
}

impl Call<'_> {
    pub(super) fn begin(&mut self, request: &PlaceRequest<'_>) {
        if request.budget_micros != 0 && self.began.is_none() {
            self.began = Some(Instant::now());
        }
    }

    /// A zero request budget means no limit and reads no clock; after an exhausted budget, make no
    /// further decision.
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

    #[cold]
    #[inline(never)]
    pub(super) fn held_tokens_taken(&self) -> u32 {
        self.hashes
            .get()
            .and_then(PromptHashes::held_tokens)
            .unwrap_or(0)
    }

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
            self.shed_over.set(None);
            ask(self)
        } else {
            Err(Unplaced::NoWorkers)
        }
    }
}

/// The decode the call's request names, and in the same word the call's uncharged mark
/// (`Made::mark_uncharged`). A reset clears both, and a lost mark lets a paid re-ask's turn refund
/// tokens it never reserved.
#[derive(Default)]
pub(super) struct NamedDecode(Cell<(u32, u32)>);

impl NamedDecode {
    const SET: u32 = 1 << 0;
    const UNCHARGED: u32 = 1 << 1;

    #[inline(always)]
    pub(super) fn get(&self) -> Option<u32> {
        let (flags, value) = self.0.get();
        (flags & Self::SET != 0).then_some(value)
    }

    #[inline(always)]
    pub(super) fn set(&self, value: u32) {
        let (flags, _) = self.0.get();
        self.0.set((flags | Self::SET, value));
    }

    #[inline(always)]
    pub(super) fn uncharged(&self) -> bool {
        self.0.get().0 & Self::UNCHARGED != 0
    }

    #[inline(always)]
    pub(super) fn mark_uncharged(&self) {
        let (flags, value) = self.0.get();
        self.0.set((flags | Self::UNCHARGED, value));
    }
}
