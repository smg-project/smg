//! Binding labels restrict workers, not request matching; the engine stores the mask but relies on
//! the host to apply it. Before each entry for a labelled binding, restrict [`Constraints::places`]
//! to matching rows, separately for each side of a pair.

#[cfg(feature = "in-process")]
use super::DrawnPair;
use super::{Engine, LABELS};
use crate::engine::view::{Candidate, Constraints};
#[cfg(feature = "in-process")]
use crate::engine::view::{Phase, RequestFacts};

impl Engine {
    pub(crate) fn hold_to_labels(&mut self, at: usize, mask: u64) {
        let entry = self.bindings.get_mut(at);
        debug_assert!(entry.is_some(), "binding {at} is not built");
        let Some(entry) = entry else { return };
        entry.labels = mask;
        if mask == 0 {
            return;
        }
        self.seat_flags |= LABELS;
        #[cfg(feature = "in-process")]
        {
            // A pair draw can reach any row, so a labelled binding takes none.
            entry.pair_drawn = DrawnPair::No;
            let drawn = |kind| self.bindings.iter().any(|entry| entry.pair_drawn == kind);
            self.pairs_drawn_in = [drawn(DrawnPair::Two), drawn(DrawnPair::ItsPass)];
            self.pairs_drawn = self.pairs_drawn_in.contains(&true);
            if let Err(at) = self.held_masks.binary_search(&mask) {
                self.held_masks.insert(at, mask);
            }
        }
    }

    pub(crate) fn labels_at(&self, at: u32) -> u64 {
        let entry = self.bindings.get(at as usize);
        entry.map_or(0, |entry| entry.labels)
    }

    /// Pass an empty `lending` and keep the guard through the pass.
    #[cfg(feature = "in-process")]
    #[cold]
    #[inline(never)]
    pub(crate) fn pair_labels_lent(
        &self,
        facts: &RequestFacts<'_>,
        lending: &mut Option<Lending>,
    ) -> u64 {
        debug_assert!(lending.is_none(), "a pass states one word");
        let (entry, at) = self.lend_of(facts, Phase::Prefill);
        if let Some(at) = at.filter(|_| entry.is_some()) {
            *lending = Some(self.lend_prefill(facts, at));
        }
        let entry = entry.and_then(super::paired);
        let entry = entry.or_else(|| self.pair_first_taker(facts.model));
        entry.map_or(0, |entry| entry.labels)
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn labels_of(&self, facts: &RequestFacts<'_>, phase: Phase) -> u64 {
        let entry = self.entry_of(facts, phase);
        entry.map_or(0, |entry| entry.labels)
    }

    #[cfg(feature = "controller")]
    pub(crate) fn pair_labels_of(&self, facts: &RequestFacts<'_>) -> u64 {
        let entry = self.entry_of(facts, Phase::Prefill).and_then(super::paired);
        let entry = entry.or_else(|| self.pair_first_taker(facts.model));
        entry.map_or(0, |entry| entry.labels)
    }

    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(crate) fn labels_lent(&self, facts: &RequestFacts<'_>) -> (u64, Option<usize>) {
        let (entry, at) = self.lend_of(facts, facts.phase);
        (entry.map_or(0, |entry| entry.labels), at)
    }

    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn lend_binding(&self, facts: &RequestFacts<'_>, at: usize) -> Lending {
        self.lend_at(facts, facts.phase, at)
    }

    #[cfg(feature = "in-process")]
    #[inline]
    fn lend_prefill(&self, facts: &RequestFacts<'_>, at: usize) -> Lending {
        self.lend_at(facts, Phase::Prefill, at)
    }

    #[cfg(feature = "in-process")]
    #[inline(always)]
    fn lend_at(&self, facts: &RequestFacts<'_>, phase: Phase, at: usize) -> Lending {
        let word = LentBinding {
            facts: std::ptr::from_ref(facts).addr(),
            engine: std::ptr::from_ref(self).addr(),
            at,
            phase,
        };
        Lending {
            was: LENT.replace(word),
        }
    }

    /// Retry and signal paths copy the facts to a new address. Forward a matching loan
    /// to that copy explicitly ([`Self::lent_place`]).
    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn lend_on(
        &self,
        from: &RequestFacts<'_>,
        to: &RequestFacts<'_>,
    ) -> Option<Lending> {
        let at = self.lent_place(from)?;
        Some(self.lend_binding(to, at))
    }

    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn lend_prefill_on(
        &self,
        from: &RequestFacts<'_>,
        to: &RequestFacts<'_>,
    ) -> Option<Lending> {
        let at = self.lent_prefill(from)?;
        Some(self.lend_prefill(to, at))
    }

    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn pair_lent(&self, facts: &RequestFacts<'_>) -> bool {
        self.holds_labels() && self.lent_prefill(facts).is_some()
    }

    /// A loan may name a miss, so `Engine::resolve_lent` must use `get` for that place.
    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(super) fn lent_place(&self, facts: &RequestFacts<'_>) -> Option<usize> {
        let word = LENT.get();
        let named = word.facts == std::ptr::from_ref(facts).addr()
            && word.engine == std::ptr::from_ref(self).addr()
            && word.phase == facts.phase;
        named.then_some(word.at)
    }

    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(super) fn lent_prefill(&self, facts: &RequestFacts<'_>) -> Option<usize> {
        let word = LENT.get();
        let named = word.facts == std::ptr::from_ref(facts).addr()
            && word.engine == std::ptr::from_ref(self).addr()
            && word.phase == Phase::Prefill;
        named.then_some(word.at)
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn labels_for(&self, model: &str, phase: Phase) -> Option<u64> {
        if !self.holds_labels() {
            return None;
        }
        let entry = self.entry(model, phase)?;
        let placed = entry.binding.plan.places(phase);
        (placed && entry.labels != 0).then_some(entry.labels)
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn holds_labels(&self) -> bool {
        self.seat_flags & LABELS != 0
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn holds_labels_for(&self, model: &str, phase: Phase) -> bool {
        if !self.holds_labels() {
            return false;
        }
        match self.entry(model, phase) {
            Some(entry) => entry.labels != 0,
            None => {
                let mut takers = self.takers(model, phase);
                takers.any(|(entry, _)| entry.labels != 0)
            }
        }
    }

    /// Distinct nonzero masks in ascending order. Each list precomputes matching
    /// places for each mask in this order (`PoolRecords::carrying_among`).
    #[cfg(feature = "in-process")]
    pub(crate) fn label_masks(&self) -> Vec<u64> {
        self.held_masks.clone()
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn mask_place(&self, mask: u64) -> usize {
        self.held_masks.partition_point(|&held| held < mask)
    }
}

/// A thread-local loan matches only the same facts and engine addresses and lookup phase; stored in
/// the facts, a stage could copy it and reuse a stale binding.
#[cfg(feature = "in-process")]
#[derive(Clone, Copy)]
struct LentBinding {
    facts: usize,
    engine: usize,
    /// Binding index or one past the last for a miss (`Engine::place_of_no_binding`).
    at: usize,
    phase: Phase,
}

#[cfg(feature = "in-process")]
impl LentBinding {
    const NONE: Self = Self {
        facts: 0,
        engine: 0,
        at: 0,
        phase: Phase::Single,
    };
}

#[cfg(feature = "in-process")]
thread_local! {
    static LENT: std::cell::Cell<LentBinding> = const { std::cell::Cell::new(LentBinding::NONE) };
}

#[cfg(feature = "in-process")]
#[must_use = "the word stands until this ends"]
pub(crate) struct Lending {
    was: LentBinding,
}

#[cfg(feature = "in-process")]
impl Drop for Lending {
    fn drop(&mut self) {
        LENT.set(self.was);
    }
}

#[inline]
pub(super) fn debug_assert_held(mask: u64, candidates: &[Candidate], cx: &Constraints<'_>) {
    let meets = |&at: &u32| {
        let row = candidates.get(at as usize);
        row.is_none_or(|row| row.labels & mask == mask)
    };
    debug_assert!(
        mask == 0
            || candidates.is_empty()
            || cx.places.is_some_and(|places| places.iter().all(meets)),
        "a labelled binding's request is held to the places of the rows that meet its mask"
    );
}

#[inline]
pub(super) fn debug_assert_sides_held(mask: u64, sides: [(&[Candidate], &Constraints<'_>); 2]) {
    if sides.iter().all(|(rows, _)| !rows.is_empty()) {
        for (rows, cx) in sides {
            debug_assert_held(mask, rows, cx);
        }
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/framework/binding_labels/tests.rs"]
mod tests;
