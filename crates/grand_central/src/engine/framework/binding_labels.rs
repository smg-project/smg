//! Binding labels restrict workers, leaving request matching unchanged. Each selector
//! in `labels` must appear in `view.labels`. The mask has one bit per listed selector.
//! A worker must have all those bits in [`Candidate::labels`].
//!
//! The engine stores the mask but its decision entries rely on the host to apply it.
//! Before each entry for a labelled binding, restrict [`Constraints::places`] to
//! matching rows, separately for each side of a pair.
//! The engine over worker lists applies the mask for its host. Validation accepts
//! binding labels only with `StageRegistry::holding_labels`.
//!
//! A pick alone over the caller's list could bypass the mask, even for a request
//! without a key ([`InTheWay::Labels`](super::InTheWay::Labels)).

#[cfg(feature = "in-process")]
use super::{AllVetoed, DrawnPair, Entry, Filter, Plan, RequestMatch};
use super::{Engine, LABELS};
use crate::engine::view::{Candidate, Constraints};
#[cfg(feature = "in-process")]
use crate::{
    engine::view::{Phase, RequestFacts},
    stages::filters::{HasCapacity, NotOverloaded},
};

impl Engine {
    /// The validator sets each labelled binding's mask once, at its index in spec order.
    /// An invalid index is a build bug caught by the debug assertion. Hosts that build
    /// bindings themselves have no public setter.
    ///
    /// An in-process pair draw can reach any row. A nonzero mask disables the draw
    /// for this binding alone. The engine's flags must reflect the remaining draws.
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
            entry.pair_drawn = DrawnPair::No;
            let drawn = |kind| self.bindings.iter().any(|entry| entry.pair_drawn == kind);
            self.pairs_drawn_in = [drawn(DrawnPair::Two), drawn(DrawnPair::ItsPass)];
            self.pairs_drawn = self.pairs_drawn_in.contains(&true);
            if let Err(at) = self.held_masks.binary_search(&mask) {
                self.held_masks.insert(at, mask);
            }
        }
    }

    /// Zero for an unlabelled binding or an index outside the spec.
    pub(crate) fn labels_at(&self, at: u32) -> u64 {
        let entry = self.bindings.get(at as usize);
        entry.map_or(0, |entry| entry.labels)
    }

    /// For a model a labelled binding can take, use the request's prefill binding
    /// for both sides of a pair and all three encode lists.
    /// Bindings for one model may differ by request. If no pair binding takes the request,
    /// use [`Self::pair_first_taker`], as a decode after prefill does. Zero if there is no
    /// such binding or it lists no label.
    ///
    /// Pass an empty `lending` and keep the guard through the pass. A table hit, even on an
    /// unlabelled binding, saves the following decisions their prefill lookup. The earlier
    /// row checks (`rows_stand_under`, `pair_rows_stand`) still resolve the binding when
    /// bindings differ on whether rows stand. Side shadows use the decision's saved place.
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
        // A pair pass lends only hits. On a miss its decisions look up the binding again.
        if let Some(at) = at.filter(|_| entry.is_some()) {
            *lending = Some(self.lend_prefill(facts, at));
        }
        let entry = entry.and_then(super::paired);
        let entry = entry.or_else(|| self.pair_first_taker(facts.model));
        entry.map_or(0, |entry| entry.labels)
    }

    /// Zero if no binding takes the request at `phase` or the binding lists no label.
    #[cfg(feature = "in-process")]
    pub(crate) fn labels_of(&self, facts: &RequestFacts<'_>, phase: Phase) -> u64 {
        let entry = self.entry_of(facts, phase);
        entry.map_or(0, |entry| entry.labels)
    }

    /// [`Self::labels_of`] at the request's phase plus the place [`Self::lend_of`] can
    /// lend to the next decision, including a miss when the engine has a binding table.
    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(crate) fn labels_lent(&self, facts: &RequestFacts<'_>) -> (u64, Option<usize>) {
        let (entry, at) = self.lend_of(facts, facts.phase);
        (entry.map_or(0, |entry| entry.labels), at)
    }

    /// Lend this thread the place [`Self::lend_of`] returned for these facts at their own
    /// phase. Keep [`Lending`] alive for the decisions that reuse it.
    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn lend_binding(&self, facts: &RequestFacts<'_>, at: usize) -> Lending {
        self.lend_at(facts, facts.phase, at)
    }

    /// Pairs and encode requests use the prefill lookup regardless of the facts' phase.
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

    /// A repeated decode uses the prefill binding even on its decode-phase copy of the facts.
    /// Forward it only if [`Self::pair_lent`] found a loan.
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

    /// With no labelled binding, no pair pass lends a binding, so skip the thread-local read.
    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn pair_lent(&self, facts: &RequestFacts<'_>) -> bool {
        self.holds_labels() && self.lent_prefill(facts).is_some()
    }

    /// Check the facts and engine addresses before comparing phases so unrelated
    /// requests skip that comparison. A loan may name a miss, so `Engine::resolve_lent`
    /// must use `get` for that place.
    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(super) fn lent_place(&self, facts: &RequestFacts<'_>) -> Option<usize> {
        let word = LENT.get();
        let named = word.facts == std::ptr::from_ref(facts).addr()
            && word.engine == std::ptr::from_ref(self).addr()
            && word.phase == facts.phase;
        named.then_some(word.at)
    }

    /// [`Self::lent_place`] for the prefill lookup ([`Self::lend_prefill`]).
    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(super) fn lent_prefill(&self, facts: &RequestFacts<'_>) -> Option<usize> {
        let word = LENT.get();
        let named = word.facts == std::ptr::from_ref(facts).addr()
            && word.engine == std::ptr::from_ref(self).addr()
            && word.phase == Phase::Prefill;
        named.then_some(word.at)
    }

    /// Only a labelled binding that takes every request for this model and places at
    /// `phase` gives a common mask. There is none if the first match needs request facts,
    /// or for a `single` plan at `prefill`, `decode` or `encode`.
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

    /// If the first binding depends on request facts, any labelled binding the model
    /// can take at this phase suffices. A list checks once for its model so a model
    /// with no possible labelled binding can skip the lookup ahead of each decision.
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

    /// Insertion index in [`Self::label_masks`] without a copy for [`Self::labelled_for`].
    #[cfg(feature = "in-process")]
    pub(crate) fn mask_place(&self, mask: u64) -> usize {
        self.held_masks.partition_point(|&held| held < mask)
    }

    /// Reachable non-`single` bindings of `model` at [`Phase::Prefill`], in priority order,
    /// capturing each binding's plan (`epd` vs `pd-pair`), overload shedding rule, reachable
    /// overload-handling modes (accounting for active canaries and hard overload filters), and
    /// label mask.
    #[cfg(feature = "in-process")]
    pub(crate) fn epd_binding_rules(&self, model: &str) -> Vec<EpdBindingRule> {
        let mut rules = Vec::new();
        let tests_overload = |index: u16| {
            self.profiles.get(usize::from(index)).is_some_and(|p| {
                p.filters.iter().any(|f| {
                    !f.soft()
                        && (f.name() == NotOverloaded.name() || f.name() == HasCapacity.name())
                })
            })
        };
        let mut push_entry = |entry: &Entry, asks: Option<&RequestMatch>| {
            let (places_encode, own_encode) = match entry.binding.plan {
                Plan::Single => return,
                Plan::PdPair => (false, None),
                Plan::Epd { encode } => (true, Some(encode)),
            };
            let shed = entry.vetoed == AllVetoed::Shed;
            let mut mode_mask = 0u16;
            let mut add_mode = |prefill_idx: u16, decode_idx: u16, encode_idx: Option<u16>| {
                let p_ignores = !tests_overload(prefill_idx);
                let d_ignores = !tests_overload(decode_idx);
                let e_ignores = encode_idx.is_some_and(|idx| !tests_overload(idx));
                let lifts = !shed && !p_ignores && self.weighs(prefill_idx);
                let bits = (u16::from(lifts) << 3)
                    | (u16::from(p_ignores) << 2)
                    | (u16::from(d_ignores) << 1)
                    | u16::from(e_ignores);
                mode_mask |= 1u16 << bits;
            };
            let own_decode = entry
                .binding
                .decode_profile
                .unwrap_or(entry.binding.profile);
            match entry.canary.as_ref() {
                Some(canary) if canary.takes_all_matching(asks) => {
                    let [cp, cd] = canary.sides();
                    add_mode(cp, cd, own_encode.map(|e| canary.encode.unwrap_or(e)));
                }
                Some(canary) if !canary.takes_none_matching(asks) => {
                    add_mode(entry.binding.profile, own_decode, own_encode);
                    let [cp, cd] = canary.sides();
                    add_mode(cp, cd, own_encode.map(|e| canary.encode.unwrap_or(e)));
                }
                _ => add_mode(entry.binding.profile, own_decode, own_encode),
            }
            let rule = EpdBindingRule {
                places_encode,
                shed,
                mode_mask,
                label_mask: entry.labels,
            };
            if !rules.contains(&rule) {
                rules.push(rule);
            }
        };
        if let Some(entry) = self.entry(model, Phase::Prefill) {
            push_entry(entry, None);
        } else {
            for (entry, asks) in self.takers(model, Phase::Prefill) {
                push_entry(entry, asks);
            }
        }
        rules
    }
}

/// How one reachable `(encode, prefill, decode)` profile branch handles overload vetoes.
#[cfg(feature = "in-process")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct EpdOverloadMode {
    /// Whether the prefill profile lifts overload vetoes when not shedding (`weighs`).
    pub prefill_weighs_load: bool,
    /// Whether the prefill profile omits any hard `not-overloaded` / `has-capacity` filter.
    pub prefill_ignores_overload: bool,
    /// Whether the decode profile omits any hard `not-overloaded` / `has-capacity` filter.
    pub decode_ignores_overload: bool,
    /// Whether the encode profile omits any hard `not-overloaded` / `has-capacity` filter.
    pub encode_ignores_overload: bool,
}

/// Summary of one reachable [`Plan::PdPair`] or [`Plan::Epd`] binding at
/// [`Phase::Prefill`] for readiness checks over EPD and PD pools.
#[cfg(feature = "in-process")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct EpdBindingRule {
    /// Whether this binding places encode workers (`Plan::Epd`) rather than `Plan::PdPair`.
    pub places_encode: bool,
    /// Whether this binding sheds when every routable worker is vetoed.
    pub shed: bool,
    mode_mask: u16,
    /// Label selector bitmask restricting each side of the binding (`0` when unrestricted).
    pub label_mask: u64,
}

#[cfg(feature = "in-process")]
impl EpdBindingRule {
    /// Reachable overload modes across the binding's active `(encode, prefill, decode)` profiles.
    pub fn overload_modes(self) -> impl Iterator<Item = EpdOverloadMode> {
        (0..16u16)
            .filter(move |&b| (self.mode_mask & (1u16 << b)) != 0)
            .map(|b| EpdOverloadMode {
                prefill_weighs_load: (b & 8) != 0,
                prefill_ignores_overload: (b & 4) != 0,
                decode_ignores_overload: (b & 2) != 0,
                encode_ignores_overload: (b & 1) != 0,
            })
    }
}

/// A thread-local binding loan matches only the same facts and engine addresses
/// and the same lookup phase. Storing it in the facts would let a stage copy it,
/// change the model or call another engine inside a decision, and reuse a stale binding.
#[cfg(feature = "in-process")]
#[derive(Clone, Copy)]
struct LentBinding {
    /// Zero when nothing is lent.
    facts: usize,
    engine: usize,
    /// Binding index or one past the last for a miss (`Engine::place_of_no_binding`).
    at: usize,
    /// The lookup phase, which can differ from the request's ([`Engine::lend_prefill`]).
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
    /// The calling thread's word of the binding lent ([`LentBinding`]).
    static LENT: std::cell::Cell<LentBinding> = const { std::cell::Cell::new(LentBinding::NONE) };
}

/// Drop restores the outer decision's loan, including during panic unwinding.
/// Keep the guard within the decision that borrowed the binding.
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

/// Check the host's place restriction in debug builds only to spare each release decision
/// the scan. Empty lists already have no candidate. Only places naming rows test the mask.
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

/// Check prefill then decode. If either list is empty the pair has no candidate,
/// so neither side needs [`debug_assert_held`].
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
