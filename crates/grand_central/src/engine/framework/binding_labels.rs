//! A binding that holds its workers to labels.
//!
//! A document's binding may list label selectors in its `match`
//! (`match.labels`). They are a fact of a worker and none of a request: the
//! binding takes the requests its other fields take, and its profile is
//! shown the workers whose rows carry every selector listed, and no other.
//! Each selector is one the document's view lists (`view.labels`), so a
//! row holds a bit for it ([`Candidate::labels`]), and the binding holds
//! one mask of those bits ([`Engine::hold_to_labels`]). A row meets the
//! mask where it holds every bit of it.
//!
//! The engine keeps the mask, and no entry of it reads the mask at a
//! decision. A host holds a labelled binding's request to the places of
//! the rows that meet the mask ([`Constraints::places`]), ahead of every
//! entry, and the rule of a request held to places decides among them
//! (`places`). A pair's request is held so a side at a time, each side to
//! the rows of its own list. The host says on its stage catalog that it
//! does so ([`StageRegistry::holding_labels`]), and the validator takes
//! the field over no other catalog. The engine over worker lists holds
//! every such request itself, so a host that decides through it owes
//! nothing more.
//!
//! One pick over the workers a caller hands would step past the mask. So
//! the place of a labelled binding is no pick's alone, for any request of
//! it ([`InTheWay::Labels`]).
//!
//! [`Candidate::labels`]: crate::engine::view::Candidate::labels
//! [`Constraints::places`]: crate::engine::view::Constraints::places
//! [`StageRegistry::holding_labels`]: crate::stages::StageRegistry::holding_labels
//! [`InTheWay::Labels`]: super::InTheWay::Labels

#[cfg(feature = "in-process")]
use super::DrawnPair;
use super::{Engine, LABELS};
use crate::engine::view::{Candidate, Constraints};
#[cfg(feature = "in-process")]
use crate::engine::view::{Phase, RequestFacts};

impl Engine {
    /// Holds the workers of the binding at `at`, in the spec's order, to
    /// the label selectors of `mask`: one bit for each selector of the
    /// document's view that the binding lists. The validator calls it for
    /// a binding that lists one, over a catalog whose host holds such a
    /// binding's requests to those workers. A host that builds its
    /// bindings itself has no door to the mask yet.
    ///
    /// The engine over worker lists keeps each mask it is told, once and
    /// ascending (`Engine::label_masks`): a binding is held once.
    ///
    /// A draw asks about any worker of its list. So the pair of a binding
    /// that lists a label is asked by no draw, by the binding's own word
    /// ([`Engine::pair_drawn_for`]), and the engine's two bytes are read
    /// again off the bindings that still draw. Another binding's pair
    /// draws as it did.
    ///
    /// The index is the validator's own: one the engine does not hold is a
    /// bug, and a debug build refuses it.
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

    /// The mask the binding at `at` holds its workers to
    /// ([`Self::hold_to_labels`]): zero where it lists no label, and where
    /// no binding stands at `at`.
    pub(crate) fn labels_at(&self, at: u32) -> u64 {
        let entry = self.bindings.get(at as usize);
        entry.map_or(0, |entry| entry.labels)
    }

    /// The mask a pair of `model` is held to, a side at a time: that of the
    /// first binding the model's requests can take
    /// ([`Self::pair_first_taker`]), which is an encode request's too. The
    /// pair bindings a model's requests can take list their labels alike,
    /// by the spec's check: so the first answers for the one a request's
    /// facts choose, at a pair's first decision and at a decode decided
    /// again, whichever binding that call's request takes.
    /// Zero where that binding lists no label, and where no pair binding
    /// takes the model. Cold and out of line: asked for a pair under a
    /// document that holds a binding to labels, and for one that names its
    /// decode by a number.
    #[cfg(feature = "in-process")]
    #[cold]
    #[inline(never)]
    pub(crate) fn pair_labels(&self, model: &str) -> u64 {
        let entry = self.pair_first_taker(model);
        entry.map_or(0, |entry| entry.labels)
    }

    /// The mask the request of `facts` is held to at `phase`: that of the
    /// binding the request resolves to ([`Self::entry_of`]). Zero where
    /// that binding lists no label, and where no binding takes the request.
    #[cfg(feature = "in-process")]
    pub(crate) fn labels_of(&self, facts: &RequestFacts<'_>, phase: Phase) -> u64 {
        let entry = self.entry_of(facts, phase);
        entry.map_or(0, |entry| entry.labels)
    }

    /// [`Self::labels_of`] at the request's own phase, with the word that
    /// lends the binding found to a copy of the request
    /// ([`Self::lend_of`]): the labels' road asks it, and the decision it
    /// makes over the copy looks nothing up.
    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn labels_lent<'a>(
        &'a self,
        facts: &RequestFacts<'_>,
    ) -> (u64, super::LentBinding<'a>) {
        let (entry, lent) = self.lend_of(facts);
        (entry.map_or(0, |entry| entry.labels), lent)
    }

    /// The mask every request of `model` is held to at `phase`: that of
    /// the binding that takes them all ([`Self::binding`]). `None` where
    /// that binding lists no label, and where no one binding takes the
    /// model's every request: its first asks a fact of the request, or
    /// none names the model. `None` too at a phase the binding's plan
    /// places no request of: a pair's phase under a single binding, the
    /// single phase under a pair's. Under a document that holds no binding
    /// to labels it is one read of a flag.
    #[cfg(feature = "in-process")]
    pub(crate) fn labels_for(&self, model: &str, phase: Phase) -> Option<u64> {
        if !self.holds_labels() {
            return None;
        }
        let entry = self.entry(model, phase)?;
        let placed = entry.binding.plan.places(phase);
        (placed && entry.labels != 0).then_some(entry.labels)
    }

    /// Whether a binding of the document holds its workers to labels.
    #[cfg(feature = "in-process")]
    pub(crate) fn holds_labels(&self) -> bool {
        self.seat_flags & LABELS != 0
    }

    /// Whether a request of `model` can be held to labels at `phase`: the
    /// binding that takes the model's every request lists one
    /// ([`Self::entry`]). Where the model's first binding asks a fact of
    /// the request, it is whether one of the bindings such a request can
    /// take lists one ([`Self::takers`]). False under a document that
    /// holds no binding to labels, and for a model no binding names.
    ///
    /// A list asks it once for its model. So under a labelled document the
    /// requests of a model no labelled binding can take are asked no word
    /// ahead of their decisions, and run as under any other document.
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

    /// Each mask a binding of the document holds its workers to, once,
    /// ascending: what a list cuts its places by, once a list
    /// (`PoolRecords::carrying_among`). None under a document that holds
    /// no binding to labels. A copy of the list the engine keeps
    /// ([`Self::hold_to_labels`]).
    #[cfg(feature = "in-process")]
    pub(crate) fn label_masks(&self) -> Vec<u64> {
        self.held_masks.clone()
    }

    /// The place of `mask` among the document's masks
    /// ([`Self::label_masks`]): how many of them stand below it. One
    /// search of the list the engine keeps, and no list made: a request
    /// of a list's second model asks it at each call
    /// ([`Self::labelled_for`]).
    #[cfg(feature = "in-process")]
    pub(crate) fn mask_place(&self, mask: u64) -> usize {
        self.held_masks.partition_point(|&held| held < mask)
    }
}

/// A debug build refuses a decision under a binding that holds its workers
/// to `mask` whose request is not held to places, or is held to a row that
/// does not meet the mask: its host did not hold it
/// ([`Engine::hold_to_labels`]). A pair's entry and the decode's ask it of
/// each side they decide, with that side's rows and constraints
/// ([`debug_assert_sides_held`]). A side over no row is asked nothing: a
/// list of no worker is answered as it stands. A release build checks
/// nothing: the test would ride every decision.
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

/// [`debug_assert_held`] of a pair's two sides, each with its rows and its
/// constraints: the prefills', then the decodes'. One list alone is no
/// pair. Over a side of no row the pair is answered for no candidate,
/// whatever the other side's places, so neither side is asked anything.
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
