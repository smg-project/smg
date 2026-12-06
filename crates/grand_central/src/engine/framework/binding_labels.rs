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

    /// The mask a pair's decision for the request of `facts` is held to, a
    /// side at a time: that of the binding the request takes
    /// ([`Self::pair_entry_of`]), the one each of a pair's decisions runs
    /// under. An encode request's pass holds its three lists to the same
    /// mask. So two bindings of one model under a plan of several sides
    /// may list other labels, and a fact of the request chooses them. A
    /// request none of the model's pair bindings takes is held to the
    /// first's ([`Self::pair_first_taker`]): a decode decided after its
    /// prefill runs under that binding. Zero where the binding lists no
    /// label, and where no pair binding names the model.
    ///
    /// The binding the lookup found is stated here for the decisions the
    /// pass makes next ([`Self::lend_prefill`]), where the engine holds a
    /// table of its bindings ([`Self::lend_of`]): they then look nothing
    /// up ([`Self::prefill_entry_of`]). The word spares those decisions'
    /// lookups and no other's. The pass's test of whether its rows rest
    /// runs ahead of this call, and finds the binding itself where a
    /// document's bindings differ in that word
    /// ([`Self::rows_stand_under`], [`Self::pair_rows_stand`]). A pair's
    /// side shadows look nothing up: they read the place the decision
    /// kept ([`Self::shadow_found`]). `lending` is the pass's room for the
    /// word's span, empty as it comes: the word stands until the pass lets
    /// what is written there end. A request whose binding lists no label
    /// is lent its binding all the same, and takes no road: this lookup is
    /// the one its decision would run.
    ///
    /// Cold and out of line: asked for a pair or an encode request whose
    /// model a labelled binding can take. The word is stated here and not
    /// in the pass, which so holds one call for it and the test of its
    /// answer.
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
        // A pair's word names a binding. Where none takes the request the
        // lookup lends the place that names none, and the pass states no
        // word of it: its decisions look the binding up.
        if let Some(at) = at.filter(|_| entry.is_some()) {
            *lending = Some(self.lend_prefill(facts, at));
        }
        let entry = entry.and_then(super::paired);
        let entry = entry.or_else(|| self.pair_first_taker(facts.model));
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

    /// [`Self::labels_of`] at the request's own phase, with the place to
    /// lend where the engine holds a table of its bindings
    /// ([`Self::lend_of`]): the labels' road asks it, and states that
    /// place for the decision it makes next ([`Self::lend_binding`]). A
    /// request no binding takes is lent the place that names none.
    // In line in the labels' road, which is built once for each word of a
    // step: as a call it cost a decision of that road 33 instructions,
    // counted with Callgrind.
    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(crate) fn labels_lent(&self, facts: &RequestFacts<'_>) -> (u64, Option<usize>) {
        let (entry, at) = self.lend_of(facts, facts.phase);
        (entry.map_or(0, |entry| entry.labels), at)
    }

    /// States the binding at `at` as the one the request of `facts`
    /// resolves to under this engine at its own phase: the calling
    /// thread's word ([`LentBinding`]), for the decisions the thread makes
    /// over these very facts until what this answers ends ([`Lending`]).
    /// The labels' road states the place its own lookup found
    /// ([`Self::labels_lent`]), and so does the decision behind a call's
    /// ask ahead of its request. `at` is a place [`Self::lend_of`]
    /// answered: a binding's, or the one past the last binding, which
    /// says that none takes the facts.
    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn lend_binding(&self, facts: &RequestFacts<'_>, at: usize) -> Lending {
        self.lend_at(facts, facts.phase, at)
    }

    /// [`Self::lend_binding`] for the lookup a pair's decision and an
    /// encode request's pass run, which is the prefill's whatever phase
    /// the facts state ([`Self::prefill_entry_of`]). The pass of a pair or
    /// of an encode request has the place it found stated ahead of the
    /// labels' road ([`Self::pair_labels_lent`]).
    #[cfg(feature = "in-process")]
    #[inline]
    fn lend_prefill(&self, facts: &RequestFacts<'_>, at: usize) -> Lending {
        self.lend_at(facts, Phase::Prefill, at)
    }

    /// States the word of the binding at `at`, found for `facts` by a
    /// lookup at `phase`.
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

    /// States for `to` the word that stands for `from` under this engine,
    /// where one does ([`Self::lent_place`]): for a copy of a request's
    /// facts that the crate itself makes on the way to the decision, a
    /// retry's or the signals' road's. Such a copy stands elsewhere and
    /// would read no word. `None` where no word names `from`.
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

    /// [`Self::lend_on`] for the prefill's lookup
    /// ([`Self::lend_prefill`]): a pair's decode decided again runs over a
    /// copy of its request's facts at the decode phase, and its lookup is
    /// the prefill's all the same. `None` where no such word names `from`.
    /// Its caller asks it where one does ([`Self::pair_lent`]).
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

    /// Whether the calling thread's word names the binding a pair's pass
    /// found for the request of `facts` ([`Self::pair_labels_lent`]). A
    /// decode asked again asks it before the word is stated for its own
    /// copy of the facts ([`Self::lend_prefill_on`]). False under every
    /// document that lists no label, by one test of the document's flag:
    /// no pass states a word there, and the thread's word is not read.
    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn pair_lent(&self, facts: &RequestFacts<'_>) -> bool {
        self.holds_labels() && self.lent_prefill(facts).is_some()
    }

    /// The place the calling thread's word lends the request of `facts`
    /// under this engine (`Engine::lend_binding`): the word's, where it
    /// names these very facts and this engine and was found at the facts'
    /// own phase, and else none. The phase is asked behind the two names:
    /// a request no word names pays nothing for it. The place may be the
    /// one past the last binding: its one reader takes a binding by `get`
    /// (`Engine::resolve_lent`).
    ///
    /// A copy of the facts stands elsewhere, so it is lent nothing. A
    /// stage that copies the facts it is shown, changes its copy and asks
    /// an engine again has the copy's binding found by the copy's own
    /// facts.
    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(super) fn lent_place(&self, facts: &RequestFacts<'_>) -> Option<usize> {
        let word = LENT.get();
        let named = word.facts == std::ptr::from_ref(facts).addr()
            && word.engine == std::ptr::from_ref(self).addr()
            && word.phase == facts.phase;
        named.then_some(word.at)
    }

    /// [`Self::lent_place`] for the prefill's lookup, whatever phase the
    /// facts state (`Engine::lend_prefill`): what a pair's decision and an
    /// encode request's pass read ([`Self::prefill_entry_of`]).
    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(super) fn lent_prefill(&self, facts: &RequestFacts<'_>) -> Option<usize> {
        let word = LENT.get();
        let named = word.facts == std::ptr::from_ref(facts).addr()
            && word.engine == std::ptr::from_ref(self).addr()
            && word.phase == Phase::Prefill;
        named.then_some(word.at)
    }

    /// How this thread's decisions found their bindings under a table of
    /// bindings since a case last asked ([`RESOLVED`]): how many by the
    /// word lent, and how many by the table's lookup.
    #[cfg(all(test, feature = "in-process"))]
    pub(crate) fn resolved_how() -> (u32, u32) {
        RESOLVED.replace((0, 0))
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

/// The binding the labels' road found for the request it decides now: the
/// calling thread's own word. It names the facts by their address, the
/// engine by its own, the binding by its place among that engine's, and
/// the phase its lookup asked at.
///
/// No request's facts carry it. The facts are a host's to copy, a stage is
/// shown them, and a stage may ask an engine again from inside a decision.
/// A word in the facts would go with the copy, to a request of another
/// model or to another document's engine. The thread's word stands for one
/// object alone, and its road takes it back behind the decision
/// (`Lending`).
#[cfg(feature = "in-process")]
#[derive(Clone, Copy)]
struct LentBinding {
    /// The address of the facts the word was stated for. Zero where
    /// nothing is lent.
    facts: usize,
    /// The address of the engine that stated it.
    engine: usize,
    /// The binding's place among that engine's bindings, or the one past
    /// the last where no binding takes the facts
    /// (`Engine::place_of_no_binding`).
    at: usize,
    /// The phase the lookup that found the binding asked at: the facts'
    /// own, or the prefill's for a pair's and an encode request's lookup
    /// (`Engine::lend_prefill`). A reader takes the word of its own
    /// lookup's phase alone.
    phase: Phase,
}

#[cfg(feature = "in-process")]
impl LentBinding {
    /// No word: what a thread holds outside every lending.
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

/// The span of a word the labels' road states ([`Engine::lend_binding`]).
/// Where it ends, the word that stood before stands again: at the road's
/// return, and on a panic's way out of it. So no word outlives the
/// decision it was stated for, and a decision asked from inside another
/// leaves the outer one its word.
#[cfg(feature = "in-process")]
#[must_use = "the word stands until this ends"]
pub(crate) struct Lending {
    /// The word as this lending found it.
    was: LentBinding,
}

#[cfg(feature = "in-process")]
impl Drop for Lending {
    fn drop(&mut self) {
        LENT.set(self.was);
    }
}

#[cfg(all(test, feature = "in-process"))]
thread_local! {
    /// How the decisions of this thread found their bindings under a
    /// table of bindings ([`Engine::resolve_lent`]): how many by the word
    /// lent, and how many by the table's lookup. A case reads it to tell
    /// a binding found once from a lookup that ran again.
    static RESOLVED: std::cell::Cell<(u32, u32)> = const { std::cell::Cell::new((0, 0)) };
}

/// Notes one lookup of a decision for the cases ([`RESOLVED`]).
#[cfg(all(test, feature = "in-process"))]
pub(super) fn resolved(by_word: bool) {
    let (lent, found) = RESOLVED.get();
    RESOLVED.set((lent + u32::from(by_word), found + u32::from(!by_word)));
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
