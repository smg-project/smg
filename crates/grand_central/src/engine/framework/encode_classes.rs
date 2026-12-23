//! An encoder hands an encoded item to the prefills that state the same end of the handoff; a
//! class's number is a name inside one derivation: never compare it across two, never keep it.

use std::collections::hash_map::Entry;
#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering};

use rustc_hash::FxHashMap;

use super::{ClassBits, PairTable};
use crate::{
    engine::view::Candidate,
    store::{pairing::known, EncodeHandoff, EncodeOffer},
};

#[cfg(test)]
#[path = "../../../tests/unit/engine/framework/encode_classes/tests.rs"]
mod tests;

/// One encoder or prefill as the derivation reads it.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct EncodeMember<'a> {
    /// The worker's runtime; empty when it is unknown.
    pub runtime: &'a str,
    pub offer: &'a EncodeOffer,
}

impl<'a> EncodeMember<'a> {
    /// A member of `runtime` (empty when unknown) and `offer`; checks nothing.
    #[must_use]
    pub const fn of(runtime: &'a str, offer: &'a EncodeOffer) -> Self {
        Self { runtime, offer }
    }
}

#[derive(Clone, Copy)]
enum Part {
    Encoder,
    Prefill,
}

/// No end holds an empty name, and a rendezvous holds no text: two empty names compare slowly in
/// some C libraries' vectorized `memcmp`.
type End<'a> = (&'a str, EncodeHandoff, Option<&'a str>);

fn end<'a>(member: &EncodeMember<'a>, part: Part) -> Option<End<'a>> {
    let runtime = known(member.runtime)?;
    let offer = member.offer;
    match offer.handoff {
        EncodeHandoff::None => None,
        EncodeHandoff::Rendezvous => Some((runtime, EncodeHandoff::Rendezvous, None)),
        EncodeHandoff::Push => {
            let stated = match part {
                Part::Encoder => offer.producer,
                Part::Prefill => offer.consumer,
            };
            let connector = offer.connector.as_deref().filter(|name| !name.is_empty())?;
            stated.then_some((runtime, EncodeHandoff::Push, Some(connector)))
        }
        EncodeHandoff::PreparedInput => {
            let contract = offer.contract.as_deref().filter(|text| !text.is_empty())?;
            Some((runtime, EncodeHandoff::PreparedInput, Some(contract)))
        }
    }
}

/// Whether `encoder` hands an encoded item to `prefill`: each states an end and the ends are one.
pub fn hands_to(encoder: &EncodeMember<'_>, prefill: &EncodeMember<'_>) -> bool {
    match (end(encoder, Part::Encoder), end(prefill, Part::Prefill)) {
        (Some(ours), Some(theirs)) => ours == theirs,
        _ => false,
    }
}

/// Read a class's number only with the classes of the derivation that made it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EncodeClasses {
    encoders: Box<[u32]>,
    prefills: Box<[u32]>,
    ends: Box<[u32]>,
    listed: Box<[u32]>,
    forms: Box<[EncodeHandoff]>,
}

impl EncodeClasses {
    /// Encoder classes are numbered from 1 in the order their first encoder is given; class `0`
    /// means no end, or for a prefill no encoder of its end. With no class the prefills are not
    /// read.
    pub fn derive<'a>(
        encoders: impl IntoIterator<Item = EncodeMember<'a>>,
        prefills: impl IntoIterator<Item = EncodeMember<'a>>,
    ) -> Self {
        let encoders = encoders.into_iter();
        let mut numbers: FxHashMap<End<'a>, u32> = FxHashMap::default();
        let mut forms = Vec::new();
        let mut classed = Vec::with_capacity(encoders.size_hint().0);
        for member in encoders {
            let class = end(&member, Part::Encoder).map_or(0, |end| {
                let next = forms.len() as u32 + 1;
                let class = *numbers.entry(end).or_insert(next);
                if class == next {
                    forms.push(end.1);
                }
                class
            });
            classed.push(class);
        }
        if forms.is_empty() {
            return Self::default();
        }
        let naming = prefills
            .into_iter()
            .map(|member| {
                let named = end(&member, Part::Prefill).and_then(|end| numbers.get(&end));
                named.copied().unwrap_or(0)
            })
            .collect();
        let mut ends = vec![0u32; forms.len()];
        for &class in &classed {
            if let Some(count) = (class as usize).checked_sub(1) {
                ends[count] += 1;
            }
        }
        let mut next = Vec::with_capacity(ends.len());
        let mut total = 0;
        for end in &mut ends {
            next.push(total);
            total += *end;
            *end = total;
        }
        let mut listed = vec![0u32; total as usize];
        for (at, &class) in (0u32..).zip(&classed) {
            if let Some(list) = (class as usize).checked_sub(1) {
                listed[next[list] as usize] = at;
                next[list] += 1;
            }
        }
        Self {
            encoders: classed.into_boxed_slice(),
            prefills: naming,
            ends: ends.into_boxed_slice(),
            listed: listed.into_boxed_slice(),
            forms: forms.into_boxed_slice(),
        }
    }

    /// Each encoder's class, in the order given: `0` if it states no end.
    pub fn encoders(&self) -> &[u32] {
        &self.encoders
    }

    /// The class each prefill names, in the order given: `0` if no encoder hands to it.
    pub fn prefills(&self) -> &[u32] {
        &self.prefills
    }

    /// The class the prefill at `place` names: `0` where no encoder hands to it, where there is no
    /// class, and past the prefills.
    pub fn prefill_class(&self, place: usize) -> u32 {
        self.prefills.get(place).copied().unwrap_or(0)
    }

    /// `offers` must be the encoders' offers in the order the classes were derived in; an offer
    /// past the encoders derived gets class `0`.
    pub fn encoder_facts<'a, C>(&self, offers: impl IntoIterator<Item = &'a EncodeOffer>) -> C
    where
        C: FromIterator<EncoderFacts>,
    {
        let stated = offers
            .into_iter()
            .enumerate()
            .map(|(at, offer)| EncoderFacts {
                class: self.encoders.get(at).copied().unwrap_or(0),
                handoff: offer.handoff,
                references: offer.references,
            });
        stated.collect()
    }

    /// How many classes there are: the distinct ends the encoders state.
    pub fn classes(&self) -> u32 {
        self.ends.len() as u32
    }

    /// The encoders of `class`, as places in the order given, ascending; empty for class `0` and
    /// for a class past the last.
    pub fn list(&self, class: u32) -> &[u32] {
        let Some(at) = (class as usize).checked_sub(1) else {
            return &[];
        };
        let Some(&end) = self.ends.get(at) else {
            return &[];
        };
        let start = at.checked_sub(1).map_or(0, |before| self.ends[before]);
        &self.listed[start as usize..end as usize]
    }

    /// The form of `class`: [`EncodeHandoff::None`] for class `0` and a class past the last.
    pub fn form(&self, class: u32) -> EncodeHandoff {
        let form = (class as usize)
            .checked_sub(1)
            .and_then(|at| self.forms.get(at));
        form.copied().unwrap_or_default()
    }

    /// The bytes the classes hold.
    pub fn bytes(&self) -> usize {
        size_of_val(&*self.encoders)
            + size_of_val(&*self.prefills)
            + size_of_val(&*self.ends)
            + size_of_val(&*self.listed)
            + size_of_val(&*self.forms)
    }
}

/// What the encode side reads of one encoder beside its candidate row, as its host states it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct EncoderFacts {
    pub class: u32,
    pub handoff: EncodeHandoff,
    pub references: bool,
}

/// `from` and `mask` both ascend by the pool's index.
#[inline(always)]
pub(super) fn number(from: &[u32], mask: &[u32], numbered: &mut Vec<u32>) {
    let mut mask = mask.iter().copied().peekable();
    for (index, &from) in (0u32..).zip(from) {
        while mask.next_if(|&at| at < from).is_some() {}
        if mask.next_if_eq(&from).is_some() {
            numbered.push(index);
        }
    }
}

const VERIFIED: u32 = u32::MAX;
const NO_NEXT: u32 = u32::MAX;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum EncoderOpen {
    Open,
    OverloadedReady,
    OverloadedDeferred(u32),
    Rejected,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SparseState {
    Open,
    Over { head: u32, tail: u32, queued: bool },
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum DeferredIndex {
    #[default]
    None,
    Single(u32),
    Multi,
}

#[derive(Debug, Default)]
pub(super) struct EncoderClasses {
    open: ClassBits,
    member: ClassBits,
    over: ClassBits,
    wanted: ClassBits,
    over_heads: Vec<(u32, u32)>,
    far_open: Vec<u32>,
    far_member: Vec<u32>,
    far_over: Vec<u32>,
    far_wanted: Vec<u32>,
    far_states: FxHashMap<u32, SparseState>,
    opened: Vec<u32>,
    overloaded: Vec<u32>,
    over_classes: Vec<(u32, u32, u32)>,
    single_head: (u32, u32),
    deferred_index: DeferredIndex,
    widens: bool,
    over_dense: bool,
    has_deferred: bool,
    #[cfg(test)]
    deferred_visits: AtomicUsize,
    #[cfg(test)]
    deferred_index_writes: usize,
}

impl EncoderClasses {
    /// Membership is read over every encoder even under `places`: it says what the model takes,
    /// and a place only what this request may reach. `deferred_prefills` enables lazy chain
    /// indexing only for unopen caller-allowed prefill classes when row-wise deferred diagnosis
    /// may run.
    #[inline(always)]
    pub(super) fn read(
        &mut self,
        encoders: &[Candidate],
        facts: &[EncoderFacts],
        places: Option<&[u32]>,
        deferred_prefills: Option<(&[u32], Option<&[u32]>)>,
        takes: impl Fn(usize, &Candidate, EncoderFacts) -> bool,
        classify: impl Fn(&Candidate, bool) -> EncoderOpen,
    ) -> bool {
        let width = encoders.len() + 1;
        self.open.reset(width);
        self.member.reset(width);
        self.far_open.clear();
        self.far_member.clear();
        self.far_over.clear();
        self.far_states.clear();
        let mut any_member = false;
        self.opened.clear();
        self.overloaded.clear();
        self.over_classes.clear();
        self.single_head = (NO_NEXT, NO_NEXT);
        self.deferred_index = DeferredIndex::None;
        #[cfg(test)]
        {
            *self.deferred_visits.get_mut() = 0;
            self.deferred_index_writes = 0;
        }
        let word_cap = self.open.words().len();
        let (mut over_reset, mut over_only, mut has_deferred) = (false, 0u32, false);
        let mut pending_prefills = deferred_prefills;
        let mut allowed = places.inspect(|p| super::places::debug_assert_ascending(p));
        for (at, (row, of)) in (0u32..).zip(encoders.iter().zip(facts)) {
            let reached = allowed.as_mut().is_none_or(|rest| {
                while let Some((_, tail)) = rest.split_first().filter(|(&p, _)| p < at) {
                    *rest = tail;
                }
                rest.first() == Some(&at)
            });
            if of.class != 0 && takes(at as usize, row, *of) {
                any_member = true;
                if !self.member.insert(of.class) {
                    self.far_member.push(of.class);
                }
                if !reached {
                    continue;
                }
                let dense = (of.class as usize / 64) < word_cap;
                let was_open = if dense {
                    self.open.has(of.class)
                } else {
                    !self.far_states.is_empty()
                        && matches!(self.far_states.get(&of.class), Some(SparseState::Open))
                };
                let state = classify(row, !was_open);
                if matches!(state, EncoderOpen::Open) {
                    self.opened.push(at);
                    if !was_open {
                        if dense {
                            self.open.insert(of.class);
                            if over_reset && self.over.remove(of.class) {
                                over_only -= 1;
                            }
                        } else {
                            self.far_open.push(of.class);
                            if self
                                .far_states
                                .insert(of.class, SparseState::Open)
                                .is_some()
                            {
                                over_only -= 1;
                            }
                        }
                        match self.deferred_index {
                            DeferredIndex::Single(wanted) if wanted == of.class => {
                                self.deferred_index = DeferredIndex::None;
                            }
                            DeferredIndex::Multi if self.wanted_has(of.class) => {
                                self.deferred_index = DeferredIndex::None;
                            }
                            _ => {}
                        }
                    }
                } else if !was_open {
                    let skip = match state {
                        EncoderOpen::OverloadedReady => VERIFIED,
                        EncoderOpen::OverloadedDeferred(skip) => {
                            debug_assert!(skip < VERIFIED);
                            skip
                        }
                        EncoderOpen::Open | EncoderOpen::Rejected => continue,
                    };
                    let idx = self.overloaded.len() as u32;
                    debug_assert!(idx < NO_NEXT);
                    if let Some((prefill_classes, prefill_places)) = pending_prefills.take() {
                        self.init_deferred_index(width, word_cap, prefill_classes, prefill_places);
                    }
                    if dense {
                        if !over_reset {
                            self.over.reset(width);
                            over_reset = true;
                        }
                        let first_for_class = !self.over.has(of.class);
                        if first_for_class {
                            over_only += 1;
                            self.over.insert(of.class);
                        }
                        match self.deferred_index {
                            DeferredIndex::Single(wanted) if wanted == of.class => {
                                self.push_single(idx);
                            }
                            DeferredIndex::Multi if self.wanted_has(of.class) => {
                                self.push_multi_dense(word_cap, of.class, idx, first_for_class);
                            }
                            _ => {}
                        }
                    } else {
                        let link_sparse = self.deferred_index == DeferredIndex::Multi
                            && self.wanted_has(of.class);
                        match self.far_states.entry(of.class) {
                            Entry::Occupied(mut entry) => {
                                if link_sparse {
                                    if let SparseState::Over { head, tail, .. } = entry.get_mut() {
                                        debug_assert_ne!(*head, NO_NEXT);
                                        self.over_classes[*tail as usize].2 = idx;
                                        *tail = idx;
                                        #[cfg(test)]
                                        {
                                            self.deferred_index_writes += 1;
                                        }
                                    }
                                }
                            }
                            Entry::Vacant(entry) => {
                                let (head, tail) = if link_sparse {
                                    #[cfg(test)]
                                    {
                                        self.deferred_index_writes += 1;
                                    }
                                    (idx, idx)
                                } else {
                                    (NO_NEXT, NO_NEXT)
                                };
                                entry.insert(SparseState::Over {
                                    head,
                                    tail,
                                    queued: false,
                                });
                                over_only += 1;
                            }
                        }
                        if self.deferred_index == DeferredIndex::Single(of.class) {
                            self.push_single(idx);
                        }
                    }
                    has_deferred |= skip != VERIFIED;
                    self.overloaded.push(at);
                    self.over_classes.push((of.class, skip, NO_NEXT));
                }
            }
        }
        self.far_open.sort_unstable();
        self.far_member.sort_unstable();
        self.over_dense = over_reset;
        self.has_deferred = has_deferred && over_only > 0;
        self.widens = over_only > 0;
        any_member
    }

    #[cold]
    #[inline(never)]
    fn init_deferred_index(
        &mut self,
        width: usize,
        word_cap: usize,
        prefill_classes: &[u32],
        prefill_places: Option<&[u32]>,
    ) {
        let (open, far_states, wanted, far_wanted) = (
            &self.open,
            &self.far_states,
            &mut self.wanted,
            &mut self.far_wanted,
        );
        let mut single = 0u32;
        let mut multi = false;
        let mut record = |pc: u32| -> bool {
            if pc == 0 {
                return false;
            }
            let is_open = if (pc as usize / 64) < word_cap {
                open.has(pc)
            } else {
                !far_states.is_empty() && matches!(far_states.get(&pc), Some(SparseState::Open))
            };
            if is_open {
                return true;
            }
            if !multi {
                if single == 0 || single == pc {
                    single = pc;
                    return false;
                }
                multi = true;
                wanted.reset(width);
                far_wanted.clear();
                if !wanted.insert(single) {
                    far_wanted.push(single);
                }
            }
            if !wanted.insert(pc) {
                far_wanted.push(pc);
            }
            false
        };
        let any_open = if let Some(stated) = prefill_places {
            super::places::debug_assert_ascending(stated);
            stated
                .iter()
                .copied()
                .take_while(|&at| (at as usize) < prefill_classes.len())
                .any(|at| record(prefill_classes[at as usize]))
        } else {
            prefill_classes.iter().copied().any(record)
        };
        if any_open || single == 0 {
            self.deferred_index = DeferredIndex::None;
            return;
        }
        if multi {
            if !far_wanted.is_empty() {
                far_wanted.sort_unstable();
                far_wanted.dedup();
            }
            self.deferred_index = DeferredIndex::Multi;
        } else {
            self.deferred_index = DeferredIndex::Single(single);
        }
    }

    #[cold]
    #[inline(never)]
    fn push_single(&mut self, idx: u32) {
        if self.single_head.0 == NO_NEXT {
            self.single_head = (idx, idx);
        } else {
            self.over_classes[self.single_head.1 as usize].2 = idx;
            self.single_head.1 = idx;
        }
        #[cfg(test)]
        {
            self.deferred_index_writes += 1;
        }
    }

    #[cold]
    #[inline(never)]
    fn push_multi_dense(&mut self, word_cap: usize, class: u32, idx: u32, first_for_class: bool) {
        let over_cap = word_cap * 64;
        if self.over_heads.len() < over_cap {
            self.over_heads.resize(over_cap, (NO_NEXT, NO_NEXT));
        }
        if first_for_class {
            self.over_heads[class as usize] = (idx, idx);
        } else {
            let (_, tail) = &mut self.over_heads[class as usize];
            self.over_classes[*tail as usize].2 = idx;
            *tail = idx;
        }
        #[cfg(test)]
        {
            self.deferred_index_writes += 1;
        }
    }

    fn wanted_has(&self, class: u32) -> bool {
        holds(&self.wanted, &self.far_wanted, class)
    }

    /// `open_tail` runs deferred lifted hard-filter checks on recorded encoders.
    #[cold]
    #[inline(never)]
    pub(super) fn read_lifted(
        &mut self,
        encoders: &[Candidate],
        open_tail: impl Fn(&Candidate, u32) -> bool,
    ) -> bool {
        self.widens = false;
        self.over_dense = false;
        self.has_deferred = false;
        self.deferred_index = DeferredIndex::None;
        self.single_head = (NO_NEXT, NO_NEXT);
        self.far_over.clear();
        for (at, (class, skip, _)) in self.overloaded.drain(..).zip(self.over_classes.drain(..)) {
            let kept = encoders
                .get(at as usize)
                .is_some_and(|row| skip == VERIFIED || open_tail(row, skip));
            if kept {
                self.opened.push(at);
                if !self.open.insert(class) {
                    self.far_open.push(class);
                }
            }
        }
        self.far_open.sort_unstable();
        self.far_open.dedup();
        self.any_open()
    }

    /// Evaluates any deferred lifted hard filters once over overloaded encoders outside `open()`;
    /// leaves `open()` and `opened()` intact.
    #[cold]
    #[inline(never)]
    pub(super) fn widen_overloaded(
        &mut self,
        encoders: &[Candidate],
        open_tail: impl Fn(&Candidate, u32) -> bool,
    ) -> bool {
        self.widens = false;
        self.over_dense = false;
        self.has_deferred = false;
        self.deferred_index = DeferredIndex::None;
        self.single_head = (NO_NEXT, NO_NEXT);
        self.far_over.clear();
        let (open_words, far_open) = (self.open.words(), &self.far_open);
        let (over, far_over, over_dense) =
            (&mut self.over, &mut self.far_over, &mut self.over_dense);
        let (mut any, mut classes) = (false, self.over_classes.drain(..));
        self.overloaded.retain(|&at| {
            let (class, skip, _) = classes.next().unwrap_or((0, VERIFIED, NO_NEXT));
            let keep = !holds_in(open_words, far_open, class)
                && encoders
                    .get(at as usize)
                    .is_some_and(|row| skip == VERIFIED || open_tail(row, skip));
            if keep {
                any = true;
                if (class as usize / 64) < open_words.len() {
                    if !*over_dense {
                        over.reset(open_words.len() * 64);
                        *over_dense = true;
                    }
                    over.insert(class);
                } else {
                    far_over.push(class);
                }
            }
            keep
        });
        far_over.sort_unstable();
        far_over.dedup();
        any
    }

    pub(super) fn can_widen(&self) -> bool {
        self.widens
    }

    pub(super) fn has_deferred(&self) -> bool {
        self.has_deferred
    }

    /// Whether `read` recorded an overloaded encoder of `class` outside `open()`.
    pub(super) fn over_holds(&self, class: u32) -> bool {
        if (class as usize / 64) < self.open.words().len() {
            self.over_dense && self.over.has(class)
        } else {
            matches!(
                self.far_states.get(&class),
                Some(SparseState::Over { queued: false, .. })
            )
        }
    }

    /// Whether widening serves `class` when every recorded encoder is verified. With deferred
    /// filters it returns `false`, queues `class` in `far_over` for `admits_matched_deferred`, and
    /// clears `over`/`far_states`; do not read them or `serves_widened` before `widen_overloaded`.
    pub(super) fn note_over_match(&mut self, class: u32) -> bool {
        if !self.has_deferred {
            return self.over_holds(class);
        }
        let dense = (class as usize / 64) < self.open.words().len();
        let matched = if dense {
            self.over_dense && self.over.remove(class)
        } else {
            match self.far_states.get_mut(&class) {
                Some(SparseState::Over { queued, .. }) if !*queued => {
                    *queued = true;
                    true
                }
                _ => false,
            }
        };
        if matched {
            self.far_over.push(class);
        }
        false
    }

    #[cold]
    #[inline(never)]
    pub(super) fn admits_matched_deferred(
        &self,
        encoders: &[Candidate],
        row_wise: bool,
        open_tail: impl Fn(&Candidate, u32) -> bool,
    ) -> bool {
        #[cfg(test)]
        self.deferred_visits.store(0, Ordering::Relaxed);
        if !self.has_deferred || self.far_over.is_empty() || self.over_classes.is_empty() {
            return false;
        }
        let admits = |at: u32, skip: u32| {
            encoders
                .get(at as usize)
                .is_some_and(|row| skip == VERIFIED || open_tail(row, skip))
        };
        let word_cap = self.open.words().len();
        if row_wise {
            for &class in &self.far_over {
                let mut cur = match self.deferred_index {
                    DeferredIndex::Single(wanted) if wanted == class => self.single_head.0,
                    DeferredIndex::Multi => {
                        if (class as usize / 64) < word_cap {
                            if self.wanted.has(class) {
                                self.over_heads
                                    .get(class as usize)
                                    .map_or(NO_NEXT, |&(head, _)| head)
                            } else {
                                NO_NEXT
                            }
                        } else {
                            match self.far_states.get(&class) {
                                Some(&SparseState::Over { head, .. }) => head,
                                _ => NO_NEXT,
                            }
                        }
                    }
                    _ => NO_NEXT,
                };
                while cur != NO_NEXT {
                    #[cfg(test)]
                    self.deferred_visits.fetch_add(1, Ordering::Relaxed);
                    let idx = cur as usize;
                    let at = self.overloaded[idx];
                    let (recorded, skip, next) = self.over_classes[idx];
                    debug_assert_eq!(recorded, class);
                    if admits(at, skip) {
                        return true;
                    }
                    cur = next;
                }
            }
            return false;
        }
        // Non-row-wise filters must see the exact same ordered inputs as `widen_overloaded`.
        let (open_words, far_open) = (self.open.words(), &self.far_open);
        for (&at, &(class, skip, _)) in self.overloaded.iter().zip(&self.over_classes) {
            if holds_in(open_words, far_open, class) {
                continue;
            }
            #[cfg(test)]
            self.deferred_visits.fetch_add(1, Ordering::Relaxed);
            if admits(at, skip) {
                let matched = if (class as usize / 64) < word_cap {
                    !self.over.has(class)
                } else {
                    matches!(
                        self.far_states.get(&class),
                        Some(SparseState::Over { queued: true, .. })
                    )
                };
                if matched {
                    return true;
                }
            }
        }
        false
    }

    pub(super) fn serves_widened(&self, class: u32) -> bool {
        self.open().holds(class)
            || (self.over_dense && self.over.has(class))
            || self.far_over.binary_search(&class).is_ok()
    }

    #[inline(always)]
    pub(super) fn any_open(&self) -> bool {
        !self.opened.is_empty()
    }

    #[inline(always)]
    pub(super) fn serves(&self, class: u32) -> bool {
        holds(&self.member, &self.far_member, class)
    }

    #[inline(always)]
    pub(super) fn open(&self) -> OpenClasses<'_> {
        OpenClasses {
            words: self.open.words(),
            far: &self.far_open,
        }
    }

    #[inline(always)]
    pub(super) fn every_open(&self, classes: &[u32]) -> bool {
        let open = self.open();
        classes.iter().all(|&class| open.holds(class))
    }

    #[inline(always)]
    pub(super) fn opened(&self) -> &[u32] {
        &self.opened
    }

    pub(super) fn overloaded(&self) -> &[u32] {
        &self.overloaded
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct OpenClasses<'a> {
    words: &'a [u64],
    far: &'a [u32],
}

impl OpenClasses<'_> {
    #[inline(always)]
    pub(super) fn holds(self, class: u32) -> bool {
        holds_in(self.words, self.far, class)
    }
}

#[derive(Debug, Default)]
pub(super) struct DecodeClasses {
    registered: ClassBits,
    vision: ClassBits,
    far: Vec<u32>,
    far_vision: Vec<u32>,
}

impl DecodeClasses {
    #[inline(always)]
    pub(super) fn fill(
        &mut self,
        decodes: &[Candidate],
        fleet: usize,
        table: &PairTable<'_>,
    ) -> &Self {
        let tabled = !table.is_empty();
        let width = if tabled { table.width() } else { fleet + 1 };
        self.registered.reset(width);
        self.vision.reset(width);
        self.far.clear();
        self.far_vision.clear();
        for row in decodes.iter().filter(|row| row.pair_class != 0) {
            if self.registered.insert(row.pair_class) {
                if row.vision {
                    self.vision.insert(row.pair_class);
                }
            } else if !tabled {
                self.far.push(row.pair_class);
                if row.vision {
                    self.far_vision.push(row.pair_class);
                }
            }
        }
        self.far.sort_unstable();
        self.far_vision.sort_unstable();
        self
    }

    #[inline(always)]
    pub(super) fn holds(&self, class: u32) -> bool {
        holds(&self.registered, &self.far, class)
    }

    #[inline(always)]
    pub(super) fn holds_vision(&self, class: u32) -> bool {
        holds(&self.vision, &self.far_vision, class)
    }
}

#[inline(always)]
fn holds(classes: &ClassBits, far: &[u32], class: u32) -> bool {
    holds_in(classes.words(), far, class)
}

#[inline(always)]
fn holds_in(words: &[u64], far: &[u32], class: u32) -> bool {
    ClassBits::has_in(words, class) || (!far.is_empty() && far_holds(far, class))
}

#[cold]
#[inline(never)]
fn far_holds(far: &[u32], class: u32) -> bool {
    far.binary_search(&class).is_ok()
}
