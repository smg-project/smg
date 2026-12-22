//! An encoder hands an encoded item to the prefills that state the same end of the handoff; a
//! class's number is a name inside one derivation: never compare it across two, never keep it.

#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering};
use std::{cmp::Reverse, collections::BinaryHeap};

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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum EncoderOpen {
    Open,
    OverloadedReady,
    OverloadedDeferred(u32),
    Rejected,
}

#[derive(Debug, Default)]
pub(super) struct EncoderClasses {
    open: ClassBits,
    member: ClassBits,
    over: ClassBits,
    far_open: Vec<u32>,
    far_member: Vec<u32>,
    far_over: Vec<u32>,
    far_states: FxHashMap<u32, bool>,
    opened: Vec<u32>,
    overloaded: Vec<u32>,
    over_classes: Vec<(u32, u32)>,
    deferred_merge: BinaryHeap<Reverse<(u32, u32, u32, u32)>>,
    widens: bool,
    over_dense: bool,
    has_deferred: bool,
    #[cfg(test)]
    deferred_visits: AtomicUsize,
}

impl EncoderClasses {
    /// Membership is read over every encoder even under `places`: it says what the model takes,
    /// and a place only what this request may reach.
    #[inline(always)]
    pub(super) fn read(
        &mut self,
        encoders: &[Candidate],
        facts: &[EncoderFacts],
        places: Option<&[u32]>,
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
        #[cfg(test)]
        {
            *self.deferred_visits.get_mut() = 0;
        }
        let word_cap = self.open.words().len();
        let (mut over_reset, mut over_only, mut has_deferred) = (false, 0u32, false);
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
                    !self.far_states.is_empty() && self.far_states.get(&of.class) == Some(&true)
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
                            if self.far_states.insert(of.class, true) == Some(false) {
                                over_only -= 1;
                            }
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
                    if dense {
                        if !over_reset {
                            self.over.reset(width);
                            over_reset = true;
                        }
                        over_only += u32::from(!self.over.has(of.class));
                        self.over.insert(of.class);
                    } else if self.far_states.insert(of.class, false).is_none() {
                        over_only += 1;
                    }
                    has_deferred |= skip != VERIFIED;
                    self.overloaded.push(at);
                    self.over_classes.push((of.class, skip));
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
        self.far_over.clear();
        for (at, (class, skip)) in self.overloaded.drain(..).zip(self.over_classes.drain(..)) {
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
        self.far_over.clear();
        let (open_words, far_open) = (self.open.words(), &self.far_open);
        let (over, far_over, over_dense) =
            (&mut self.over, &mut self.far_over, &mut self.over_dense);
        let (mut any, mut classes) = (false, self.over_classes.drain(..));
        self.overloaded.retain(|&at| {
            let (class, skip) = classes.next().unwrap_or((0, VERIFIED));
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
            self.far_states.get(&class) == Some(&false)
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
            self.far_states
                .get_mut(&class)
                .is_some_and(|open| !std::mem::replace(open, true))
        };
        if matched {
            self.far_over.push(class);
        }
        false
    }

    #[cold]
    #[inline(never)]
    pub(super) fn admits_matched_deferred(
        &mut self,
        encoders: &[Candidate],
        classes: Option<&EncodeClasses>,
        open_tail: impl Fn(&Candidate, u32) -> bool,
    ) -> bool {
        #[cfg(test)]
        self.deferred_visits.store(0, Ordering::Relaxed);
        if self.far_over.is_empty() || self.overloaded.is_empty() {
            return false;
        }
        let admits = |at: u32, skip: u32| {
            encoders
                .get(at as usize)
                .is_some_and(|row| skip == VERIFIED || open_tail(row, skip))
        };
        let listed = classes.filter(|c| {
            c.classes() > 0 && self.far_over.iter().all(|&cl| cl >= 1 && cl <= c.classes())
        });
        if let Some(classes) = listed {
            if let &[class] = self.far_over.as_slice() {
                let (list, mut li, mut oi) = (classes.list(class), 0, 0);
                while let Some((at, next_li, next_oi)) =
                    next_in_overloaded(list, &self.overloaded, li, oi)
                {
                    #[cfg(test)]
                    self.deferred_visits.fetch_add(1, Ordering::Relaxed);
                    let (recorded, skip) = self.over_classes[next_oi];
                    debug_assert_eq!(recorded, class);
                    if recorded == class && admits(at, skip) {
                        return true;
                    }
                    (li, oi) = (next_li + 1, next_oi + 1);
                }
                return false;
            }
            self.deferred_merge.clear();
            for &class in &self.far_over {
                if let Some((at, li, oi)) =
                    next_in_overloaded(classes.list(class), &self.overloaded, 0, 0)
                {
                    self.deferred_merge
                        .push(Reverse((at, class, li as u32, oi as u32)));
                }
            }
            while let Some(Reverse((at, class, li, oi))) = self.deferred_merge.pop() {
                #[cfg(test)]
                self.deferred_visits.fetch_add(1, Ordering::Relaxed);
                let (recorded, skip) = self.over_classes[oi as usize];
                debug_assert_eq!(recorded, class);
                if recorded == class && admits(at, skip) {
                    return true;
                }
                if let Some((next_at, next_li, next_oi)) = next_in_overloaded(
                    classes.list(class),
                    &self.overloaded,
                    li as usize + 1,
                    oi as usize + 1,
                ) {
                    self.deferred_merge.push(Reverse((
                        next_at,
                        class,
                        next_li as u32,
                        next_oi as u32,
                    )));
                }
            }
            return false;
        }
        if self.far_over.len() > 1 {
            self.far_over.sort_unstable();
        }
        self.overloaded
            .iter()
            .zip(&self.over_classes)
            .any(|(&at, &(class, skip))| {
                #[cfg(test)]
                self.deferred_visits.fetch_add(1, Ordering::Relaxed);
                let matched = match self.far_over.as_slice() {
                    &[only] => class == only,
                    sorted => sorted.binary_search(&class).is_ok(),
                };
                matched && admits(at, skip)
            })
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

fn next_in_overloaded(
    list: &[u32],
    overloaded: &[u32],
    mut li: usize,
    mut oi: usize,
) -> Option<(u32, usize, usize)> {
    while li < list.len() && oi < overloaded.len() {
        let (at, ov) = (list[li], overloaded[oi]);
        if at == ov {
            return Some((at, li, oi));
        }
        if at < ov {
            li += list[li..].partition_point(|&p| p < ov);
        } else {
            oi += overloaded[oi..].partition_point(|&p| p < at);
        }
    }
    None
}
