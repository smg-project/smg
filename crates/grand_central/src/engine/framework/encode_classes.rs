//! An encoder hands an encoded item to the prefills that state the same end of the handoff; a
//! class's number is a name inside one derivation: never compare it across two, never keep it.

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

#[derive(Debug, Default)]
pub(super) struct EncoderClasses {
    open: ClassBits,
    member: ClassBits,
    over: ClassBits,
    far_open: Vec<u32>,
    far_member: Vec<u32>,
    far_over: Vec<u32>,
    opened: Vec<u32>,
    overloaded: Vec<u32>,
    reached: Vec<u32>,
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
        open: impl Fn(&Candidate) -> bool,
        record_overloaded: bool,
    ) -> bool {
        let width = encoders.len() + 1;
        self.open.reset(width);
        self.member.reset(width);
        self.far_open.clear();
        self.far_member.clear();
        let mut any_member = false;
        self.opened.clear();
        self.overloaded.clear();
        for (at, (row, of)) in (0u32..).zip(encoders.iter().zip(facts)) {
            if of.class != 0 && takes(at as usize, row, *of) {
                any_member = true;
                if !self.member.insert(of.class) {
                    self.far_member.push(of.class);
                }
                if open(row) {
                    self.opened.push(at);
                    if !self.open.insert(of.class) {
                        self.far_open.push(of.class);
                    }
                } else if record_overloaded && row.health.overloaded {
                    if self.overloaded.is_empty() {
                        self.over.reset(width);
                        self.far_over.clear();
                    }
                    self.overloaded.push(at);
                    if !self.over.insert(of.class) {
                        self.far_over.push(of.class);
                    }
                }
            }
        }
        if let Some(places) = places {
            self.hold(facts, width, places);
        }
        self.far_open.sort_unstable();
        self.far_member.sort_unstable();
        any_member
    }

    /// `open` is asked with the overload veto lifted over recorded overloaded encoders.
    #[cold]
    #[inline(never)]
    pub(super) fn read_lifted(
        &mut self,
        encoders: &[Candidate],
        facts: &[EncoderFacts],
        open: impl Fn(&Candidate) -> bool,
    ) -> bool {
        for at in self.overloaded.drain(..) {
            if encoders.get(at as usize).is_some_and(&open) {
                self.opened.push(at);
                let class = facts.get(at as usize).map_or(0, |of| of.class);
                if !self.open.insert(class) {
                    self.far_open.push(class);
                }
            }
        }
        self.far_open.sort_unstable();
        self.any_open()
    }

    #[cold]
    #[inline(never)]
    fn hold(&mut self, facts: &[EncoderFacts], width: usize, places: &[u32]) {
        super::places::debug_assert_ascending(places);
        self.reached.clear();
        number(&self.opened, places, &mut self.reached);
        // Both lists ascend, so a kept encoder moves to a slot at or before its own.
        let mut kept = 0;
        for &from in &self.reached {
            self.opened[kept] = self.opened[from as usize];
            kept += 1;
        }
        self.opened.truncate(kept);
        if !self.overloaded.is_empty() {
            self.reached.clear();
            number(&self.overloaded, places, &mut self.reached);
            for (kept, &from) in self.reached.iter().enumerate() {
                self.overloaded[kept] = self.overloaded[from as usize];
            }
            self.overloaded.truncate(self.reached.len());
            if !self.overloaded.is_empty() {
                self.over.reset(width);
                self.far_over.clear();
                for &at in &self.overloaded {
                    let class = facts.get(at as usize).map_or(0, |of| of.class);
                    if !self.over.insert(class) {
                        self.far_over.push(class);
                    }
                }
            }
        }
        self.open.reset(width);
        self.far_open.clear();
        for &at in &self.opened {
            let class = facts.get(at as usize).map_or(0, |of| of.class);
            if !self.open.insert(class) {
                self.far_open.push(class);
            }
        }
    }

    /// Evaluates lifted hard filters once over overloaded encoders outside `open()`; leaves
    /// `open()` and `opened()` intact.
    #[cold]
    #[inline(never)]
    pub(super) fn widen_overloaded(
        &mut self,
        encoders: &[Candidate],
        facts: &[EncoderFacts],
        open: impl Fn(&Candidate) -> bool,
    ) -> bool {
        let (open_words, far_open) = (self.open.words(), &self.far_open);
        let (over, far_over) = (&mut self.over, &mut self.far_over);
        let mut any = false;
        self.overloaded.retain(|&at| {
            let class = facts.get(at as usize).map_or(0, |of| of.class);
            let keep = !holds_in(open_words, far_open, class)
                && encoders.get(at as usize).is_some_and(&open);
            if keep {
                if !any {
                    over.reset(facts.len() + 1);
                    far_over.clear();
                    any = true;
                }
                if !over.insert(class) {
                    far_over.push(class);
                }
            }
            keep
        });
        if any {
            far_over.sort_unstable();
        }
        any
    }

    #[inline(always)]
    pub(super) fn can_widen(&self) -> bool {
        !self.overloaded.is_empty() && self.over_has_unopened()
    }

    #[cold]
    #[inline(never)]
    fn over_has_unopened(&self) -> bool {
        self.over
            .words()
            .iter()
            .zip(self.open.words())
            .any(|(&over, &open)| (over & !open) != 0)
            || self
                .far_over
                .iter()
                .any(|&class| !holds_in(self.open.words(), &self.far_open, class))
    }

    #[inline(always)]
    pub(super) fn serves_widened(&self, class: u32) -> bool {
        self.open().holds(class) || holds(&self.over, &self.far_over, class)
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

    #[inline(always)]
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
