//! An encoder hands an encoded item to the prefills that state the same end of the handoff; a
//! class's number is a name inside one derivation: never compare it across two, never keep it.

use std::collections::hash_map::Entry;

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
    prefill_bits: Box<[u64]>,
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
        let mut prefill_bits = Vec::new();
        let naming = prefills
            .into_iter()
            .map(|member| {
                let named = end(&member, Part::Prefill).and_then(|end| numbers.get(&end));
                let class = named.copied().unwrap_or(0);
                if class != 0 {
                    if prefill_bits.is_empty() {
                        prefill_bits.resize((forms.len() + 1).div_ceil(64), 0u64);
                    }
                    prefill_bits[class as usize / 64] |= 1u64 << (class % 64);
                }
                class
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
            prefill_bits: prefill_bits.into_boxed_slice(),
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

    /// Dense bitset of classes named by at least one prefill in this derivation; empty when none.
    pub(super) fn prefill_bits(&self) -> &[u64] {
        &self.prefill_bits
    }

    /// The bytes the classes hold.
    pub fn bytes(&self) -> usize {
        size_of_val(&*self.encoders)
            + size_of_val(&*self.prefills)
            + size_of_val(&*self.ends)
            + size_of_val(&*self.listed)
            + size_of_val(&*self.forms)
            + size_of_val(&*self.prefill_bits)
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
const INLINE_DENSE_HEADS: usize = 64;
const INLINE_REACH_WORDS: usize = 4;
const INLINE_REACH_BITS: usize = INLINE_REACH_WORDS * 64;
const INLINE_REACH_FAR: usize = 4;

#[derive(Clone, Copy)]
pub(super) enum PrefillReach<'a> {
    None,
    Bits(&'a [u64]),
    One(u32),
    Two(u32, u32),
    Inline {
        dense: [u64; INLINE_REACH_WORDS],
        far: [u32; INLINE_REACH_FAR],
        far_len: u8,
    },
    All,
}

impl PrefillReach<'_> {
    fn from_slice(prefill_classes: &[u32]) -> (Self, bool, bool) {
        let mut reach = Self::None;
        let mut has_zero = false;
        let insert_inline = |dense: &mut [u64; INLINE_REACH_WORDS],
                             far: &mut [u32; INLINE_REACH_FAR],
                             far_len: &mut u8,
                             class: u32|
         -> bool {
            let c = class as usize;
            if c < INLINE_REACH_BITS {
                dense[c / 64] |= 1u64 << (c % 64);
                true
            } else {
                let len = usize::from(*far_len);
                if far[..len].contains(&class) {
                    true
                } else if len < INLINE_REACH_FAR {
                    far[len] = class;
                    *far_len += 1;
                    true
                } else {
                    false
                }
            }
        };
        for &c in prefill_classes {
            if c == 0 {
                has_zero = true;
                continue;
            }
            match &mut reach {
                Self::None => reach = Self::One(c),
                Self::One(a) if *a == c => {}
                Self::One(a) => reach = Self::Two(*a, c),
                Self::Two(a, b) if *a == c || *b == c => {}
                Self::Two(a, b) => {
                    let (a, b) = (*a, *b);
                    let mut dense = [0u64; INLINE_REACH_WORDS];
                    let mut far = [0u32; INLINE_REACH_FAR];
                    let mut far_len = 0u8;
                    if insert_inline(&mut dense, &mut far, &mut far_len, a)
                        && insert_inline(&mut dense, &mut far, &mut far_len, b)
                        && insert_inline(&mut dense, &mut far, &mut far_len, c)
                    {
                        reach = Self::Inline {
                            dense,
                            far,
                            far_len,
                        };
                    } else {
                        return (Self::All, has_zero, false);
                    }
                }
                Self::Inline {
                    dense,
                    far,
                    far_len,
                } => {
                    if !insert_inline(dense, far, far_len, c) {
                        return (Self::All, has_zero, false);
                    }
                }
                Self::Bits(_) | Self::All => return (Self::All, has_zero, false),
            }
        }
        (reach, has_zero, true)
    }

    #[inline(always)]
    fn tracks(self) -> bool {
        !matches!(self, Self::None)
    }

    #[inline(always)]
    fn holds(self, class: u32) -> bool {
        match self {
            Self::None => false,
            Self::Bits(words) => ClassBits::has_in(words, class),
            Self::One(only) => class == only,
            Self::Two(a, b) => class == a || class == b,
            Self::Inline {
                dense,
                far,
                far_len,
            } => {
                let c = class as usize;
                if c < INLINE_REACH_BITS {
                    (dense[c / 64] >> (c % 64)) & 1 == 1
                } else {
                    far[..usize::from(far_len)].contains(&class)
                }
            }
            Self::All => true,
        }
    }

    /// True only when `class` is known to be named by at least one prefill in the generation.
    #[inline(always)]
    fn holds_exact(self, class: u32) -> bool {
        match self {
            Self::None | Self::All => false,
            Self::Bits(words) => ClassBits::has_in(words, class),
            Self::One(only) => class == only,
            Self::Two(a, b) => class == a || class == b,
            Self::Inline { .. } => self.holds(class),
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct DeferredPlan<'a> {
    derived: Option<&'a EncodeClasses>,
    reach: PrefillReach<'a>,
    exact_prefills: bool,
    has_zero: bool,
    open_stops: bool,
}

impl<'a> DeferredPlan<'a> {
    pub(super) const fn none() -> Self {
        Self {
            derived: None,
            reach: PrefillReach::None,
            exact_prefills: false,
            has_zero: false,
            open_stops: false,
        }
    }

    pub(super) fn for_pass(
        classes: Option<&'a EncodeClasses>,
        prefill_classes: &[u32],
        prefill_places: Option<&[u32]>,
        encoders_len: usize,
    ) -> Self {
        let derived = classes.filter(|c| c.classes() > 0 && c.encoders().len() == encoders_len);
        let (reach, has_zero, exact_prefills) =
            if let Some(c) = derived.filter(|c| c.prefills().len() == prefill_classes.len()) {
                debug_assert_eq!(c.prefills(), prefill_classes);
                let reach = if c.prefill_bits().is_empty() {
                    PrefillReach::None
                } else {
                    PrefillReach::Bits(c.prefill_bits())
                };
                (reach, false, false)
            } else {
                PrefillReach::from_slice(prefill_classes)
            };
        Self {
            derived,
            reach,
            exact_prefills,
            has_zero,
            open_stops: prefill_places.is_none(),
        }
    }

    #[inline(always)]
    pub(super) fn all_open(&self, encoders: &EncoderClasses) -> Option<bool> {
        if !self.exact_prefills {
            return None;
        }
        if self.has_zero {
            return Some(false);
        }
        let open = encoders.open();
        let all = match self.reach {
            PrefillReach::None => true,
            PrefillReach::One(only) => open.holds(only),
            PrefillReach::Two(a, b) => open.holds(a) && open.holds(b),
            PrefillReach::Inline {
                dense,
                far,
                far_len,
            } => {
                let mut ok = far[..usize::from(far_len)].iter().all(|&c| open.holds(c));
                if ok {
                    for (i, &w) in dense.iter().enumerate() {
                        if w == 0 {
                            continue;
                        }
                        if let Some(&ow) = open.words.get(i) {
                            if (w & !ow) != 0 {
                                ok = false;
                                break;
                            }
                        } else {
                            let mut rem = w;
                            while rem != 0 {
                                let bit = rem.trailing_zeros();
                                rem &= rem - 1;
                                if !far_holds(open.far, (i as u32) * 64 + bit) {
                                    ok = false;
                                    break;
                                }
                            }
                            if !ok {
                                break;
                            }
                        }
                    }
                }
                ok
            }
            PrefillReach::Bits(_) | PrefillReach::All => return None,
        };
        Some(all)
    }

    #[cfg(test)]
    pub(super) fn all(classes: Option<&'a EncodeClasses>) -> Self {
        Self {
            derived: classes.filter(|c| c.classes() > 0),
            reach: PrefillReach::All,
            exact_prefills: false,
            has_zero: false,
            open_stops: false,
        }
    }
}

#[derive(Debug)]
struct DenseHeads {
    bits_inline: u64,
    inline: [(u32, u32); INLINE_DENSE_HEADS],
    bits_spill: Vec<u64>,
    spill: Vec<(u32, u32)>,
}

impl Default for DenseHeads {
    fn default() -> Self {
        Self {
            bits_inline: 0,
            inline: [(NO_NEXT, NO_NEXT); INLINE_DENSE_HEADS],
            bits_spill: Vec::new(),
            spill: Vec::new(),
        }
    }
}

impl DenseHeads {
    #[inline(always)]
    fn reset(&mut self) {
        self.bits_inline = 0;
        if !self.bits_spill.is_empty() {
            self.bits_spill.fill(0);
        }
    }

    #[inline(always)]
    fn push(&mut self, class: u32, idx: u32, over_classes: &mut [(u32, u32, u32)]) {
        let c = class as usize;
        if c < INLINE_DENSE_HEADS {
            let bit = 1u64 << c;
            if self.bits_inline & bit == 0 {
                self.bits_inline |= bit;
                self.inline[c] = (idx, idx);
            } else {
                let (_, tail) = &mut self.inline[c];
                over_classes[*tail as usize].2 = idx;
                *tail = idx;
            }
        } else {
            self.push_spill(c - INLINE_DENSE_HEADS, idx, over_classes);
        }
    }

    #[cold]
    #[inline(never)]
    fn push_spill(&mut self, slot: usize, idx: u32, over_classes: &mut [(u32, u32, u32)]) {
        let word = slot / 64;
        if self.bits_spill.len() <= word {
            self.bits_spill.resize(word + 1, 0);
        }
        if self.spill.len() <= slot {
            self.spill.resize((word + 1) * 64, (NO_NEXT, NO_NEXT));
        }
        let bit = 1u64 << (slot % 64);
        if self.bits_spill[word] & bit == 0 {
            self.bits_spill[word] |= bit;
            self.spill[slot] = (idx, idx);
        } else {
            let (_, tail) = &mut self.spill[slot];
            over_classes[*tail as usize].2 = idx;
            *tail = idx;
        }
    }

    #[inline(always)]
    fn head(&self, class: u32) -> u32 {
        let c = class as usize;
        if c < INLINE_DENSE_HEADS {
            if self.bits_inline & (1u64 << c) != 0 {
                self.inline[c].0
            } else {
                NO_NEXT
            }
        } else {
            let slot = c - INLINE_DENSE_HEADS;
            let has = self
                .bits_spill
                .get(slot / 64)
                .is_some_and(|&w| w & (1u64 << (slot % 64)) != 0);
            if has {
                self.spill[slot].0
            } else {
                NO_NEXT
            }
        }
    }
}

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

#[derive(Debug, Default)]
pub(super) struct EncoderClasses {
    open: ClassBits,
    member: ClassBits,
    over: ClassBits,
    dense_heads: DenseHeads,
    far_open: Vec<u32>,
    far_member: Vec<u32>,
    far_over: Vec<u32>,
    far_states: FxHashMap<u32, SparseState>,
    opened: Vec<u32>,
    overloaded: Vec<u32>,
    over_classes: Vec<(u32, u32, u32)>,
    widens: bool,
    over_dense: bool,
    has_deferred: bool,
    dense_prefix: u32,
    single_run_class: u32,
    single_run_start: u32,
    single_run_end: u32,
    dense_heads_valid: bool,
    #[cfg(debug_assertions)]
    row_wise_tracked: bool,
    #[cfg(debug_assertions)]
    open_stopped: bool,
    #[cfg(test)]
    deferred_visits: usize,
    #[cfg(test)]
    deferred_setup_writes: usize,
    #[cfg(test)]
    deferred_setup_probes: usize,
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
        deferred: DeferredPlan<'_>,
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
        self.dense_prefix = 0;
        self.single_run_class = 0;
        self.single_run_start = 0;
        self.single_run_end = 0;
        self.dense_heads_valid = false;
        let mut reach = deferred.reach;
        let derived = deferred
            .derived
            .filter(|c| c.encoders().len() == encoders.len());
        let has_derived = derived.is_some();
        let mut dense_need_direct = reach.tracks() && !has_derived;
        let mut dense_prefix = 0u32;
        let mut single_run_class = 0u32;
        let mut single_run_start = 0u32;
        let mut single_run_end = 0u32;
        let mut single_run_open = false;
        let mut need_backfill_from = NO_NEXT;
        #[cfg(debug_assertions)]
        {
            self.row_wise_tracked = reach.tracks();
            self.open_stopped = false;
        }
        #[cfg(test)]
        {
            self.deferred_visits = 0;
            self.deferred_setup_writes = 0;
            self.deferred_setup_probes = 0;
        }
        let word_cap = self.open.words().len();
        let (mut over_reset, mut over_only, mut has_deferred) = (false, 0u32, false);
        let mut allowed = places.inspect(|p| super::places::debug_assert_ascending(p));
        for (at, (row, of)) in (0u32..).zip(encoders.iter().zip(facts)) {
            #[cfg(debug_assertions)]
            if let Some(d) = derived {
                debug_assert_eq!(
                    d.encoders()[at as usize],
                    of.class,
                    "EncodePool::classes must match EncodePool::facts at encoder {at}"
                );
            }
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
                let dense = (of.class as usize / 64) < word_cap;
                if !reached {
                    if !dense_need_direct
                        && dense
                        && reach.holds(of.class)
                        && !self.open.has(of.class)
                    {
                        dense_prefix = self.overloaded.len() as u32;
                        dense_need_direct = true;
                    }
                    continue;
                }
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
                        if single_run_open && single_run_class == of.class {
                            single_run_class = 0;
                            single_run_start = 0;
                            single_run_end = 0;
                            single_run_open = false;
                        }
                        if deferred.open_stops && reach.holds_exact(of.class) {
                            reach = PrefillReach::None;
                            dense_need_direct = false;
                            dense_prefix = 0;
                            single_run_class = 0;
                            single_run_start = 0;
                            single_run_end = 0;
                            single_run_open = false;
                            need_backfill_from = NO_NEXT;
                            #[cfg(debug_assertions)]
                            {
                                self.open_stopped = true;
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
                        EncoderOpen::Open | EncoderOpen::Rejected => {
                            if !dense_need_direct && dense && reach.holds(of.class) {
                                dense_prefix = self.overloaded.len() as u32;
                                dense_need_direct = true;
                            }
                            continue;
                        }
                    };
                    debug_assert!(self.overloaded.len() < NO_NEXT as usize);
                    let idx = self.overloaded.len() as u32;
                    let gapped = self.overloaded.last().is_some_and(|&prev| prev + 1 != at);
                    if !dense_need_direct && reach.tracks() && gapped {
                        dense_prefix = idx;
                        dense_need_direct = true;
                    }
                    if !has_deferred && skip != VERIFIED {
                        has_deferred = true;
                        if reach.tracks() && need_backfill_from != NO_NEXT {
                            debug_assert!(
                                need_backfill_from >= dense_prefix
                                    && need_backfill_from >= single_run_end
                            );
                            self.backfill_deferred(need_backfill_from as usize, word_cap, reach);
                            need_backfill_from = NO_NEXT;
                        }
                    }
                    if single_run_open && single_run_class != of.class {
                        single_run_open = false;
                    }
                    if dense {
                        if !over_reset {
                            self.over.reset(width);
                            over_reset = true;
                        }
                        if !self.over.has(of.class) {
                            over_only += 1;
                            self.over.insert(of.class);
                        }
                        if dense_need_direct && reach.holds(of.class) {
                            if single_run_open && single_run_class == of.class {
                                single_run_end = idx + 1;
                            } else if single_run_class == 0 {
                                single_run_class = of.class;
                                single_run_start = idx;
                                single_run_end = idx + 1;
                                single_run_open = true;
                            } else if has_deferred {
                                if !self.dense_heads_valid {
                                    self.dense_heads.reset();
                                    self.dense_heads_valid = true;
                                }
                                self.dense_heads.push(of.class, idx, &mut self.over_classes);
                                #[cfg(test)]
                                {
                                    self.deferred_setup_writes += 1;
                                }
                            } else if need_backfill_from == NO_NEXT {
                                need_backfill_from = idx;
                            }
                        }
                    } else {
                        let in_single = if reach.holds(of.class) {
                            if single_run_open && single_run_class == of.class {
                                single_run_end = idx + 1;
                                true
                            } else if single_run_class == 0 {
                                single_run_class = of.class;
                                single_run_start = idx;
                                single_run_end = idx + 1;
                                single_run_open = true;
                                true
                            } else {
                                false
                            }
                        } else {
                            false
                        };
                        match self.far_states.entry(of.class) {
                            Entry::Vacant(entry) => {
                                let (head, tail) = if in_single || !reach.holds(of.class) {
                                    (NO_NEXT, NO_NEXT)
                                } else if has_deferred {
                                    (idx, idx)
                                } else {
                                    if need_backfill_from == NO_NEXT {
                                        need_backfill_from = idx;
                                    }
                                    (NO_NEXT, NO_NEXT)
                                };
                                entry.insert(SparseState::Over {
                                    head,
                                    tail,
                                    queued: false,
                                });
                                over_only += 1;
                            }
                            Entry::Occupied(mut entry) if !in_single && reach.holds(of.class) => {
                                if has_deferred {
                                    if let SparseState::Over { head, tail, .. } = entry.get_mut() {
                                        if *head == NO_NEXT {
                                            *head = idx;
                                            *tail = idx;
                                        } else {
                                            self.over_classes[*tail as usize].2 = idx;
                                            *tail = idx;
                                        }
                                        #[cfg(test)]
                                        {
                                            self.deferred_setup_writes += 1;
                                        }
                                    }
                                } else if need_backfill_from == NO_NEXT {
                                    need_backfill_from = idx;
                                }
                            }
                            Entry::Occupied(_) => {}
                        }
                    }
                    self.overloaded.push(at);
                    self.over_classes.push((of.class, skip, NO_NEXT));
                }
            } else if of.class != 0
                && !dense_need_direct
                && (of.class as usize / 64) < word_cap
                && reach.holds(of.class)
                && !self.open.has(of.class)
            {
                dense_prefix = self.overloaded.len() as u32;
                dense_need_direct = true;
            }
        }
        if !dense_need_direct && reach.tracks() && has_derived {
            dense_prefix = self.overloaded.len() as u32;
        }
        self.far_open.sort_unstable();
        self.far_member.sort_unstable();
        self.over_dense = over_reset;
        self.has_deferred = has_deferred && over_only > 0;
        self.dense_prefix = dense_prefix;
        self.single_run_class = single_run_class;
        self.single_run_start = single_run_start;
        self.single_run_end = single_run_end;
        self.widens = over_only > 0;
        any_member
    }

    #[cold]
    #[inline(never)]
    fn backfill_deferred(&mut self, start: usize, word_cap: usize, reach: PrefillReach<'_>) {
        for prev_idx in start..self.over_classes.len() {
            #[cfg(test)]
            {
                self.deferred_setup_probes += 1;
            }
            let prev = prev_idx as u32;
            let prev_class = self.over_classes[prev_idx].0;
            if !reach.holds(prev_class) {
                continue;
            }
            if (prev_class as usize / 64) < word_cap {
                if !self.open.has(prev_class) {
                    if !self.dense_heads_valid {
                        self.dense_heads.reset();
                        self.dense_heads_valid = true;
                    }
                    self.dense_heads
                        .push(prev_class, prev, &mut self.over_classes);
                    #[cfg(test)]
                    {
                        self.deferred_setup_writes += 1;
                    }
                }
            } else if let Some(SparseState::Over { head, tail, .. }) =
                self.far_states.get_mut(&prev_class)
            {
                if *head == NO_NEXT {
                    *head = prev;
                    *tail = prev;
                } else {
                    self.over_classes[*tail as usize].2 = prev;
                    *tail = prev;
                    #[cfg(test)]
                    {
                        self.deferred_setup_writes += 1;
                    }
                }
            }
        }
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
        self.dense_prefix = 0;
        self.single_run_class = 0;
        self.single_run_start = 0;
        self.single_run_end = 0;
        self.dense_heads_valid = false;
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
        self.dense_prefix = 0;
        self.single_run_class = 0;
        self.single_run_start = 0;
        self.single_run_end = 0;
        self.dense_heads_valid = false;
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
        &mut self,
        encoders: &[Candidate],
        classes: Option<&EncodeClasses>,
        row_wise: bool,
        open_tail: impl Fn(&Candidate, u32) -> bool,
    ) -> bool {
        #[cfg(test)]
        {
            self.deferred_visits = 0;
        }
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
            #[cfg(debug_assertions)]
            {
                debug_assert!(
                    self.row_wise_tracked,
                    "row-wise diagnosis requires row-wise tracking in read"
                );
                debug_assert!(
                    !self.open_stopped,
                    "row-wise diagnosis cannot run when an allowed prefill class opened"
                );
                debug_assert!(
                    self.dense_prefix == 0 || classes.is_some(),
                    "derived dense prefix lookup requires EncodeClasses"
                );
            }
            for &class in &self.far_over {
                let dense = (class as usize / 64) < word_cap;
                if dense && self.dense_prefix > 0 {
                    if let Some(derived) = classes {
                        let first = self.overloaded[0];
                        let last = first + self.dense_prefix - 1;
                        for &pos in derived.list(class) {
                            if pos > last {
                                break;
                            }
                            debug_assert!(pos >= first);
                            let idx = (pos - first) as usize;
                            debug_assert_eq!(self.overloaded[idx], pos);
                            #[cfg(test)]
                            {
                                self.deferred_visits += 1;
                            }
                            let (recorded, skip, _) = self.over_classes[idx];
                            debug_assert_eq!(recorded, class);
                            if admits(pos, skip) {
                                return true;
                            }
                        }
                    }
                }
                if class == self.single_run_class {
                    let range = self.single_run_start as usize..self.single_run_end as usize;
                    for (&at, &(recorded, skip, _)) in self.overloaded[range.clone()]
                        .iter()
                        .zip(&self.over_classes[range])
                    {
                        #[cfg(test)]
                        {
                            self.deferred_visits += 1;
                        }
                        debug_assert_eq!(recorded, class);
                        if admits(at, skip) {
                            return true;
                        }
                    }
                }
                let mut cur = if dense {
                    if self.dense_heads_valid {
                        self.dense_heads.head(class)
                    } else {
                        NO_NEXT
                    }
                } else if let Some(&SparseState::Over { head, .. }) = self.far_states.get(&class) {
                    head
                } else {
                    NO_NEXT
                };
                while cur != NO_NEXT {
                    #[cfg(test)]
                    {
                        self.deferred_visits += 1;
                    }
                    let idx = cur as usize;
                    let (recorded, skip, next) = self.over_classes[idx];
                    debug_assert_eq!(recorded, class);
                    if admits(self.overloaded[idx], skip) {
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
            {
                self.deferred_visits += 1;
            }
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
