//! The encode classes: which encoders hand an encoded item to which
//! prefills. A host derives them over the lists it lends a decision, and
//! hands what they say of each encoder and of each prefill beside those
//! lists. A worker host does so once for a generation of its lists. A
//! decision that carries encode items reads them as the class its chosen
//! prefill names and that class's encoders.
//!
//! One invariant: **a worker states its own end of the encode handoff, and
//! an encoder hands to the prefills that state the same end.** An end is
//! the worker's runtime, the form its registration states for the handoff
//! ([`EncodeHandoff`]) and, under a push, the connector it states its role on.
//! Under a prepared input an end is the runtime, the form and the contract
//! the worker states ([`EncodeOffer::contract`]): a worker that states no
//! contract states no end, as a push with no connector states none.
//! The encoders of one end are one class, a prefill names the class of its
//! end, and no item is handed across two classes.
//!
//! Nothing is read off another fact. A worker that states no form has no
//! end, which is how a registration that never heard of the form reads. A
//! runtime's name does not say its form and a role does not either: under a
//! push an encoder states the producer role and a prefill the consumer
//! role, each on a connector, and a rendezvous asks for neither.
//!
//! The derivation ([`EncodeClasses::derive`]) is a function of the
//! members it is given and of nothing else. A worker stands in it at its
//! place in the order given, and the classes are numbered as their first
//! encoder comes. A worker host gives each side as the list it lends, in
//! that list's order, so a place here is a place of the list lent.
//!
//! **A class's number is a name inside one derivation.** A list that
//! loses a class's first encoder is numbered again at its next
//! derivation, so a number is read with the classes of one derivation,
//! never compared across two and never kept.
//!
//! Every value here is opaque text: a runtime, a connector and a contract
//! are compared for equality and never interpreted. Deriving an offer from
//! what an engine reports is the registration handshake's.
//!
//! What a stated value is follows the pairing rule
//! ([`pairing`](crate::store::pairing)): a runtime's name is compared as
//! it is handed and is never read, and an empty one is unknown. Whoever
//! makes a member hands the reading: a worker host hands the worker
//! crate's reading of a row's engine kind, and the row's own text where
//! that crate does not know the kind. A connector is free text, and so is
//! a contract. The store's door normalizes both once a write
//! ([`EncodeOffer::normalized`]), so a blank one states none.
//!
//! The two facts a registration states, the form and the offer, are the
//! types of the store's worker record and stand with it
//! ([`EncodeHandoff`], [`EncodeOffer`]).
//!
//! Where the pair classes beside this module judge nothing
//! ([`PartnerClasses`](super::super::PartnerClasses): which workers pair is the
//! caller's word), this rule judges: whether a worker states an end, and
//! which ends are one ([`hands_to`]).
//!
//! What one decision reads of the classes stands here too: each encoder's
//! facts as its host states them ([`EncoderFacts`]), the sets of the encode
//! classes and of the decodes' classes that a pass fills and asks
//! ([`EncoderClasses`], [`OpenClasses`], [`DecodeClasses`]), the walk that
//! numbers a mask by the rows admitted ([`number`]), and the tests of a set
//! beside its far list ([`holds`], [`holds_in`], [`far_holds`]).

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
    /// A member's runtime and its offer. It takes every field whose silence
    /// would change an answer with no word, as a runtime left out would read
    /// as unknown, and a later field with a true neutral value joins by
    /// assignment. A caller that knows no runtime states it empty. It checks
    /// nothing. Code outside this crate starts here: the record gains fields,
    /// so no literal of it builds there.
    #[must_use]
    pub const fn of(runtime: &'a str, offer: &'a EncodeOffer) -> Self {
        Self { runtime, offer }
    }
}

/// The side of the handoff a worker stands on.
#[derive(Clone, Copy)]
enum Part {
    Encoder,
    Prefill,
}

/// A worker's end: its runtime, the form and one text more, the connector
/// under a push and the contract under a prepared input. No end holds an
/// empty name, and a rendezvous has no text at all: a key is compared once
/// a worker, and two empty names compare slowly in some C libraries'
/// vectorized `memcmp`.
type End<'a> = (&'a str, EncodeHandoff, Option<&'a str>);

/// The end `member` states as `part`, or `None` when it states none: no
/// form, an unknown runtime, under a push no role of that part on a
/// connector, or under a prepared input no contract.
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

/// Whether `encoder` hands an encoded item to `prefill`: the rule, worker by
/// worker. Each states an end and the two ends are one.
pub fn hands_to(encoder: &EncodeMember<'_>, prefill: &EncodeMember<'_>) -> bool {
    match (end(encoder, Part::Encoder), end(prefill, Part::Prefill)) {
        (Some(ours), Some(theirs)) => ours == theirs,
        _ => false,
    }
}

/// The encode classes of one model's encoders and prefills: each worker's
/// class at its place in the order the derivation was given, and each
/// class's encoders.
///
/// A class's number is a name inside the derivation that made these
/// classes. A later one may number the classes again, so a number is read
/// with its list, never compared across two derivations and never kept.
///
/// The default holds no class and no table, and names class `0` at every
/// place.
///
/// Beside the replay of the recorded rows and the cases, nothing reads a
/// class's list or form yet.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EncodeClasses {
    /// Each encoder's class, in the order given.
    encoders: Box<[u32]>,
    /// The class each prefill names, in the order given.
    prefills: Box<[u32]>,
    /// Where class `k`'s list ends in `listed`, at `k - 1`.
    ends: Box<[u32]>,
    /// The lists one after another: each class's encoders, as places in the
    /// order given, ascending.
    listed: Box<[u32]>,
    /// Each class's form, at `k - 1`.
    forms: Box<[EncodeHandoff]>,
}

impl EncodeClasses {
    /// Derive the encode classes of one model's `encoders` and `prefills`.
    ///
    /// The encoders that state one end are one class. The classes are
    /// numbered from `1` in the order their first encoder is given; an
    /// encoder that states no end is class `0` and takes no number. A
    /// prefill names the class of the end it states, and `0` when it states
    /// none or no encoder states the same.
    ///
    /// When no encoder states an end there is no class: the prefills are
    /// not read and the classes hold no table.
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
        // The lists, one after another, each in the order its encoders are
        // given: every class's count first, then where each list ends, then
        // each encoder at its list's next place.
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

    /// Each encoder's class, in the order given: `0` for an encoder that
    /// states no end, else a class numbered from `1`. Empty when there is
    /// no class.
    pub fn encoders(&self) -> &[u32] {
        &self.encoders
    }

    /// The class each prefill names, in the order given: `0` for a prefill
    /// no encoder hands to. Empty when there is no class.
    pub fn prefills(&self) -> &[u32] {
        &self.prefills
    }

    /// The class the prefill at `place` names: `0` when no encoder hands to
    /// it, and at every place when there is no class.
    pub fn prefill_class(&self, place: usize) -> u32 {
        self.prefills.get(place).copied().unwrap_or(0)
    }

    /// What a decision reads of each encoder beside its row
    /// ([`EncoderFacts`]), one for each of `offers`: the offers the encoders
    /// state, in the order the classes were derived in.
    ///
    /// An encoder's class is the one it has here: `0` where it states no
    /// end, where there is no class, and for an offer past the encoders
    /// derived. Its form is the one its registration states, with its role
    /// or without. It takes an item's references where its offer says so.
    ///
    /// A host that holds its own lists of workers writes these for its
    /// encoders by this one rule.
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

    /// The encoders of class `class`, as places in the order given,
    /// ascending; empty for class `0` and for a class past the last.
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

    /// The form of class `class`: [`EncodeHandoff::None`] for class `0` and for a
    /// class past the last.
    pub fn form(&self, class: u32) -> EncodeHandoff {
        let form = (class as usize)
            .checked_sub(1)
            .and_then(|at| self.forms.get(at));
        form.copied().unwrap_or_default()
    }

    /// The bytes the classes hold: a class a worker, and each class's list
    /// and form.
    pub fn bytes(&self) -> usize {
        size_of_val(&*self.encoders)
            + size_of_val(&*self.prefills)
            + size_of_val(&*self.ends)
            + size_of_val(&*self.listed)
            + size_of_val(&*self.forms)
    }
}

/// What the encode side reads of one encoder beside its candidate row, as
/// its host states it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct EncoderFacts {
    /// The encoder's encode class; `0` when it states no end. Its host
    /// numbers the classes from 1 over the encoders it lends, as their
    /// first encoder stands.
    pub class: u32,
    /// The form its registration states for the handoff, with its role or
    /// without.
    pub handoff: EncodeHandoff,
    /// It processes the references of an item itself.
    pub references: bool,
}

/// One mask over a pool's rows numbered by the rows admitted from it, whose
/// places in the pool are `from`: each masked row that was admitted is
/// pushed by its index among the admitted. Both ascend by the pool's index.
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

/// The encode classes of the encoders one decision reads: the classes with
/// a registered encoder that takes the request's media, the classes with an
/// open one, and the open encoders by their row. One pass fills it
/// ([`Self::read`]), and behind it the type only answers.
///
/// A host states each encoder's class, and no class is held to the count of
/// the rows handed: one bit a number up to that count, and a list for the
/// numbers above it. No number is dropped and no set is wider than the
/// fleet. The pass sorts both lists before it ends, so no answer reads one
/// unsorted.
#[derive(Debug, Default)]
pub(super) struct EncoderClasses {
    /// The classes with an open encoder that takes the request's media: one
    /// bit a class.
    open: ClassBits,
    /// The classes with a registered encoder that takes it.
    member: ClassBits,
    /// The open classes whose number the bits do not hold, ascending.
    far_open: Vec<u32>,
    /// The same of the classes with a registered encoder.
    far_member: Vec<u32>,
    /// The open encoders that take the request's media, by their row,
    /// ascending. The pass reads an encoder's hard filters once, and the
    /// items are offered from this list.
    opened: Vec<u32>,
    /// The opened encoders at the places the request is held to, each by
    /// its index among the opened: the buffer of [`Self::hold`] alone.
    reached: Vec<u32>,
}

impl EncoderClasses {
    /// Reads `encoders`, whose facts are `facts`. An encoder that states a
    /// class and takes the request (`takes`) makes its class a member.
    /// Where its hard filters keep it (`open`), it is opened and its class
    /// is open. A request held to `places` of the encode pool keeps the
    /// opened encoders at them alone ([`Self::hold`]). The membership is
    /// read over every encoder all the same: it says what the model takes,
    /// and a place says what this request may reach.
    ///
    /// The answer is whether a registered encoder that states a class takes
    /// the request, whatever its filters and the places say.
    #[inline(always)]
    pub(super) fn read(
        &mut self,
        encoders: &[Candidate],
        facts: &[EncoderFacts],
        places: Option<&[u32]>,
        takes: impl Fn(usize, &Candidate, EncoderFacts) -> bool,
        open: impl Fn(&Candidate) -> bool,
    ) -> bool {
        let width = encoders.len() + 1;
        self.open.reset(width);
        self.member.reset(width);
        self.far_open.clear();
        self.far_member.clear();
        let mut any_member = false;
        self.opened.clear();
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

    /// [`Self::read`] once more, for a fleet the overload veto left no
    /// encoder open in: `open` is asked with that veto lifted. The answer
    /// is whether an encoder is open now. Cold and out of line: a request
    /// an encoder is open for under the veto never comes here.
    #[cold]
    #[inline(never)]
    pub(super) fn read_lifted(
        &mut self,
        encoders: &[Candidate],
        facts: &[EncoderFacts],
        places: Option<&[u32]>,
        takes: impl Fn(usize, &Candidate, EncoderFacts) -> bool,
        open: impl Fn(&Candidate) -> bool,
    ) -> bool {
        self.read(encoders, facts, places, takes, open);
        self.any_open()
    }

    /// Holds the opened encoders to `places`, the places of the encode pool
    /// the request's host holds it to: an encoder outside them takes no key
    /// and opens no class. The places are numbered over the opened
    /// encoders by the walk that numbers a mask ([`number`]). The open
    /// classes are then read again from the encoders kept, whose facts are
    /// `facts`, into a set `width` wide. Out of line: a request held to no
    /// place runs none of it.
    #[cold]
    #[inline(never)]
    fn hold(&mut self, facts: &[EncoderFacts], width: usize, places: &[u32]) {
        super::places::debug_assert_ascending(places);
        self.reached.clear();
        number(&self.opened, places, &mut self.reached);
        // Both lists ascend, so a kept encoder moves to a slot at or ahead
        // of its own.
        let mut kept = 0;
        for &from in &self.reached {
            self.opened[kept] = self.opened[from as usize];
            kept += 1;
        }
        self.opened.truncate(kept);
        self.open.reset(width);
        self.far_open.clear();
        for &at in &self.opened {
            let class = facts.get(at as usize).map_or(0, |of| of.class);
            if !self.open.insert(class) {
                self.far_open.push(class);
            }
        }
    }

    /// Whether an encoder is open for the request.
    #[inline(always)]
    pub(super) fn any_open(&self) -> bool {
        !self.opened.is_empty()
    }

    /// Whether a registered encoder that takes the request is of `class`.
    #[inline(always)]
    pub(super) fn serves(&self, class: u32) -> bool {
        holds(&self.member, &self.far_member, class)
    }

    /// The open classes, bound for a pass that asks them once a row. Read
    /// through the scratch, each row loaded the set's place and its count
    /// again.
    #[inline(always)]
    pub(super) fn open(&self) -> OpenClasses<'_> {
        OpenClasses {
            words: self.open.words(),
            far: &self.far_open,
        }
    }

    /// Whether each of `classes` has an open encoder.
    #[inline(always)]
    pub(super) fn every_open(&self, classes: &[u32]) -> bool {
        let open = self.open();
        classes.iter().all(|&class| open.holds(class))
    }

    /// The open encoders that take the request, by their row, ascending.
    #[inline(always)]
    pub(super) fn opened(&self) -> &[u32] {
        &self.opened
    }
}

/// The open classes of one decision, bound for a pass
/// ([`EncoderClasses::open`]): the set's words and its far list.
#[derive(Clone, Copy, Debug)]
pub(super) struct OpenClasses<'a> {
    words: &'a [u64],
    far: &'a [u32],
}

impl OpenClasses<'_> {
    /// Whether an open encoder is of `class`.
    #[inline(always)]
    pub(super) fn holds(self, class: u32) -> bool {
        holds_in(self.words, self.far, class)
    }
}

/// The decode classes of the decodes one decision reads: the classes with a
/// registered decode, and those whose decode takes images. It is filled from
/// the decodes' rows under the pair table ([`Self::fill`]) and read by a
/// class's number ([`Self::holds`], [`Self::holds_vision`]).
///
/// The classes stand in sets of bits no wider than the fleet. Under a table
/// the width is the table's own, as the pair entry keeps it, and a number
/// above it is no class of the table. Under none a class pairs by its
/// number, whatever the number: one bit a number up to the count of the
/// decodes, and a list for the numbers above it, which a dense numbering
/// never names.
#[derive(Debug, Default)]
pub(super) struct DecodeClasses {
    /// The classes with a registered decode: one bit a class.
    registered: ClassBits,
    /// The classes with a registered decode that takes images.
    vision: ClassBits,
    /// Under no table, the classes of the decodes whose number the bits do
    /// not hold, ascending.
    far: Vec<u32>,
    /// The same of the decodes that take images.
    far_vision: Vec<u32>,
}

impl DecodeClasses {
    /// Fills the index from `decodes`, the decodes a decision reads of a
    /// fleet of `fleet` decodes, under `table`, and answers it filled. A
    /// decode of no class enters none. One row's insertion records the
    /// class and whether its decode takes images. A number the bits do not
    /// hold is kept in the lists under no table, and is no class under one.
    /// Both lists are sorted before the index is read.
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

    /// Whether a registered decode is of `class`.
    #[inline(always)]
    pub(super) fn holds(&self, class: u32) -> bool {
        holds(&self.registered, &self.far, class)
    }

    /// Whether a registered decode that takes images is of `class`.
    #[inline(always)]
    pub(super) fn holds_vision(&self, class: u32) -> bool {
        holds(&self.vision, &self.far_vision, class)
    }
}

/// Whether a set holds `class`: by its bit, or by `far`, the ascending list
/// of the numbers the bits do not hold. The bit's read is inlined into each
/// pass; the list's stays a call.
#[inline(always)]
fn holds(classes: &ClassBits, far: &[u32], class: u32) -> bool {
    holds_in(classes.words(), far, class)
}

/// [`holds`] over a set's words, for a pass that bound them once.
#[inline(always)]
fn holds_in(words: &[u64], far: &[u32], class: u32) -> bool {
    ClassBits::has_in(words, class) || (!far.is_empty() && far_holds(far, class))
}

/// Whether `far` holds `class`. A numbering that is dense over the rows
/// handed leaves the list empty, so the read stands apart from the pass
/// over the rows.
#[cold]
#[inline(never)]
fn far_holds(far: &[u32], class: u32) -> bool {
    far.binary_search(&class).is_ok()
}
