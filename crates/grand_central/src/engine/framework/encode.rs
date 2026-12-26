//! The encode side of a pair decision under the `epd` plan: a request with encode items gets its
//! pair and each item's encoder over one view.

use std::{any::Any, ops::Range};

use super::{
    carries_a_column, column_fits, debug_assert_cells, debug_assert_indexed,
    encode_classes::{
        number, DecodeClasses, DeferredPlan, EncodeClasses, EncoderClasses, EncoderFacts,
        EncoderOpen,
    },
    reason_of, run_profile, shed, undecided, written, AllVetoed, Buffers, Engine, Filter as _,
    PairPools, PairSide, Plan, Planned, Scratch, Set, ShedOver, UNWRITTEN_ROOM,
};
use crate::{
    engine::{
        decision::{
            Decision, LiftedVeto, Pick, Shed, ShedReason, Target, Trace, AFFINITY_COLUMN, BINDING,
            DECODE_VISION, EC_COMPATIBLE, ENCODERS, ENCODE_COLUMN, ENCODE_MEDIA, ENCODE_SCOPE,
            ENCODE_VISION, NO_STAGE, PLACES, TARGET_WORKER,
        },
        demands::{DemandFacts, Demands, References, UnmetDemand},
        sticky_sessions::SessionVerdict,
        view::{
            AffinityFacts, Candidate, Constraints, Identity, Phase, PoolFacts, RequestFacts,
            WireModes, WorkerId,
        },
    },
    load::signals::{SignalCell, SignalCells},
    policies::consistent_hashing::{Head, LentRing},
    stages::filters::{HasCapacity, Healthy, NotOverloaded},
    store::EncodeHandoff,
    Draw,
};

#[cfg(test)]
#[path = "../../../tests/unit/engine/framework/encode/tests/mod.rs"]
mod tests;

/// The encode pool of a pair decision: the model's encoders, open or not, and the columns the
/// encode side reads, each by a row's index in its pool.
#[derive(Clone, Copy, Default)]
#[non_exhaustive]
pub struct EncodePool<'a> {
    pub encoders: &'a [Candidate],
    pub facts: &'a [EncoderFacts],
    /// `0` for a prefill no encoder hands to.
    pub prefill_classes: &'a [u32],
    pub affinity: &'a [AffinityFacts],
    pub signal_cells: Option<&'a SignalCells>,
    /// What each encoder states for hard demands, in order; empty: none states any. Another length
    /// declines a request with items whose demand names a runtime or references (`encode-column`).
    pub demands: &'a [DemandFacts],
    /// When set, must be the derivation that produced [`Self::facts`] and [`Self::prefill_classes`].
    pub classes: Option<&'a EncodeClasses>,
    /// `u32::MAX`: none stated; `None` limits none.
    pub(crate) limit: Option<&'a dyn Fn(usize) -> u32>,
}

/// Whether `classes`, when supplied, matches an encoder pool of length `encoders`.
#[inline]
pub(crate) fn encode_classes_fit(classes: Option<&EncodeClasses>, encoders: usize) -> bool {
    classes.is_none_or(|c| c.classes() == 0 || c.encoders().len() == encoders)
}

/// The encode items of a request and what it asks for them.
#[derive(Clone, Copy, Debug, Default)]
#[non_exhaustive]
pub struct EncodeItems<'a> {
    pub keys: &'a [Identity<'a>],
    /// The caller's opaque digest over all items, placed in their stead under a class that pushes
    /// (so callers sharing a fleet agree); `None` when each item is encoded on its own.
    pub one: Option<Identity<'a>>,
    pub references: bool,
    pub decode_images: bool,
    pub ring: Option<&'a dyn LentRing>,
}

#[derive(Clone, Copy)]
enum Asked {
    Text,
    Head,
}

impl Asked {
    fn place(self, ring: &dyn LentRing, text: &str) -> Option<u64> {
        match self {
            Self::Text => Some(ring.position(text)),
            Self::Head => ring.head_position(Head::Text(text)),
        }
    }
}

impl EncodeItems<'_> {
    /// Whether the request's decode is held to the decodes that take images: by its demand, or by
    /// its references where `pixels` holds.
    #[must_use]
    pub const fn holds_decode_to_images(&self, pixels: bool) -> bool {
        self.decode_images || (self.references && pixels)
    }

    #[must_use]
    pub(crate) const fn lays_a_pass(&self, pixels: bool) -> bool {
        !self.keys.is_empty() || self.holds_decode_to_images(pixels)
    }
}

/// Where an encode-pair decision puts each placed key's encoder.
#[derive(Debug, Default)]
pub struct EncodePlaced {
    encoders: Vec<Target>,
    one: bool,
    overload_lifted: bool,
}

impl EncodePlaced {
    pub fn new() -> Self {
        Self::default()
    }

    /// A target's position is its row in the encode pool, and 0 in an answer read from a link;
    /// empty unless the decision is a pick.
    pub fn encoders(&self) -> &[Target] {
        &self.encoders
    }

    /// The answer says whether the one key was placed: the list's length does not, since one item
    /// reads the same either way.
    pub fn one(&self) -> bool {
        self.one
    }

    /// Whether this decision lifted the overload veto to pick the encoders: false where the
    /// caller's constraints had already lifted it.
    #[must_use]
    pub fn overload_lifted(&self) -> bool {
        self.overload_lifted
    }

    /// Each named encoder with the run of the request's items it takes, in the encoders' order.
    pub fn runs(&self, items: usize) -> impl Iterator<Item = (&Target, Range<usize>)> + '_ {
        let (named, chunks) = (self.encoders.iter().enumerate(), self.encoders.len());
        named.map(move |(at, encoder)| (encoder, cut_at(items, chunks, at)))
    }

    pub(crate) fn clear(&mut self) {
        self.encoders.clear();
        self.one = false;
        self.overload_lifted = false;
    }

    /// The caller that reads a link's answer empties it first ([`Self::clear`]) and writes the
    /// encoders in the keys' order, as a decision in process does.
    #[cfg(feature = "follower")]
    pub(crate) fn room(&mut self, one: bool, overload_lifted: bool) -> &mut Vec<Target> {
        self.one = one;
        self.overload_lifted = overload_lifted;
        &mut self.encoders
    }
}

/// The one spelling of the cut: the pass keys a chunk by its run's first item, and
/// [`EncodePlaced::runs`] answers a host by the same lines.
#[inline]
fn cut_at(items: usize, runs: usize, at: usize) -> Range<usize> {
    let (base, rest) = (items / runs.max(1), items % runs.max(1));
    let start = |at: usize| at * base + at.min(rest);
    start(at)..start(at + 1)
}

#[derive(Debug, Default)]
struct Admitted {
    rows: Vec<Candidate>,
    from: Vec<u32>,
    affinity: Vec<AffinityFacts>,
    cells: SignalCells,
    masked: Vec<u32>,
    held: Vec<u32>,
}

#[derive(Clone, Copy)]
struct Handed<'a> {
    affinity: &'a [AffinityFacts],
    cells: Option<&'a SignalCells>,
    rows: usize,
}

struct Lent<'a> {
    admitted: &'a Admitted,
    cx: &'a Constraints<'a>,
    copied: bool,
    numbered: bool,
}

impl<'a> Lent<'a> {
    #[inline(always)]
    fn stand_in(
        &self,
    ) -> (
        &'a [Candidate],
        &'a [AffinityFacts],
        Option<&'a SignalCells>,
    ) {
        (
            &self.admitted.rows,
            &self.admitted.affinity,
            self.copied.then_some(&self.admitted.cells),
        )
    }

    #[inline(always)]
    fn numbered(&self) -> Option<Constraints<'a>> {
        self.numbered.then(|| self.admitted.numbered(self.cx))
    }

    #[inline(always)]
    fn origin(&self, position: u32) -> u32 {
        self.admitted.origin(position)
    }
}

impl Admitted {
    #[inline(always)]
    fn admit<'a, 'r>(
        &'a mut self,
        kept: impl Iterator<Item = (usize, &'r Candidate)>,
        pool: Handed<'_>,
        cx: &'a Constraints<'a>,
    ) -> Lent<'a> {
        self.clear();
        kept.for_each(|(at, row)| self.push(row, at, pool.affinity));
        if let Some(cells) = pool.cells {
            self.copy_cells(cells);
        }
        self.take_room();
        let numbered = !cx.stalled.is_empty() && self.rows.len() != pool.rows;
        if numbered {
            self.renumber(cx.stalled, cx.held);
        }
        Lent {
            admitted: self,
            cx,
            copied: pool.cells.is_some(),
            numbered,
        }
    }

    #[inline(always)]
    fn numbered<'a>(&'a self, cx: &Constraints<'a>) -> Constraints<'a> {
        Constraints {
            stalled: &self.masked,
            held: &self.held,
            ..*cx
        }
    }

    #[inline(always)]
    fn origin(&self, position: u32) -> u32 {
        self.from
            .get(position as usize)
            .copied()
            .unwrap_or(position)
    }

    fn clear(&mut self) {
        self.rows.clear();
        self.from.clear();
        self.affinity.clear();
        self.masked.clear();
    }

    /// A stage reads a row by its index here, so on the host's cells (by pool position) it would
    /// read another row's value.
    fn copy_cells(&mut self, cells: &SignalCells) {
        let signals = cells.signals();
        let admitted = self.cells.refill(signals);
        for &at in &self.from {
            match cells.row(at) {
                Some(row) => admitted.extend_from_slice(row),
                None => admitted.extend(std::iter::repeat_n(SignalCell::NONE, signals)),
            }
        }
    }

    fn renumber(&mut self, stalled: &[u32], held: &[u32]) {
        number(&self.from, stalled, &mut self.masked);
        self.held.clear();
        if !held.is_empty() {
            self.held.reserve(self.rows.len());
            number(&self.from, held, &mut self.held);
        }
    }

    fn take_room(&mut self) {
        self.masked.reserve(self.rows.len());
    }

    fn push(&mut self, row: &Candidate, at: usize, affinity: &[AffinityFacts]) {
        self.rows.push(Candidate {
            position: self.rows.len() as u32,
            ..*row
        });
        self.from.push(at as u32);
        if let Some(facts) = affinity.get(at) {
            self.affinity.push(*facts);
        }
    }
}

fn swap_saved(saved: &mut [Vec<u32>; 3], scratch: &mut Scratch, places: &mut Vec<u32>) {
    std::mem::swap(&mut saved[0], &mut scratch.classes);
    std::mem::swap(&mut saved[1], &mut scratch.firsts);
    std::mem::swap(&mut saved[2], places);
}

/// First-pass trigger: whether a narrow-pass shed starts the overloaded-encoder retry.
fn starts_retry(refused: &Shed, scratch: &Scratch) -> bool {
    scratch.closed_failure.is_none()
        && refused.reason != ShedReason::PolicyDeclined
        && refused.emptied_by != TARGET_WORKER
        && (refused.emptied_by != HasCapacity.name() || scratch.liveness_full)
}

/// Widened-pass restore: whether a widened shed restores the first pass's stalled result;
/// declines, target misses, fail-closed plugin failures and healthy capacity waits stand.
fn restores_first(refused: &Shed, scratch: &Scratch) -> bool {
    starts_retry(refused, scratch)
}

#[derive(Debug, Default)]
pub(super) struct EncodeScratch {
    run: Buffers,
    encoders: EncoderClasses,
    decode_classes: DecodeClasses,
    prefill_places: Vec<u32>,
    decode_places: Vec<u32>,
    offered: Admitted,
    bounded: Vec<u32>,
    among: Vec<u32>,
    pair_under: Option<[bool; 2]>,
    saved: [Vec<u32>; 3],
}

#[cfg(feature = "in-process")]
impl Scratch {
    /// Reads the last pass on this scratch, so a caller asks right behind its own pass only; `None`
    /// where the pass answered ahead of its pair.
    pub(crate) fn beside_encode_pair<R>(
        &mut self,
        (cx, decode_cx): (&Constraints<'_>, &Constraints<'_>),
        ask: impl FnOnce(&Constraints<'_>, &Constraints<'_>, &mut Self) -> R,
    ) -> Option<R> {
        let side = self.encode.take()?;
        let asked = side.pair_under.map(|[prefill, decode]| {
            let prefill_held = Constraints {
                places: Some(side.prefill_places.as_slice()),
                ..*cx
            };
            let decode_held = Constraints {
                places: Some(side.decode_places.as_slice()),
                ..*decode_cx
            };
            let cx = if prefill { &prefill_held } else { cx };
            let decode_cx = if decode { &decode_held } else { decode_cx };
            ask(cx, decode_cx, self)
        });
        self.encode = Some(side);
        asked
    }
}

fn admitted_places<'a>(
    places: &'a mut Vec<u32>,
    whole: usize,
    stated: Option<&[u32]>,
    admits: impl Fn(u32) -> bool,
) -> Option<&'a [u32]> {
    places.clear();
    // A row's place is a `u32`, and a list's count of rows need not fit
    // one: a list whose last place is the last `u32` holds one row more.
    let rows = (0..whole).map_while(|at| u32::try_from(at).ok());
    let Some(stated) = stated else {
        places.extend(rows.filter(|&at| admits(at)));
        return Some(places.as_slice());
    };
    super::places::debug_assert_ascending(stated);
    let named = stated
        .iter()
        .copied()
        .take_while(|&at| (at as usize) < whole);
    places.extend(named.filter(|&at| admits(at)));
    let names_a_row = stated.first().is_some_and(|&at| (at as usize) < whole);
    let held_off = places.is_empty() && names_a_row && rows.into_iter().any(admits);
    (!held_off).then_some(places.as_slice())
}

#[cold]
#[inline(never)]
pub(super) fn hold_to_vision(counted: &mut Vec<u32>, decodes: &[Candidate]) {
    counted.retain(|&at| decodes.get(at as usize).is_some_and(|row| row.vision));
}

struct Wanted<'a> {
    references: bool,
    pixels: bool,
    wires: WireModes,
    demands: Demands,
    held: bool,
    stated: &'a [DemandFacts],
}

impl<'a> Wanted<'a> {
    fn of(
        items: &EncodeItems<'_>,
        pixels: bool,
        cx: &Constraints<'_>,
        encode: &EncodePool<'a>,
    ) -> Self {
        let demands = cx.demands;
        Self {
            references: items.references,
            pixels: pixels || demands.vision,
            wires: cx.wire_modes,
            demands,
            held: reads_entries(demands),
            stated: encode.demands,
        }
    }

    #[inline(always)]
    fn stated_at(&self, at: usize) -> DemandFacts {
        self.stated.get(at).copied().unwrap_or_default()
    }

    #[inline(always)]
    fn references(&self, at: usize, of: EncoderFacts) -> bool {
        (!self.references || of.references)
            && (!self.held
                || self
                    .demands
                    .references_unmet_by(self.stated_at(at))
                    .is_none())
    }

    #[inline(always)]
    fn vision(&self, row: &Candidate) -> bool {
        !self.pixels || row.vision
    }

    #[inline(always)]
    fn on_wire(&self, at: usize, row: &Candidate) -> bool {
        dialed(self.wires, row) && (!self.held || self.demands.on_runtime(self.stated_at(at)))
    }

    /// The one test of an encoder; it must answer as references, vision and on_wire together,
    /// written out so a request with no demand reads no entry: a change to one part is made here
    /// too.
    #[inline(always)]
    fn takes(&self, at: usize, row: &Candidate, of: EncoderFacts) -> bool {
        (!self.references || of.references)
            && self.vision(row)
            && dialed(self.wires, row)
            && (!self.held || self.meets(at))
    }

    #[inline(never)]
    fn meets(&self, at: usize) -> bool {
        let stated = self.stated_at(at);
        self.demands.on_runtime(stated) && self.demands.references_unmet_by(stated).is_none()
    }

    fn names_media(&self) -> bool {
        self.references || self.pixels || self.demands.references != References::None
    }
}

#[inline(always)]
fn reads_entries(demands: Demands) -> bool {
    demands.runtime != 0 || demands.references != References::None
}

fn encode_gap(encode: &EncodePool<'_>, wanted: &Wanted<'_>, any_member: bool) -> &'static str {
    if any_member {
        return ENCODERS;
    }
    let rows = || encode.encoders.iter().zip(encode.facts).enumerate();
    let but_vision = |(at, (row, of)): (usize, (&Candidate, &EncoderFacts))| {
        of.class != 0 && wanted.references(at, *of) && wanted.on_wire(at, row)
    };
    if wanted.pixels && rows().any(but_vision) {
        return ENCODE_VISION;
    }
    let pushes = |of: &EncoderFacts| of.handoff == EncodeHandoff::Push;
    if rows().any(|(at, (row, of))| pushes(of) && wanted.references(at, *of) && wanted.vision(row))
    {
        return EC_COMPATIBLE;
    }
    if !encode.encoders.is_empty() && wanted.names_media() {
        return ENCODE_MEDIA;
    }
    ENCODERS
}

#[inline(always)]
fn dialed(wires: WireModes, row: &Candidate) -> bool {
    wires.is_empty() || row.wire_modes.intersects(wires)
}

fn reached<'a>(
    encode: &EncodePool<'a>,
    places: Option<&'a [u32]>,
) -> impl Iterator<Item = (usize, &'a Candidate, &'a EncoderFacts)> {
    let (encoders, facts) = (encode.encoders, encode.facts);
    let (every, held): (u32, &[u32]) = match places {
        None => (encoders.len() as u32, &[]),
        Some(places) => (0, places),
    };
    (0..every)
        .chain(held.iter().copied())
        .filter_map(move |at| {
            let at = at as usize;
            Some((at, encoders.get(at)?, facts.get(at)?))
        })
}

fn lift_invariant(filter: &dyn super::Filter) -> bool {
    let any: &dyn Any = filter;
    any.is::<Healthy>() || any.is::<NotOverloaded>() || any.is::<HasCapacity>()
}

#[cold]
#[inline(never)]
fn saturation(
    profile: Planned<'_>,
    facts: &RequestFacts<'_>,
    cx: &Constraints<'_>,
    encode: &EncodePool<'_>,
    wanted: &Wanted<'_>,
    probe: bool,
) -> Option<&'static str> {
    let hard = || profile.hard_filters();
    let taken = || {
        reached(encode, cx.places)
            .filter(|(at, row, of)| of.class != 0 && wanted.takes(*at, row, **of))
            .map(|(_, row, _)| row)
    };
    let last = taken()
        .filter_map(|row| hard().position(|f| !f.keep(facts, row, cx)))
        .max()?;
    let stage = hard().nth(last)?.name();
    if reason_of(stage) == ShedReason::Saturated {
        return Some(stage);
    }
    if stage != HasCapacity.name() {
        return None;
    }
    let opens = || {
        let lifted = Constraints {
            overload_lifted: true,
            ..*cx
        };
        taken().any(|row| hard().all(|f| f.keep(facts, row, &lifted)))
    };
    (!probe || opens()).then(|| NotOverloaded.name())
}

const BOUND_FACTOR: (u64, u64) = (5, 4);

#[inline(never)]
fn under_the_bound<'a>(
    rows: impl ExactSizeIterator<Item = (u32, &'a Candidate)> + Clone,
    limit: impl Fn(usize) -> u32,
    place: u64,
    places: &mut Vec<u32>,
) {
    places.clear();
    let count = rows.len() as u64;
    let Some(start) = place.checked_rem(count) else {
        return;
    };
    let total: u64 = rows.clone().map(|(_, row)| u64::from(row.in_flight)).sum();
    let (over, under) = BOUND_FACTOR;
    let ceiling = if total < count {
        1
    } else {
        (total.saturating_add(1).saturating_mul(over)).div_ceil(count.saturating_mul(under))
    };
    let below = |(at, row): &(u32, &Candidate)| {
        u64::from(row.in_flight) < ceiling && row.in_flight < limit(*at as usize)
    };
    places.extend(rows.clone().filter(below).map(|(at, _)| at));
    if !places.is_empty() {
        return;
    }
    let from = rows.cycle().skip(start as usize).take(count as usize);
    let least = from.min_by_key(|(at, row)| (row.in_flight >= limit(*at as usize), row.in_flight));
    places.extend(least.map(|(at, _)| at));
}

const SPREAD_UNDER: u32 = 2;

#[inline(never)]
fn light(rows: &[Candidate], limit: impl Fn(usize) -> u32, among: &mut Vec<u32>) {
    among.clear();
    let takes = |(at, row): &(u32, &Candidate)| {
        row.in_flight < SPREAD_UNDER && row.in_flight < limit(*at as usize)
    };
    among.extend((0u32..).zip(rows).filter(takes).map(|(at, _)| at));
}

#[cold]
#[inline(never)]
fn turned_away(reason: ShedReason, stage: &'static str, bare: Trace) -> Decision {
    shed(reason, stage, bare)
}

impl Engine {
    /// The pair's two sides are held to no wire and no demand here: the caller judges a demand of
    /// them before this call.
    #[expect(
        clippy::too_many_arguments,
        reason = "the pair entry's inputs and the encode side's"
    )]
    #[inline]
    pub fn decide_encode_pair(
        &self,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        pools: PairPools<'_>,
        encode: EncodePool<'_>,
        items: EncodeItems<'_>,
        cx: &Constraints<'_>,
        decode_cx: &Constraints<'_>,
        encode_cx: &Constraints<'_>,
        scratch: &mut Scratch,
        placed: &mut EncodePlaced,
    ) -> Decision {
        let mut decision = undecided();
        self.decide_encode_pair_into(
            facts,
            pool,
            pools,
            encode,
            items,
            cx,
            decode_cx,
            encode_cx,
            None,
            scratch,
            placed,
            &mut decision,
        );
        debug_assert!(written(&decision), "{UNWRITTEN_ROOM}");
        decision
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "the pair entry's inputs, the encode side's and the decision's room"
    )]
    pub(crate) fn decide_encode_pair_into(
        &self,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        pools: PairPools<'_>,
        encode: EncodePool<'_>,
        items: EncodeItems<'_>,
        cx: &Constraints<'_>,
        decode_cx: &Constraints<'_>,
        encode_cx: &Constraints<'_>,
        unmet: Option<(UnmetDemand, PairSide)>,
        scratch: &mut Scratch,
        placed: &mut EncodePlaced,
        room: &mut Decision,
    ) {
        placed.clear();
        // The shed-over word is this decision's: one an earlier decision left goes here.
        scratch.shed_over = None;
        // The encode side's buffers leave the scratch: the pair entry takes the scratch whole while
        // they hold its sides' places.
        let mut side = scratch.encode.take().unwrap_or_default();
        side.run.reset_exclusions();
        // Its word of the pair is this decision's too: one an earlier decision left goes here.
        side.pair_under = None;
        self.encode_pair(
            facts, pool, pools, encode, items, cx, decode_cx, encode_cx, unmet, scratch, &mut side,
            placed, room,
        );
        scratch.encode = Some(side);
        if room.pick().is_none() {
            placed.clear();
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "the pair entry's inputs, the encode side's and the decision's room"
    )]
    fn encode_pair(
        &self,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        pools: PairPools<'_>,
        encode: EncodePool<'_>,
        items: EncodeItems<'_>,
        cx: &Constraints<'_>,
        decode_cx: &Constraints<'_>,
        encode_cx: &Constraints<'_>,
        unmet: Option<(UnmetDemand, PairSide)>,
        scratch: &mut Scratch,
        side: &mut EncodeScratch,
        placed: &mut EncodePlaced,
        room: &mut Decision,
    ) {
        let unbound = Trace {
            seed: facts.seed,
            generation: pool.generation,
            ..Trace::default()
        };
        let epd = self
            .prefill_entry_of(facts)
            .and_then(|entry| match entry.binding.plan {
                Plan::Epd { encode } => {
                    let canary = entry.canary.as_ref();
                    let taken = canary.and_then(|canary| canary.encode_of(facts));
                    Some((taken.unwrap_or(encode), entry))
                }
                Plan::Single | Plan::PdPair => None,
            });
        let Some((index, entry)) = epd else {
            *room = turned_away(ShedReason::PolicyDeclined, BINDING, unbound);
            return;
        };
        let vetoed = entry.vetoed;
        let Some(profile) = self.planned(index) else {
            *room = turned_away(ShedReason::PolicyDeclined, BINDING, unbound);
            return;
        };
        let bare = Trace {
            profile: index,
            ..unbound
        };
        let declined = |stage| turned_away(ShedReason::PolicyDeclined, stage, bare);
        let gap = |stage| turned_away(ShedReason::NoEndpoints, stage, bare);
        let needs = !items.keys.is_empty();
        if needs
            && (encode.facts.len() != encode.encoders.len()
                || encode.prefill_classes.len() != pools.prefills.len()
                || !encode_classes_fit(encode.classes, encode.encoders.len())
                || !column_fits(encode.affinity, encode.encoders)
                || (reads_entries(encode_cx.demands)
                    && !column_fits(encode.demands, encode.encoders)))
        {
            *room = declined(ENCODE_COLUMN);
            return;
        }
        if !column_fits(pools.prefill_affinity, pools.prefills)
            || !column_fits(pools.decode_affinity, pools.decodes)
        {
            *room = turned_away(ShedReason::PolicyDeclined, AFFINITY_COLUMN, unbound);
            return;
        }
        if carries_a_column(facts) {
            *room = turned_away(ShedReason::PolicyDeclined, AFFINITY_COLUMN, unbound);
            return;
        }
        if decode_cx.target_worker.is_some() {
            std::hint::cold_path();
            if decode_cx.places.is_none() {
                *room = turned_away(ShedReason::PolicyDeclined, TARGET_WORKER, unbound);
                return;
            }
        }
        debug_assert_indexed(encode.encoders);
        debug_assert_cells(encode.signal_cells, encode.encoders);
        debug_assert_cells(pools.prefill_signal_cells, pools.prefills);
        debug_assert_cells(pools.decode_signal_cells, pools.decodes);
        if needs && self.marks[usize::from(index)].scoped() {
            *room = declined(ENCODE_SCOPE);
            return;
        }
        let pixels = facts.media.holds_pixels();
        let images = items.holds_decode_to_images(pixels);
        if !items.lays_a_pass(pixels) {
            side.pair_under = Some([false; 2]);
            self.decide_pair_into(facts, pool, pools, cx, decode_cx, scratch, room);
            return;
        }
        let mut encode_facts = RequestFacts {
            phase: Phase::Encode,
            affinity: encode.affinity,
            // The encoders' own cells: the request's would be read by another pool's positions.
            signal_cells: encode.signal_cells,
            ring: None,
            ring_positions: &[],
            decode_ring_positions: None,
            session_key_from_rid: false,
            ..*facts
        };
        let wanted = Wanted::of(&items, pixels, encode_cx, &encode);
        let unplaced;
        let steered;
        let mut key_cx = encode_cx;
        let mut held_off = false;
        let lifted = Constraints {
            overload_lifted: true,
            ..*encode_cx
        };
        let record_over = vetoed == AllVetoed::Steer && !encode_cx.overload_lifted;
        let built_in = self.row_tests[usize::from(index)].is_some();
        // Hard filters ahead of this index keep, under the lift, every row they kept under the veto.
        let proven = if !needs || built_in || !record_over {
            u32::MAX
        } else {
            profile
                .hard_filters()
                .take_while(|f| lift_invariant(*f))
                .count() as u32
        };
        let classify = |row: &Candidate, can_record_over: bool| {
            let mut hard = profile.hard_filters();
            let mut at = 0u32;
            while let Some(f) = hard.next() {
                if !f.keep(&encode_facts, row, encode_cx) {
                    if !can_record_over
                        || !record_over
                        || !row.health.overloaded
                        || !f.keep(&encode_facts, row, &lifted)
                    {
                        return EncoderOpen::Rejected;
                    }
                    let rem = hard.len();
                    if rem == 0 && at <= proven {
                        return EncoderOpen::OverloadedReady;
                    }
                    if built_in {
                        return if hard.all(|r| r.keep(&encode_facts, row, &lifted)) {
                            EncoderOpen::OverloadedReady
                        } else {
                            EncoderOpen::Rejected
                        };
                    }
                    return EncoderOpen::OverloadedDeferred(at);
                }
                at += 1;
            }
            EncoderOpen::Open
        };
        let open_tail = |row: &Candidate, reject: u32| {
            let reject = reject as usize;
            profile.hard_filters().enumerate().all(|(i, f)| {
                if i < reject {
                    lift_invariant(f) || f.keep(&encode_facts, row, &lifted)
                } else {
                    i == reject || f.keep(&encode_facts, row, &lifted)
                }
            })
        };
        let scoped_pair = || {
            cfg!(any(feature = "wasm", feature = "controller"))
                && super::pair_sides(entry, facts)
                    .0
                    .into_iter()
                    .any(|s| self.marks.get(usize::from(s)).is_some_and(|m| m.scoped()))
        };
        let row_wise_deferred = needs
            && record_over
            && !built_in
            && scoped_pair()
            && profile.hard_filters().all(|f| f.row_wise());
        let deferred_plan = if needs && row_wise_deferred {
            DeferredPlan::for_pass(
                encode.classes,
                encode.prefill_classes,
                cx.places,
                encode.encoders.len(),
            )
        } else {
            DeferredPlan::none()
        };
        if needs {
            let any_member = side.encoders.read(
                encode.encoders,
                encode.facts,
                encode_cx.places,
                deferred_plan,
                |at, row, of| wanted.takes(at, row, of),
                classify,
            );
            if let Some(places) = encode_cx.places {
                let mut at_places = reached(&encode, Some(places)).peekable();
                let named = at_places.peek().is_some();
                held_off = any_member
                    && named
                    && !at_places.any(|(at, row, of)| of.class != 0 && wanted.takes(at, row, *of));
                unplaced = Constraints {
                    places: None,
                    ..*encode_cx
                };
                key_cx = &unplaced;
            }
            if !side.encoders.any_open() && !held_off {
                let probe = vetoed != AllVetoed::Steer;
                let veto = saturation(profile, &encode_facts, encode_cx, &encode, &wanted, probe);
                let Some(stage) = veto else {
                    *room = gap(encode_gap(&encode, &wanted, any_member));
                    return;
                };
                if probe {
                    scratch.shed_over = Some(ShedOver::Encoders);
                    *room = turned_away(ShedReason::Saturated, stage, bare);
                    return;
                }
                let opened = side.encoders.read_lifted(encode.encoders, open_tail);
                if !opened {
                    *room = gap(encode_gap(&encode, &wanted, any_member));
                    return;
                }
                steered = Constraints {
                    places: None,
                    ..lifted
                };
                key_cx = &steered;
            }
            if let Some((demand, lacking)) = unmet {
                if pools.prefills.is_empty() || pools.decodes.is_empty() {
                    let prefills = !pools.prefills.is_empty();
                    *room = self.decide_over_an_empty_list(facts, pool, prefills, cx, scratch);
                    return;
                }
                let stage = demand.stage();
                *room = turned_away(ShedReason::NoEndpoints, stage, unbound).of_side(lacking);
                return;
            }
        }
        let encoders = &side.encoders;
        let class_of = |at: usize| encode.prefill_classes.get(at).copied().unwrap_or(0);
        let (mut any_pair, mut any_served, mut any_vision) = (false, false, false);
        let every_open = || {
            deferred_plan
                .all_open(encoders)
                .unwrap_or_else(|| encoders.every_open(encode.prefill_classes))
        };
        let ahead = (needs && !images).then(&every_open);
        let (decodes, prefills): (&[Candidate], &[Candidate]) = match ahead {
            Some(true) => (&[], &[]),
            _ => (pools.decodes, pools.prefills),
        };
        let decode_classes = side
            .decode_classes
            .fill(decodes, pools.decodes.len(), &pools.table);
        for (at, row) in prefills.iter().enumerate() {
            let listed = pools.table.of(&row.pair_class);
            if listed.iter().any(|&class| decode_classes.holds(class)) {
                any_pair = true;
                if !needs || encoders.serves(class_of(at)) {
                    any_served = true;
                    if !images {
                        break;
                    }
                    if listed
                        .iter()
                        .any(|&class| decode_classes.holds_vision(class))
                    {
                        any_vision = true;
                        break;
                    }
                }
            }
        }
        if needs && any_pair && !any_served {
            *room = gap(EC_COMPATIBLE);
            return;
        }
        if items.decode_images && any_served && !any_vision {
            *room = gap(DECODE_VISION);
            return;
        }
        if held_off {
            scratch.shed_over = Some(ShedOver::Encoders);
            *room = gap(PLACES);
            return;
        }
        let vision = items.decode_images || (items.references && pixels && any_vision);
        let every_prefill = !needs || ahead.unwrap_or_else(&every_open);
        let lift = !every_prefill && needs && vetoed == AllVetoed::Steer && !key_cx.overload_lifted;
        let (oc, mut cx, mut decode_cx) = (cx, cx, decode_cx);
        let (prefill_held, decode_held);
        let (mut widened, mut prefill_narrowed) = (false, !every_prefill);
        let widen = |enc: &mut EncoderClasses| enc.widen_overloaded(encode.encoders, open_tail);
        let admit_widened = |enc: &EncoderClasses, prefill_places: &mut Vec<u32>| {
            let narrowed = !encode
                .prefill_classes
                .iter()
                .all(|&c| enc.serves_widened(c));
            if narrowed {
                let serves = |at: u32| enc.serves_widened(class_of(at as usize));
                admitted_places(prefill_places, pools.prefills.len(), oc.places, serves)?;
            }
            Some(narrowed)
        };
        let mut over_admits = false;
        let mut any_over = false;
        if !every_prefill {
            let whole = pools.prefills.len();
            let widens = lift && side.encoders.can_widen();
            let track = widens && scoped_pair();
            let deferred = track && side.encoders.has_deferred();
            side.prefill_places.clear();
            let visit = |at: u32| {
                let c = class_of(at as usize);
                if side.encoders.open().holds(c) {
                    side.prefill_places.push(at);
                } else {
                    any_over = any_over || (widens && side.encoders.over_holds(c));
                    if side.prefill_places.is_empty()
                        && track
                        && (!over_admits || deferred)
                        && side.encoders.note_over_match(c)
                    {
                        over_admits = true;
                    }
                }
            };
            let rows = (0..whole).map_while(|at| u32::try_from(at).ok());
            let held_off = if let Some(stated) = cx.places {
                super::places::debug_assert_ascending(stated);
                stated
                    .iter()
                    .copied()
                    .take_while(|&at| (at as usize) < whole)
                    .for_each(visit);
                let names_a_row = stated.first().is_some_and(|&at| (at as usize) < whole);
                let encoders = &side.encoders;
                let open = encoders.open();
                // Only a verified class is known to open: a deferred one needs its filter tail,
                // which a refusal does not ask, so the empty pass's `none` shed stands there.
                let verified_over = !any_over && widens && !encoders.has_deferred();
                side.prefill_places.is_empty()
                    && names_a_row
                    && rows.into_iter().any(|at| {
                        let c = class_of(at as usize);
                        open.holds(c) || (verified_over && encoders.over_holds(c))
                    })
            } else {
                rows.for_each(visit);
                false
            };
            if held_off {
                widened = any_over && widen(&mut side.encoders);
                let Some(narrowed) = widened
                    .then(|| admit_widened(&side.encoders, &mut side.prefill_places))
                    .flatten()
                else {
                    *room = gap(PLACES);
                    return;
                };
                prefill_narrowed = narrowed;
            }
            if prefill_narrowed {
                let places = Some(side.prefill_places.as_slice());
                prefill_held = Constraints { places, ..*cx };
                cx = &prefill_held;
            }
        }
        let every_decode = !vision || pools.decodes.iter().all(|row| row.vision);
        if !every_decode {
            let sees = |at: u32| pools.decodes.get(at as usize).is_some_and(|row| row.vision);
            let (whole, stated) = (pools.decodes.len(), decode_cx.places);
            let admitted = admitted_places(&mut side.decode_places, whole, stated, sees);
            let Some(places) = admitted else {
                // A call that lent it the decodes its request's number counts tells this refusal
                // from the prefills' by the word.
                scratch.shed_over = Some(ShedOver::Decodes);
                *room = gap(PLACES);
                return;
            };
            if decode_cx.counted {
                scratch.hold_counted_to_vision(pools.decodes);
            }
            decode_held = Constraints {
                places: Some(places),
                ..*decode_cx
            };
            decode_cx = &decode_held;
        }
        // Which sides this pass held to its places, for the side shadows an entry reads behind the
        // pass ([`Scratch::beside_encode_pair`]). The last pass to reach this line owns the scratch.
        side.pair_under = Some([prefill_narrowed, !every_decode]);
        let may_widen = lift && !widened && any_over && side.encoders.can_widen();
        scratch.want_overload_pair = may_widen;
        self.decide_pair_into(facts, pool, pools, cx, decode_cx, scratch, room);
        scratch.want_overload_pair = false;
        // A `has-capacity` shed waits for a slot unless it came from the liveness tier
        // (`Scratch::liveness_full`): a stalled pair is not worth the wait.
        let retries = may_widen
            && !scratch.overload_pair
            && match &*room {
                Decision::Pick(pick) => pick.trace.lifted == LiftedVeto::Liveness,
                Decision::Shed(r) => starts_retry(r, scratch),
                Decision::Queue(_) => false,
            };
        if retries && widen(&mut side.encoders) {
            std::hint::cold_path();
            let first = *room;
            let keep_first = matches!(first, Decision::Pick(_)) || scratch.liveness_full;
            let first_claimed = matches!(&first, Decision::Pick(p) if self.withdraw(facts, p));
            let saved = (keep_first && !first_claimed).then(|| {
                let left = scratch.pass_left();
                let under = side.pair_under;
                swap_saved(&mut side.saved, scratch, &mut side.prefill_places);
                (left, under)
            });
            if let Some(narrowed) = admit_widened(&side.encoders, &mut side.prefill_places) {
                widened = true;
                let places = narrowed.then_some(&*side.prefill_places).or(oc.places);
                let retry_cx = Constraints { places, ..*oc };
                side.pair_under = Some([narrowed, !every_decode]);
                self.decide_pair_into(facts, pool, pools, &retry_cx, decode_cx, scratch, room);
            } else {
                scratch.shed_over = None;
                scratch.closed_failure = None;
                side.pair_under = None;
                *room = gap(PLACES);
            }
            if keep_first && matches!(&*room, Decision::Shed(r) if restores_first(r, scratch)) {
                widened = false;
                if let Some((left, under)) = saved {
                    *room = first;
                    swap_saved(&mut side.saved, scratch, &mut side.prefill_places);
                    scratch.set_pass_left(left);
                    side.pair_under = under;
                } else {
                    let holds = |at: u32| side.encoders.open().holds(class_of(at as usize));
                    let n = pools.prefills.len();
                    let places = admitted_places(&mut side.prefill_places, n, oc.places, holds);
                    let held = Constraints { places, ..*oc };
                    side.pair_under = Some([true, !every_decode]);
                    self.decide_pair_into(facts, pool, pools, &held, decode_cx, scratch, room);
                }
            }
        }
        let Decision::Pick(pick) = room else {
            // Attribute an internally emptied pass whose widening only a fail-closed plugin
            // stopped so an unproven controller list does not convert the refusal into Busy.
            if let (Decision::Shed(r), Some(stage)) = (&mut *room, scratch.closed_failure) {
                let blocked =
                    !widened && may_widen && prefill_narrowed && side.prefill_places.is_empty();
                if blocked && r.reason == ShedReason::NoEndpoints && r.emptied_by == NO_STAGE {
                    std::hint::cold_path();
                    let admits = over_admits
                        || (side.encoders.has_deferred()
                            && side.encoders.admits_matched_deferred(
                                encode.encoders,
                                encode.classes,
                                row_wise_deferred,
                                open_tail,
                            ));
                    if admits {
                        r.emptied_by = stage;
                    }
                }
            }
            return;
        };
        if !needs {
            return;
        }
        let chosen = pick.targets.first().map(|target| target.position as usize);
        let class = chosen.map_or(0, class_of);
        let fallback_steered;
        let candidates = if widened && !side.encoders.open().holds(class) {
            let places = None;
            fallback_steered = Constraints { places, ..lifted };
            key_cx = &fallback_steered;
            side.encoders.overloaded()
        } else {
            side.encoders.opened()
        };
        let encoders_lifted = key_cx.overload_lifted && !encode_cx.overload_lifted;
        placed.overload_lifted = encoders_lifted;
        if encoders_lifted && pick.trace.lifted == LiftedVeto::None {
            pick.trace.lifted = LiftedVeto::Overload;
        }
        let mut form = EncodeHandoff::None;
        let kept = candidates.iter().filter_map(|&at| {
            let at = at as usize;
            let (row, of) = (encode.encoders.get(at)?, encode.facts.get(at)?);
            (of.class == class).then(|| {
                form = of.handoff;
                (at, row)
            })
        });
        let handed = Handed {
            affinity: encode.affinity,
            cells: encode.signal_cells,
            rows: encode.encoders.len(),
        };
        let offered = side.offered.admit(kept, handed, key_cx);
        debug_assert!(
            key_cx.places.is_none(),
            "a key's constraints state no place"
        );
        let (offered_rows, offered_affinity, offered_cells) = offered.stand_in();
        let offered_lists;
        let mut encode_cx = key_cx;
        if let Some(numbered) = offered.numbered() {
            offered_lists = numbered;
            encode_cx = &offered_lists;
        }
        let one = items.one.filter(|_| form == EncodeHandoff::Push);
        placed.one = one.is_some();
        let keys = one.as_ref().map_or(items.keys, std::slice::from_ref);
        let prepared = form == EncodeHandoff::PreparedInput;
        let lent = items.ring.and_then(|ring| {
            let profile = (Some(usize::from(index)), None);
            let asked = if self.key_place_of(profile) {
                Asked::Text
            } else {
                self.head_rule_of(profile).map(|_| Asked::Head)?
            };
            Some((ring, asked))
        });
        let bounded = prepared && self.key_place_of((Some(usize::from(index)), None));
        let limit = |at: usize| {
            let stated = encode.limit?;
            Some(stated(offered.origin(at as u32) as usize))
        };
        // Each key draws its own sequence, derived from the request's seed.
        let mut seeds = Draw::new(Draw::new(facts.seed).next_u64());
        let cap = |row: usize| limit(row).unwrap_or(u32::MAX);
        let spread = prepared && keys.len() > 1;
        let (mut run, mut runs) = (0, 1);
        if spread {
            light(offered_rows, cap, &mut side.among);
            runs = side.among.len().clamp(1, keys.len());
        }
        let every_key = &mut encode_facts;
        every_key.affinity = offered_affinity;
        every_key.signal_cells = offered_cells;
        let mut of_key = undecided();
        'runs: loop {
            let (of_run, among) = if spread {
                let first = cut_at(keys.len(), runs, run).start;
                let Some(of_run) = keys.get(first..=first) else {
                    break;
                };
                let left = &side.among[..];
                (of_run, (!left.is_empty()).then_some(left))
            } else {
                (keys, None)
            };
            let lit;
            let mut encode_cx = encode_cx;
            if let Some(left) = among.filter(|left| !bounded && left.len() != offered_rows.len()) {
                lit = Constraints {
                    places: Some(left),
                    ..*encode_cx
                };
                encode_cx = &lit;
            }
            for key in of_run {
                let place = lent.and_then(|(ring, asked)| {
                    let at = asked.place(ring, key.plain?)?;
                    Some((ring, [at]))
                });
                let (ring, ring_positions): (_, &[u64]) = match &place {
                    Some((ring, at)) => (Some(*ring), at),
                    None => (None, &[]),
                };
                let held;
                let mut encode_cx = encode_cx;
                if bounded {
                    let at = ring_positions.first().copied().unwrap_or(key.hash);
                    let room = &mut side.bounded;
                    match among {
                        None => {
                            let every = (0..offered_rows.len() as u32).zip(offered_rows);
                            under_the_bound(every, cap, at, room);
                        }
                        Some(among) => {
                            let left = among.iter().map(|&at| (at, &offered_rows[at as usize]));
                            under_the_bound(left, cap, at, room);
                        }
                    }
                    if side.bounded.len() != offered_rows.len() {
                        held = Constraints {
                            places: Some(&side.bounded),
                            ..*encode_cx
                        };
                        encode_cx = &held;
                    }
                }
                let ringed;
                let key_facts = match ring {
                    Some(_) => {
                        ringed = RequestFacts {
                            session_key: *key,
                            seed: seeds.next_u64(),
                            ring,
                            ring_positions,
                            ..*every_key
                        };
                        &ringed
                    }
                    None => {
                        every_key.session_key = *key;
                        every_key.seed = seeds.next_u64();
                        &*every_key
                    }
                };
                run_profile(
                    profile,
                    index,
                    key_facts,
                    pool,
                    Set::side(offered_rows, None, None),
                    encode_cx,
                    &mut side.run,
                    &mut of_key,
                );
                let target = match &of_key {
                    Decision::Pick(of_key) => of_key.targets.first(),
                    Decision::Shed(_) | Decision::Queue(_) => None,
                };
                let Some(target) = target else {
                    // A chunk's key that is turned away drops every chunk's encoder: one encoder of
                    // all the offered then takes the whole request.
                    if runs > 1 {
                        placed.encoders.clear();
                        side.among.clear();
                        (run, runs) = (0, 1);
                        continue 'runs;
                    }
                    // The pair's own queue keeps the prefill's claim for the pair it waits on; an
                    // item's names no pair to wait on.
                    let _ = self.withdraw(facts, pick);
                    *room = match of_key {
                        Decision::Pick(_) => gap(ENCODERS),
                        answered => answered,
                    };
                    return;
                };
                placed.encoders.push(Target {
                    position: offered.origin(target.position),
                    pair: None,
                    ..*target
                });
            }
            run += 1;
            if run == runs {
                break;
            }
            let taken = placed.encoders.last().map(|encoder| encoder.position);
            side.among.retain(|&at| Some(offered.origin(at)) != taken);
        }
    }

    /// Only a claim of this decision still unconfirmed goes; a verdict that is no claim writes
    /// nothing, so a pin the decision followed stands. Says whether a claim went.
    #[cold]
    #[inline(never)]
    fn withdraw(&self, facts: &RequestFacts<'_>, pick: &Pick) -> bool {
        let session = |phase| RequestFacts { phase, ..*facts }.session();
        let at = facts.now_micros;
        let mut went = false;
        if let SessionVerdict::Claimed(claimed) = pick.session_verdict {
            self.sessions
                .move_claim(session(Phase::Prefill), claimed, WorkerId(0), at);
            went = true;
        }
        let decode = pick.targets.first().and_then(|target| target.pair);
        let decode = decode.map(|pair| pair.decode_verdict.on(pair.decode_id));
        if let Some(SessionVerdict::Claimed(claimed)) = decode {
            self.sessions
                .move_claim(session(Phase::Decode), claimed, WorkerId(0), at);
            went = true;
        }
        went
    }
}
