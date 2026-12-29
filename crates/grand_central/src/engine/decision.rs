//! The host walks a pick's targets in order at dispatch. A remote decider
//! signals busy on its stream outside [`Decision`], triggering immediate fallback.

use std::fmt;

#[cfg(any(test, feature = "in-process"))]
use crate::engine::view::AffinityFacts;
#[cfg(feature = "controller")]
use crate::service::proto;
use crate::{
    document::spec::RulePlaced,
    engine::{
        sticky_sessions::{DecodeVerdict, SessionVerdict},
        view::{Candidate, WorkerId},
    },
};

/// Targets a decision carries at most: the pick and its alternates.
pub const MAX_TARGETS: usize = 4;

/// Most candidates a trace names with their scores.
pub const TRACE_TOP: usize = 3;

/// A worker a decision picks, the prefill when `pair` is set; outside the crate, build it from
/// `Target::default()` or [`Target::of`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Target {
    /// Position in the host's candidate slice (the prefill's for a pair).
    pub position: u32,
    pub id: WorkerId,
    pub dp_rank: u16,
    /// The decode side of a pair; the target itself is then the prefill.
    pub pair: Option<Pair>,
}

/// The decode side of a paired [`Target`], indexed in the host's decode slice.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Pair {
    pub decode_position: u32,
    pub decode_id: WorkerId,
    pub decode_dp_rank: u16,
    pub decode_verdict: DecodeVerdict,
    pub decode_placing: DecodePlacing,
}

impl Target {
    /// Creates an unpaired target.
    #[inline]
    #[must_use]
    pub fn of(record: &Candidate) -> Self {
        Self {
            position: record.position,
            id: record.id,
            dp_rank: record.dp_rank,
            pair: None,
        }
    }

    /// Pairs `prefill` with the defaults of [`Pair::of`] for `decode`.
    #[must_use]
    pub fn paired(prefill: &Candidate, decode: &Candidate) -> Self {
        Self {
            pair: Some(Pair::of(decode)),
            ..Self::of(prefill)
        }
    }
}

impl Pair {
    /// Builds the decode side from `decode`, with stage placement, no session verdict and a clear
    /// canary bit.
    #[must_use]
    pub fn of(decode: &Candidate) -> Self {
        Self {
            decode_position: decode.position,
            decode_id: decode.id,
            decode_dp_rank: decode.dp_rank,
            decode_verdict: DecodeVerdict::NONE,
            decode_placing: DecodePlacing::STAGES,
        }
    }
}

#[cfg(feature = "in-process")]
#[derive(Debug, Default)]
pub(crate) enum PairFallback {
    #[default]
    NoRetry,
    Retried,
    GateRefused,
}

#[cfg(feature = "in-process")]
impl PairFallback {
    pub(crate) fn retry(&mut self, gate_refused: bool) {
        if gate_refused {
            *self = Self::GateRefused;
        } else if !self.retried() {
            *self = Self::Retried;
        }
    }

    pub(crate) const fn retried(&self) -> bool {
        !matches!(self, Self::NoRetry)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum PairSide {
    Prefill,
    Decode,
}

impl PairSide {
    /// The prefill and decode sides, in the order a pair decides them.
    pub const BOTH: [Self; 2] = [Self::Prefill, Self::Decode];

    pub(crate) const fn index(self) -> usize {
        match self {
            Self::Prefill => 0,
            Self::Decode => 1,
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Prefill => "prefill",
            Self::Decode => "decode",
        }
    }
}

/// The targets of a decision, best first: the pick, then its alternates.
#[derive(Clone, Copy, Default)]
pub struct Targets {
    /// Entries from `len & LEN_MASK` on are stale: read and compare only those below it.
    items: [Target; MAX_TARGETS],
    /// [`Self::lead`] and [`Self::clear`] retain placement. [`Self::pair_under`] transfers it.
    /// A [`Placing`] below the pick's class. Ahead of `len`: decisions run slower the other way.
    placing: u8,
    /// Low 3 bits hold target count (`0..=MAX_TARGETS`); top 2 bits hold optional local overflow side.
    len: u8,
    overlap: Overlap,
}

/// Equality and debug output ignore stale entries beyond `len` left by [`Targets::clear`].
impl PartialEq for Targets {
    fn eq(&self, other: &Self) -> bool {
        self.len == other.len
            && self.placing == other.placing
            && self.overlap == other.overlap
            && self.as_slice() == other.as_slice()
    }
}

impl Eq for Targets {}

impl fmt::Debug for Targets {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut s = f.debug_struct("Targets");
        s.field("items", &self.as_slice())
            .field("placing", &Placing::of(self.placing))
            .field("class", &(self.placing >> Placing::BITS))
            .field("overlap", &self.overlap);
        if let Some(side) = self.local_side() {
            s.field("local_side", &side);
        }
        s.finish()
    }
}

impl Targets {
    const LEN_MASK: u8 = 0x07;
    const LOCAL_SIDE_SHIFT: u32 = 6;
    const LOCAL_SIDE_PREFILL: u8 = 1;
    const LOCAL_SIDE_DECODE: u8 = 2;

    #[inline]
    const fn count(&self) -> usize {
        (self.len & Self::LEN_MASK) as usize
    }

    pub const fn new() -> Self {
        Self {
            items: [Target {
                position: 0,
                id: WorkerId(0),
                dp_rank: 0,
                pair: None,
            }; MAX_TARGETS],
            len: 0,
            placing: Placing::Stages as u8,
            overlap: Overlap::NONE,
        }
    }

    /// Which side's pool a local-overflow `pd-pair` pick targets directly without KV transfer;
    /// `None` for normal single or paired decisions.
    #[inline]
    #[must_use]
    pub const fn local_side(&self) -> Option<PairSide> {
        match self.len >> Self::LOCAL_SIDE_SHIFT {
            Self::LOCAL_SIDE_PREFILL => Some(PairSide::Prefill),
            Self::LOCAL_SIDE_DECODE => Some(PairSide::Decode),
            _ => None,
        }
    }

    #[inline]
    pub(crate) fn set_local_side(&mut self, side: PairSide) {
        let bits = match side {
            PairSide::Prefill => Self::LOCAL_SIDE_PREFILL,
            PairSide::Decode => Self::LOCAL_SIDE_DECODE,
        };
        self.len = (self.len & Self::LEN_MASK) | (bits << Self::LOCAL_SIDE_SHIFT);
    }

    pub(crate) const fn untold() -> Self {
        Self {
            placing: Placing::RuleUntold as u8,
            ..Self::new()
        }
    }

    pub(crate) fn state(&mut self, overlap: Overlap) {
        self.overlap = overlap;
        self.placing &= Placing::MASK;
    }

    pub(crate) fn keep_overlap(&mut self, overlap: Overlap) {
        self.overlap = overlap;
    }

    /// States the class of a pick whose overlap is stated: its code, above the placing's bits.
    #[cfg(feature = "in-process")]
    pub(crate) fn classed(&mut self, bits: u8) {
        debug_assert_eq!(bits & Placing::MASK, 0);
        self.placing = (self.placing & Placing::MASK) | bits;
    }

    /// Records placement by the binding's sessions rule alone and whether the
    /// profile hears about it ([`PlacedBy`]).
    pub(crate) fn by_rule(&mut self, kept: RulePlaced) {
        self.placing = match kept {
            RulePlaced::Told => Placing::Rule,
            RulePlaced::Untold => Placing::RuleUntold,
        } as u8;
    }

    pub(crate) const fn placing(&self) -> u8 {
        self.placing
    }

    /// Returns false if already booked.
    #[cfg(feature = "in-process")]
    pub(crate) fn book(&mut self) -> bool {
        let free = !self.booked();
        self.placing |= Placing::BOOKED;
        free
    }

    #[cfg(feature = "in-process")]
    pub(crate) const fn booked(&self) -> bool {
        self.placing & Placing::BOOKED != 0
    }

    #[cfg(any(test, feature = "in-process"))]
    pub(crate) fn placed_as(&mut self, held: &Self) {
        self.placing = held.placing;
    }

    #[cfg(any(test, feature = "in-process"))]
    pub(crate) fn decode_placed_as(&mut self, held: &Pair) {
        let named = |pair: Pair| (pair.decode_id, pair.decode_dp_rank);
        let first = self.first().and_then(|first| first.pair);
        if first.map(named) != Some(named(*held)) {
            return;
        }
        let word = held.decode_placing.0 & !DecodePlacing::CANARY;
        let count = self.count();
        for target in &mut self.items[..count] {
            if let Some(pair) = &mut target.pair {
                let own = pair.decode_placing.0 & DecodePlacing::CANARY;
                pair.decode_placing.0 = word | own;
            }
        }
    }

    /// Append a target; a list already full keeps what it has.
    pub fn push(&mut self, target: Target) {
        let count = self.count();
        if count < MAX_TARGETS {
            self.items[count] = target;
            self.len += 1;
        }
    }

    pub(crate) fn pair_under(
        &mut self,
        prefill: &Target,
        decode: SessionVerdict,
        placed: u8,
        canary: bool,
    ) {
        // Booking happens after issue, and no decode list is classed: neither bit enters a pair.
        #[cfg(feature = "in-process")]
        debug_assert!(self.placing < Placing::BOOKED, "a booked or classed list");
        let mut verdict = DecodeVerdict::of(decode);
        let bit = if canary { DecodePlacing::CANARY } else { 0 };
        let placing = DecodePlacing(self.placing | bit);
        self.len &= Self::LEN_MASK;
        let count = self.count();
        for target in &mut self.items[..count] {
            *target = Target {
                position: prefill.position,
                id: prefill.id,
                dp_rank: prefill.dp_rank,
                pair: Some(Pair {
                    decode_position: target.position,
                    decode_id: target.id,
                    decode_dp_rank: target.dp_rank,
                    decode_verdict: std::mem::take(&mut verdict),
                    decode_placing: placing,
                }),
            };
        }
        self.placing = placed;
        self.overlap = Overlap::NONE;
    }

    /// Clears targets, overlap, local overflow side and selection class, retaining placement and
    /// booking.
    pub fn clear(&mut self) {
        self.len = 0;
        self.placing &= Placing::MASK;
        self.overlap = Overlap::NONE;
    }

    /// Drops any overflow, overlap and selection class, even if the first target stays the same.
    pub fn lead(&mut self, target: Target) {
        let mut led = Self::new();
        led.placing = self.placing & Placing::MASK;
        if let Some(side) = self.local_side() {
            led.set_local_side(side);
        }
        led.push(target);
        for t in self.as_slice() {
            if *t != target {
                led.push(*t);
            }
        }
        *self = led;
    }

    pub fn len(&self) -> usize {
        self.count()
    }

    pub fn is_empty(&self) -> bool {
        self.count() == 0
    }

    pub fn first(&self) -> Option<&Target> {
        self.as_slice().first()
    }

    pub fn as_slice(&self) -> &[Target] {
        &self.items[..self.count()]
    }

    pub fn iter(&self) -> std::slice::Iter<'_, Target> {
        self.as_slice().iter()
    }
}

/// Why a decision sheds a request; the host maps each reason to a status code and `Retry-After`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[expect(clippy::exhaustive_enums, reason = "a caller answers every case")]
pub enum ShedReason {
    Saturated,
    FlowLimit,
    NoEndpoints,
    PolicyDeclined,
    Deadline,
}

/// Admission `rate_limits` test amounts in variant order. The same order
/// determines [`Shed::amount`] across refusing limits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum LimitAmount {
    Requests,
    Tokens,
    OutputTokens,
    UncachedTokens,
    CachedTokens,
    InputTokens,
}

impl LimitAmount {
    /// Metric and log label, omitting the rate limit's `_per_minute` suffix.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Requests => "requests",
            Self::Tokens => "tokens",
            Self::OutputTokens => "output_tokens",
            Self::UncachedTokens => "uncached_tokens",
            Self::CachedTokens => "cached_tokens",
            Self::InputTokens => "input_tokens",
        }
    }
}

/// Candidate count after filtering, or [`Self::NOT_COUNTED`] when no filtering pass ran.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub struct Survivors(u32);

impl Survivors {
    /// No count: the decision skipped the filtering pass.
    pub const NOT_COUNTED: Self = Self(u32::MAX);

    /// Saturate at `u32::MAX - 1` so a real count never reads as missing.
    pub const fn counted(kept: u32) -> Self {
        Self(if kept == Self::NOT_COUNTED.0 {
            kept - 1
        } else {
            kept
        })
    }

    pub const fn get(self) -> Option<u32> {
        if self.0 == Self::NOT_COUNTED.0 {
            None
        } else {
            Some(self.0)
        }
    }
}

impl fmt::Debug for Survivors {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.get().fmt(f)
    }
}

/// Which soft veto, if any, a decision lifted because that veto left no candidate eligible.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
#[non_exhaustive]
pub enum LiftedVeto {
    #[default]
    None,
    Overload,
    Liveness,
}

#[cfg(feature = "controller")]
impl From<LiftedVeto> for proto::LiftedVeto {
    fn from(mark: LiftedVeto) -> Self {
        match mark {
            LiftedVeto::None => Self::None,
            LiftedVeto::Overload => Self::Overload,
            LiftedVeto::Liveness => Self::Liveness,
        }
    }
}

/// The trace header and explain calls report this decision data.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct Trace {
    pub profile: u16,
    pub survivors: Survivors,
    pub top: [(WorkerId, f32); TRACE_TOP],
    pub top_len: u8,
    pub seed: u64,
    pub generation: u64,
    pub lifted: LiftedVeto,
}

impl Default for Trace {
    #[inline]
    fn default() -> Self {
        Self {
            profile: Self::NO_PROFILE,
            survivors: Survivors::default(),
            top: Default::default(),
            top_len: 0,
            seed: 0,
            generation: 0,
            lifted: LiftedVeto::default(),
        }
    }
}

impl Trace {
    /// The profile count cannot exceed this value, so it cannot be a profile position.
    pub const NO_PROFILE: u16 = u16::MAX;

    /// The profile the decision ran under, `None` when no profile resolved; a shed names it even if
    /// none of its stages ran.
    #[must_use]
    pub const fn made_under(&self) -> Option<u16> {
        if self.profile == Self::NO_PROFILE {
            None
        } else {
            Some(self.profile)
        }
    }

    /// Whether the decision skipped the filtering pass, so `survivors` holds no count.
    pub const fn drew_first(&self) -> bool {
        self.survivors.get().is_none()
    }

    #[cfg(feature = "controller")]
    pub(crate) fn wire(&self) -> proto::Trace {
        let profile = self.made_under();
        proto::Trace {
            profile: u32::from(profile.unwrap_or_default()),
            no_profile: profile.is_none(),
            survivors: self.survivors.get(),
            drew_first: self.drew_first(),
            top: self
                .top
                .iter()
                .take(usize::from(self.top_len))
                .map(|&(id, score)| proto::Scored {
                    worker_id: id.0,
                    score,
                    ..proto::Scored::default()
                })
                .collect(),
            seed: self.seed,
            generation: self.generation,
            lifted: proto::LiftedVeto::from(self.lifted) as i32,
            ..proto::Trace::default()
        }
    }
}

/// What an [`Overlap`] was measured from, which sets the units of its `blocks` and `of`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
#[non_exhaustive]
pub enum OverlapSource {
    #[default]
    None,
    Index,
    Predictor,
    /// Token ids count in tokens and text in UTF-8 bytes, excluding the host marker in both counts.
    Tree,
    Map,
}

/// The first target's share is `blocks / of` in [`OverlapSource`] units; only [`Self::NONE`] has a
/// zero total. Both counts shift right together to fit `of` in 16 bits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Overlap {
    pub blocks: u16,
    pub of: u16,
    pub source: OverlapSource,
    pub margin_held: bool,
}

#[cfg(feature = "in-process")]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Share {
    blocks: u16,
    of: u16,
}

#[cfg(feature = "in-process")]
impl Share {
    #[must_use]
    pub(crate) fn held_of(self, tokens: u32) -> u32 {
        if self.of == 0 {
            return 0;
        }
        let held = u64::from(tokens) * u64::from(self.blocks) / u64::from(self.of);
        u32::try_from(held).map_or(tokens, |held| held.min(tokens))
    }
}

impl Overlap {
    /// No overlap stated: zero of zero, from no source.
    pub const NONE: Self = Self {
        blocks: 0,
        of: 0,
        source: OverlapSource::None,
        margin_held: false,
    };

    #[cfg(feature = "in-process")]
    #[must_use]
    pub(crate) const fn share(self) -> Share {
        Share {
            blocks: self.blocks,
            of: self.of,
        }
    }

    pub(crate) fn of(blocks: u32, indexed: bool, request_blocks: u32, margin_held: bool) -> Self {
        let source = if blocks == 0 {
            OverlapSource::None
        } else if indexed {
            OverlapSource::Index
        } else {
            OverlapSource::Predictor
        };
        Self::halved(blocks, request_blocks, source, margin_held)
    }

    /// A zero match is a miss, but a small positive match keeps its tree source even if scaling
    /// rounds it to zero.
    pub(crate) fn in_tree(matched: u32, of: u32, margin_held: bool) -> Self {
        let source = if matched == 0 {
            OverlapSource::None
        } else {
            OverlapSource::Tree
        };
        Self::halved(matched, of, source, margin_held)
    }

    /// A zero head states no share, unlike a tree miss. Both counts are in tokens.
    #[cfg(any(test, feature = "in-process"))]
    pub(crate) fn in_map(head: u32, of: u32) -> Self {
        if head == 0 {
            return Self::NONE;
        }
        Self::halved(head, of, OverlapSource::Map, false)
    }

    fn halved(held: u32, of: u32, source: OverlapSource, margin_held: bool) -> Self {
        let shift = (u32::BITS - of.leading_zeros()).saturating_sub(u16::BITS);
        Self {
            blocks: u16::try_from(held >> shift).unwrap_or(u16::MAX),
            of: u16::try_from(of >> shift).unwrap_or(u16::MAX),
            source,
            margin_held,
        }
    }

    #[cfg(any(test, feature = "in-process"))]
    pub(crate) fn held(entry: AffinityFacts, request_blocks: u32) -> Self {
        let blocks = entry.overlap_blocks.max(entry.predicted_blocks);
        Self::of(
            blocks,
            entry.overlap_blocks == blocks,
            request_blocks,
            false,
        )
    }
}

/// Who placed the first target: the profile's stages or the sessions rule alone.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
#[non_exhaustive]
pub enum PlacedBy {
    #[default]
    Stages,
    Rule,
}

/// Reserve separate bits for untold and booked so either takes a single test.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Placing {
    #[default]
    Stages = 0,
    Rule = 1,
    RuleUntold = 2,
    #[cfg(feature = "in-process")]
    StagesBooked = Self::BOOKED,
    #[cfg(feature = "in-process")]
    RuleBooked = 1 | Self::BOOKED,
    #[cfg(feature = "in-process")]
    RuleUntoldBooked = 2 | Self::BOOKED,
}

impl Placing {
    #[cfg(feature = "in-process")]
    const BOOKED: u8 = 4;
    #[cfg(any(test, feature = "in-process"))]
    const UNTOLD: u8 = Self::RuleUntold as u8;
    pub(crate) const BITS: u32 = 3;
    const MASK: u8 = (1 << Self::BITS) - 1;

    const fn of(byte: u8) -> Self {
        match byte & Self::MASK {
            0 => Self::Stages,
            1 => Self::Rule,
            #[cfg(feature = "in-process")]
            4 => Self::StagesBooked,
            #[cfg(feature = "in-process")]
            5 => Self::RuleBooked,
            #[cfg(feature = "in-process")]
            6 => Self::RuleUntoldBooked,
            _ => Self::RuleUntold,
        }
    }
}

/// The decode side's independent placement and notification rule.
/// Every byte must be valid so this field cannot encode `Option<Pair>`
/// presence or change the pick's layout. Unknown placements read as stages.
/// [`Self::placed_by`] and `untold` mask the canary bit. With it set, the
/// whole byte compares unequal to all three placement constants.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DecodePlacing(u8);

impl DecodePlacing {
    /// The profile's stages placed the side ([`PlacedBy::Stages`]).
    pub const STAGES: Self = Self(Placing::Stages as u8);
    /// The sessions rule alone placed the decode and the profile is told.
    pub const RULE: Self = Self(Placing::Rule as u8);
    /// The sessions rule alone placed the decode and keeps it from the profile.
    pub const RULE_UNTOLD: Self = Self(Placing::RuleUntold as u8);
    /// No placement value may use this bit.
    const CANARY: u8 = 0x80;

    #[must_use]
    pub const fn placed_by(self) -> PlacedBy {
        match Self(self.0 & !Self::CANARY) {
            Self::RULE | Self::RULE_UNTOLD => PlacedBy::Rule,
            _ => PlacedBy::Stages,
        }
    }

    #[cfg(any(test, feature = "in-process"))]
    pub(crate) const fn untold(self) -> bool {
        self.0 & !Self::CANARY == Self::RULE_UNTOLD.0
    }

    /// Whether the pair decided under the binding's canary, asked once by its first decision.
    #[must_use]
    pub const fn under_canary(self) -> bool {
        self.0 & Self::CANARY != 0
    }

    #[cfg(feature = "controller")]
    #[must_use]
    pub(crate) const fn decided_under(self, canary: bool) -> Self {
        if canary {
            Self(self.0 | Self::CANARY)
        } else {
            self
        }
    }
}

/// A decision's targets, trace and session verdict; copy the verdict to the committed lease.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct Pick {
    pub targets: Targets,
    pub trace: Trace,
    pub session_verdict: SessionVerdict,
}

impl Pick {
    /// The first target's prompt overlap.
    pub const fn overlap(&self) -> Overlap {
        self.targets.overlap
    }

    /// Which side's pool a `pd-pair` local-overflow decision selected directly without KV
    /// transfer; `None` for normal single or paired picks.
    #[must_use]
    pub const fn local_side(&self) -> Option<PairSide> {
        self.targets.local_side()
    }

    /// The class of a single named-holder pick, stated with its overlap; `None` for any other pick.
    #[cfg(feature = "in-process")]
    #[must_use]
    pub fn selection(&self) -> Option<super::SelectionClass> {
        let stated = self.targets.overlap.of != 0;
        super::selection::coded(self.targets.placing >> Placing::BITS).filter(|_| stated)
    }

    /// Only the first target receives the share. Alternates get no credit.
    #[cfg(feature = "in-process")]
    #[must_use]
    pub(crate) const fn share_at(&self, index: usize) -> Share {
        if index != 0 {
            return Share { blocks: 0, of: 0 };
        }
        self.targets.overlap.share()
    }

    /// For pairs this reports prefill placement. See [`DecodePlacing::placed_by`]
    /// for the decode. On a later decode the guard and host see the original
    /// prefill placement. Stages hearing that issue see only decode placement
    /// before the prefill placement is restored.
    pub const fn placed_by(&self) -> PlacedBy {
        match Placing::of(self.targets.placing) {
            Placing::Stages => PlacedBy::Stages,
            Placing::Rule | Placing::RuleUntold => PlacedBy::Rule,
            #[cfg(feature = "in-process")]
            Placing::StagesBooked => PlacedBy::Stages,
            #[cfg(feature = "in-process")]
            Placing::RuleBooked | Placing::RuleUntoldBooked => PlacedBy::Rule,
        }
    }

    #[cfg(any(test, feature = "in-process"))]
    pub(crate) const fn untold(&self) -> bool {
        self.targets.placing & Placing::UNTOLD != 0
    }

    #[cfg(any(test, feature = "in-process"))]
    #[inline]
    pub(crate) fn decode_untold(&self) -> bool {
        match self.targets.first().and_then(|first| first.pair) {
            Some(pair) => pair.decode_placing.untold(),
            None => self.untold(),
        }
    }
}

/// A refused request: why, which stage emptied the list, when a retry may help and the trace.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct Shed {
    pub reason: ShedReason,
    pub emptied_by: &'static str,
    /// Seconds after which a retry may find room, at least one. Zero means no retry helps.
    pub retry_after_secs: u16,
    pub wait_allowed: bool,
    pub amount: Option<LimitAmount>,
    pub side: Option<PairSide>,
    pub trace: Trace,
}

/// A host holding the request waits in binding admission order and retries on a capacity signal; a
/// host that holds no requests refuses it.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct Queue {
    pub ticket: u64,
    pub max_wait_micros: u32,
    pub trace: Trace,
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[expect(clippy::exhaustive_enums, reason = "a caller answers every case")]
pub enum Decision {
    Pick(Pick),
    Shed(Shed),
    Queue(Queue),
}

impl Decision {
    pub fn pick(&self) -> Option<&Pick> {
        match self {
            Self::Pick(pick) => Some(pick),
            Self::Shed(_) | Self::Queue(_) => None,
        }
    }

    pub fn trace(&self) -> &Trace {
        match self {
            Self::Pick(pick) => &pick.trace,
            Self::Shed(shed) => &shed.trace,
            Self::Queue(queue) => &queue.trace,
        }
    }

    #[cfg(feature = "in-process")]
    #[must_use]
    pub(crate) fn again() -> Self {
        Self::Pick(Pick::default())
    }

    /// Like [`Self::again`], but the named profile's draw filtered out every
    /// holder offered. The host must skip those holders on retry.
    #[cfg(feature = "in-process")]
    #[must_use]
    pub(crate) fn again_under(profile: u16) -> Self {
        let mut pick = Pick::default();
        pick.trace.profile = profile;
        Self::Pick(pick)
    }

    /// `None` for a decision, `Some(false)` for [`Self::again`] and
    /// `Some(true)` for [`Self::again_under`].
    #[cfg(feature = "in-process")]
    #[must_use]
    pub(crate) fn asks_again(&self) -> Option<bool> {
        match self {
            Self::Pick(pick) if pick.targets.is_empty() => Some(pick.trace.made_under().is_some()),
            Self::Pick(_) | Self::Shed(_) | Self::Queue(_) => None,
        }
    }

    #[must_use]
    pub(crate) fn of_side(mut self, side: PairSide) -> Self {
        if let Self::Shed(shed) = &mut self {
            shed.side = Some(side);
        }
        self
    }
}

/// How a shadow's decision stands beside the live one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ShadowKind {
    Agreed,
    OtherTarget,
    OtherOutcome,
    Skipped,
}

impl ShadowKind {
    /// Compares outcomes and, when both picked, first targets.
    pub fn of(live: &Decision, shadow: &Decision) -> Self {
        use Decision::{Pick, Queue, Shed};

        match (live, shadow) {
            (Pick(a), Pick(b)) => {
                if a.targets.first() == b.targets.first() {
                    Self::Agreed
                } else {
                    Self::OtherTarget
                }
            }
            (_, Shed(shed)) if shed.emptied_by == SHADOW_FRAMES => Self::Skipped,
            (Shed(_), Shed(_)) | (Queue(_), Queue(_)) => Self::Agreed,
            (Pick(_), Shed(_) | Queue(_))
            | (Shed(_), Pick(_) | Queue(_))
            | (Queue(_), Pick(_) | Shed(_)) => Self::OtherOutcome,
        }
    }

    pub(crate) const COUNT: usize = 4;

    /// Counter order. Keep in sync with `Self::index`.
    pub const ALL: [Self; Self::COUNT] = [
        Self::Agreed,
        Self::OtherTarget,
        Self::OtherOutcome,
        Self::Skipped,
    ];

    pub(crate) const fn index(self) -> usize {
        match self {
            Self::Agreed => 0,
            Self::OtherTarget => 1,
            Self::OtherOutcome => 2,
            Self::Skipped => 3,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Agreed => "agreed",
            Self::OtherTarget => "other-target",
            Self::OtherOutcome => "other-outcome",
            Self::Skipped => "skipped",
        }
    }
}

pub(crate) const WIRES: &str = "wires";

pub(crate) const SUBSET_HINT: &str = "subset-hint";

pub(crate) const PLACES: &str = "places";

/// Treat any shed under this name as a decline.
pub const TARGET_WORKER: &str = "target-worker";

/// The `emptied_by` of a `PolicyDeclined` shed when no plan binds the request kind for this model.
pub const BINDING: &str = "binding";

/// The `emptied_by` of a `FlowLimit` shed at the admission's ticket cap.
pub const ADMISSION: &str = "admission";

/// The `emptied_by` of a `PolicyDeclined` shed when a request asks for a ticket after admission
/// closed for shutdown.
pub const ADMISSION_CLOSED: &str = "admission-closed";

/// Only the first ask of the initial attempt faces `rate_limits` in `enforce` mode.
pub const ADMISSION_LIMIT: &str = "admission-limit";

/// The `emptied_by` of a `Saturated` shed when a `can_preempt` arrival evicts a `preemptible`
/// request without requeue.
pub const ADMISSION_PREEMPTED: &str = "admission-preempted";

/// The `emptied_by` of a `PolicyDeclined` shed when `override: allowed` but the binding cannot name
/// the requested profile.
pub const PROFILE_OVERRIDE: &str = "profile-override";

/// Engine refusal names match exactly, including case; a spec naming one fails with
/// [`SpecError::BadStage`](crate::document::SpecError::BadStage).
#[must_use]
pub fn refuses_under(name: &str) -> bool {
    KEPT.contains(&name)
}

pub(crate) const VISION: &str = "vision";

pub(crate) const REFERENCES: &str = "references";

pub(crate) const PIPELINE: &str = "pipeline";

pub(crate) const CACHE_PARTITION: &str = "cache-partition";

pub(crate) const CONTEXT_WINDOW: &str = "context-window";

pub(crate) const DECODING: &str = "decoding";

pub(crate) const REALTIME: &str = "realtime";

impl crate::engine::UnmetDemand {
    /// Runtime shares the gateway wire check's name and vision shares the `epd` rule's.
    #[must_use]
    pub const fn stage(self) -> &'static str {
        match self {
            Self::Runtime => WIRES,
            Self::Vision => VISION,
            Self::References => REFERENCES,
            Self::Pipeline => PIPELINE,
            Self::CachePartition => CACHE_PARTITION,
            Self::Window => CONTEXT_WINDOW,
            Self::Decoding => DECODING,
            Self::Realtime => REALTIME,
        }
    }
}

pub(crate) const AFFINITY_COLUMN: &str = "affinity-column";

pub(crate) const WRITTEN_ROWS: &str = "written-rows";

pub(crate) const SHADOW_FRAMES: &str = "shadow-frames";

pub(crate) const NO_STAGE: &str = "none";

pub(crate) const PARTNERS: &str = "partners";

pub(crate) const PARTNERED: &str = "partnered";

pub(crate) const PREFILL_GONE: &str = "prefill-gone";

pub(crate) const ENCODERS: &str = "encoders";

pub(crate) const ENCODE_VISION: &str = "encode-vision";

pub(crate) const EC_COMPATIBLE: &str = "ec-compatible";

pub(crate) const ENCODE_MEDIA: &str = "encode-media";

pub(crate) const DECODE_VISION: &str = "decode-vision";

pub(crate) const ENCODE_COLUMN: &str = "encode-column";

pub(crate) const ENCODE_SCOPE: &str = "encode-scope";

pub(crate) const DECODE_LATER: &str = "decode-later";

pub(crate) const ENCODE_ITEMS: &str = "encode-items";

pub(crate) const ADMITS: &str = "admits";

pub(crate) const BUDGET: &str = "budget";

pub(crate) const BINDING_LABELS: &str = "binding-labels";

pub(crate) use crate::names::CONTROLLER;

pub(crate) const KEPT: [&str; 37] = [
    WIRES,
    SUBSET_HINT,
    PLACES,
    TARGET_WORKER,
    BINDING,
    ADMISSION,
    ADMISSION_CLOSED,
    ADMISSION_LIMIT,
    ADMISSION_PREEMPTED,
    PROFILE_OVERRIDE,
    VISION,
    REFERENCES,
    PIPELINE,
    CACHE_PARTITION,
    CONTEXT_WINDOW,
    DECODING,
    REALTIME,
    AFFINITY_COLUMN,
    WRITTEN_ROWS,
    SHADOW_FRAMES,
    NO_STAGE,
    PARTNERS,
    PARTNERED,
    PREFILL_GONE,
    ENCODERS,
    ENCODE_VISION,
    EC_COMPATIBLE,
    ENCODE_MEDIA,
    DECODE_VISION,
    ENCODE_COLUMN,
    ENCODE_SCOPE,
    DECODE_LATER,
    ENCODE_ITEMS,
    ADMITS,
    BUDGET,
    BINDING_LABELS,
    CONTROLLER,
];

#[cfg_attr(
    not(feature = "in-process"),
    expect(
        dead_code,
        reason = "the deciders that say it are built under `in-process`"
    )
)]
pub(crate) fn shed(
    reason: ShedReason,
    emptied_by: &'static str,
    seed: u64,
    generation: u64,
) -> Decision {
    Decision::Shed(Shed {
        reason,
        emptied_by,
        retry_after_secs: 1,
        wait_allowed: false,
        amount: None,
        side: None,
        trace: Trace {
            seed,
            generation,
            ..Trace::default()
        },
    })
}

#[cfg(test)]
#[path = "../../tests/unit/engine/decision/tests.rs"]
mod tests;
