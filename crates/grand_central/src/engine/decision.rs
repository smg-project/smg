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

/// Candidates a trace names with their scores.
pub const TRACE_TOP: usize = 3;

/// Outside the crate, set fields on `Target::default()` or [`Target::of`]
/// and end patterns with `..` to allow new fields.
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

/// The decode side, indexed in the host's decode slice. The host arranges the rendezvous
/// at dispatch. Build it as for [`Target`], from the default or [`Pair::of`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Pair {
    pub decode_position: u32,
    pub decode_id: WorkerId,
    pub decode_dp_rank: u16,
    /// The first target's pair carries the decode session verdict. A claim names
    /// that pair's decode. [`Pick::session_verdict`] covers the prefill.
    pub decode_verdict: DecodeVerdict,
    /// All pairs in a pick share the decode decision's placement and notification rule.
    /// [`Pick::placed_by`] covers the prefill.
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
    /// Defaults to stage placement, no session verdict and a clear canary bit.
    /// For a later decode, pass the first decision's actual target so it retains
    /// the canary choice ([`DecodePlacing::under_canary`]).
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

/// After either side retries, the whole pass needs its own stream.
/// Only a failed draw with a gate refusal pauses later draws.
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
    /// Both sides, the prefill first: the order a pair decides them in.
    pub const BOTH: [Self; 2] = [Self::Prefill, Self::Decode];

    /// The side's place in a table of the two ([`Self::BOTH`]).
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

/// Best first. Before prefill dispatch, alternates can replace the pair.
/// After dispatch they can change only the chosen prefill's decode.
#[derive(Clone, Copy, Default)]
pub struct Targets {
    items: [Target; MAX_TARGETS],
    /// [`Self::lead`] and [`Self::clear`] retain placement. [`Self::pair_under`] transfers it.
    /// A [`Placing`] below the pick's class. Ahead of `len`: decisions run slower the other way.
    placing: u8,
    len: u8,
    overlap: Overlap,
}

/// Equality and debug output ignore stale entries beyond `len` left by [`Targets::clear`].
impl PartialEq for Targets {
    fn eq(&self, other: &Self) -> bool {
        self.placing == other.placing
            && self.overlap == other.overlap
            && self.as_slice() == other.as_slice()
    }
}

impl Eq for Targets {}

impl fmt::Debug for Targets {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Targets")
            .field("items", &self.as_slice())
            .field("placing", &Placing::of(self.placing))
            .field("class", &(self.placing >> Placing::BITS))
            .field("overlap", &self.overlap)
            .finish()
    }
}

impl Targets {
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

    /// `Sides::with_held_single` lends a targetless pick for an untold single.
    /// For an untold prefill, `Sides::with_held_pair` adds targets to this list.
    pub(crate) const fn untold() -> Self {
        Self {
            placing: Placing::RuleUntold as u8,
            ..Self::new()
        }
    }

    /// A lease file can restore recorded overlap on a borrowed pick for dispatch
    /// and for a single's subsequent end. `Sides::stating` skips misses and untold picks.
    pub(crate) fn state(&mut self, overlap: Overlap) {
        self.overlap = overlap;
        self.placing &= Placing::MASK;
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

    /// Only `InProcess` marks a booking on admission load limits, after issue. The flag lives
    /// on the pick alone; the limits use the lease to end the booking. An untold pick takes
    /// it too: its dispatch bypasses the send count, so admission counts it via
    /// `Admitted::dispatched_untold`. Returns false if already booked.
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

    /// A later decode makes no prefill decision. Restore the first decision's
    /// prefill placement from the held pick because the lease lacks it.
    #[cfg(any(test, feature = "in-process"))]
    pub(crate) fn placed_as(&mut self, held: &Self) {
        self.placing = held.placing;
    }

    /// If a later call finds the held decode first (same id and rank), by the
    /// original claim or by stages, all pairs retain the original placement.
    /// A different first decode keeps the new placement. Either way, each pair
    /// keeps this call's canary bit under the current spec.
    #[cfg(any(test, feature = "in-process"))]
    pub(crate) fn decode_placed_as(&mut self, held: &Pair) {
        let named = |pair: Pair| (pair.decode_id, pair.decode_dp_rank);
        let first = self.first().and_then(|first| first.pair);
        if first.map(named) != Some(named(*held)) {
            return;
        }
        let word = held.decode_placing.0 & !DecodePlacing::CANARY;
        for target in &mut self.items[..usize::from(self.len)] {
            if let Some(pair) = &mut target.pair {
                let own = pair.decode_placing.0 & DecodePlacing::CANARY;
                pair.decode_placing.0 = word | own;
            }
        }
    }

    /// Append a target; a list already full keeps what it has.
    pub fn push(&mut self, target: Target) {
        if usize::from(self.len) < MAX_TARGETS {
            self.items[usize::from(self.len)] = target;
            self.len += 1;
        }
    }

    /// Pair the fresh decode list with `prefill` in order. The sides decide independently, so
    /// a sessions rule may place just one. Each pair takes the list's placement and the
    /// binding's `canary` choice for that decision; only the first takes `decode`
    /// ([`Pair::decode_verdict`]). The list takes the prefill's `placed` and drops decode
    /// overlap so `InProcess` can record prefill overlap. As with [`Self::clear`], accessors
    /// must ignore untouched entries beyond the count.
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
        for target in &mut self.items[..usize::from(self.len)] {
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

    /// Clears targets, overlap and selection class, retaining placement and booking.
    pub fn clear(&mut self) {
        self.len = 0;
        self.placing &= Placing::MASK;
        self.overlap = Overlap::NONE;
    }

    /// Move `target` first, removing equal copies and preserving the remaining order.
    /// Drop any overflow, overlap and selection class, even if the first target stays the same.
    pub fn lead(&mut self, target: Target) {
        let mut led = Self::new();
        led.placing = self.placing & Placing::MASK;
        led.push(target);
        for t in self.as_slice() {
            if *t != target {
                led.push(*t);
            }
        }
        *self = led;
    }

    pub fn len(&self) -> usize {
        usize::from(self.len)
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn first(&self) -> Option<&Target> {
        self.as_slice().first()
    }

    pub fn as_slice(&self) -> &[Target] {
        &self.items[..usize::from(self.len)]
    }

    pub fn iter(&self) -> std::slice::Iter<'_, Target> {
        self.as_slice().iter()
    }
}

/// The host maps each reason to a status code and `Retry-After`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[expect(clippy::exhaustive_enums, reason = "a caller answers every case")]
pub enum ShedReason {
    /// Every candidate is over the overload thresholds and shedding is on.
    Saturated,
    /// A queue at its limit, or a rate limit's budget.
    FlowLimit,
    /// Nothing routable is left after the filters.
    NoEndpoints,
    /// The picker declined every surviving candidate.
    PolicyDeclined,
    /// The decision budget passed.
    Deadline,
}

/// Admission `rate_limits` test amounts in variant order. The same order
/// determines [`Shed::amount`] across refusing limits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum LimitAmount {
    /// The count of requests: `requests_per_minute`.
    Requests,
    /// The tokens of every kind together: `tokens_per_minute`.
    Tokens,
    /// The tokens of the answers: a budget of output tokens.
    OutputTokens,
    /// Prompt tokens the worker computes.
    UncachedTokens,
    /// Prompt tokens the worker takes from cache.
    CachedTokens,
    /// The whole of the prompts, cached or not: a budget of input tokens.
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

/// Candidate count after filtering, zero by default. When [`Trace::drew_first`]
/// is true, [`Self::get`] returns `None`, even for a keyed pick without a draw.
/// Display the absence instead of a number.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub struct Survivors(u32);

impl Survivors {
    /// No count: the decision drew first.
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

/// Hosts count picks by the soft veto lifted when it left nobody eligible,
/// in the all-vetoed rule's lift order. One mark covers the pick and alternates.
/// If the veto left a session key no worker, the pick also records the lift
/// when the key stays on its worker or passes on at the sessions rule's
/// in-flight cap. A prefill profile weighing load against affinity marks a pair
/// if no prefill stood under the veto. Encode requests include overload lifted
/// for encoders.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
#[non_exhaustive]
pub enum LiftedVeto {
    /// No veto was lifted.
    #[default]
    None,
    /// The overload veto: every usable worker was over its thresholds.
    Overload,
    /// No worker stood until the veto lifted. The pick is among workers of doubtful liveness.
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
/// When ranks put rows in front, [`Self::top`] may show different scores
/// from a full pass. Stages asked only about the front normalize over it.
/// The rows and order agree with the full pass except within ties in its
/// rounded sums. The full pass draws among tied rows and front scores order
/// them. A tie across the cutoff can change which tied rows appear.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct Trace {
    /// The position of the profile the decision was made under, or
    /// [`Self::NO_PROFILE`] where it was made ahead of every profile.
    pub profile: u16,
    pub survivors: Survivors,
    /// Top combined scores among the rows compared, best first. The picker may narrow
    /// the survivors. See [`Trace`] for front scoring and [`Self::drew_first`] for draws.
    pub top: [(WorkerId, f32); TRACE_TOP],
    /// Number of populated `top` rows. Even after comparisons a retained single or pair pick
    /// skips them if no stage takes issue events and the spec keeps no sample.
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
    /// No binding resolved a profile. The profile count cannot exceed this value,
    /// so it cannot be a profile position.
    pub const NO_PROFILE: u16 = u16::MAX;

    /// A shed names a resolved profile even if none of its stages ran.
    #[must_use]
    pub const fn made_under(&self) -> Option<u16> {
        if self.profile == Self::NO_PROFILE {
            None
        } else {
            Some(self.profile)
        }
    }

    /// No survivor count. With [`Picker::draw_first`](crate::engine::Picker::draw_first),
    /// each profile filter checks drawn rows individually without a pool pass.
    /// Following a pin or walking a ring via
    /// [`Engine::decide_keyed`](crate::engine::Engine::decide_keyed) also skips the pass
    /// and sets this mark without a draw. In these cases `top` covers rows handed out.
    /// For a draw on each side of a pair, only a prefill retry or exclusion of
    /// a place sets the mark. Otherwise the trace counts the full prefill list.
    pub const fn drew_first(&self) -> bool {
        self.survivors.get().is_none()
    }

    /// The trace on the wire. Ahead of every profile the position stays zero.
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

/// Units for both [`Overlap`] counts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
#[non_exhaustive]
pub enum OverlapSource {
    /// Nothing is held, or nothing is stated.
    #[default]
    None,
    /// The event index: whole blocks of the request's blocks.
    Index,
    /// Whole blocks from the sent-prefix predictor.
    Predictor,
    /// A host tree counts token ids in tokens and text in UTF-8 bytes, excluding the host
    /// marker in both counts. Text matched by hashed windows in a token tree still uses bytes.
    Tree,
    /// Hash-index placement map, in tokens excluding the host marker. Used only for send
    /// counts that credit the remainder. The classic policy records no cache ratio here.
    Map,
}

/// The first target's share is `blocks / of` in [`OverlapSource`] units.
/// A miss holds zero of a nonzero total. Only [`Self::NONE`] has a zero total.
/// The host records the share in its cache series except for a placement map.
/// To fit `of` in 16 bits, both counts shift right together, preserving the
/// share to within one part in 32,768. See [`Pick::overlap`] for coverage.
/// Build it as for [`Target`], from [`Self::NONE`] or `Overlap::default()`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Overlap {
    /// Held prefix. For block rows, `InProcess` takes the larger index or predictor reading.
    pub blocks: u16,
    /// Request size. Count blocks as the prefix stage does, dividing prompt size by block
    /// size, with at least one block and at least the supplied block hash count before scaling.
    pub of: u16,
    /// `InProcess` breaks nonzero ties in favor of the index.
    pub source: OverlapSource,
    /// The prefix stage kept a deepest holder in front at the pass mean. Its load exceeded
    /// the swing margin but fit the priced margin. `InProcess` asks no stage and reports false.
    pub margin_held: bool,
}

/// Send counts that credit the remainder use [`Pick::share_at`] at lease dispatch.
/// A placement without a lease keeps this share with its owed send for the same check.
#[cfg(feature = "in-process")]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Share {
    blocks: u16,
    of: u16,
}

#[cfg(feature = "in-process")]
impl Share {
    /// Held prompt tokens, capped at `tokens`. An unstated share credits zero.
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
    /// Nothing is stated.
    pub const NONE: Self = Self {
        blocks: 0,
        of: 0,
        source: OverlapSource::None,
        margin_held: false,
    };

    /// Used for the deepest holder before placement and the first target after it.
    #[cfg(feature = "in-process")]
    #[must_use]
    pub(crate) const fn share(self) -> Share {
        Share {
            blocks: self.blocks,
            of: self.of,
        }
    }

    /// [`Scorer::said`](crate::engine::Scorer::said) and `Self::held` use this same
    /// mapping so identical block counts and index flags name the same source.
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

    /// Use [`OverlapSource::Tree`] units. A zero match is a miss, but a small
    /// positive match keeps its tree source even if scaling rounds it to zero
    /// (e.g. 1 of 100,000 becomes 0 of 50,000).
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

    /// Unlike a prefix stage, this applies no gate and compares both sources.
    /// A stage may report less because it uses only its own source and counts
    /// a prediction only past its threshold.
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

/// Who placed the first target stays off the wire because the decider records it.
/// For rule placements, the gateway and controller use `lease_events::stages_hear`
/// with [`RulePlaced`]. By default (`told`), subscribing stages hear issue and
/// dispatch and the host records the prompt destination as usual.
/// For an `untold` single, as with the gateway's sticky map, stages hear neither
/// event and neither the sent-prompt record nor a borrowed tree or placement map
/// stores the prompt. The session table hears dispatch either way.
/// Pairs decide each side separately ([`Pick::placed_by`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
#[non_exhaustive]
pub enum PlacedBy {
    /// Default for any pick the sessions rule did not place, including every keyless request.
    #[default]
    Stages,
    /// The binding's sessions rule alone followed a pin or assigned the key without stages.
    Rule,
}

/// One byte encodes [`PlacedBy`], `RulePlaced::Untold` and booking.
/// Reserve separate bits for untold and booked so either takes a single test.
/// Only admission load limits distinguish booked variants. See `Targets::book`.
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

    /// The first pair decision asks the binding's canary once for its request.
    /// A set bit selects canary profiles for both sides, falling back to the
    /// binding's own profile for each side the canary omits.
    /// A later decode with a held pair follows that bit without asking again,
    /// regardless of its request. It reports its own result under the current
    /// spec, so the bit clears if the binding no longer has a canary.
    /// The engine's two decode entries without a held pair ask again and report
    /// that answer.
    #[must_use]
    pub const fn under_canary(self) -> bool {
        self.0 & Self::CANARY != 0
    }

    /// The controller restores the first decision's canary choice from its
    /// lease file for a held decode. A false argument leaves the byte unchanged.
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

/// Copy the session verdict (`None` without a key) to the committed lease.
/// For every keyed request, even without a rule, also copy the session from
/// [`crate::engine::RequestFacts::session`]. Only the verdict determines
/// whether commit moves a pin.
/// Build it as for [`Target`], from `Pick::default()`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct Pick {
    pub targets: Targets,
    pub trace: Trace,
    pub session_verdict: SessionVerdict,
}

impl Pick {
    /// `InProcess` reads the first target's overlap from host data, a caller's
    /// column or caller-named rows. An initial pair, including encode with or
    /// without items, has room only for the prefill's share from its column.
    /// [`Overlap::NONE`] applies without rows, on a later decode, for a pick
    /// kept from the profile by the sessions rule, and for
    /// [`Engine::decide`](crate::engine::Engine::decide) itself.
    /// In a borrowed tree, a named holder gets the classic ratio's two counts
    /// in tree units, even below one block. Other picks there report a miss in
    /// blocks. Beyond the profile sample, holders are drawn.
    /// In a borrowed placement map under a hash index, a single reports a share
    /// only for a named head holder and only under the send count described in
    /// [`OverlapSource::Map`].
    pub const fn overlap(&self) -> Overlap {
        self.targets.overlap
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

    /// Whether [`RulePlaced::Untold`] applies to the single or prefill, as read by
    /// `lease_events::stages_hear`. See [`Self::decode_untold`] for the other side.
    #[cfg(any(test, feature = "in-process"))]
    pub(crate) const fn untold(&self) -> bool {
        self.targets.placing & Placing::UNTOLD != 0
    }

    /// Whether the decode placement shared by all pairs, read from the first, is untold;
    /// [`Self::untold`] if the first target has no pair.
    #[cfg(any(test, feature = "in-process"))]
    #[inline]
    pub(crate) fn decode_untold(&self) -> bool {
        match self.targets.first().and_then(|first| first.pair) {
            Some(pair) => pair.decode_placing.untold(),
            None => self.untold(),
        }
    }
}

/// For pairs judged over whole lists, saturation names the overload veto
/// regardless of which stage stopped the pass. The judged list is wholly over
/// thresholds. If that veto stopped the pass but the result is `NoEndpoints`,
/// name the stage that refused the first worker with room on the judged list.
/// If none has room, use the first ready worker, then the first worker if
/// none is ready. Use `partnered` for an empty list or no refusing stage.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct Shed {
    pub reason: ShedReason,
    /// Filter or picker that left no candidate, or an engine refusal name
    /// ([`refuses_under`]). See [`Shed`] for pair exceptions.
    pub emptied_by: &'static str,
    /// Seconds after which a retry may find room, at least one. Zero means no retry helps,
    /// only under [`ADMISSION_LIMIT`] when the request exceeds a refusing limit's minute budget.
    pub retry_after_secs: u16,
    /// The binding's scale-from-zero budget lets the host hold the request.
    pub wait_allowed: bool,
    /// First refusing amount in [`LimitAmount`] order under [`ADMISSION_LIMIT`] only.
    /// A link reports the sender's value, `None` for senders predating this field.
    pub amount: Option<LimitAmount>,
    /// The host answers for the refused role. Singles and pairs refused before either
    /// side was read have no side. Refusals over a link omit it because the protocol does.
    /// - A prefill decline or prefill admission limit names prefill. Otherwise, when no
    ///   prefill is placed, follow [`Engine::decide_pair`](crate::engine::Engine::decide_pair)
    ///   on the supplied pools. An empty prefill list names prefill. With prefills but
    ///   no possible pair, even for an empty decode list, name decode. Otherwise name
    ///   decode if a pairable prefill stands ignoring its admission limit, else prefill.
    /// - With both lists nonempty, a hard demand eliminating a whole list takes precedence,
    ///   prefill first. The gateway checks pairing first, so roles may differ if no pair
    ///   exists or only excluded workers pair.
    /// - Encode keeps the pair's side and the same empty-list and demand rules. Its pass
    ///   restricts places, preserving whole-list tests as in the gateway. Other refusals
    ///   of that pass have no side, including those for encoders, items, served pairs,
    ///   image-capable decodes and places.
    /// - A refused decode run names decode, both after prefill selection and on a later decode.
    ///   A later decode that cannot find its held prefill names prefill.
    /// - [`TARGET_WORKER`] names the side the number missed, prefill first. If no named
    ///   pair can be sent, name decode if a pair in the last decision lost only its
    ///   decode, otherwise prefill. The gateway checks prefill first.
    /// - A `NoEndpoints` refusal that stands after a route rule narrows the lists loses
    ///   its side, except when held to a named prefill alone. If no prefill pairs with
    ///   any decode before the rule, the refusal keeps its side. The rule is skipped.
    /// - For a named prefill alone, a rule rejecting a whole list names its side.
    ///   Rejecting that prefill names prefill and ends the call before testing decodes.
    ///   The gateway considers all pairable prefills and can fall back across a veto.
    ///   With another prefill open but none paired with an open decode, it names decode
    ///   unless fallback succeeds.
    /// - A saturation refusal that survives a route rule names the side the gateway
    ///   judges among the rule's workers. If none of its prefills can take the request,
    ///   name prefill regardless of the initial decision.
    pub side: Option<PairSide>,
    pub trace: Trace,
}

/// Admission ticket. A host holding the request waits in binding admission
/// order and retries on a capacity signal. A host that holds no requests
/// refuses it.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct Queue {
    pub ticket: u64,
    /// Maximum wait in microseconds within the request's admission budget.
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

    /// Internal empty pick for [`AffinityRows::asks_again`](super::AffinityRows::asks_again).
    /// No profile ran or filter checked a holder. The host names holders again and retries.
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
    /// The same first target, or the same outcome without a pick.
    Agreed,
    /// Both picked, with different first targets.
    OtherTarget,
    /// One picked, shed or queued where the other did something else.
    OtherOutcome,
    /// No shadow decision was made.
    Skipped,
}

impl ShadowKind {
    /// Compare outcomes and, for two picks, first targets. A shadow shed under
    /// `shadow-frames` counts as [`Self::Skipped`] even if the live decision
    /// also shed. The shadow profile never ran.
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

/// A nonempty pool shares no wire with the gateway or has no matching runtime.
pub(crate) const WIRES: &str = "wires";

/// The stage a decision is shed under when its gateway hints a subset of 0
/// of a pool that has rows: a decision over no candidates, as it asked.
pub(crate) const SUBSET_HINT: &str = "subset-hint";

/// Decline a pair specifying one set of places for two lists. Encode places come from
/// the host or a demand. For refusal order see [`crate::engine::Engine::decide_encode_pair`].
pub(crate) const PLACES: &str = "places";

/// The named worker cannot take the request in process or via a controller.
/// Treat any shed under this name as a decline. See [`crate::engine::Engine::decide_pair`].
pub const TARGET_WORKER: &str = "target-worker";

/// `PolicyDeclined` when no plan binds the request kind for this model.
/// The caller may report that retrying cannot help.
pub const BINDING: &str = "binding";

/// `FlowLimit` at the admission's ticket cap. Report a full hold with the retry hint.
pub const ADMISSION: &str = "admission";

/// `PolicyDeclined` if a request would take a ticket after admission closed for shutdown.
pub const ADMISSION_CLOSED: &str = "admission-closed";

/// Only the first ask of the initial attempt faces `rate_limits` in `enforce` mode.
/// Report a `FlowLimit` here as a rate limit with [`Shed::retry_after_secs`].
pub const ADMISSION_LIMIT: &str = "admission-limit";

/// `Saturated` when a `can_preempt` arrival evicts a `preemptible` request without requeue.
/// Before the first byte `Preemptible::preempted` normally returns a ticket; evictions after
/// it or of controller placements end in refusal. Report with the retry hint.
pub const ADMISSION_PREEMPTED: &str = "admission-preempted";

/// `PolicyDeclined` in process or via a controller if `override: allowed` but the binding
/// cannot name the requested profile. The caller may report that retrying cannot help.
pub const PROFILE_OVERRIDE: &str = "profile-override";

/// Check before shipping a stage. Engine refusal names match exactly, including
/// case, and more may be reserved. The registry accepts them, but a spec naming
/// one fails with [`SpecError::BadStage`](crate::document::SpecError::BadStage).
/// Stock stage names are separate and the registry itself rejects duplicates.
/// Validation checks the registered name at each build. It may miss collisions
/// in profiles built directly in code or when a stage gives a different name
/// after registration and validation, e.g. when building the engine, keeping
/// a profile or making a decision.
#[must_use]
pub fn refuses_under(name: &str) -> bool {
    KEPT.contains(&name)
}

/// No row takes the request's pixels (image or video).
pub(crate) const VISION: &str = "vision";

pub(crate) const REFERENCES: &str = "references";

pub(crate) const PIPELINE: &str = "pipeline";

pub(crate) const CACHE_PARTITION: &str = "cache-partition";

pub(crate) const CONTEXT_WINDOW: &str = "context-window";

pub(crate) const DECODING: &str = "decoding";

pub(crate) const REALTIME: &str = "realtime";

impl crate::engine::UnmetDemand {
    /// Refusal name when a demand eliminates the last candidate. Runtime shares
    /// the gateway wire check's name and vision shares the `epd` rule's.
    /// These names exclude encoder refusals. The encode pass tests encoder demands
    /// together and names failures in its own order.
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

/// Hosts count refusals for the affinity column under this name.
pub(crate) const AFFINITY_COLUMN: &str = "affinity-column";

/// A profile that exposes rows to a plugin received rows with a separate mask.
pub(crate) const WRITTEN_ROWS: &str = "written-rows";

/// Only shadows use this name, when the profile exposes rows to a plugin and
/// the request budget cannot cover plugin frames. See [`ShadowKind::of`].
pub(crate) const SHADOW_FRAMES: &str = "shadow-frames";

/// The crate's word, in a shed's `emptied_by`, for a pool no stage emptied.
pub(crate) const NO_STAGE: &str = "none";

/// No compatible class on the other side, as when no decode pairs with the chosen prefill.
pub(crate) const PARTNERS: &str = "partners";

/// No prefill survives the open-partner class filter, surviving prefills lack partners,
/// or a worker with room has no partner in a `NoEndpoints` refusal (`Half::refused_room`).
pub(crate) const PARTNERED: &str = "partnered";

/// A later decode lost its held prefill from the lists.
pub(crate) const PREFILL_GONE: &str = "prefill-gone";

/// No encoder registered or none open despite a compatible registration. A retry may help.
/// If overload left none open and the binding sheds, use `not-overloaded` instead.
pub(crate) const ENCODERS: &str = "encoders";

/// No otherwise eligible registered encoder accepts images for an image, video
/// or explicit vision demand.
pub(crate) const ENCODE_VISION: &str = "encode-vision";

/// The stage named when no registered encoder hands to a prefill of a pair:
/// a pushing encoder states no role, or no prefill states its end.
pub(crate) const EC_COMPATIBLE: &str = "ec-compatible";

/// No registered encoder accepts the media in the request facts or demand.
pub(crate) const ENCODE_MEDIA: &str = "encode-media";

/// The decode must accept images but none in a pair served by an encoder does.
pub(crate) const DECODE_VISION: &str = "decode-vision";

/// The stage named when a column of the encode pool is not one entry a row.
pub(crate) const ENCODE_COLUMN: &str = "encode-column";

/// With items and a profile exposing rows to a plugin, no scope opens over a key's encoders.
pub(crate) const ENCODE_SCOPE: &str = "encode-scope";

/// Decline an encode with `decode_later` if the later decode, without items, would miss an image
/// check (`decode_images` or references with pixels) or apply the encoders' part of a hard demand.
pub(crate) const DECODE_LATER: &str = "decode-later";

/// Decline encode items outside the three encode lists because no list holds encoders.
pub(crate) const ENCODE_ITEMS: &str = "encode-items";

/// The route rule (`PlaceRequest::admits`) accepts no worker in the list.
/// A pair's first saturation refusal takes precedence if it still stands.
pub(crate) const ADMITS: &str = "admits";

/// Earlier decisions exhausted `PlaceRequest::budget_micros`.
pub(crate) const BUDGET: &str = "budget";

/// `NoEndpoints` when no host-allowed worker has the binding's required labels.
/// A matching registration can serve the next request.
pub(crate) const BINDING_LABELS: &str = "binding-labels";

/// Client fallback for controller stages except demand names, `BINDING`, `TARGET_WORKER`,
/// `DECODE_LATER`, `ADMISSION`, `PROFILE_OVERRIDE` and `ADMISSION_LIMIT` (`wire::emptied_by`).
pub(crate) const CONTROLLER: &str = "controller";

/// Use these constants at every engine refusal site. See [`refuses_under`] for
/// stage naming restrictions and [`CONTROLLER`] for client mapping.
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
