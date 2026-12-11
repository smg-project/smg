//! The bounded view: the per-decision, handle-free picture of one request and
//! its candidates (design 5.3, 5.4). Built once per decision by the host into a
//! reused buffer; every row is `Copy`, and nothing here reaches back into the
//! host. The names are the wire's: a candidate on the wire is this row with
//! its affinity facts and without its position and sample instant, a request
//! this request without its host clock and its affinity column, and positions
//! into the spec's declared lists (zones, engine kinds, labels, headers) are
//! the same positions here.

use std::{
    cell::{Cell, RefCell},
    sync::{atomic::AtomicU64, Arc},
};

use rustc_hash::FxHashMap;

use super::demands::DemandFacts;
use crate::{
    load::signals, policies::consistent_hashing::LentRing, stages::DEFAULT_MEAN_PREFILL_TOKENS,
    tracking::dispatch_credit::ReportedSends,
};

/// The identity of a candidate, as its host states it. A controller's
/// membership states a hash of the registration key and the incarnation
/// ([`identity`](crate::store::identity)): a same-URL replacement is a new
/// id. A gateway's worker list states the fingerprint of the worker's
/// address ([`WorkerId::from_address`]), one id for a worker and the one
/// that replaces it there, unless its program states ids of its own
/// ([`FixedFacts::id`]). A hash ring a caller lends finds a worker's row
/// by the address's fingerprint alone.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[expect(clippy::exhaustive_structs, reason = "its one value is the record")]
pub struct WorkerId(pub u64);

impl WorkerId {
    /// The id a gateway's worker list states for the worker registered at
    /// `address`: the address's fingerprint, the same for every worker
    /// object registered there. A hash ring a caller lends names its
    /// workers by address ([`LentRing`]), and a decision finds a named
    /// worker's row by this: the ring serves rows whose ids are stated
    /// this way.
    #[must_use]
    pub fn from_address(address: &str) -> Self {
        Self(fingerprint(address.as_bytes()))
    }
}

/// A worker's role in the fleet.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[expect(clippy::exhaustive_enums, reason = "a caller answers every case")]
pub enum Role {
    #[default]
    Single,
    Prefill,
    Decode,
    Encode,
}

/// The role of a worker object of this type.
#[cfg(any(feature = "in-process", feature = "worker-host"))]
impl From<smg_worker::worker::WorkerType> for Role {
    fn from(worker_type: smg_worker::worker::WorkerType) -> Self {
        use smg_worker::worker::WorkerType;
        match worker_type {
            WorkerType::Regular => Self::Single,
            WorkerType::Prefill => Self::Prefill,
            WorkerType::Decode => Self::Decode,
            WorkerType::Encode => Self::Encode,
        }
    }
}

impl crate::engine::Demands {
    /// What a worker of `role`'s pool is held to: the request's demands,
    /// less its completion's bound and the way its constraint was decided
    /// for a prefill worker. A prefill runs the input: the decode beside it
    /// holds the budget and generates the tokens a constraint holds. The
    /// door reads a request's demands through this where it judges rows:
    /// the role is the door's to know.
    #[must_use]
    pub const fn held_by(self, role: Role) -> Self {
        match role {
            Role::Prefill => Self {
                output_window: 0,
                decoding: 0,
                ..self
            },
            Role::Single | Role::Decode | Role::Encode => self,
        }
    }
}

/// Which phase of a request a decision is for.
#[derive(
    Clone,
    Copy,
    Debug,
    Default,
    PartialEq,
    Eq,
    Hash,
    serde::Serialize,
    serde::Deserialize,
    schemars::JsonSchema,
)]
#[serde(rename_all = "lowercase")]
#[expect(clippy::exhaustive_enums, reason = "a caller answers every case")]
pub enum Phase {
    #[default]
    Single,
    Prefill,
    Decode,
    Encode,
}

impl Phase {
    /// The phase's name, as a document writes it.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Single => "single",
            Self::Prefill => "prefill",
            Self::Decode => "decode",
            Self::Encode => "encode",
        }
    }

    /// The role whose list decides a request of this phase that stands
    /// alone: the role its demands are held by
    /// ([`Demands::held_by`](super::demands::Demands::held_by)), and the
    /// list a controller lends it.
    #[cfg(feature = "in-process")]
    pub(crate) const fn role(self) -> Role {
        match self {
            Self::Single => Role::Single,
            Self::Prefill => Role::Prefill,
            Self::Decode => Role::Decode,
            Self::Encode => Role::Encode,
        }
    }
}

/// What the request's block hashes were computed over.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum HashKind {
    /// Token blocks of the model's block size of record.
    #[default]
    Token,
    /// Fixed windows of bytes over the text, for a host without a tokenizer.
    Text,
}

/// Bytes of a request's text a token, for a host with no tokenizer. A text
/// window is this many times the model's block size in bytes, and a text's
/// size in tokens is its bytes over this (`tokens_or_text`).
pub const TEXT_BYTES_PER_TOKEN: u32 = 4;

/// A request's size in tokens for a reader that prices a request of text
/// by its length: `tokens`, the count of its token ids, and where it states
/// none its text's `length` in bytes at [`TEXT_BYTES_PER_TOKEN`] a token.
/// The one statement of the rule: a request's facts read it
/// ([`RequestFacts::prompt_size`]), and so does a held decision's record,
/// by the bytes its lease keeps
/// ([`Lease::prompt_size`](crate::tracking::lease::Lease::prompt_size)).
pub(crate) const fn tokens_or_text(tokens: u32, length: u32) -> u32 {
    if tokens == 0 {
        length / TEXT_BYTES_PER_TOKEN
    } else {
        tokens
    }
}

/// The first `tokens` tokens of a request hashed in `kind`, in the unit its
/// blocks are sized in: tokens, and under the text kind their bytes.
pub(crate) fn units_within(tokens: u32, kind: HashKind) -> u32 {
    match kind {
        HashKind::Token => tokens,
        HashKind::Text => tokens.saturating_mul(TEXT_BYTES_PER_TOKEN),
    }
}

/// How many whole blocks of `block_size` lie within the first `tokens`
/// tokens of a request hashed in `kind`: the tokens over the block size,
/// under the text kind their bytes over the window's size in bytes. A
/// block size is one at least.
pub(crate) fn blocks_within(tokens: u32, kind: HashKind, block_size: u32) -> u32 {
    units_within(tokens, kind) / block_size
}

/// Where a candidate's load row came from.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum SignalSource {
    #[default]
    None,
    /// The load records riding the worker's event stream.
    Events,
    /// The scrape of an engine without a servicer.
    Scrape,
    /// A gateway relaying a host-local worker's reports.
    Relay,
    /// The poll a servicer falls back to when its stream stops.
    Poll,
}

/// The pool's overload regime, as the host reads it per decision.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum OverloadRegime {
    /// The overload veto refuses no usable worker of the pool. Also what a
    /// host that reads no regime hands.
    #[default]
    None,
    /// The overload veto refuses some of the pool's usable workers.
    Partial,
    /// The overload veto refuses every usable worker of the pool, or the
    /// pool holds none.
    Saturated,
}

/// The wires a worker serves, or the wires a deciding gateway speaks, as
/// bits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct WireModes(u8);

impl WireModes {
    /// No wire.
    pub const NONE: Self = Self(0);
    pub const HTTP: Self = Self(1);
    pub const GRPC: Self = Self(2);
    pub const ZMQ: Self = Self(4);

    /// The bits as the wire carries them.
    pub const fn bits(self) -> u8 {
        self.0
    }

    /// The set of the three known bits in `bits`; unknown bits are dropped.
    pub const fn from_bits(bits: u8) -> Self {
        Self(bits & 0b111)
    }

    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Every wire of `other` is in `self`.
    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }

    /// Some wire is in both: the compatibility read of a worker against the
    /// gateway deciding for it.
    pub const fn intersects(self, other: Self) -> bool {
        self.0 & other.0 != 0
    }

    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

/// The one wire a worker object of this connection mode serves.
#[cfg(any(feature = "in-process", feature = "worker-host"))]
impl From<smg_worker::worker::ConnectionMode> for WireModes {
    fn from(mode: smg_worker::worker::ConnectionMode) -> Self {
        use smg_worker::worker::ConnectionMode;
        match mode {
            ConnectionMode::Http => Self::HTTP,
            ConnectionMode::Grpc => Self::GRPC,
            ConnectionMode::Zmq => Self::ZMQ,
        }
    }
}

/// Health as the pool reads it. Each flag is one bit of the host's routing
/// state, read once per decision.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Health {
    /// The worker's status is ready.
    pub healthy: bool,
    /// The pool's circuit breaker refuses execution, and no rule lifts it.
    /// A host writes it into a row it copies for the decision, for a veto
    /// of its own that holds, beside the stalled bit every veto of its own
    /// writes. Over a publication's own rows such a row stands among the
    /// host's held rows instead ([`Constraints::held`]).
    pub breaker_open: bool,
    /// A standing veto of the asking host masks the row: the liveness
    /// veto, unreachable or wedged, or a veto that holds, which writes the
    /// breaker bit too. A host writes it into a row it copies for the
    /// decision. Over a publication's own rows the asking host's vetoes
    /// stand beside the rows instead, and a reader of this bit asks both
    /// ([`Constraints::masks`]). The all-vetoed rule lifts it as its last
    /// resort, on a row whose breaker bit is clear.
    pub stalled: bool,
    /// Being drained; nothing new goes there.
    pub draining: bool,
    /// The latched overload verdict of the last load report: the engine
    /// is at a threshold, or an answer of it named another of its ranks
    /// and not this one. That mark ends when an answer or a record names
    /// the rank again, when its member's rows go, or with the build that
    /// follows its member's registration under another rank number. The
    /// bit reads the mark only while a rank the answer named has a record
    /// on file.
    pub overloaded: bool,
}

impl Health {
    /// Every routing veto but the overload one, as the row carries them: a
    /// veto that stands beside lent rows is asked of the decision's
    /// constraints ([`Constraints::masks`]).
    pub const fn routable_ignoring_overload(self) -> bool {
        self.healthy && !self.breaker_open && !self.stalled && !self.draining
    }

    /// Every routing veto the row carries
    /// ([`Self::routable_ignoring_overload`]).
    pub const fn routable(self) -> bool {
        self.routable_ignoring_overload() && !self.overloaded
    }
}

/// A ratio as a permille field: the one rounding a report's ratio and a
/// usage threshold both take, so one rank's usage at or above a threshold
/// stated as a ratio is never read as under it. A mean of
/// several ranks' rounded usages within a permille of the threshold can
/// read on either side of it.
pub fn permille(ratio: f64) -> u16 {
    (ratio * 1000.0).round().clamp(0.0, 1000.0) as u16
}

/// A usage threshold as a permille field: [`permille`]'s rounding with a
/// floor of one, the one conversion every threshold stated as a ratio
/// takes. At no permille a host's load monitor reads every worker with a
/// report as over the threshold, an idle one too, so a valid threshold
/// that would round to none is held as one. A worker's registration is
/// its one caller.
#[cfg(feature = "worker-host")]
pub(crate) fn threshold_permille(usage: f64) -> u16 {
    permille(usage).max(1)
}

/// One load row as the view carries it: the engine load record's routing
/// core, in the record's own names, rounded to narrow fields by the host.
/// Permille fields are the record's ratios times 1000.
///
/// The record gains fields: code outside this crate starts from the default
/// and assigns what it knows, and a pattern of it ends with `..`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct LoadRow {
    /// Requests running on the engine.
    pub running: u32,
    /// Requests queued on the engine.
    pub queued: u32,
    /// Token-work of the queue, when the engine reports it (`0` when it
    /// reports a depth alone).
    pub waiting_uncached_tokens: u32,
    /// KV-cache usage, in permille.
    pub kv_usage_permille: u16,
    /// The share of the KV cache the running requests hold, in permille.
    pub active_kv_permille: u16,
    /// Tokens per second the worker drains; `0` when unknown, and a known
    /// rate under one reads as `1`.
    pub live_rate: u32,
    /// Context tokens resident for the running requests; `0` too when the
    /// engine does not count them.
    pub resident_tokens: u32,
    /// Whether the report counts resident tokens: an engine that does not
    /// count them sends none, which is not a count of zero. The host's own
    /// reading of the report, in no plugin's view.
    pub resident_counted: bool,
    /// Age of the report's sample at the decision, in milliseconds. On a
    /// row a store lends, it is the age the report carried when it was
    /// recorded. The request's `now_micros` less the row's
    /// `load_sampled_at_micros` gives the age on either form of the row.
    pub report_age_ms: u32,
    /// Where the row came from.
    pub source: SignalSource,
    /// The engine's admission window (maximum running requests); `0` when
    /// unknown.
    pub max_running: u32,
}

impl LoadRow {
    /// KV-cache usage as a ratio, `0.0` to `1.0`.
    pub fn kv_usage(&self) -> f32 {
        f32::from(self.kv_usage_permille) / 1000.0
    }

    /// The running requests' share of the KV cache as a ratio, `0.0` to
    /// `1.0`: the occupancy a request waits on, the reclaimable prefix
    /// cache left out (a report without the split carries its usage here).
    pub fn active_kv(&self) -> f32 {
        f32::from(self.active_kv_permille) / 1000.0
    }
}

/// A tenant or a session key as the view carries it: its fingerprint, and the
/// plain form while the host has it. Native stages read the fingerprint; a
/// plugin sees one form or the other by its exposure. [`Identity::NONE`] is
/// the absent key.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Identity<'a> {
    /// The fingerprint of the key; `0` when absent.
    pub hash: u64,
    /// The key as the host received it, when it keeps it beside the hash.
    pub plain: Option<&'a str>,
}

impl<'a> Identity<'a> {
    /// The absent key.
    pub const NONE: Self = Self {
        hash: 0,
        plain: None,
    };

    /// A key the host holds in the clear, fingerprinted here.
    pub fn plain(key: &'a str) -> Self {
        Self {
            hash: fingerprint(key.as_bytes()),
            plain: Some(key),
        }
    }

    /// A key the host holds as its fingerprint alone.
    pub const fn hashed(hash: u64) -> Self {
        Self { hash, plain: None }
    }

    pub const fn is_none(&self) -> bool {
        self.hash == 0
    }
}

/// The key of a prefix one block longer: the key of the prefix before it
/// folded with the block's hash. A host hashes each block by its own
/// content ([`RequestFacts::block_hashes`]), so one hash names one block
/// wherever it stands. A prefix is named by this fold over its blocks'
/// hashes in order from the first, started at the request's cache
/// namespace ([`RequestFacts::namespace_seed`]): the ring's key of a prefix
/// and the sent-prefix predictor's are that one number. The key's top bits
/// take every bit of both.
pub(crate) const fn fold_block(prefix: u64, hash: u64) -> u64 {
    (prefix.rotate_left(23) ^ hash).wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

/// The fingerprint of a key: FNV-1a over its bytes, never `0` for a present
/// key, so `0` reads as absent everywhere a fingerprint travels (the lease,
/// the trace, a session table).
pub fn fingerprint(key: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in key {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    if h == 0 {
        1
    } else {
        h
    }
}

/// The fingerprint of a model's name, the model's part of a session's value.
/// A host that keeps its models makes it once a model and carries it in the
/// request's facts, so a keyed decision does not read the name's bytes
/// again. Only [`ModelFingerprint::of`] makes one: a number of the host's
/// own is no model's fingerprint.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ModelFingerprint(u64);

impl ModelFingerprint {
    /// Not carried: a read of the request's session fingerprints the name.
    pub const NONE: Self = Self(0);

    /// The fingerprint of `model`, the name as a request carries it.
    pub fn of(model: &str) -> Self {
        Self(fingerprint(model.as_bytes()))
    }

    /// The fingerprint's value, for a key the crate derives from a model.
    pub(crate) const fn get(self) -> u64 {
        self.0
    }
}

/// A session: a key within its model and phase, as the one value a lease
/// carries and the session table is keyed by. [`RequestFacts::session`]
/// derives the value from a request. A lease read from the wire already
/// carries that value.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Session(u64);

impl Session {
    /// No session: the request carried no key. `0` is no session's and no
    /// key's: a present key never makes it ([`RequestFacts::session`]).
    pub const NONE: Self = Self(0);

    pub const fn is_none(self) -> bool {
        self.0 == 0
    }

    /// The value as the wire carries it; `0` for no session.
    pub const fn get(self) -> u64 {
        self.0
    }

    /// The bytes [`Self::text`] writes: a `u64` in sixteen hexadecimal
    /// digits.
    pub const TEXT_LEN: usize = 16;

    /// The session's number as text, written into `buffer`: sixteen
    /// lower-case hexadecimal digits, the highest first. A worker object
    /// counts a key's requests under a text, and where held decisions on
    /// file count a session's requests there, this is that text
    /// ([`HostCount::session_booked`](crate::tracking::HostCount::session_booked)).
    /// It is the one writer of it: what moves a held decision's count onto
    /// a worker object and what reads a record's count both call it, so
    /// the two name one entry. Nothing is allocated: the buffer is the
    /// caller's, on its stack.
    pub fn text(self, buffer: &mut [u8; Self::TEXT_LEN]) -> &str {
        for (at, digit) in buffer.iter_mut().enumerate() {
            let nibble = (self.0 >> (60 - 4 * at)) & 0xf;
            *digit = b"0123456789abcdef"[nibble as usize];
        }
        // Sixteen ASCII digits: the conversion cannot fail.
        std::str::from_utf8(buffer).unwrap_or_default()
    }

    /// A session from the scoped value the wire carries: a lease's, and a
    /// key a snapshot's request asks.
    #[cfg(any(test, feature = "follower", feature = "controller"))]
    pub(crate) const fn from_raw(value: u64) -> Self {
        Self(value)
    }
}

/// What the affinity stages read of one candidate: a column beside the rows,
/// by the candidate's index ([`RequestFacts::affinity`]). A host fills it for
/// a profile whose stages declare it
/// ([`Needs::affinity`](crate::document::Needs::affinity)) and for no other, so a
/// decision that reads none of it copies none of it. `Default` is nothing
/// held by a worker just admitted, which is what every candidate reads as
/// when the column is empty. On a wire the five are fields of the
/// candidate's own record, at the numbers they were given.
///
/// The record gains fields: code outside this crate starts from the default
/// and assigns what it knows, and a pattern of it ends with `..`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct AffinityFacts {
    /// Prefix blocks of the request this worker holds, by the event index.
    pub overlap_blocks: u32,
    /// The same by the sent-prefix predictor.
    pub predicted_blocks: u32,
    /// Milliseconds since the worker was admitted to the pool, saturating at
    /// `u32::MAX` as `report_age_ms` does; never wrapping.
    pub admitted_age_ms: u32,
    /// Blocks the index learned about the worker since admission.
    pub indexed_growth: u32,
    /// Blocks the index holds for the worker: what a warm-up stage reads
    /// thinness from, against the fleet's level.
    pub indexed_blocks: u32,
}

/// What a host that names rows feeds a decision in place of the affinity
/// column: the rows that hold a leading part of the request and the pool's
/// warming rows, as indices into the candidate slice the decision is made
/// over. A host that derives them where it writes hands these and no
/// column, so nothing of the pool's length is filled for a decision. Both
/// lists are the host's to keep ascending by row and under the candidates'
/// count: a debug build asserts it where a decision takes its inputs, and a
/// release build reads them as they stand, a row past the count naming
/// nobody. In-process only.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct AffinityRows<'a> {
    /// The rows that hold a leading part of the request, ascending by row,
    /// each with what it holds. A row not named reads as holding nothing.
    /// A row named may hold under one block, both of its counts zero: a
    /// tree's match names every worker it found, and [`Self::tree`] says
    /// how much they hold.
    pub holders: &'a [AffinityHolder],
    /// The pool's warming rows, ascending, by the warm-up stage's rule as
    /// the host applied it: the thin whatever the fleet's age, else the
    /// young unless every row is young. The in-process engine names none
    /// while the model's index of cache events holds no block, and none
    /// under a tree index for a profile that reads its holders in a tree
    /// alone: a scorer of it reads sent prefixes, and no stage of it reads
    /// a request's holders from the cache events.
    pub warming: &'a [u32],
    /// The warming rows are the thin.
    pub thin: bool,
    /// The mean in-flight count the spill gate reads behind a draw: the
    /// mean of the rows the picker drew, so a row the host named does not
    /// move the mean it is judged against. The engine sets it; a host
    /// leaves `None`, which reads as the mean of the rows a stage is
    /// handed, and a debug build asserts that it did.
    pub mean_in_flight: Option<f32>,
    /// The match the holders were named from, where a tree or a placement
    /// map a host lends named them ([`TreeMatch`]): every holder holds
    /// that match. `None` from any other naming, whose holders say what
    /// each holds in whole blocks. The built-in prefix stage reads the
    /// match in place of the holders' blocks: it divides the two counts
    /// as the classic policy divides a tree's match, and holds every row
    /// named a holder alike.
    pub tree: Option<TreeMatch>,
    /// What the host says of the cap on the holders it names ([`Cap`]):
    /// nothing for a naming that stands as made, which every naming of a
    /// host outside this crate is. The in-process engine alone says more.
    pub(crate) cap: Cap,
    /// Mean effective load across freshly reporting drawn rows (meaningful
    /// when `drawn_flags` carries `DRAWN_SPILL | DRAWN_HAS_REPORTED`). Stored
    /// as flat scalars beside [`Self::drawn_min_backlog`] and
    /// [`Self::drawn_flags`] so [`AffinityRows`] stays 64 bytes and
    /// [`RequestFacts`] stays pinned at 336 bytes.
    pub(crate) drawn_reported_mean: f32,
    /// Minimum estimated waiting backlog across freshly reporting drawn rows
    /// (clamped to `u32::MAX`; meaningful when `drawn_flags` carries
    /// `DRAWN_SPILL | DRAWN_HAS_REPORTED`).
    pub(crate) drawn_min_backlog: u32,
    /// Bitmask for drawn spill baselines: bit 0 = set by engine, bit 1 = at
    /// least one drawn row had a fresh report, bit 2 = every drawn row had a
    /// fresh report.
    pub(crate) drawn_flags: u8,
}

const DRAWN_SPILL: u8 = 1;
const DRAWN_HAS_REPORTED: u8 = 2;
const DRAWN_ALL_REPORTED: u8 = 4;

impl AffinityRows<'_> {
    /// Attach drawn spill baselines computed over the sampled rows behind a
    /// draw, keeping [`AffinityRows`] compact.
    #[inline(always)]
    pub(crate) fn with_drawn_spill(mut self, stats: SpillStats) -> Self {
        self.mean_in_flight = Some(stats.avg_local);
        let mut flags = DRAWN_SPILL;
        if let Some(avg_reported) = stats.avg_reported {
            flags |= DRAWN_HAS_REPORTED;
            self.drawn_reported_mean = avg_reported;
        }
        if stats.all_reported {
            flags |= DRAWN_ALL_REPORTED;
        }
        if let Some(min_backlog) = stats.min_backlog {
            self.drawn_min_backlog = u32::try_from(min_backlog).unwrap_or(u32::MAX);
        }
        self.drawn_flags = flags;
        self
    }

    /// Drawn spill baselines set by the engine behind a draw, if present.
    #[inline(always)]
    pub(crate) fn drawn_spill(self) -> Option<SpillStats> {
        if self.drawn_flags & DRAWN_SPILL == 0 {
            return None;
        }
        let has_reported = self.drawn_flags & DRAWN_HAS_REPORTED != 0;
        Some(SpillStats {
            avg_local: self.mean_in_flight.unwrap_or(0.0),
            avg_reported: has_reported.then_some(self.drawn_reported_mean),
            all_reported: self.drawn_flags & DRAWN_ALL_REPORTED != 0,
            min_backlog: has_reported.then_some(u64::from(self.drawn_min_backlog)),
        })
    }
}

/// What a host says of the cap on the holders it names
/// ([`AffinityRows::cap`]): the sample it capped them at. Holders that the
/// pass refuses may hide a holder it would take behind a naming that fills
/// the cap, so a host that can name past them asks to be asked again.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Cap {
    /// Nothing: the naming stands as made, and its decision is asked once.
    #[default]
    Unsaid,
    /// The naming fills the cap, and the pass's test was asked of none of
    /// its holders: a decision whose filters keep none of them is not made
    /// ([`AffinityRows::asks_again`]).
    Filled,
    /// The naming follows an answer to ask again: the host read past the
    /// cap where the pass's test said so. It stands as made, and its
    /// decision takes up the draw that the answer left
    /// ([`AffinityRows::asked_again`]).
    #[cfg(feature = "in-process")]
    ReadPast,
}

/// The match of a tree a host lends, where it named a decision's rows
/// ([`AffinityRows::tree`]): how much of the request the tree holds for the
/// workers its match found, and the request's size. Both are counted in the
/// tree's own unit, a host's marker in neither. A reader tells the unit by
/// the request ([`RequestFacts::hash_kind`]): tokens for a request hashed
/// by its token ids, which its host's token tree matched, and UTF-8 bytes
/// for a request hashed by its text, which its string tree matched. No
/// count is rounded to a block: a match that ends inside a block is larger
/// than its whole blocks say.
///
/// A host that holds no text names a request hashed by its text in its
/// token tree, by the hashes of its windows, as a controller does. That
/// match states UTF-8 bytes as well. Under such a host both counts are of
/// the hashed head its entry names: whole windows, and no more of the
/// request than its host hashed.
///
/// A placement map a host lends names its rows by the same record: the
/// head of the request whose live holders are named, and the request's
/// size, both in tokens. Such a head is priced by its whole count
/// ([`Self::counted`]).
///
/// The record gains fields: code outside this crate starts from the default
/// and assigns what it knows, and a pattern of it ends with `..`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct TreeMatch {
    /// The request's leading tokens, or UTF-8 bytes, the tree holds.
    pub matched: u32,
    /// The request's size, in the same unit.
    pub of: u32,
    /// Whether the match is priced by its whole count. A tree's match is
    /// priced by its whole blocks, as the classic policy prices it. A
    /// placement map holds a head at its boundary, which need be no whole
    /// number of blocks, and the classic policy prices a holder of it by
    /// the boundary's tokens. A counted match is in tokens, both of its
    /// counts, whatever the request's hash kind. The price is held in
    /// single precision: a head of more than 16,777,216 tokens is priced
    /// by the nearest count that holds, where the classic policy's double
    /// holds each.
    pub counted: bool,
}

impl TreeMatch {
    /// A match of `matched` units of a request of `of`: what a lent tree's
    /// walk makes, in the engine over a host's worker lists.
    #[cfg(any(test, feature = "in-process"))]
    pub(crate) const fn new(matched: u32, of: u32) -> Self {
        Self {
            matched,
            of,
            counted: false,
        }
    }

    /// A head of `matched` tokens of a request of `of`, priced by its whole
    /// count ([`Self::counted`]): what the read of a lent placement map
    /// makes, in the engine over a host's worker lists.
    #[cfg(any(test, feature = "in-process"))]
    pub(crate) const fn head(matched: u32, of: u32) -> Self {
        Self {
            matched,
            of,
            counted: true,
        }
    }

    /// Whether the match is more than the share `threshold` of the request:
    /// one division of the two counts in single precision, as the classic
    /// policy tests a tree's match. A request of no size has a share of
    /// zero.
    #[inline]
    pub(crate) fn clears(self, threshold: f32) -> bool {
        let share = if self.of == 0 {
            0.0
        } else {
            self.matched as f32 / self.of as f32
        };
        share > threshold
    }
}

/// One row a host names as a holder: what the row's entry of a column says
/// of what it holds, by both readings. Its age and its index size stay with
/// the host, which ruled the warming rows from them. Both counts are whole
/// blocks of the request, so a row a tree's match names may hold none
/// ([`AffinityRows::tree`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct AffinityHolder {
    /// The row's index in the candidate slice.
    pub row: u32,
    /// As [`AffinityFacts::overlap_blocks`].
    pub overlap_blocks: u32,
    /// As [`AffinityFacts::predicted_blocks`].
    pub predicted_blocks: u32,
}

impl<'a> AffinityRows<'a> {
    /// Row `index`'s entry: what the host said the row holds when it is
    /// named, nothing held otherwise.
    ///
    /// The search ends on the first holder at or past the row, and the
    /// entry is read from that holder or from a holder of nothing, by
    /// whether it is the row: a choice between two places, where a branch
    /// would tell a named row from another. Behind a draw the rows asked
    /// come in the draw's order, and such a branch is one nothing predicts.
    #[inline]
    pub(crate) fn entry(&self, index: u32) -> AffinityFacts {
        const NOBODY: AffinityHolder = AffinityHolder {
            row: 0,
            overlap_blocks: 0,
            predicted_blocks: 0,
        };
        let Some(last) = self.holders.len().checked_sub(1) else {
            return AffinityFacts::default();
        };
        let at = self.holders.partition_point(|holder| holder.row < index);
        let found = &self.holders[at.min(last)];
        let holder = if found.row == index { found } else { &NOBODY };
        holder.facts()
    }

    /// Whether row `index` is named among the holders, whatever its whole
    /// blocks: a tree's match names a worker that holds under one block
    /// ([`Self::tree`]), whose entry reads as nothing held.
    #[inline]
    pub(crate) fn names(&self, index: u32) -> bool {
        let at = self.holders.partition_point(|holder| holder.row < index);
        self.holders
            .get(at)
            .is_some_and(|holder| holder.row == index)
    }

    /// Whether the host asks to be asked again: its naming fills the cap
    /// ([`Cap::Filled`]). A draw that keeps none of the holders named
    /// then makes no decision. It answers a pick of no target that names
    /// its profile
    /// ([`Decision::again_under`](super::Decision::again_under)): the
    /// profile's filters refused each holder. Every other road answers a
    /// pick of no target before it reads a row
    /// ([`Decision::again`](super::Decision::again)). The host names past
    /// the holders refused and asks once more ([`Self::asked_again`]).
    ///
    /// A decision whose host is not ready for that answer is handed no
    /// word of the cap: the host holds such a naming to the pass's test
    /// first.
    #[inline]
    pub(crate) fn asks_again(&self) -> bool {
        self.cap == Cap::Filled
    }

    /// Whether the naming follows an answer to ask again
    /// ([`Cap::ReadPast`]). It stands as made, as one that says nothing of
    /// its cap does. Its decision takes up the draw that the answer left
    /// with the thread's buffers, and no other decision does: the ask
    /// stands right behind that answer, on the same thread.
    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn asked_again(&self) -> bool {
        self.cap == Cap::ReadPast
    }

    /// Whether the host says a word of the cap, either one. Such a request
    /// is decided by the records' decision that may answer to ask again
    /// ([`decide_or_again`](super::records::decide_or_again)), and every
    /// other by the plain one. The host's lookup knows which naming it
    /// hands and asks no test of the word: a debug build asserts it here.
    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn says_cap(&self) -> bool {
        self.cap != Cap::Unsaid
    }

    /// Whether the engine drew the rows a stage is handed: it set their
    /// mean ([`AffinityRows::mean_in_flight`]). They stand in the draw's
    /// order, so a pass reads each row by a search and keeps no cursor; a
    /// walk is the read of a pool read whole, whose rows stand ascending.
    /// The sign chooses a cost and never an answer: both reads answer
    /// alike in whatever order the rows are asked.
    #[inline]
    pub(crate) fn drawn(&self) -> bool {
        self.mean_in_flight.is_some()
    }
}

impl AffinityHolder {
    /// The row's entry of a column: what it holds by both readings, and
    /// nothing said of its age or its index.
    #[inline]
    pub(super) fn facts(self) -> AffinityFacts {
        AffinityFacts {
            overlap_blocks: self.overlap_blocks,
            predicted_blocks: self.predicted_blocks,
            ..AffinityFacts::default()
        }
    }
}

/// One candidate row: a worker, or one DP rank of a data-parallel worker:
/// what every decision reads. Its fields take 107 bytes, and the row is
/// aligned to a 64-byte cache line: 128 bytes in memory, every row on a
/// line's start.
///
/// The alignment is measured. The filters walk the rows once a filter, and
/// where the pull-request bench gate runs, such a pass over 512 rows read 5
/// to 11 percent slower at a stride of 96, 104 or 112 bytes than at 128,
/// wherever the flags sat in the row. A build host read the narrower
/// strides faster, so a change of the row's size or alignment carries the
/// decision bench (`benches/decision.rs`) on both.
///
/// The wire form drops the position and the sample instant, carries the
/// candidate's [`AffinityFacts`] in the same record and encodes to about 76
/// bytes with its load row.
///
/// The record gains fields: code outside this crate starts from the default,
/// or from [`Candidate::ready`], and assigns what it knows, and a pattern of
/// it ends with `..`.
#[derive(Clone, Copy, Debug, Default)]
#[repr(align(64))]
#[non_exhaustive]
pub struct Candidate {
    /// The row's position in the host's candidate slice; targets name it.
    /// In-process only: the wire names rows by their order. It is also the
    /// row's index in the slice the decision is made over (its own side's
    /// pool on a pair): the plugin's filter adapter asks for its row by it
    /// and the pair plan looks a chosen prefill up by it. A filter's `keep`
    /// takes one row and no index, so a filter that read the affinity
    /// column there would have to read it at the position; no filter of
    /// this crate does. A debug build asserts that the two agree where a
    /// decision takes its inputs; a release build does not check.
    pub position: u32,
    /// The worker's id ([`WorkerId`]). Each rank of a data-parallel engine
    /// is a row of its own with an id of its own: a rank's worker object
    /// stands at an address of its own, and its id is that address's
    /// fingerprint. The rows of one engine are joined by
    /// [`Self::engine`], and never by this id.
    pub id: WorkerId,
    pub role: Role,
    pub dp_rank: u16,
    pub dp_size: u16,
    pub health: Health,
    /// The wires the worker serves.
    pub wire_modes: WireModes,
    /// The engine family, as a position into the spec's declared list; `0`
    /// when unspecified.
    pub engine_kind: u16,
    /// The pairing descriptor's connector, as a number a host assigns; `0`
    /// when none. The spec declares no list of connectors, and the rows this
    /// crate builds read `0`.
    pub connector: u16,
    /// Requests the deciding host holds on the worker right now: what
    /// [`RequestFacts::in_flight`] reads.
    ///
    /// The in-process front reads it off the worker object at every
    /// decision, but for a pair's or an encode request's rows filled with
    /// no read of the object, under a binding nothing of which reads this
    /// count. It is the object's own counter, which a host raises where it
    /// makes the worker's load guard and lowers where the guard is
    /// dropped. A guard can be made ahead of its send. The decode of a
    /// pair named at the first decision is so counted on its row before
    /// it is sent, and the classic policies count it the same way. Where
    /// the host states [`Constraints::counted_on_decode`], a decode asked
    /// again reads that decode's row without the asking request.
    pub in_flight: u32,
    /// The latest load row, when the host has a report for the worker.
    pub load: Option<LoadRow>,
    /// The sample instant of `load` on the host's clock, in microseconds since
    /// the host's origin: dispatches made at or before it are the engine's by
    /// now and leave a load scorer's credit, or those made a profile's
    /// `sent_report_delay_ms` before it where the profile sets one. A
    /// dispatch a row has folded leaves with the newest of its fold.
    /// In-process only; the wire carries the row's age.
    pub load_sampled_at_micros: u64,
    /// The session key of the request is pinned to this worker. A host
    /// writes it into a row it copies for the decision.
    pub session_hit: bool,
    /// Requests of the request's session key in flight on this worker. A
    /// host writes it into a row it copies for the decision.
    pub session_in_flight: u16,
    /// The pairing class: `0` for a worker outside any pairing. Which decode
    /// classes a prefill class pairs with is the pair table's to say
    /// ([`PairTable`](crate::engine::PairTable)); with no table a decode pairs with a
    /// prefill of the same class. Whoever holds the worker objects derives
    /// the classes and their table from the membership, under the pairing
    /// mode in force ([`store::pairing`](crate::store::pairing)): the store
    /// derives none. The rule numbers each side by itself, so a derived
    /// class pairs through its table alone: a prefill and a decode of one
    /// number are not a pair for that. A host that builds its own rows keys
    /// it by the open prefill a decode partners with.
    pub pair_class: u32,
    /// Host-supplied admission bit: the prefill capacity window has a slot.
    /// The store knows no window, so a row it builds reads the bit open.
    pub has_capacity: bool,
    /// Host-supplied admission bit: the decode's running window has a room
    /// for the request, one nobody waiting at its gate is in line for or
    /// the room the request holds there already. Open on a row the store
    /// builds, as [`Self::has_capacity`] is.
    pub has_room: bool,
    /// The zone, as a position into the spec's declared list; `0` when
    /// unzoned.
    pub zone: u16,
    /// The worker's labels, as bits over the spec's declared list (at most
    /// 64).
    pub labels: u64,
    /// Encode-side compatibility for an encode-prefill-decode dispatch.
    pub ec_compatible: bool,
    /// The worker takes pixel media: an image or a video
    /// ([`MediaCounts::holds_pixels`]). The crate's docs say of such a
    /// worker that it takes images.
    pub vision: bool,
    /// Reachable from one gateway only (a host-local wire).
    pub host_local: bool,
    /// Session keys with a request in flight on this worker. Last because the
    /// wire numbers its fields in the record's order and this one came after
    /// the contract's first cut.
    pub active_sessions: u16,
    /// The worker's stable identity for placement: its registration key's
    /// fingerprint (the low 32 bits), equal across the handles of one worker
    /// and across gateway replicas, where the id is the handle's. A ring
    /// positions a member by it, so a replaced handle keeps its
    /// predecessor's positions and every replica agrees on a key's owner.
    /// Two members with equal keys share positions and the lower member
    /// index owns first: by the birthday bound, n(n - 1) / 2 over 2^32, about
    /// one chance in 8,600 over a pool of a thousand and one in 870,000 over
    /// a hundred; the 64-bit form waits for the candidate's byte budget.
    /// Zero when the host carries none. After the contract's first cut (the
    /// wire numbers its fields in the record's order).
    pub key: u32,
    /// The place of the row's engine among the engines of its list, in the
    /// order each engine's first row stands in the list: the rows that
    /// state one place are the ranks of one data-parallel engine, and a
    /// worker that stands alone states a place no other row states. Where
    /// the list lists its engines ([`Engines`]) it is the place
    /// [`Engines::rows`] takes. The number holds within one generation of
    /// one list and is no id beyond it.
    ///
    /// The engine in a gateway's own process writes it, once a list, where
    /// it finds the list's engines. The engine over the policy store and a
    /// default record leave `0` on every row, which would read as one
    /// engine: a stage reads the field under the engine in a gateway's own
    /// process alone, until that engine is the one engine. In-process
    /// only: no wire form carries it. After the contract's first cut (the
    /// wire numbers its fields in the record's order).
    pub engine: u32,
}

impl Candidate {
    /// A record of a worker that can be sent to, for a caller that makes
    /// records by hand: its status is ready and no other health bit is set,
    /// both admission bits are open, and it is an engine of its own
    /// ([`Self::engine`] is its position). Every other field is the
    /// default's, and a caller assigns what its stage reads over it:
    /// `let mut row = Candidate::ready(0, id, Role::Single); row.in_flight = 3;`.
    ///
    /// An engine states its place among the engines of its list, so the
    /// position is that place only while every record before it is an
    /// engine of its own. A caller that makes several records the ranks of
    /// one engine writes the engine of each record behind them too.
    ///
    /// A default record is no such record. It is not ready and both of its
    /// admission bits are closed, so the health and admission filters drop
    /// it, and every default record states engine `0`.
    #[must_use]
    pub fn ready(position: u32, id: WorkerId, role: Role) -> Self {
        Self {
            position,
            id,
            role,
            health: Health {
                healthy: true,
                ..Health::default()
            },
            has_capacity: true,
            has_room: true,
            engine: position,
            ..Self::default()
        }
    }
}

/// What a program says of a worker for the half of its record that no
/// request changes, where the worker object holds no such fact: whether
/// the worker takes images, the id the program knows the worker by where
/// it keeps ids of its own, and what the worker states for a request's
/// hard demands. A host that keeps such a fact beside its workers tells it
/// to what writes the workers' records, once a list: a gateway of its own
/// registrations, a controller of the stored worker an object stands for.
/// The default says nothing. Further facts add their fields, so a host
/// starts from the default and sets what it knows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct FixedFacts {
    /// Whether the worker takes pixel media, an image or a video
    /// ([`Candidate::vision`]).
    pub vision: bool,
    /// The id the program knows the worker by ([`Candidate::id`]): a
    /// controller's id of the stored worker an object stands for. A
    /// decision's targets name the worker by it, and so does every state
    /// the engine writes from a decision. `None` for the fingerprint of
    /// the worker's address, which a gateway's own process names a worker
    /// by. A program states an id for every worker of its lists or for
    /// none: one id space a program. A stated id is never `WorkerId(0)`:
    /// zero reads as absent wherever an id travels (a lease, a trace, a
    /// session's pins), so a zero stated here states none. A program that
    /// states ids lends no hash ring ([`RequestFacts::ring`]): a lent ring
    /// finds a worker's row by the fingerprint of its address, so it would
    /// find none and every key would go by its position alone.
    pub id: Option<WorkerId>,
    /// What the worker states for a request's hard demands: its entry of
    /// the column beside the records.
    pub demands: DemandFacts,
}

impl FixedFacts {
    /// The id the engine knows the worker by: the one stated
    /// ([`Self::id`]), or `address`, the fingerprint of the worker's
    /// address, where none is stated or the one stated is zero. A list's
    /// records are written by it, so no record carries zero for an id.
    #[must_use]
    pub fn id_or(&self, address: WorkerId) -> WorkerId {
        match self.id {
            Some(id) if id != WorkerId(0) => id,
            _ => address,
        }
    }
}

/// How far back the store's decision clock starts.
pub(crate) const LOAD_REPORT_CLOCK_HISTORY_MS: u32 = 3_600_000;

/// A sample clipped to the clock's origin must already be past the limit.
pub(crate) const MAX_LOAD_REPORT_AGE_MS: u32 = LOAD_REPORT_CLOCK_HISTORY_MS - 1;

/// The oldest sample a decision can use under a report age limit.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LoadReportCutoff(u64);

impl LoadReportCutoff {
    /// The cutoff of a view that sets no limit: no sample is older than
    /// the clock's origin, so every report is read.
    pub(crate) const ANY_AGE: Self = Self(0);

    pub(crate) fn new(now_micros: u64, max_age_ms: u64) -> Self {
        Self(now_micros.saturating_sub(max_age_ms * 1_000))
    }

    #[inline(always)]
    pub(crate) fn load(self, row: &Candidate) -> Option<&LoadRow> {
        row.load
            .as_ref()
            .filter(|_| self.0 == 0 || row.load_sampled_at_micros >= self.0)
    }

    #[inline(always)]
    pub(crate) fn keeps(self, row: &Candidate) -> bool {
        self.0 == 0 || row.load_sampled_at_micros >= self.0
    }
}

/// Media on the request: counts and bytes, for workers that take media.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct MediaCounts {
    pub images: u16,
    pub audio: u16,
    pub video: u16,
    pub bytes: u32,
}

impl MediaCounts {
    /// No media: every count at zero, and no bytes.
    pub const NONE: Self = Self {
        images: 0,
        audio: 0,
        video: 0,
        bytes: 0,
    };

    /// Whether the request holds pixels: an image or a video. Only a
    /// worker with a vision encoder takes such media, so a test of vision
    /// by these counts reads this, never the image count alone. A host
    /// states each count as it is.
    #[must_use]
    pub const fn holds_pixels(&self) -> bool {
        (self.images | self.video) != 0
    }
}

/// An allow-listed header: its name as a position into the spec's declared
/// header list, and its value. A value never pairs with a name the spec did
/// not allow.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Header<'a> {
    pub name: u8,
    pub value: &'a str,
}

/// Maximum age (in milliseconds) of a backend load report consumed by the
/// per-candidate spill gate. Matches the classic gateway's 2 s bound so stale
/// slow-poll reports or failed-fetch carry-over fall back to local in-flight
/// counts instead of spilling hits off an idle holder.
pub(crate) const SPILL_REPORT_MAX_AGE_MS: u64 = 2_000;

/// Freshness cutoff the spill gate applies to backend reports: the stricter of
/// any profile-configured `max_age_ms` and [`SPILL_REPORT_MAX_AGE_MS`].
#[inline(always)]
pub(crate) fn spill_cutoff(now_micros: u64, max_age_ms: Option<u64>) -> LoadReportCutoff {
    let ms = max_age_ms.map_or(SPILL_REPORT_MAX_AGE_MS, |ms| {
        ms.min(SPILL_REPORT_MAX_AGE_MS)
    });
    LoadReportCutoff::new(now_micros, ms)
}

/// Monomorphizable read-only post-sample dispatch lookup for the spill gate:
/// avoids vtable calls and hash lookups when a profile's dispatch tally is
/// absent or empty.
pub(crate) trait SpillSends: Copy {
    const EMPTY: bool;
    fn sends(self, row: &Candidate) -> (u64, u32);
    fn sends_after(self, row: &Candidate, after_micros: u64) -> (u64, u32);
    #[inline(always)]
    fn reqs(self, row: &Candidate) -> u32 {
        self.sends(row).1
    }
}

/// Zero-sized empty dispatch lookup used when no post-sample dispatches are
/// pending.
#[derive(Clone, Copy)]
pub(crate) struct NoSpillSends;

impl SpillSends for NoSpillSends {
    const EMPTY: bool = true;

    #[inline(always)]
    fn sends(self, _row: &Candidate) -> (u64, u32) {
        (0, 0)
    }

    #[inline(always)]
    fn sends_after(self, _row: &Candidate, _after_micros: u64) -> (u64, u32) {
        (0, 0)
    }
}

/// Active post-sample dispatch lookup backed by a borrowed `ReportedSends`
/// pass.
pub(crate) struct ActiveSpillSends<'a, R: ReportedSends>(pub(crate) &'a R);

impl<R: ReportedSends> Clone for ActiveSpillSends<'_, R> {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}

impl<R: ReportedSends> Copy for ActiveSpillSends<'_, R> {}

impl<R: ReportedSends> SpillSends for ActiveSpillSends<'_, R> {
    const EMPTY: bool = false;

    #[inline(always)]
    fn sends(self, row: &Candidate) -> (u64, u32) {
        self.0.outstanding(row, DEFAULT_MEAN_PREFILL_TOKENS)
    }

    #[inline(always)]
    fn sends_after(self, row: &Candidate, after_micros: u64) -> (u64, u32) {
        self.0
            .outstanding_after(row, after_micros, DEFAULT_MEAN_PREFILL_TOKENS)
    }
}

/// One DP rank's load counters and host-clock sample instant for decision-time
/// spill freshness and staggered-rank dispatch reconciliation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RankSpillSample {
    pub(crate) running: u32,
    pub(crate) queued: u32,
    pub(crate) waiting_uncached_tokens: u32,
    pub(crate) sampled_at_micros: u64,
}

/// Per-worker multi-rank load entries active during a decision whose snapshot
/// includes at least one aggregated multi-rank worker (`loads.len() > 1`).
pub(crate) type MultiRankSpill = FxHashMap<WorkerId, Box<[RankSpillSample]>>;

thread_local! {
    static HAS_MULTI_RANK_SPILL: Cell<bool> = const { Cell::new(false) };
    static MULTI_RANK_SPILL: RefCell<Option<Arc<MultiRankSpill>>> = const { RefCell::new(None) };
}

#[cfg(any(test, feature = "in-process"))]
struct MultiRankSpillReset {
    prev_has: bool,
    prev_map: Option<Arc<MultiRankSpill>>,
}

#[cfg(any(test, feature = "in-process"))]
impl Drop for MultiRankSpillReset {
    fn drop(&mut self) {
        HAS_MULTI_RANK_SPILL.with(|flag| flag.set(self.prev_has));
        MULTI_RANK_SPILL.with(|slot| *slot.borrow_mut() = self.prev_map.take());
    }
}

/// Runs `f` with `ranks` bound as the thread's decision-time multi-rank spill
/// table. When `ranks` is `None`, calls `f` directly with zero thread-local
/// writes.
#[cfg(any(test, feature = "in-process"))]
#[inline(always)]
pub(crate) fn with_multi_rank_spill<R>(
    ranks: Option<Arc<MultiRankSpill>>,
    f: impl FnOnce() -> R,
) -> R {
    let Some(ranks) = ranks else {
        return f();
    };
    let prev_has = HAS_MULTI_RANK_SPILL.with(|flag| flag.replace(true));
    let prev_map = MULTI_RANK_SPILL.with(|slot| slot.borrow_mut().replace(ranks));
    let _reset = MultiRankSpillReset { prev_has, prev_map };
    f()
}

/// Single-instruction check for whether the current decision carries any
/// aggregated multi-rank worker reports.
#[inline(always)]
pub(crate) fn has_multi_rank_spill() -> bool {
    HAS_MULTI_RANK_SPILL.with(Cell::get)
}

/// Decision-time fresh reading of one multi-rank worker's backend load for the
/// spill gate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SpillRowReading {
    pub(crate) running: u32,
    pub(crate) queued: u32,
    pub(crate) waiting_uncached_tokens: u32,
    pub(crate) all_fresh: bool,
    pub(crate) since_tokens: u64,
    pub(crate) since_reqs: u32,
}

/// Result of evaluating a candidate against the decision's multi-rank spill table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MultiRankEval {
    /// Candidate is not an aggregated multi-rank worker; use `row.load`.
    SingleRank,
    /// Multi-rank worker whose every contributing rank is stale at `cutoff`.
    AllStale,
    /// Multi-rank worker with at least one fresh rank at `cutoff`.
    Fresh(SpillRowReading),
}

/// Queued token-work from a multi-rank [`SpillRowReading`].
#[inline(always)]
pub(crate) fn spill_reading_queued(reading: SpillRowReading) -> u64 {
    if reading.waiting_uncached_tokens > 0 {
        u64::from(reading.waiting_uncached_tokens)
    } else {
        u64::from(reading.queued) * u64::from(DEFAULT_MEAN_PREFILL_TOKENS)
    }
}

/// Effective request load from a multi-rank [`SpillRowReading`].
#[inline(always)]
pub(crate) fn spill_reading_eff(local: u32, reading: SpillRowReading) -> u32 {
    local.max(
        reading
            .running
            .saturating_add(reading.queued)
            .saturating_add(reading.since_reqs.min(local)),
    )
}

/// Estimated waiting backlog in tokens from a multi-rank [`SpillRowReading`].
#[inline(always)]
pub(crate) fn spill_reading_backlog(local: u32, reading: SpillRowReading) -> u64 {
    let active_since_reqs = reading.since_reqs.min(local);
    let active_since_tokens = if active_since_reqs == 0 || reading.since_reqs == 0 {
        0
    } else if active_since_reqs == reading.since_reqs {
        reading.since_tokens
    } else {
        reading
            .since_tokens
            .saturating_mul(u64::from(active_since_reqs))
            / u64::from(reading.since_reqs)
    };
    let accounted = u64::from(reading.running)
        .saturating_add(u64::from(reading.queued))
        .saturating_add(u64::from(active_since_reqs));
    let unaccounted = u64::from(local).saturating_sub(accounted);
    spill_reading_queued(reading)
        .saturating_add(active_since_tokens)
        .saturating_add(unaccounted.saturating_mul(u64::from(DEFAULT_MEAN_PREFILL_TOKENS)))
}

/// Evaluate per-rank freshness at `cutoff` and staggered-rank post-sample
/// dispatch reconciliation for an aggregated multi-rank worker. Cold path:
/// invoked only when [`has_multi_rank_spill`] is true.
#[cold]
#[inline(never)]
pub(crate) fn eval_multi_rank_spill<S: SpillSends>(
    row: &Candidate,
    cutoff: LoadReportCutoff,
    sends: S,
) -> MultiRankEval {
    MULTI_RANK_SPILL.with(|slot| {
        let borrow = slot.borrow();
        let Some(ranks) = borrow.as_deref().and_then(|map| map.get(&row.id)) else {
            return MultiRankEval::SingleRank;
        };
        let mut fresh_count = 0usize;
        let mut running = 0u32;
        let mut queued = 0u32;
        let mut waiting_uncached_tokens = 0u32;
        let mut oldest_fresh = u64::MAX;
        let mut newest_fresh = 0u64;
        for r in ranks {
            if cutoff.0 == 0 || r.sampled_at_micros >= cutoff.0 {
                fresh_count += 1;
                running = running.saturating_add(r.running);
                queued = queued.saturating_add(r.queued);
                waiting_uncached_tokens =
                    waiting_uncached_tokens.saturating_add(r.waiting_uncached_tokens);
                oldest_fresh = oldest_fresh.min(r.sampled_at_micros);
                newest_fresh = newest_fresh.max(r.sampled_at_micros);
            }
        }
        if fresh_count == 0 {
            return MultiRankEval::AllStale;
        }
        let all_fresh = fresh_count == ranks.len();
        let (since_tokens, since_reqs) = if S::EMPTY {
            (0, 0)
        } else if fresh_count == 1 || oldest_fresh == newest_fresh {
            if all_fresh && row.load.is_some() && newest_fresh == row.load_sampled_at_micros {
                sends.sends(row)
            } else {
                sends.sends_after(row, newest_fresh)
            }
        } else {
            // Release expired entries through `oldest_rank_sampled_at` when all
            // ranks are fresh, then walk fresh ranks newest-to-oldest so an idle
            // rank's heartbeat cannot erase active sends to an older rank while
            // sends reflected in a busy newer rank are not double-counted.
            if all_fresh && row.load.is_some() {
                let _ = sends.sends(row);
            }
            let (mut tokens, mut reqs) = sends.sends_after(row, newest_fresh);
            let mut fresh_ranks: Vec<(u64, u32)> = ranks
                .iter()
                .filter(|r| cutoff.0 == 0 || r.sampled_at_micros >= cutoff.0)
                .map(|r| (r.sampled_at_micros, r.running.saturating_add(r.queued)))
                .collect();
            fresh_ranks.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
            let mut avail_reported = 0u32;
            let mut prev_tokens = tokens;
            let mut prev_reqs = reqs;
            let mut i = 0;
            while i < fresh_ranks.len() {
                let t_hi = fresh_ranks[i].0;
                while i < fresh_ranks.len() && fresh_ranks[i].0 == t_hi {
                    avail_reported = avail_reported.saturating_add(fresh_ranks[i].1);
                    i += 1;
                }
                let Some(&(t_lo, _)) = fresh_ranks.get(i) else {
                    break;
                };
                let (cum_tokens, cum_reqs) = sends.sends_after(row, t_lo);
                let interval_reqs = cum_reqs.saturating_sub(prev_reqs);
                let interval_tokens = cum_tokens.saturating_sub(prev_tokens);
                prev_reqs = cum_reqs;
                prev_tokens = cum_tokens;
                if interval_reqs == 0 {
                    continue;
                }
                let reflected = interval_reqs.min(avail_reported);
                avail_reported -= reflected;
                let unreflected = interval_reqs - reflected;
                if unreflected > 0 {
                    reqs = reqs.saturating_add(unreflected);
                    let unreflected_tokens = if reflected == 0 {
                        interval_tokens
                    } else {
                        interval_tokens.saturating_mul(u64::from(unreflected))
                            / u64::from(interval_reqs)
                    };
                    tokens = tokens.saturating_add(unreflected_tokens);
                }
            }
            (tokens, reqs)
        };
        MultiRankEval::Fresh(SpillRowReading {
            running,
            queued,
            waiting_uncached_tokens,
            all_fresh,
            since_tokens,
            since_reqs,
        })
    })
}

/// Runs `body` with a monomorphized [`SpillSends`] binding: [`NoSpillSends`]
/// whenever `sent` is `None` or currently holds zero entries (checked via a
/// single atomic load without touching `ArcSwap`), else [`ActiveSpillSends`]
/// over the active dispatch pass. Allocates nothing.
macro_rules! with_spill_sends {
    ($sent:expr, $facts:expr, |$sends:ident| $body:expr) => {
        match $sent {
            Some(credit) if credit.has_entries() => {
                if credit.limited() {
                    let pass = credit.pass($facts);
                    let rows = pass.rows();
                    let $sends = $crate::engine::view::ActiveSpillSends(&rows);
                    $body
                } else {
                    let pass = credit.reads_unlimited();
                    let rows = pass.rows();
                    let $sends = $crate::engine::view::ActiveSpillSends(&rows);
                    $body
                }
            }
            _ => {
                let $sends = $crate::engine::view::NoSpillSends;
                $body
            }
        }
    };
}
pub(crate) use with_spill_sends;

/// Request load the spill gate reads for `row`: when a fresh backend report
/// is present, the larger of the router's local in-flight count and
/// `running + queued + since_poll_reqs.min(local)`, so multi-replica routers
/// see the engine's real concurrency and concurrent local bursts between
/// samples still show up immediately, while short requests that already
/// completed before the next sample do not inflate concurrency.
#[inline(always)]
pub(crate) fn spill_load(
    facts: &RequestFacts<'_>,
    row: &Candidate,
    load: Option<&LoadRow>,
    since_poll_reqs: u32,
) -> u32 {
    let local = facts.in_flight(row);
    match load {
        Some(report) => local.max(
            report
                .running
                .saturating_add(report.queued)
                .saturating_add(since_poll_reqs.min(local)),
        ),
        None => local,
    }
}

/// Queued token-work stated by a non-absent backend report:
/// `waiting_uncached_tokens` whenever positive (including engines that publish
/// pending token-work before their first request-count sample), else
/// `queued * DEFAULT_MEAN_PREFILL_TOKENS` for reqs-only backends.
#[inline(always)]
pub(crate) fn reported_queued_tokens_of(report: &LoadRow) -> u64 {
    if report.waiting_uncached_tokens > 0 {
        u64::from(report.waiting_uncached_tokens)
    } else {
        u64::from(report.queued) * u64::from(DEFAULT_MEAN_PREFILL_TOKENS)
    }
}

/// Queued token-work stated by an optional backend report; zero when absent.
#[inline(always)]
pub(crate) fn reported_queued_tokens(load: Option<&LoadRow>) -> u64 {
    load.map_or(0, reported_queued_tokens_of)
}

/// Estimated waiting backlog in tokens for a reporting row's pool baseline:
/// reported queued token-work plus active post-sample dispatches (capped by
/// `local` so completed requests between samples do not inflate the baseline)
/// and any local in-flight requests accounted for by neither, priced at
/// `DEFAULT_MEAN_PREFILL_TOKENS`.
#[inline(always)]
pub(crate) fn spill_backlog(
    facts: &RequestFacts<'_>,
    row: &Candidate,
    report: &LoadRow,
    since_poll_tokens: u64,
    since_poll_reqs: u32,
) -> u64 {
    let local = facts.in_flight(row);
    let active_since_reqs = since_poll_reqs.min(local);
    let active_since_tokens = if active_since_reqs == 0 || since_poll_reqs == 0 {
        0
    } else if active_since_reqs == since_poll_reqs {
        since_poll_tokens
    } else {
        since_poll_tokens.saturating_mul(u64::from(active_since_reqs)) / u64::from(since_poll_reqs)
    };
    let accounted = u64::from(report.running)
        .saturating_add(u64::from(report.queued))
        .saturating_add(u64::from(active_since_reqs));
    let unaccounted = u64::from(local).saturating_sub(accounted);
    reported_queued_tokens(Some(report))
        .saturating_add(active_since_tokens)
        .saturating_add(unaccounted.saturating_mul(u64::from(DEFAULT_MEAN_PREFILL_TOKENS)))
}

/// Pool-level spill-gate baselines gathered once over the kept or drawn rows:
/// `avg_local` over all rows, `avg_reported` over freshly reporting rows alone,
/// `all_reported` indicating whether every row carried a fresh report, and
/// `min_backlog` across fresh reporters (`None` when no row reported).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct SpillStats {
    pub(crate) avg_local: f32,
    pub(crate) avg_reported: Option<f32>,
    pub(crate) all_reported: bool,
    pub(crate) min_backlog: Option<u64>,
}

/// Pool-level spill baselines over `rows` in one pass: mean local in-flight
/// across all rows, mean effective request load across freshly reporting rows,
/// whether every row reported freshly, and the minimum estimated waiting
/// backlog across fresh reporters (`None` when no row reports).
#[inline(always)]
pub(crate) fn spill_stats_with<S: SpillSends>(
    facts: &RequestFacts<'_>,
    candidates: &[Candidate],
    rows: &[u32],
    load: impl Fn(&Candidate) -> Option<&LoadRow>,
    cutoff: LoadReportCutoff,
    sends: S,
) -> SpillStats {
    if rows.is_empty() {
        return SpillStats::default();
    }
    let multi_rank = has_multi_rank_spill();
    let mut local_sum = 0u64;
    let mut reported_sum = 0u64;
    let mut reported_count = 0usize;
    let mut min_backlog = u64::MAX;
    for &i in rows {
        let candidate = &candidates[i as usize];
        let local = facts.in_flight(candidate);
        local_sum += u64::from(local);
        if multi_rank {
            match eval_multi_rank_spill(candidate, cutoff, sends) {
                MultiRankEval::SingleRank => {}
                MultiRankEval::AllStale => continue,
                MultiRankEval::Fresh(reading) => {
                    if reading.all_fresh {
                        reported_sum += u64::from(spill_reading_eff(local, reading));
                        min_backlog = min_backlog.min(spill_reading_backlog(local, reading));
                        reported_count += 1;
                    }
                    continue;
                }
            }
        }
        if let Some(report) = load(candidate) {
            if S::EMPTY {
                let rep = report.running.saturating_add(report.queued);
                let queued = reported_queued_tokens_of(report);
                let unaccounted = u64::from(local.saturating_sub(rep));
                reported_sum += u64::from(local.max(rep));
                min_backlog = min_backlog.min(
                    queued.saturating_add(unaccounted * u64::from(DEFAULT_MEAN_PREFILL_TOKENS)),
                );
            } else {
                let (since_tokens, since_reqs) = sends.sends(candidate);
                reported_sum += u64::from(spill_load(facts, candidate, Some(report), since_reqs));
                min_backlog = min_backlog.min(spill_backlog(
                    facts,
                    candidate,
                    report,
                    since_tokens,
                    since_reqs,
                ));
            }
            reported_count += 1;
        }
    }
    SpillStats {
        avg_local: local_sum as f32 / rows.len() as f32,
        avg_reported: (reported_count > 0).then(|| reported_sum as f32 / reported_count as f32),
        all_reported: reported_count == rows.len(),
        min_backlog: (reported_count > 0).then_some(min_backlog),
    }
}

/// The mean effective request load of `rows` of `candidates`; zero over no row.
// Forced into its callers: out of line the walk cost an affinity pass a call
// and one instruction a row more than the loop that stood inside the pass.
#[cfg(test)]
#[inline(always)]
pub(crate) fn mean_in_flight(
    facts: &RequestFacts<'_>,
    candidates: &[Candidate],
    rows: &[u32],
) -> f32 {
    let cut = spill_cutoff(facts.now_micros, None);
    let stats = spill_stats_with(facts, candidates, rows, |c| cut.load(c), cut, NoSpillSends);
    if stats.all_reported {
        stats.avg_reported.unwrap_or(stats.avg_local)
    } else {
        stats.avg_local
    }
}

/// Where a worker's object counts the requests of a request's session
/// key: the name the count stands under there. A request's maker states it
/// ([`RequestMaker::session_counted_under`](super::decision_engine::RequestMaker::session_counted_under)),
/// and the reader of a record's count asks under that name.
///
/// One worker object stands in one process, which counts by its own guards
/// or by the decisions it holds on file and never by both, so the two
/// names do not meet on one object.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum SessionCountedUnder {
    /// The key's own text: the caller's own guard counts each request on
    /// the worker it sends it to, for as long as the request runs. What a
    /// process that serves its requests itself does.
    #[default]
    KeyText,
    /// The session's number written as text ([`Session::text`]): the
    /// decisions held on file count them, one a lease that books the
    /// worker
    /// ([`HostCount::session_booked`](crate::tracking::HostCount::session_booked)).
    /// What a controller does, which serves no request. Its frame carries
    /// the key in the clear or hashed: the lease carries the number alone.
    SessionNumber,
}

impl SessionCountedUnder {
    /// The name the count of `facts`' session key stands under on a
    /// worker's object: the key's text as the request carries it, or the
    /// session's number as [`Session::text`] writes it into `buffer`.
    /// `None` for a request with no such name: no key in the clear under
    /// the first, no key at all under the second. The one place that turns
    /// the statement into the name.
    pub fn name<'a: 'b, 'b>(
        self,
        facts: &RequestFacts<'a>,
        buffer: &'b mut [u8; Session::TEXT_LEN],
    ) -> Option<&'b str> {
        match self {
            Self::KeyText => facts.session_key.plain,
            Self::SessionNumber => {
                let session = facts.session();
                (!session.is_none()).then(|| session.text(buffer))
            }
        }
    }

    /// [`Self::name`] for each side of a pair: the prefill side's name,
    /// then the decode side's, each under the side's own session and
    /// written into its own buffer of `buffers`. One text names both sides
    /// where the key's own text is the name, and a session's number is
    /// each side's own.
    ///
    /// Out of line: a pair's decision and an encode request's ask it under
    /// a document one of whose stages reads the count, and each keeps the
    /// one call off the path of every other document.
    #[cfg(feature = "in-process")]
    #[inline(never)]
    pub(crate) fn sides<'a: 'b, 'b>(
        self,
        facts: &RequestFacts<'a>,
        buffers: &'b mut [[u8; Session::TEXT_LEN]; 2],
    ) -> [Option<&'b str>; 2] {
        let [prefill, decode] = buffers;
        let side = |phase| RequestFacts { phase, ..*facts };
        [
            self.name(&side(Phase::Prefill), prefill),
            self.name(&side(Phase::Decode), decode),
        ]
    }
}

/// One request as a decision sees it. Borrowed from the host for the
/// duration of the decision.
///
/// The record gains fields: code outside this crate starts from the default
/// and assigns what it knows, and a pattern of it ends with `..`.
#[derive(Clone, Copy, Debug, Default)]
#[non_exhaustive]
pub struct RequestFacts<'a> {
    /// The resolved model id, after aliasing.
    pub model: &'a str,
    /// The cache namespace folded into a seed (salt, adapter, extra key).
    pub namespace_seed: u64,
    pub tenant: Identity<'a>,
    /// Priority as a signed band; `0` where the request's host states
    /// none; negative is sheddable.
    pub priority: i32,
    pub streaming: bool,
    pub max_output_tokens: u32,
    /// The count of the request's token ids, or the count its host states,
    /// and zero where the request gives no ids: a request of text alone
    /// states its text's length ([`Self::prompt_bytes`],
    /// [`Self::prompt_chars`]) and no count, so
    /// a stage that prices a request of no stated size prices it by its
    /// own rule. A stage that reads the size declares
    /// [`Needs::prompt_size`](crate::document::Needs::prompt_size): a host
    /// that sends a request on without reading its prompt states zero
    /// where no stage does. Nothing masks the field for a stage of a
    /// host's own build, which reads it here: undeclared, it reads zero on
    /// such a request and the true size on every other.
    pub prompt_tokens: u32,
    /// One hash a whole block of the prompt, in order from the first,
    /// capped by the host. A hash is of its own block's content and of
    /// nothing ahead of it: what names a prefix is the fold of its
    /// blocks' hashes, which the stages that key by a prefix make.
    pub block_hashes: &'a [u64],
    pub hash_kind: HashKind,
    /// The routing key as the host derives it, lineage-stripped: the key
    /// alone, in the form the host holds. The session it names within the
    /// request's model and phase is [`RequestFacts::session`].
    pub session_key: Identity<'a>,
    pub phase: Phase,
    /// The retry number, `0` for the first attempt.
    pub attempt: u8,
    /// Candidates earlier attempts of this request already tried.
    pub tried: &'a [WorkerId],
    /// Time left for the whole decision, relative to the host's receipt; a
    /// plugin's own share of it rides its frame, clamped to at most this.
    /// A host that asks in process states no budget by `0`
    /// ([`crate::engine::Request`]); on the wire a frame's `0` says none is
    /// left.
    pub budget_micros: u32,
    /// Allow-listed headers only.
    pub headers: &'a [Header<'a>],
    pub media: MediaCounts,
    /// The per-decision seed, recorded in the trace: the only randomness a
    /// stage gets. The seed's own stream is the one the profile's picker
    /// reads. A filter or a scorer its host registers is to draw from the
    /// stream of its own name
    /// ([`Draw::for_stage`](crate::Draw::for_stage)), whose values are not
    /// the picker's.
    pub seed: u64,
    /// The size of one of the request's blocks as the host counted them.
    /// Under the token kind it is in tokens: an index's learned block size
    /// on an event-fed request, the configured one on a tree-fed request;
    /// `0` reads the view's. Under the text kind it is the window's size in
    /// bytes, and a text request always states it: the wire refuses one
    /// that carries hashes and states none. A request the engine's own
    /// placing call makes under a document no stage of which declares the
    /// request's hashes or reads what the workers hold of it states `0`, of
    /// either kind: no block of it is counted. Last on the wire (the
    /// numbering follows the record's order).
    pub block_size: u32,
    /// The length of the request's text in characters, where the request
    /// gives text and no token ids and a stage of the document reads a
    /// request's size ([`Needs::prompt_size`](crate::document::Needs::prompt_size));
    /// `0` otherwise. Its reader at a decision is a stage that sizes a
    /// request of text by its characters, as `bucket` does, and a lease
    /// keeps it ([`Lease::chars`](crate::tracking::lease::Lease::chars)).
    /// Counting it is one pass over the text, made once a request.
    /// In-process only: a frame states a count.
    pub prompt_chars: u32,
    /// The length of the request's text in bytes, where the request gives
    /// text and no token ids; `0` otherwise. It is written wherever the
    /// text is at hand and costs no pass. [`Self::prompt_size`] makes a
    /// count of it, which every reader that prices a request of text by
    /// its length takes: the room rule, a plugin's view of a request, the
    /// prefix stages, whose windows of text are bytes, and a frame. A
    /// lease keeps it ([`Lease::bytes`](crate::tracking::lease::Lease::bytes)),
    /// so a held decision reads the same count.
    /// In-process only: a frame states a count.
    pub prompt_bytes: u32,
    /// The host's clock at the decision, in microseconds since its origin.
    /// In-process only; no absolute instant crosses the wire.
    pub now_micros: u64,
    /// The host holds each row's count of this request's session key, the
    /// count a capped sessions rule asks for
    /// ([`Needs::session_in_flight`](crate::document::Needs::session_in_flight)),
    /// written into the rows ([`Candidate::session_in_flight`]): a sessions
    /// rule's in-flight cap reads it there. A key kept on its
    /// worker over the overload veto is kept under a capped rule only
    /// where this is set: with no count the cap could not hand the key on,
    /// so the veto stands for it as for any request. Where the count
    /// stands on a worker's object is the request's maker's to say
    /// ([`SessionCountedUnder`]). In-process only.
    pub session_counted: bool,
    /// The candidates' affinity facts, by index in the candidate slice the
    /// decision is made over: the one column the affinity stages read, in
    /// the candidates' own order. It is EMPTY or holds exactly one entry a
    /// candidate; the engine refuses any other before a stage runs. An
    /// empty column is the host's word that it holds nothing, unless the
    /// host names rows in its place ([`RequestFacts::named`]): it reads as
    /// nothing held for every candidate, under a profile that declared
    /// [`Needs::affinity`](crate::document::Needs::affinity) as under one that did
    /// not, and the engine neither refuses it nor counts it. A host that
    /// owes the column and hands none is routed by its other stages alone,
    /// with no signal. A pair decision takes each side's column from
    /// its pool ([`PairPools`](crate::engine::PairPools)) and none from here: a
    /// non-empty column on the request of a pair decision is refused, as a
    /// column of another length is. The host keeps it readable, as it keeps
    /// the candidates, until the decision is committed. In-process only: a
    /// wire carries each candidate's facts in its record.
    pub affinity: &'a [AffinityFacts],
    /// The rows the host names in that column's place ([`AffinityRows`]):
    /// beside an empty column, the affinity stages read them. A pair
    /// decision takes none: its sides read their pools' columns. In-process
    /// only.
    pub named: Option<AffinityRows<'a>>,
    /// The fingerprint of `model` when the host holds it, as a host that
    /// keeps its models makes it once a model; [`ModelFingerprint::NONE`]
    /// when it does not, and each read of [`RequestFacts::session`] then
    /// fingerprints the name. A debug build holds a carried fingerprint to
    /// the name. A release build trusts it: a request that carries another
    /// name's fingerprint is that model's session for its key, and reads
    /// and moves that model's pins. The trust ends when the facts carry
    /// the model as one value, its name with its fingerprint: the change
    /// that hands a decision its facts from the host's own store makes
    /// them so. In-process only: the wire carries the name.
    pub model_fingerprint: ModelFingerprint,
    /// The signal cells beside the rows of this decision, by the row's
    /// position: handed by a host for a profile whose stages read a signal
    /// ([`Needs::signal_cells`](crate::document::Needs::signal_cells)), and for no
    /// other. The engine over worker lists takes none from its host: it
    /// makes a list's cells from the load snapshot its decision holds, and
    /// cells a caller put here are not read by a single request's decision.
    /// `None` reads as no value for every row. A pair decision takes
    /// each side's cells from its pool ([`PairPools`](crate::engine::PairPools)),
    /// and an encode pair its encoders' from theirs: cells here are not
    /// read there. One word for every signal the document declares: a
    /// second signal adds none. In-process only: the contract's facts gain
    /// nothing.
    pub signal_cells: Option<&'a signals::SignalCells>,
    /// The fingerprint of the request's client key, `0` where it has none
    /// ([`KeySources::derive_client`](crate::document::KeySources::derive_client)):
    /// what a ring places by where the request carries no session key. It
    /// lifts no overload veto, pins no session and is counted under no key.
    /// The wire's request facts carry it to a controller, and a plugin's
    /// frame keeps `0` under every exposure.
    pub client_key: u64,
    /// The request's own id handed [`Self::session_key`]: a `rid` source
    /// of the spec's `view.routing_key` block, and no header. The prefix
    /// form of a ring places no request by such a key. It names the
    /// session alone: a sessions rule pins it, and the ring places the
    /// request by its prompt, as one that carries no routing key. The
    /// plain ring places by it as by any session key. The one call sets it
    /// where it derives the key
    /// ([`DerivedKey::source`](crate::document::DerivedKey)). An encode
    /// item's facts state it as false: the key they carry is the item's
    /// own. A gateway's frame states it to a controller, and a plugin's
    /// frame states false. A frame of a host older than the field reads
    /// false: under that host the prefix form places by any session key.
    pub session_key_from_rid: bool,
    /// The hash ring the request's caller keeps of the model's workers,
    /// lent to this decision ([`LentRing`]): the ring stage places the
    /// request where this ring's walk reaches, and its own ring learns
    /// nothing of the decision. The rows of such a decision carry the ids
    /// the ring's walk names its workers by ([`LentRing::walk_ids`]): the
    /// ids of their addresses ([`WorkerId::from_address`]), or the ids a
    /// program states of its own ([`FixedFacts::id`]) where its ring
    /// answers with those. A caller
    /// that keeps rings lends one with every such request, an empty one
    /// for a model whose ring it has not built: a key its walk hands to no
    /// kept worker goes to the kept worker at the key's position modulo
    /// their count, and under the prefix form to the worker the stages
    /// behind the ring take. `None` from a caller that keeps no ring: the
    /// stage places by its own. A controller lends its own lay of its
    /// gateways' ring, by the wire contract's recipe, to a request whose
    /// frame states a place ([`Self::ring_positions`]), under a profile
    /// that places a routing value by its own text or a request by its
    /// heads. Both sides of a pair take
    /// the one ring, each over its own list: a side takes a worker of the
    /// ring only where its list keeps that worker, and a key no kept
    /// worker of the side takes goes by the same rule over that side's
    /// kept workers. An encode request's items take none of this: the
    /// place stated is the request's routing value's. An item whose key
    /// carries its text is placed by that text on the ring lent for the
    /// items ([`EncodeItems::ring`](crate::engine::EncodeItems::ring)),
    /// where the encode profile reads that ring and its lender places
    /// what it is asked. Every other item is placed by its own key on the
    /// stage's ring. No frame carries a ring.
    pub ring: Option<&'a dyn LentRing>,
    /// Where the request stands on the lent ring, as its caller states it:
    /// the position of the value it is placed by ([`LentRing::position`]).
    /// A routing value gives one entry. Empty where the request states
    /// nothing to place by, and the lent ring is then not asked. A caller
    /// states a key's position with every ring it lends, an empty ring
    /// too. The list stands as long as the request does: a caller that
    /// finds a position while it makes the request, with the request's
    /// keys ([`KeySources::derive_keys`](crate::document::KeySources::derive_keys)),
    /// keeps it beside the request. A prompt gives one entry for each of
    /// its heads the caller's ring places it by, the deepest first: a stage
    /// under a bounded-load rule tries the entries in that order, and any
    /// other reads the first. The one call states them by the profile's
    /// word: a routing value's own entry under the plain ring, and under
    /// the prefix form what the lender answers for each head
    /// ([`LentRing::head_position`]). Where a pair's decode side is stated
    /// places of its own ([`Self::decode_ring_positions`]) this is the
    /// prefill side's list.
    ///
    /// A frame carries the list to a controller
    /// (`RequestFacts.ring_positions` of the wire contract), where the
    /// asking host's document places the request by one list: a routing
    /// value's own entry, or the heads' entries, the first 64 of a longer
    /// list. A pair's two lists cross in no frame: a controller's stages
    /// place such a pair by their own rings. A plugin's frame carries none.
    pub ring_positions: &'a [u64],
    /// Where the request stands on the lent ring for a pair's decode side,
    /// where the pair's two sides read that ring by two words: one places
    /// a routing value by its own text and the other by the request's
    /// heads, or the two cut a prompt by two rules. Each side is then
    /// stated what a single request of its own profile is stated:
    /// [`Self::ring_positions`] is the prefill side's list, this the
    /// decode side's, and an empty list leaves that side's stage to its
    /// own ring. `None` for every other request: the one list is both
    /// sides'. It is the word of what makes the request to the function
    /// that makes each side's facts
    /// ([`PairPools`](crate::engine::PairPools)), and no stage's to read:
    /// a side's own facts hold that side's list in
    /// [`Self::ring_positions`] and `None` here. In-process only: no
    /// frame carries it.
    pub decode_ring_positions: Option<&'a [u64]>,
    /// The leading blocks of the prompt that a worker of the request's
    /// list holds by the model's index of cache events, the deepest such
    /// prefix and as deep as the request's block hashes read, each block
    /// [`Self::block_size`] tokens. What the request's estimated uncached
    /// tokens take off its size ([`Self::uncached_tokens`]). The engine's
    /// own placing call states it, once a call, under a document a binding
    /// of which matches by that estimate (`match.uncached_tokens`). A
    /// pair's list is its prefill list, of its two lists and of an encode
    /// request's three, and a pair's decode decided again states the count
    /// of the pair's first call. A controller states it of a single
    /// request's frame under such a document, by its own index: it takes
    /// the count where it decides the frame. `0` under every other
    /// document, for a request that neither made, for a request over no
    /// list, and where the index names no worker of the list for the
    /// prompt. A count of blocks, since it fills the two bytes the facts
    /// had spare: a count of tokens would grow them. No frame carries it.
    pub(crate) held_blocks: u16,
}

/// The multiplier that spreads a session's model and phase over its key.
const SESSION_MIX: u64 = 0x9e37_79b9_7f4a_7c15;

/// A phase's number in a session's value: pinned here, never the enum's
/// order, which a later phase may change.
const fn session_phase(phase: Phase) -> u64 {
    match phase {
        Phase::Single => 1,
        Phase::Prefill => 2,
        Phase::Decode => 3,
        Phase::Encode => 4,
    }
}

/// The fingerprint of the key whose session within a model and a phase is
/// `session`: the formula of [`RequestFacts::session`] run backwards, each
/// step of which is one-to-one. A host that is sent a session key as the
/// session's value reads the key's fingerprint by it, so its record is the
/// one the plain key gives: the session is `session` again, and a stage
/// that reads the key itself reads the same key. `model` is the
/// fingerprint of the model's name.
///
/// `0` for no session, and for the one value a model and a phase give the
/// fingerprint no key has: neither is a key's session. The value `1` reads
/// as the key the formula sends there by itself, not the one it lifts
/// there.
pub const fn key_of_session(session: u64, model: u64, phase: Phase) -> u64 {
    if session == 0 {
        return 0;
    }
    let mut h = session;
    h ^= (h >> 31) ^ (h >> 62);
    h = h.wrapping_mul(0x3196_42b2_d24d_8ec3);
    h ^= (h >> 27) ^ (h >> 54);
    h = h.wrapping_mul(0x96de_1b17_3f11_9089);
    h ^= (h >> 30) ^ (h >> 60);
    let scope = model ^ session_phase(phase).wrapping_mul(SESSION_MIX);
    h ^ scope.wrapping_mul(SESSION_MIX)
}

/// The session of the key whose fingerprint is `key` within a model and a
/// phase: the formula of [`RequestFacts::session`], which calls it. `model`
/// is the fingerprint of the model's name. A caller in the crate that keeps
/// that fingerprint and makes no request states a key's session by it, and
/// hashes no name. `key` is a present key's: no key has no session, and
/// the caller answers that itself.
#[inline]
pub(crate) const fn session_of_key(key: u64, model: u64, phase: Phase) -> Session {
    let scope = model ^ session_phase(phase).wrapping_mul(SESSION_MIX);
    let mut h = key ^ scope.wrapping_mul(SESSION_MIX);
    h = (h ^ (h >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^= h >> 31;
    Session(if h == 0 { 1 } else { h })
}

impl<'a> RequestFacts<'a> {
    /// The request's size in tokens for a reader that prices a request of
    /// text by its length (`tokens_or_text`): the count of its token ids
    /// ([`Self::prompt_tokens`]), and where it states none its text's
    /// bytes at [`TEXT_BYTES_PER_TOKEN`] a token ([`Self::prompt_bytes`]).
    /// Zero where it states neither. A window of text is bytes, so a
    /// prefix stage divides one unit by the same unit.
    #[inline]
    #[must_use]
    pub const fn prompt_size(&self) -> u32 {
        tokens_or_text(self.prompt_tokens, self.prompt_bytes)
    }

    /// The request's estimated uncached tokens: its size
    /// ([`Self::prompt_size`]) less the deepest prefix of it that a
    /// worker of the request's list holds by the model's index of cache
    /// events ([`Self::held_blocks`], each block [`Self::block_size`]
    /// tokens, as the placing call that states them counted). An
    /// estimate, taken ahead of the answer and once a call. The whole
    /// prompt where no estimate was taken and where the index names no
    /// worker of the list for the prompt. A binding's match is its one
    /// reader (`match.uncached_tokens`).
    #[inline]
    pub(crate) fn uncached_tokens(&self) -> u32 {
        let held = u32::from(self.held_blocks).saturating_mul(self.block_size);
        self.prompt_size().saturating_sub(held)
    }

    /// The rows the host named, where they answer: beside an empty column.
    /// The column is asked first, so a host that fills one pays nothing for
    /// the rows it does not name.
    #[inline(always)]
    pub(crate) fn named_alone(&self) -> Option<AffinityRows<'a>> {
        if self.affinity.is_empty() {
            self.named
        } else {
            None
        }
    }

    /// The request's size in blocks: its token count over the block size
    /// (the text kind's bytes over the window's size in bytes), never under
    /// one and never under the block hashes the host sent. The host caps
    /// that list, so a long request's hashes alone would understate it and
    /// overstate every holder's share. The block size is the request's
    /// ([`Self::block_size_or`]), and the count is the request's size
    /// ([`Self::prompt_size`]): a request of text states its length and no
    /// count of tokens. The prefix stage's gates and the overlap a pick
    /// states both count here.
    pub(crate) fn blocks(&self, view_block: u32) -> u32 {
        let block = self.block_size_or(view_block);
        let from_tokens = blocks_within(self.prompt_size(), self.hash_kind, block).max(1);
        let from_hashes = u32::try_from(self.block_hashes.len()).unwrap_or(u32::MAX);
        from_tokens.max(from_hashes)
    }

    /// The size of one of the request's blocks: the request's own where its
    /// host counted with one (an index's learned size), else `view_block`,
    /// the view's.
    pub(crate) fn block_size_or(&self, view_block: u32) -> u32 {
        if self.block_size > 0 {
            self.block_size
        } else {
            view_block
        }
    }

    /// The requests in flight of `row`: the row's own count
    /// ([`Candidate::in_flight`]).
    #[inline]
    #[expect(
        clippy::unused_self,
        reason = "stages call the reader on the request: the receiver keeps their calls as they stand"
    )]
    pub fn in_flight(&self, row: &Candidate) -> u32 {
        row.in_flight
    }

    /// The key a ring places the request by: its session key's fingerprint,
    /// else its client's ([`RequestFacts::client_key`]), `0` where it has
    /// neither.
    #[must_use]
    pub fn ring_key(&self) -> u64 {
        match self.session_key.hash {
            0 => self.client_key,
            session => session,
        }
    }

    /// The session the request belongs to: its key within its model and
    /// phase, as one value; [`Session::NONE`] when it carries no key. One key names one
    /// session per model, and each side of a pair keeps its own. The value
    /// is a wire fact: a lease carries it and a session table is keyed by
    /// it on every replica, so this formula alone makes it, from the key's
    /// fingerprint, the fingerprint of the model's name as the request
    /// carries it and the phase's pinned number. Two hosts that hold one
    /// key in different forms (the plain key, its fingerprint) get one
    /// value, and so do a host that carries the model's fingerprint and
    /// one that leaves it to this read. The value is never `0` for a
    /// present key: a result of `0` is carried as `1`, a term of the
    /// formula as the plugin protocol states it.
    pub fn session(&self) -> Session {
        if self.session_key.is_none() {
            return Session::NONE;
        }
        let model = if self.model_fingerprint == ModelFingerprint::NONE {
            fingerprint(self.model.as_bytes())
        } else {
            debug_assert_eq!(
                self.model_fingerprint,
                ModelFingerprint::of(self.model),
                "the carried fingerprint is not the model name's"
            );
            self.model_fingerprint.0
        };
        session_of_key(self.session_key.hash, model, self.phase)
    }
}

/// What only the deciding host knows now: its standing vetoes, the wires it
/// speaks and the request-level lifts around the profile. The admission bits
/// of a prefill window and a decode room ride the candidate rows.
///
/// The record gains fields: code outside this crate starts from the default
/// and assigns what it knows, and a pattern of it ends with `..`.
#[derive(Clone, Copy, Debug, Default)]
#[non_exhaustive]
pub struct Constraints<'a> {
    /// Candidates this host just failed to reach.
    pub excluded: &'a [WorkerId],
    /// The wires this host speaks.
    pub wire_modes: WireModes,
    /// The overload veto does not apply to this decision: the host's
    /// override, for a pool whose policy balances load against affinity
    /// itself. An engine built from a document lifts the veto itself for a
    /// keyed request of a profile that places by the session key, where the
    /// binding steers; under a sessions rule with an in-flight cap, only
    /// where the host holds the key's counts
    /// ([`RequestFacts::session_counted`]). An engine built by hand does
    /// not: its host says so here.
    pub overload_lifted: bool,
    /// This pair's decode is sent after its prefill has run. Default: false.
    /// A door in process reads it. Over a link a frame carries it over a
    /// session of protocol 2 or later, the placing call's
    /// (`InProcess::place_asked`) and a handle's own ask
    /// (`DecisionGuard::asked`): the controller issues the prefill alone.
    /// Over a session welcomed on a version the hello did not offer the
    /// frame states none, and the controller issues both sides at the
    /// first ask. The decode is asked again over the link by a call that
    /// waits: the placing call's two halves (`Placement::decode_asked`,
    /// then `decode_placed`), or a handle's own call
    /// (`DecisionGuard::asked_decode`). The engine's own call on a linked
    /// handle answers that the side was not chosen.
    pub decode_later: bool,
    /// The host counts this request on the decode its pair's first
    /// decision named while it asks that decode again: one of that
    /// decode's requests in flight. Default: false. The decode asked again
    /// over the host's own worker lists then reads that decode's record
    /// with one request less in flight: the record of that id in the list
    /// handed at the call. Where a stage reads the count of the key's
    /// requests on a worker, that record carries one of the key's requests
    /// less too: the host's guard counts the request under its key. That
    /// key is the one the pair's first decision read. An answer that holds
    /// the host's guard across the call says that guard's own key in its
    /// place, which is the route's own where the first decision named
    /// none (`Placed::decode_again`). A call that holds the first
    /// decision, a guard's or a placement's, and reads another key
    /// takes the request off no count of the key it reads. A call handed
    /// a bare target reads the word as stated: its host says it where its
    /// guard counts the request under the key of this call. Its
    /// count of session keys is read as the worker states it. A first
    /// decision does not read it, and no frame carries it: a controller's
    /// requests are counted by the leases it holds on file.
    pub counted_on_decode: bool,
    /// A subset hint: decide over at most this many candidates.
    pub subset_hint: Option<u32>,
    /// What the request demands of the worker that takes it
    /// ([`Demands`](crate::engine::Demands)). A door keeps the demands before any
    /// stage runs, where it keeps its gateway's wires, and no stage reads
    /// them: an engine handed rows by a host of its own is handed rows
    /// that meet them. Over a pair's two worker lists each side is held
    /// to the workers that meet them as its role is held to them
    /// ([`Demands::held_by`](crate::engine::Demands::held_by)). An encode
    /// request's pair is held a side at a time too. Where it has
    /// items its encoders are held to the runtime and the media's demands
    /// ([`Demands::beside_pair`](crate::engine::Demands::beside_pair)),
    /// and its pair's two sides to the rest. The encoders' part is the one
    /// demand an entry of the engine keeps itself: the encode pass holds
    /// each encoder to what its encode side's constraints state, against
    /// what the encoder states beside its row
    /// ([`EncodePool::demands`](crate::engine::EncodePool::demands)).
    /// Over a link a request states them on its frame where its session's
    /// protocol carries them (`DecideRequest.demands`). Over any other
    /// session a handle refuses a request that states one before it sends
    /// it (`DecisionGuard::asked`).
    pub demands: crate::engine::Demands,
    /// The rows a standing veto of this host masks, by position, in order,
    /// where the host did not write them into the rows: a view of a
    /// publication's own rows hands them here, and a reader of a row's
    /// stalled bit asks both ([`Constraints::masks`]). Empty where the rows
    /// were written for the decision. In-process only.
    ///
    /// They are positions of the one list a set is opened over, as
    /// [`Self::places`] are. A pair's host states each side's beside its
    /// two lists, with the rows a hold stands on. A pair's request that
    /// states either of its own, and an encode request's, is declined by
    /// the engine over worker lists, by name, as one that states places
    /// of its own is.
    pub stalled: &'a [u32],
    /// The rows of [`Self::stalled`] a hold of this host stands on, in
    /// order, each once: a veto no rule lifts, as an open breaker's is. The
    /// all-vetoed rule lifts the mask as its last resort and leaves these
    /// rows masked. Empty where the rows were written for the decision:
    /// there a held row carries the breaker bit beside the stalled one.
    /// In-process only.
    pub held: &'a [u32],
    /// The places of the pool's list the request may take, ascending, each
    /// once, where its host holds it to a part of the pool: the workers a
    /// retry may still take, the worker a request names, the workers that
    /// meet its route's rule. `None`: every place.
    ///
    /// The request's own fact and no veto of a worker: no stage reads it,
    /// and a profile that lists no filter is held to it like any other. A
    /// decision's staged pass opens its set with these places and hands no
    /// target outside them. A pass that draws from the pool leaves such a
    /// request to it, and so does a keyed request's read of a row by its
    /// place. They are places of the one list a set is opened over: a
    /// single request's, or one side's of a pair, whose entry takes one
    /// set of constraints a side. A pair's host states each side's places
    /// beside its two lists. A pair's request that states places of its
    /// own is declined by the engine over worker lists, by name, and the
    /// served controller states none.
    ///
    /// A request held to places whose every worker it already tried is
    /// handed one of them again, not refused: the filter of tried
    /// workers is soft, so the answer is the one a list of those workers
    /// alone gives. In-process only.
    pub places: Option<&'a [u32]>,
    /// The number a pair's request names its decode by, where the prefill
    /// is the decision's own pick: the number its header states, counted
    /// from 0. It counts, in the decode list's order, the rows the decode
    /// side's set opens with for the prefill a decision chose: the side's
    /// places ([`Self::places`]) whose class that prefill's class pairs
    /// with, its first partners alone while one is open
    /// ([`FirstPartners`](crate::engine::framework::FirstPartners)). The
    /// decode side keeps the row the number reaches and no other, in every
    /// pass of its run and of the all-vetoed rule. Where the number reaches
    /// no row the pair's decision is shed under `target-worker`, and asks
    /// the partners of no other prefill.
    ///
    /// Under a binding that lists labels the engine's own door holds the
    /// side to the decodes that carry them, and the number goes on
    /// counting the places its host lent, whatever their labels. A number
    /// that reaches a decode the labels leave out is shed under
    /// `target-worker` too.
    ///
    /// An encode request's decision counts the number so too, among the
    /// decodes its encode pass admits. Under a binding that lists labels
    /// its door holds the side to the decodes that carry them as well, and
    /// the number goes on counting the lent decodes that the pass admits,
    /// whatever their labels.
    ///
    /// It is the count the gateway's own pair selection makes only where
    /// the host states, as the decode side's places, the decodes that
    /// selection counts: the ones the request can be sent to. So a number
    /// stands beside places: a pair's decision that states one beside none
    /// is declined under `target-worker`, and so is an encode request's.
    /// And the host states a number only where a
    /// prefill the request can be sent to pairs with one of those decodes:
    /// where none does, that selection reads no header and answers as for
    /// a pair that names no worker.
    ///
    /// No other set reads it: a single request's decision, a pair's
    /// prefill side and the pair's default for a pool its vetoes refuse
    /// answer as they do with none. That default pairs among the decode
    /// side's places as they are stated, so under a number it sees the
    /// lent decodes alone: a host that states a number as above meets it
    /// only where the fleet changes between its read and the decision's.
    /// `None`: the request names no decode so. No frame carries the field:
    /// a controller states it for a pair's frame, and for an encode
    /// request's, whose decode side alone reads the number the frame names
    /// its worker by.
    pub target_worker: Option<u32>,
    /// Whether a decode's number counts ([`Self::target_worker`]) more
    /// places than the side may take: the places the decision's scratch
    /// keeps for the count
    /// ([`Scratch::count_among`](crate::engine::Scratch::count_among)),
    /// ascending, each once, with every place of [`Self::places`] among
    /// them. The number then counts the rows at those places that the
    /// side's classes keep, and reaches a row only at a place the side may
    /// take: at any other the pair's decision is shed under
    /// `target-worker`. Nothing else reads them. The side's set, the
    /// classes with an open partner and the pair's default for a pool its
    /// vetoes refuse read the side's own places. `false`: the number
    /// counts those.
    ///
    /// Private to the crate. Its writers are the doors of a pair and of
    /// an encode request whose binding lists labels: the labels cut the
    /// side's places, and the number goes on counting the places the
    /// pair's host lent that meet the request's demand, as it counts them
    /// under any binding. The door writes the places to the scratch it
    /// hands the decision, and says so here. An encode request's pass
    /// then holds them to the decodes it admits.
    ///
    /// The places stand in the scratch and not here. As a list of this
    /// record they made it two words longer, and every pair's decision
    /// paid the copy of each side's record. The word fits where the
    /// record's last field ended.
    pub(crate) counted: bool,
}

impl Constraints<'_> {
    /// Whether a standing veto of this host masks the row at `position`,
    /// beside the row's own stalled bit. A decision under no such veto pays
    /// the first test alone.
    #[inline]
    pub fn masks(&self, position: u32) -> bool {
        !self.stalled.is_empty() && self.stalled.binary_search(&position).is_ok()
    }
}

/// Healthy capacity of one zone, by the zone's position.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct ZoneCapacity {
    pub zone: u16,
    pub healthy: u32,
    pub total: u32,
}

/// The engines of a pool, as its host lists them beside the rows: each
/// engine's rows by position, the ranks of a data-parallel engine together
/// and in their ranks' order, a single-rank worker alone. A stage that
/// names the engine as its unit ([`Picker::unit`](crate::engine::Picker::unit))
/// draws over the list and reads the rows of the engine it takes, so a
/// decision it makes does not grow with the ranks of the engines it passes
/// by. Empty where the host lists none: a pool with no engine of several
/// rows, or rows whose positions are not the list's. In-process only.
///
/// A host that lists a pool's engines hands the pool's own rows with the
/// list, in the order of their ids and under a membership epoch
/// ([`PoolFacts::membership_epoch`]), and numbers the pool
/// ([`Engines::pool`]). A stage that finds a member's row by its id, with
/// no pool read whole ([`Scorer::own`](crate::engine::Scorer::own)), takes the
/// list as that word.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Engines<'a> {
    pool: u32,
    rows: &'a [u32],
    ends: &'a [u32],
}

impl<'a> Engines<'a> {
    /// The list of the pool its host numbers `pool`, over `rows`, the
    /// positions engine after engine, and `ends`, each engine's end in
    /// `rows` in rising order. A list whose last end is not the count of
    /// its rows is no list, and reads as empty.
    pub fn new(pool: u32, rows: &'a [u32], ends: &'a [u32]) -> Self {
        if ends.last().is_some_and(|&end| end as usize == rows.len()) {
            Self { pool, rows, ends }
        } else {
            Self::default()
        }
    }

    /// The host's number for the pool: one pool's while a membership epoch
    /// stands, and no other pool's under that epoch. A stage that keeps
    /// what it learned of a pool keeps it by this number and the epoch.
    pub const fn pool(&self) -> u32 {
        self.pool
    }

    /// How many engines the pool holds.
    pub const fn len(&self) -> usize {
        self.ends.len()
    }

    pub const fn is_empty(&self) -> bool {
        self.ends.is_empty()
    }

    /// The rows of the engine at `engine`, by position; none for a place
    /// past the list.
    #[inline]
    pub fn rows(&self, engine: usize) -> &'a [u32] {
        let from = match engine.checked_sub(1) {
            Some(before) => self.ends.get(before).copied(),
            None => Some(0),
        };
        let to = self.ends.get(engine).copied();
        match (from, to) {
            (Some(from), Some(to)) => self
                .rows
                .get(from as usize..to as usize)
                .unwrap_or_default(),
            _ => &[],
        }
    }
}

/// Pool-wide facts beside the candidates.
///
/// The record gains fields: code outside this crate starts from the default
/// and assigns what it knows, and a pattern of it ends with `..`.
#[derive(Clone, Copy, Debug, Default)]
#[non_exhaustive]
pub struct PoolFacts<'a> {
    /// Pool size before any narrowing.
    pub pool_size: u32,
    pub membership_epoch: u64,
    /// The epoch of the pool's hash ring; `0` without one.
    pub ring_epoch: u64,
    pub regime: OverloadRegime,
    /// The spec generation the decision runs under.
    pub generation: u64,
    /// Healthy capacity per zone; empty for an unzoned fleet.
    pub zones: &'a [ZoneCapacity],
    /// Which of the pool's lists the candidates are, where the host hands
    /// more than one of a pool under one membership epoch: two that differ
    /// by a row, or by a bit the host writes on a row for one asker alone,
    /// carry different values, and a host that hands one leaves `0`. A
    /// stage that keeps state by the pool and reads no row for it, as a
    /// rotation does, keys it by this too. In-process only: a plugin reads
    /// the rows it is handed.
    pub reach: u64,
    /// Whether every row of the pool holds a report. A host says so where
    /// it knows it of the rows it wrote, and a decision reads it once: a
    /// profile decided by rank ([`Scorer::spread`](crate::engine::Scorer::spread))
    /// is asked by rank only where it is on, since the load stage costs a
    /// row without a report from every row that holds one. By rank the
    /// targets are the whole pass's wherever its sums tell the rows in
    /// front apart: rows it rounds to one sum it draws among, and by rank
    /// they are ordered. Off by default: a host that does not say it gets
    /// the whole pass. A report without a rate is a report: among the rows
    /// in front it drains as in the whole pass, at the mean rate of the
    /// rows that pass costs, which the load stage folds over them, and the
    /// decision is the one by rank. A host that says the fact of a pool
    /// that holds a row without a report is answered by what the row
    /// lacks: in front it makes the stage say that it must be asked whole
    /// ([`ScoreFront::Whole`](crate::engine::ScoreFront::Whole)), and the
    /// decision is the whole pass's, which paid for its ranks' reading. Behind
    /// the rows in front it is not costed where they decide alone, and the
    /// decision is the one by rank. Where they cannot, their band being wider
    /// than the ranks leave room for, every row is asked, that row with them,
    /// and the decision is the whole pass's. In-process only.
    pub reported: bool,
    /// The pool's engines, where the host lists them ([`Engines`]): the
    /// candidates are then the rows the list's positions name. Empty by
    /// default, and every decision then reads rows alone.
    pub engines: Engines<'a>,
    /// The pool's own word, where the host keeps one beside the list of
    /// workers the candidates are and lends it to the decision: the word a
    /// pick over that list alone counts its turns in
    /// ([`PoolWord::word`](crate::engine::PoolWord::word)). A picker that
    /// takes turns counts a draw's turn in it too, and looks no rotation up
    /// by the pool's name. That pick and that draw over one list then turn
    /// one rotation, and two lists turn two, whatever else they share. `None`:
    /// such a picker finds its rotation by the pool's name, with
    /// [`Self::reach`] in it. In-process only.
    pub word: Option<&'a AtomicU64>,
}

#[cfg(test)]
#[path = "../../tests/unit/engine/view/tests.rs"]
mod tests;
