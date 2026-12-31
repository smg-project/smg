//! The bounded view: the per-decision, handle-free picture of one request and
//! its candidates (design 5.3, 5.4). Built once per decision by the host into a
//! reused buffer; every row is `Copy`, and nothing here reaches back into the
//! host. The names are the wire's: a candidate on the wire is this row with
//! its affinity facts and without its position and sample instant, a request
//! this request without its host clock and its affinity column, and positions
//! into the spec's declared lists (zones, engine kinds, labels, headers) are
//! the same positions here.

use std::sync::atomic::AtomicU64;

use rustc_hash::FxHashMap;
#[cfg(feature = "in-process")]
use smg_worker::load::state::DecodeSlot;

use super::demands::DemandFacts;
use crate::{load::signals, policies::consistent_hashing::LentRing};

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
    /// The demands on this role. A prefill runs the input, leaving the
    /// completion budget and constraint to the decode, and alone is held to
    /// the prefill's vision.
    #[must_use]
    pub const fn held_by(self, role: Role) -> Self {
        match role {
            Role::Prefill => Self {
                output_window: 0,
                decoding: 0,
                vision: self.vision || self.prefill_vision,
                prefill_vision: false,
                ..self
            },
            Role::Single | Role::Decode | Role::Encode => Self {
                prefill_vision: false,
                ..self
            },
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

    /// Whether this phase reads the KV-event index for `match.uncached_tokens`.
    pub(crate) const fn takes_estimate(self) -> bool {
        matches!(self, Self::Single | Self::Prefill)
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
    /// A polled load answer: an engine's native load route, gRPC or ZMQ
    /// `GetLoads`, or a host's `LoadSource` (and for a streaming worker, the
    /// fallback poll when its stream goes quiet).
    Poll,
}

/// The signal source of a worker load report.
#[cfg(any(feature = "in-process", feature = "worker-host"))]
impl From<smg_worker::worker::LoadReportSource> for SignalSource {
    fn from(source: smg_worker::worker::LoadReportSource) -> Self {
        use smg_worker::worker::LoadReportSource;
        match source {
            LoadReportSource::None => Self::None,
            LoadReportSource::Events => Self::Events,
            LoadReportSource::Scrape => Self::Scrape,
            LoadReportSource::Poll => Self::Poll,
        }
    }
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
/// that would round to none is held as one. A worker's registration and
/// the gateway's overload threshold as a load limit take it.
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
    /// Whether these queue values cover every serving rank (host-only).
    pub(crate) queue_complete: bool,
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
    /// How long after the row's sample an estimate of its only rank's queue was observed, in
    /// milliseconds, if it holds waiting tokens and no count of requests; `0` for any other report
    /// (host-only).
    pub(crate) lone_estimate_lead_ms: u8,
}

impl LoadRow {
    /// Backend queue work only where the report covers the worker, not where a partial
    /// report merely happened to contain an idle rank.
    pub(crate) fn complete_queue_tokens(&self) -> Option<u32> {
        self.queue_complete.then_some(self.waiting_uncached_tokens)
    }

    pub(crate) fn queue_idle(&self) -> bool {
        self.queue_complete
            && self.running == 0
            && self.queued == 0
            && self.waiting_uncached_tokens == 0
    }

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
    /// Whether the predicted match is of every block that the engine's record keys of a longer
    /// prompt, so where it ends is unknown. A tree measures where its match ends: `false`.
    pub(crate) cut: bool,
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
    /// Whether the same draw contained a verified idle peer before named rows joined.
    pub(crate) drawn_idle_peer: bool,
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
    /// As [`AffinityFacts::cut`], for every holder with a prediction: one read of the record names them.
    pub(crate) cut: bool,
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
        AffinityFacts {
            cut: self.cut & (holder.predicted_blocks > 0),
            ..holder.facts()
        }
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
    /// (`Decision::again_under`): the
    /// profile's filters refused each holder. Every other road answers a
    /// pick of no target before it reads a row
    /// (`Decision::again`). The host names past
    /// the holders refused and asks once more (`Self::asked_again`).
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
/// what every decision reads. Its fields take 123 bytes, and the row is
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
    /// Position in the worker snapshot borrowed by this decision.
    pub(crate) decode_slot: Option<std::num::NonZeroU32>,
    /// Publication number of `load` in the worker snapshot; zero for none.
    pub(crate) load_publication: u64,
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
    /// Retained report window or registration fallback (`max_num_seqs`); zero for none.
    pub(crate) running_window: u32,
}

impl Candidate {
    /// A reporting decode worker needs a verified KV measurement.
    pub(crate) fn decode_comparable(&self) -> bool {
        self.role != Role::Decode || self.decode_slot.is_some()
    }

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

/// The mean of the in-flight counts of `rows` of `candidates`; zero over no
/// row.
#[inline(always)]
pub(crate) fn mean_in_flight(
    facts: &RequestFacts<'_>,
    candidates: &[Candidate],
    rows: &[u32],
) -> f32 {
    if rows.is_empty() {
        return 0.0;
    }
    let sum: u64 = rows
        .iter()
        .map(|&i| u64::from(facts.in_flight(&candidates[i as usize])))
        .sum();
    sum as f32 / rows.len() as f32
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

/// The worker page type fixes the stride at the borrow site.
pub(crate) const DECODE_PAGE: usize = 256;

/// Worker-owned pages borrowed once for the decision. The slot on each
/// candidate is already joined to its report, including after narrowing.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DecodeKv<'a> {
    #[cfg(feature = "in-process")]
    pub pages: &'a [std::sync::Arc<[DecodeSlot; DECODE_PAGE]>],
    #[cfg(not(feature = "in-process"))]
    pub pages: &'a [std::sync::Arc<[u32; DECODE_PAGE]>],
    pub covered: bool,
    pub mean_active_tokens: u32,
    /// Non-zero when `mean_active_tokens` matches the exact decode pool of this many rows.
    /// Comparisons whose row count equals `pool_rows` use `mean_active_tokens` directly without
    /// folding slot denominators.
    #[cfg(feature = "in-process")]
    pub pool_rows: u32,
}

impl DecodeKv<'_> {
    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(crate) fn slot(&self, slot: std::num::NonZeroU32) -> Option<DecodeSlot> {
        let i = (slot.get() - 1) as usize;
        Some(self.pages.get(i / DECODE_PAGE)?[i % DECODE_PAGE])
    }

    #[inline(always)]
    pub(crate) fn slot_tokens(&self, slot: std::num::NonZeroU32) -> Option<u32> {
        #[cfg(feature = "in-process")]
        {
            self.slot(slot).map(DecodeSlot::active_tokens)
        }
        #[cfg(not(feature = "in-process"))]
        {
            let i = (slot.get() - 1) as usize;
            Some(self.pages.get(i / DECODE_PAGE)?[i % DECODE_PAGE])
        }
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
    ///
    /// Under a document that states a priority or reads one, a request
    /// that its host makes states its band whole here: the engine reads no
    /// header and no tenant's own priority for it, and cuts the band to its
    /// tenant's cap. A request that the engine makes of a placing call
    /// bears the band that the request asks, cut the same way.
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
    /// The tokens of the prompt that a worker of the request's
    /// list holds by the model's index of cache events, the deepest such
    /// prefix and as deep as the request's block hashes read, in whole
    /// blocks of the call that counted it. What the request's estimated uncached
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
    /// prompt. A count of tokens, so that a later call of the request
    /// states it whatever block size that call hashes by. No frame carries it.
    pub(crate) held_tokens: u32,
    /// Worker-owned measurements for the decode side of a PD placement.
    pub(crate) decode_kv: Option<&'a DecodeKv<'a>>,
    /// Whether the decision's load snapshot may hold a [`LoadRow::lone_estimate_lead_ms`]. A draw of
    /// two rows leaves it unsaid.
    pub(crate) estimates: bool,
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
    /// events ([`Self::held_tokens`], as the call that first stated
    /// them counted). An
    /// estimate, taken ahead of the answer and once a call. The whole
    /// prompt where no estimate was taken and where the index names no
    /// worker of the list for the prompt. A binding's match is its one
    /// reader (`match.uncached_tokens`).
    #[inline]
    pub(crate) fn uncached_tokens(&self) -> u32 {
        self.prompt_size().saturating_sub(self.held_tokens)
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
    /// keeps for the count (`Scratch::count_among`),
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
    /// Row positions and engine indices excluded independently of optional filters.
    /// In-crate callers carrying `Some(_)` enter through `Engine::decide_hard`, not `decide`.
    pub(crate) hard_excluded: Option<&'a HardExclusions<'a>>,
}

#[inline]
const fn mix_u64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Order-independent digest of worker identities (`(WorkerId, dp_rank)`), composable in O(1)
/// across disjoint worker sets.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct MaskDigest {
    pub(crate) count: u32,
    pub(crate) xor: u64,
    pub(crate) sum: u64,
}

impl MaskDigest {
    pub(crate) const EMPTY: Self = Self {
        count: 0,
        xor: 0,
        sum: 0,
    };

    /// Mixes full 64-bit `WorkerId` and 16-bit `dp_rank` asymmetrically so distinct `(id, rank)`
    /// pairs cannot cancel across XOR or bit-shift overlaps.
    #[inline]
    pub(crate) fn member_key(id: WorkerId, dp_rank: u16) -> u64 {
        let h = mix_u64(id.0);
        let r = mix_u64(u64::from(dp_rank).wrapping_add(0x517C_C1B7_2722_0A95));
        mix_u64(h.rotate_left(29).wrapping_add(r ^ 0x9E37_79B9_7F4A_7C15))
    }

    #[inline]
    pub(crate) fn row_key(row: &Candidate) -> u64 {
        Self::member_key(row.id, row.dp_rank)
    }

    #[inline]
    pub(crate) fn add_key(&mut self, key: u64) {
        let mixed = mix_u64(key);
        self.count = self.count.wrapping_add(1);
        self.xor ^= mixed;
        self.sum = self.sum.wrapping_add(mixed);
    }

    #[inline]
    pub(crate) fn add_row(&mut self, row: &Candidate) {
        self.add_key(Self::row_key(row));
    }

    #[inline]
    pub(crate) fn add_digest(&mut self, other: Self) {
        self.count = self.count.wrapping_add(other.count);
        self.xor ^= other.xor;
        self.sum = self.sum.wrapping_add(other.sum);
    }

    #[cfg(feature = "controller")]
    #[inline]
    pub(crate) fn combined(mut self, other: Self) -> Self {
        self.add_digest(other);
        self
    }

    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn sub_key(&mut self, key: u64) {
        let mixed = mix_u64(key);
        self.count = self.count.wrapping_sub(1);
        self.xor ^= mixed;
        self.sum = self.sum.wrapping_sub(mixed);
    }

    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn sub_row(&mut self, row: &Candidate) {
        self.sub_key(Self::row_key(row));
    }

    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn sub_digest(&mut self, other: Self) {
        self.count = self.count.wrapping_sub(other.count);
        self.xor ^= other.xor;
        self.sum = self.sum.wrapping_sub(other.sum);
    }

    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) const fn is_empty(self) -> bool {
        self.count == 0
    }

    #[inline]
    fn fold_ordered(acc: u64, member_key: u64) -> u64 {
        mix_u64(acc.rotate_left(17) ^ member_key)
    }

    pub(crate) fn ordered_all(candidates: &[Candidate]) -> u64 {
        #[cfg(test)]
        use crate::policies::round_robin::SET_KEY_READS;

        let mut acc = 0x6F72_6465_7261_6C6C;
        for row in candidates {
            #[cfg(test)]
            SET_KEY_READS.with(|reads| reads.set(reads.get().saturating_add(1)));
            acc = Self::fold_ordered(acc, Self::row_key(row));
        }
        Self::fold_ordered(acc, candidates.len() as u64)
    }

    pub(crate) fn ordered_places(candidates: &[Candidate], valid_places: &[u32]) -> u64 {
        #[cfg(test)]
        use crate::policies::round_robin::SET_KEY_READS;

        let mut acc = 0x6F72_6465_7270_6C63;
        let mut count = 0u64;
        for &place in valid_places {
            if let Some(row) = candidates.get(place as usize) {
                #[cfg(test)]
                SET_KEY_READS.with(|reads| reads.set(reads.get().saturating_add(1)));
                acc = Self::fold_ordered(acc, Self::row_key(row));
                count += 1;
            }
        }
        Self::fold_ordered(acc, count)
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn snapshot_ordered_all(candidates: &[Candidate]) -> u64 {
        let mut acc = 0x6F72_6465_7261_6C6C;
        for row in candidates {
            acc = Self::fold_ordered(acc, Self::row_key(row));
        }
        Self::fold_ordered(acc, candidates.len() as u64)
    }

    pub(crate) fn from_all(candidates: &[Candidate]) -> Self {
        #[cfg(test)]
        use crate::policies::round_robin::SET_KEY_READS;

        let mut digest = Self::EMPTY;
        for row in candidates {
            #[cfg(test)]
            SET_KEY_READS.with(|reads| reads.set(reads.get().saturating_add(1)));
            digest.add_row(row);
        }
        digest
    }

    pub(crate) fn from_places(candidates: &[Candidate], valid_places: &[u32]) -> Self {
        #[cfg(test)]
        use crate::policies::round_robin::SET_KEY_READS;

        let mut digest = Self::EMPTY;
        for &place in valid_places {
            if let Some(row) = candidates.get(place as usize) {
                #[cfg(test)]
                SET_KEY_READS.with(|reads| reads.set(reads.get().saturating_add(1)));
                digest.add_row(row);
            }
        }
        digest
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn snapshot_all(candidates: &[Candidate]) -> Self {
        let mut digest = Self::EMPTY;
        for row in candidates {
            digest.add_row(row);
        }
        digest
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn snapshot_places(candidates: &[Candidate], places: &[u32]) -> Self {
        let mut digest = Self::EMPTY;
        for &place in places {
            if let Some(row) = candidates.get(place as usize) {
                digest.add_row(row);
            }
        }
        digest
    }

    pub(crate) fn from_admitted(
        candidates: &[Candidate],
        slice: &[u32],
        hard: HardExclusions<'_>,
    ) -> Self {
        let mut digest = Self::EMPTY;
        for &place in slice {
            if let Some(row) = candidates.get(place as usize) {
                super::framework::count_hard_candidate_read();
                if hard.admits(row.position, row.engine) {
                    digest.add_row(row);
                }
            }
        }
        digest
    }

    #[cfg(all(debug_assertions, feature = "controller"))]
    pub(crate) fn from_admitted_unchecked(
        candidates: &[Candidate],
        slice: &[u32],
        hard: HardExclusions<'_>,
    ) -> Self {
        let mut digest = Self::EMPTY;
        for &place in slice {
            if let Some(row) = candidates
                .get(place as usize)
                .filter(|row| hard.admits(row.position, row.engine))
            {
                digest.add_row(row);
            }
        }
        digest
    }

    pub(crate) fn from_admitted_places(
        candidates: &[Candidate],
        valid_places: &[u32],
        slice: &[u32],
        hard: HardExclusions<'_>,
    ) -> Self {
        let mut digest = Self::EMPTY;
        for &place in slice {
            if valid_places.binary_search(&place).is_err() {
                continue;
            }
            if let Some(row) = candidates.get(place as usize) {
                super::framework::count_hard_candidate_read();
                if hard.admits(row.position, row.engine) {
                    digest.add_row(row);
                }
            }
        }
        digest
    }

    #[cfg(all(debug_assertions, feature = "controller"))]
    pub(crate) fn from_admitted_places_unchecked(
        candidates: &[Candidate],
        valid_places: &[u32],
        slice: &[u32],
        hard: HardExclusions<'_>,
    ) -> Self {
        let mut digest = Self::EMPTY;
        for &place in slice {
            if valid_places.binary_search(&place).is_err() {
                continue;
            }
            if let Some(row) = candidates
                .get(place as usize)
                .filter(|row| hard.admits(row.position, row.engine))
            {
                digest.add_row(row);
            }
        }
        digest
    }

    pub(crate) fn from_hard_excluded(
        candidates: &[Candidate],
        projected: Option<&[u32]>,
        engines: &Engines<'_>,
        hard: HardExclusions<'_>,
    ) -> Self {
        if hard.places.is_empty() && hard.engines.is_empty() {
            return Self::EMPTY;
        }
        let len = candidates.len();
        let single_rank = engines.is_empty();
        let mut digest = Self::EMPTY;
        let in_domain = |place: u32| -> bool {
            match projected {
                Some(places) => places.binary_search(&place).is_ok(),
                None => (place as usize) < len,
            }
        };
        #[cfg(feature = "in-process")]
        let bound_engines = hard.engine_slots.filter(|slots| slots.matches(projected));
        let mut prev_e = None;
        for &engine in hard.engines {
            if prev_e == Some(engine) {
                continue;
            }
            prev_e = Some(engine);
            if single_rank {
                if in_domain(engine) {
                    if let Some(row) = candidates.get(engine as usize) {
                        super::framework::count_hard_candidate_read();
                        digest.add_row(row);
                    }
                }
            } else {
                #[cfg(feature = "in-process")]
                if let Some(slots) = bound_engines {
                    digest.add_digest(slots.index.digest_of(engine));
                    continue;
                }
                for &row_pos in engines.rows(engine as usize) {
                    if in_domain(row_pos) {
                        if let Some(row) = candidates.get(row_pos as usize) {
                            super::framework::count_hard_candidate_read();
                            digest.add_row(row);
                        }
                    }
                }
            }
        }
        let mut prev_p = None;
        for &place in hard.places {
            if prev_p == Some(place) || !in_domain(place) {
                continue;
            }
            prev_p = Some(place);
            let Some(row) = candidates.get(place as usize) else {
                continue;
            };
            super::framework::count_hard_candidate_read();
            let by_engine = if hard.engines.is_empty() {
                false
            } else if single_rank {
                contains_sorted_u32(hard.engines, place)
            } else {
                contains_sorted_u32(hard.engines, row.engine)
            };
            if !by_engine {
                digest.add_row(row);
            }
        }
        digest
    }
}

/// Worker-identity [`MaskDigest`] bound to either the whole pool or one borrowed `places` projection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct KeyedDigest {
    projected: bool,
    ptr: usize,
    len: usize,
    digest: MaskDigest,
}

impl KeyedDigest {
    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) const fn whole(digest: MaskDigest) -> Self {
        Self {
            projected: false,
            ptr: 0,
            len: 0,
            digest,
        }
    }

    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn for_places(places: &[u32], digest: MaskDigest) -> Self {
        Self {
            projected: true,
            ptr: places.as_ptr().addr(),
            len: places.len(),
            digest,
        }
    }

    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn of(places: Option<&[u32]>, digest: MaskDigest) -> Self {
        match places {
            Some(slice) => Self::for_places(slice, digest),
            None => Self::whole(digest),
        }
    }

    #[inline]
    pub(crate) fn for_projection(self, projected: Option<&[u32]>) -> Option<MaskDigest> {
        match (self.projected, projected) {
            (false, None) => Some(self.digest),
            (true, Some(slice)) if self.ptr == slice.as_ptr().addr() && self.len == slice.len() => {
                Some(self.digest)
            }
            _ => None,
        }
    }
}

#[cfg(all(test, feature = "in-process"))]
thread_local! {
    pub(crate) static PROJECTED_ENGINES_BUILDS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// Per-engine worker-name digest and ascending pool-position slice for one snapshot-published
/// partition, composable in O(1) across disjoint slices without rebuilding on the decision path.
#[cfg(feature = "in-process")]
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct ProjectedEngines {
    by_engine: FxHashMap<u32, (MaskDigest, u32, u32)>,
    places: Box<[u32]>,
}

#[cfg(feature = "in-process")]
impl ProjectedEngines {
    pub(crate) fn build(
        places: &[u32],
        place_engines: &[u32],
        name_at: impl Fn(u32) -> u64,
    ) -> Self {
        #[cfg(test)]
        PROJECTED_ENGINES_BUILDS.with(|n| n.set(n.get().saturating_add(1)));
        if places.is_empty() || place_engines.is_empty() {
            return Self::default();
        }
        let mut counts: FxHashMap<u32, (MaskDigest, u32)> = FxHashMap::default();
        for &place in places {
            let Some(&engine) = place_engines.get(place as usize) else {
                continue;
            };
            let entry = counts.entry(engine).or_insert((MaskDigest::EMPTY, 0));
            entry.0.add_key(name_at(place));
            entry.1 += 1;
        }
        let mut by_engine: FxHashMap<u32, (MaskDigest, u32, u32)> =
            FxHashMap::with_capacity_and_hasher(counts.len(), Default::default());
        let mut next: FxHashMap<u32, u32> =
            FxHashMap::with_capacity_and_hasher(counts.len(), Default::default());
        let mut offset = 0u32;
        for (engine, (digest, count)) in counts {
            let end = offset + count;
            by_engine.insert(engine, (digest, offset, end));
            next.insert(engine, offset);
            offset = end;
        }
        let mut out_places = vec![0u32; offset as usize];
        for &place in places {
            let Some(&engine) = place_engines.get(place as usize) else {
                continue;
            };
            if let Some(cursor) = next.get_mut(&engine) {
                if let Some(out) = out_places.get_mut(*cursor as usize) {
                    *out = place;
                }
                *cursor += 1;
            }
        }
        Self {
            by_engine,
            places: out_places.into(),
        }
    }

    #[inline]
    pub(crate) fn digest_of(&self, engine: u32) -> MaskDigest {
        self.by_engine
            .get(&engine)
            .map_or(MaskDigest::EMPTY, |&(digest, _, _)| digest)
    }

    #[inline]
    pub(crate) fn places_of(&self, engine: u32) -> &[u32] {
        let Some(&(_, start, end)) = self.by_engine.get(&engine) else {
            return &[];
        };
        self.places.get(start as usize..end as usize).unwrap_or(&[])
    }

    #[inline]
    pub(crate) fn count_places_le(&self, engine: u32, max_place: u32) -> usize {
        self.places_of(engine).partition_point(|&p| p <= max_place)
    }
}

#[cfg(feature = "in-process")]
#[inline]
fn contiguous_run_len_from(sorted: &[u32], slot: u32) -> usize {
    let Ok(idx) = sorted.binary_search(&slot) else {
        return 0;
    };
    let tail = &sorted[idx..];
    let (mut lo, mut hi) = (0usize, tail.len());
    while lo + 1 < hi {
        let mid = lo + (hi - lo) / 2;
        if tail[mid] - slot == mid as u32 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo + 1
}

/// Composable view over snapshot-published per-engine digests and ascending pool positions.
#[cfg(feature = "in-process")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EngineIndex<'a> {
    Whole {
        places: &'a [u32],
        ends: &'a [u32],
        digests: &'a [MaskDigest],
    },
    Single(&'a ProjectedEngines),
    #[cfg(feature = "controller")]
    Union2(&'a ProjectedEngines, &'a ProjectedEngines),
    KindMask {
        engines: &'a [ProjectedEngines],
        meet: u64,
    },
}

#[cfg(feature = "in-process")]
impl EngineIndex<'_> {
    #[inline]
    pub(crate) fn digest_of(self, engine: u32) -> MaskDigest {
        match self {
            Self::Whole { digests, .. } => digests
                .get(engine as usize)
                .copied()
                .unwrap_or(MaskDigest::EMPTY),
            Self::Single(pe) => pe.digest_of(engine),
            #[cfg(feature = "controller")]
            Self::Union2(a, b) => a.digest_of(engine).combined(b.digest_of(engine)),
            Self::KindMask { engines, mut meet } => {
                let mut total = MaskDigest::EMPTY;
                while meet != 0 {
                    let kind = meet.trailing_zeros() as usize;
                    meet &= meet - 1;
                    if let Some(pe) = engines.get(kind) {
                        total.add_digest(pe.digest_of(engine));
                    }
                }
                total
            }
        }
    }

    #[inline]
    pub(crate) fn count_places_le(self, engine: u32, max_place: u32) -> usize {
        match self {
            Self::Whole { places, ends, .. } => {
                let idx = engine as usize;
                let start = idx
                    .checked_sub(1)
                    .and_then(|before| ends.get(before).copied())
                    .unwrap_or(0) as usize;
                let Some(&end) = ends.get(idx) else {
                    return 0;
                };
                places
                    .get(start..end as usize)
                    .map_or(0, |slice| slice.partition_point(|&p| p <= max_place))
            }
            Self::Single(pe) => pe.count_places_le(engine, max_place),
            #[cfg(feature = "controller")]
            Self::Union2(a, b) => {
                a.count_places_le(engine, max_place) + b.count_places_le(engine, max_place)
            }
            Self::KindMask { engines, mut meet } => {
                let mut count = 0usize;
                while meet != 0 {
                    let kind = meet.trailing_zeros() as usize;
                    meet &= meet - 1;
                    if let Some(pe) = engines.get(kind) {
                        count += pe.count_places_le(engine, max_place);
                    }
                }
                count
            }
        }
    }

    #[inline]
    fn contiguous_run_in_projection(self, slice: &[u32], engine: u32, slot: usize) -> usize {
        let Some(&start_place) = slice.get(slot) else {
            return 0;
        };
        let max_len = slice.len() - slot;
        if max_len <= 1 {
            return max_len;
        }
        let base = self.count_places_le(engine, start_place);
        let all_engine = |len: usize| -> bool {
            let end_place = slice[slot + len - 1];
            self.count_places_le(engine, end_place) - base + 1 == len
        };
        if !all_engine(2) {
            return 1;
        }
        let mut lo = 2usize;
        let mut hi = 4usize;
        while hi < max_len && all_engine(hi) {
            lo = hi;
            hi = hi.saturating_mul(2);
        }
        let mut hi = hi.min(max_len);
        if all_engine(hi) {
            return hi;
        }
        while lo + 1 < hi {
            let mid = lo + (hi - lo) / 2;
            if all_engine(mid) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        lo
    }
}

/// Published engine lookup bound to either the whole pool or one exact borrowed `places` slice.
#[cfg(feature = "in-process")]
#[derive(Clone, Copy, Debug)]
pub(crate) struct BoundEngines<'a> {
    projected: Option<(usize, usize)>,
    index: EngineIndex<'a>,
}

#[cfg(feature = "in-process")]
impl<'a> BoundEngines<'a> {
    #[inline]
    pub(crate) fn new(places: Option<&[u32]>, index: EngineIndex<'a>) -> Self {
        Self {
            projected: places.map(|p| (p.as_ptr().addr(), p.len())),
            index,
        }
    }

    #[inline]
    pub(crate) fn matches(self, places: Option<&[u32]>) -> bool {
        places.map(|p| (p.as_ptr().addr(), p.len())) == self.projected
    }

    #[inline]
    pub(crate) fn contiguous_run_from(
        self,
        projected: Option<&[u32]>,
        engine: u32,
        slot: u32,
    ) -> usize {
        if projected.map(|p| (p.as_ptr().addr(), p.len())) != self.projected {
            return 0;
        }
        match (self.index, projected) {
            (EngineIndex::Whole { places, ends, .. }, None) => {
                let idx = engine as usize;
                let start = idx
                    .checked_sub(1)
                    .and_then(|before| ends.get(before).copied())
                    .unwrap_or(0) as usize;
                let Some(&end) = ends.get(idx) else {
                    return 0;
                };
                contiguous_run_len_from(places.get(start..end as usize).unwrap_or(&[]), slot)
            }
            (index, Some(slice)) => {
                index.contiguous_run_in_projection(slice, engine, slot as usize)
            }
            _ => 0,
        }
    }
}

/// Ascending, deduplicated row positions and published engine indices excluded before filtering.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct HardExclusions<'a> {
    pub(crate) places: &'a [u32],
    pub(crate) engines: &'a [u32],
    pub(crate) list_digest: Option<KeyedDigest>,
    #[cfg(feature = "in-process")]
    pub(crate) engine_slots: Option<BoundEngines<'a>>,
    pub(crate) excluded_digest: Option<KeyedDigest>,
    pub(crate) stalled_digest: Option<KeyedDigest>,
    pub(crate) written_stalled: bool,
}

#[inline]
pub(crate) fn contains_sorted_u32(slice: &[u32], value: u32) -> bool {
    if slice.len() <= 8 {
        slice.contains(&value)
    } else {
        slice.binary_search(&value).is_ok()
    }
}

impl HardExclusions<'_> {
    #[inline]
    pub(crate) fn admits(self, at: u32, engine: u32) -> bool {
        (self.places.is_empty() || !contains_sorted_u32(self.places, at))
            && (self.engines.is_empty() || !contains_sorted_u32(self.engines, engine))
    }

    #[inline]
    #[cfg_attr(
        not(feature = "in-process"),
        expect(
            clippy::unused_self,
            reason = "engine_slots is populated only under in-process"
        )
    )]
    pub(crate) fn contiguous_engine_run_from(
        self,
        projected: Option<&[u32]>,
        engine: u32,
        slot: u32,
    ) -> usize {
        #[cfg(feature = "in-process")]
        {
            self.engine_slots
                .map_or(0, |s| s.contiguous_run_from(projected, engine, slot))
        }
        #[cfg(not(feature = "in-process"))]
        {
            let _ = (projected, engine, slot);
            0
        }
    }
}

impl Constraints<'_> {
    /// Whether this request carries filter-independent place or engine exclusions.
    #[inline(always)]
    pub(crate) const fn has_hard_exclusions(&self) -> bool {
        self.hard_excluded.is_some()
    }

    /// Whether the candidate domain is restricted by stated places or hard exclusions.
    #[inline(always)]
    pub(crate) const fn is_restricted(&self) -> bool {
        self.places.is_some() || self.hard_excluded.is_some()
    }

    /// Whether `at` (with published `engine` index) passes [`Self::hard_excluded`].
    #[inline(always)]
    pub(crate) fn admits_place(&self, at: u32, engine: u32) -> bool {
        self.hard_excluded
            .is_none_or(|excluded| excluded.admits(at, engine))
    }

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
    /// Id-to-row index borrowed from the list's prebuilt map. When present with
    /// length equal to the candidates slice handed beside it, `map[&id] == i`
    /// iff `candidates[i].id == id`; `None` when duplicate ids exist.
    pub(crate) places: Option<&'a FxHashMap<WorkerId, u32>>,
    /// Order-sensitive worker-member identity (`MaskDigest::ordered_all`) of the full candidate list.
    pub(crate) order_key: Option<u64>,
}

#[cfg(test)]
#[path = "../../tests/unit/engine/view/tests.rs"]
mod tests;
