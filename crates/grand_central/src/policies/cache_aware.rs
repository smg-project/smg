//! The `cache_aware` policy's composition and its affinity stages:
//! - `prefix-affinity`: the holders of the request's prefix first, with the match threshold and
//!   the spill gate;
//! - `warmup-slice`: a slice of the misses, and some diverted hits, for a worker with a thin or
//!   young cache;
//! - `kv-pressure`: orders nothing; it configures the fleet gate under which affinity yields to
//!   load.
//!
//! The three read one [`Gates`], so a profile's KV-pressure and block-size parameters configure
//! all of them; the slice holds a warming worker to the fewest requests in flight among the kept
//! rows. What they read of a candidate beyond its row (blocks held, age in the pool, index size)
//! is the affinity column ([`RequestFacts::affinity`]) or the rows the host names in its place
//! ([`AffinityRows`]), never the row. A stateful part (the slice's period, the diversion's
//! window per worker) keeps its state behind the lifecycle alone, and no stage allocates per
//! decision.
//!
//! The affinity score is a rank, not a share: holders of the deepest match under the spill gate
//! first, other rows under the gate next, the rest last, so the load scorer orders within each
//! group. A share-weighted sum cannot hold a deeper holder ahead of a lighter one, which the
//! preset requires. "The classic policy" below is the gateway's own `cache_aware` policy
//! (`model_gateway/src/policies/cache_aware.rs`).

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use parking_lot::Mutex;
use rustc_hash::FxHashMap;

use crate::{
    document::spec::{
        AffinitySource, BestParams, KvPressureParams, Needs, PickStage, PrefixAffinityParams,
        ProfileSpec, ScoreStage, WarmupSliceParams,
    },
    engine::{
        affinity_feed::{Feed, Walk},
        decision::{Overlap, MAX_TARGETS},
        framework::{ScoreFront, ScoreSpread, Scorer, TieBand},
        prefix_pass::{keep_prefix_pass, take_prefix_pass, withdraw_prefix_pass, PrefixStageId},
        view::{
            blocks_within, mean_in_flight, units_within, AffinityFacts, AffinityRows, Candidate,
            HashKind, LoadRow, Phase, RequestFacts, TreeMatch, WorkerId, TEXT_BYTES_PER_TOKEN,
        },
        warm_up::WarmUpRule,
    },
    policies::standard_filters,
    stages::{
        lifecycle::Lifecycle,
        pickers::tempered_key,
        scorers::{ReadsLoad, DEFAULT_MEAN_PREFILL_TOKENS},
    },
    tracking::lease::Membership,
    Draw,
};

/// How the `cache_aware` policy is composed: its filters, its scorers and its
/// picker.
pub(crate) fn profile() -> ProfileSpec {
    // The weights are ranks: each stage scores 0, 0.5 or 1, so a stage outweighs everything
    // after it. The slice and the diversion over everything when due, the holder tiers over
    // the load, the fleet gate configuring both.
    ProfileSpec {
        filter: standard_filters(),
        score: vec![
            ScoreStage::WarmupSlice(WarmupSliceParams {
                weight: 8.0,
                ..WarmupSliceParams::default()
            })
            .into(),
            ScoreStage::PrefixAffinity(PrefixAffinityParams {
                weight: 4.0,
                ..PrefixAffinityParams::default()
            })
            .into(),
            "kv-pressure".into(),
            "least-load".into(),
        ],
        // A large pool is decided by a draw of sixteen rows and the
        // rows the host names: its holders and its warming rows.
        pick: PickStage::Best(BestParams { sample: 16 }).into(),
        sent_ttl_ms: None,
        sent_report_delay_ms: None,
    }
}

/// The floor of the spill gate's swing-sized absolute margin: a handful of
/// requests above the mean on an otherwise idle pool is not pressure.
const MIN_ABSOLUTE_MARGIN: f32 = 4.0;

/// A match of at most this many blocks and under half the request is a miss for the slice: a
/// chat template's head every holder shares, cheaper to recompute than a warming worker idle.
const WARMUP_MISS_BLOCKS: u32 = 4;

/// A hit whose deepest match is at most this share of the request is shallow: diverting it to a
/// thin worker recomputes little, so these go first.
const DIVERT_SHALLOW_SHARE: f32 = 0.5;

/// A thin worker with requests in flight takes no second diverted hit
/// sooner than this after its last one.
const DIVERT_WINDOW_MICROS: u64 = 2_000_000;

/// Tokens per block when the document names none: the block size of record
/// of the common engines.
const DEFAULT_BLOCK_SIZE: u32 = 16;

/// The matched share under which a request is balanced instead of pinned, when the document
/// names no threshold; also the slice's default share at or under which a hit is a miss.
pub(crate) const DEFAULT_THRESHOLD: f32 = 0.3;

/// How long after admission a worker counts as warming, in seconds, when
/// the document names no time.
pub(crate) const DEFAULT_WARMUP_SECS: u64 = 60;

/// The share of misses offered to warming workers when the document names
/// none.
pub(crate) const DEFAULT_WARMUP_SHARE: f32 = 0.25;

/// The index growth after which a worker is warm, in blocks, when the
/// document names none.
pub(crate) const DEFAULT_WARMUP_BLOCKS: u64 = 1024;

/// The share of the fleet's median index under which a worker is thin, when
/// the document names none.
pub(crate) const DEFAULT_WARMUP_THIN_RATIO: f32 = 0.5;

/// One hit in this many is diverted to a thin worker when the document
/// names no count.
pub(crate) const DEFAULT_WARMUP_DIVERT_EVERY: u64 = 8;

/// The gates the affinity stages of one profile share: the spill gate of
/// `prefix-affinity`, the fleet KV gate of `kv-pressure`, and the block size
/// a held prefix is priced by.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct Gates {
    /// A holder spills when loaded past this multiple of the mean in flight (the kept rows', or
    /// the drawn rows' behind a draw) AND past the absolute margin above that mean.
    pub rel: f32,
    /// The absolute margin's configured part, in requests: the margin is the smaller of this and
    /// the largest of the count's natural swing at the mean, the held prefix's price, and four.
    pub abs: u32,
    /// Tokens per request a held prefix is priced at in the margin; `0`
    /// leaves the margin to the swing.
    pub prefix_margin_tokens: u32,
    /// The usage spread (hottest minus coldest, as a ratio) past which
    /// affinity yields to load; `1.0` and above is off.
    pub kv_spread: f32,
    /// The usage the hottest candidate crosses for affinity to yield to
    /// load; `1.0` and above is off.
    pub kv_ceiling: f32,
    /// Tokens per block.
    pub block_size: u32,
}

impl Default for Gates {
    fn default() -> Self {
        Self {
            rel: 1.5,
            abs: 64,
            prefix_margin_tokens: 0,
            kv_spread: 1.0,
            kv_ceiling: 1.0,
            block_size: DEFAULT_BLOCK_SIZE,
        }
    }
}

impl Gates {
    /// The gates of a profile from the parameters its affinity stages wrote
    /// and the view's block size.
    pub fn of(
        affinity: Option<&PrefixAffinityParams>,
        kv: Option<&KvPressureParams>,
        block_size: Option<u32>,
    ) -> Self {
        let defaults = Self::default();
        let spill = affinity.and_then(|p| p.spill.as_ref());
        Self {
            rel: spill.and_then(|s| s.rel).unwrap_or(defaults.rel),
            abs: spill.and_then(|s| s.abs).unwrap_or(defaults.abs),
            prefix_margin_tokens: spill
                .and_then(|s| s.prefix_margin_tokens)
                .unwrap_or(defaults.prefix_margin_tokens),
            kv_spread: kv.and_then(|k| k.spread).unwrap_or(defaults.kv_spread),
            kv_ceiling: kv.and_then(|k| k.ceiling).unwrap_or(defaults.kv_ceiling),
            block_size: block_size.unwrap_or(defaults.block_size).max(1),
        }
    }

    /// Whether the KV gate reads the fleet at all.
    fn kv_configured(&self) -> bool {
        self.kv_spread < 1.0 || self.kv_ceiling < 1.0
    }

    /// Whether backend KV pressure demands abandoning affinity: the hottest
    /// kept candidate over the ceiling, or materially hotter than the
    /// coldest. Read from the active share of the rows that report; a pool
    /// without a report is never under pressure.
    fn kv_imbalanced(
        &self,
        candidates: &[Candidate],
        kept: &[u32],
        load: impl Fn(&Candidate) -> Option<&LoadRow>,
    ) -> bool {
        if !self.kv_configured() {
            return false;
        }
        let mut bounds: Option<(f32, f32)> = None;
        for &i in kept {
            let Some(load) = load(&candidates[i as usize]) else {
                continue;
            };
            let usage = load.active_kv();
            bounds = Some(bounds.map_or((usage, usage), |(lo, hi)| (lo.min(usage), hi.max(usage))));
        }
        let Some((lo, hi)) = bounds else {
            return false;
        };
        hi > self.kv_ceiling || hi - lo > self.kv_spread
    }

    /// The absolute margin at `avg` for a candidate holding `held_tokens` of
    /// the request: the configured part, capped at the larger of the
    /// count's natural swing (two standard deviations of a Poisson count,
    /// rounded up) and the held prefix's price, never under the floor unless
    /// the configured part is lower.
    fn margin(&self, avg: f32, held_tokens: f32) -> f32 {
        let swing = (2.0 * avg.sqrt()).ceil();
        let price = if self.prefix_margin_tokens == 0 || held_tokens <= 0.0 {
            0.0
        } else {
            (held_tokens / self.prefix_margin_tokens as f32).ceil()
        };
        (self.abs as f32).min(swing.max(MIN_ABSOLUTE_MARGIN).max(price))
    }

    /// Whether a candidate with `load` requests in flight is over the spill
    /// gate at the mean `avg`.
    fn over(&self, load: f32, avg: f32, held_tokens: f32) -> bool {
        load > avg * self.rel && load > avg + self.margin(avg, held_tokens)
    }

    /// The spill gate at the mean `avg` for a candidate holding
    /// `held_tokens` of the request, as [`Self::over`] tests it: the two
    /// bounds a pass behind a draw takes once.
    fn spill(&self, avg: f32, held_tokens: f32) -> Spill {
        Spill {
            rel: avg * self.rel,
            abs: avg + self.margin(avg, held_tokens),
        }
    }

    /// The size of one of the request's blocks: the facts' own when the
    /// host counted with one (an index's learned size), else the view's.
    fn block_size_of(&self, facts: &RequestFacts<'_>) -> u32 {
        facts.block_size_or(self.block_size)
    }

    /// How many whole blocks of the request lie within its first `tokens`
    /// tokens ([`blocks_within`]), at the block size the request was
    /// counted with.
    pub(crate) fn whole_blocks(&self, tokens: u32, facts: &RequestFacts<'_>) -> u32 {
        blocks_within(tokens, facts.hash_kind, self.block_size_of(facts))
    }

    /// The request's size in blocks ([`RequestFacts::blocks`]): its token
    /// count over the block size (the text kind's bytes over the window's
    /// size in bytes, as `tokens_of` reads them back), never under one and
    /// never under the block hashes the host sent.
    fn request_blocks(&self, facts: &RequestFacts<'_>) -> u32 {
        facts.blocks(self.block_size)
    }

    /// What a sent prefix's share of the request is taken of ([`Whole::clears`]): one block and
    /// the request's size, both in the unit the request was counted in ([`units_within`]). The
    /// size is the whole prompt's, larger than its whole blocks where it ends inside a block, and
    /// never under one block nor under the block hashes the host sent.
    fn whole(&self, facts: &RequestFacts<'_>) -> Whole {
        let block = self.block_size_of(facts);
        let hashed = u32::try_from(facts.block_hashes.len()).unwrap_or(u32::MAX);
        let size = units_within(facts.prompt_size(), facts.hash_kind);
        Whole {
            block,
            size: size.max(block).max(hashed.saturating_mul(block)),
        }
    }

    /// `blocks` of the request in tokens, for the held prefix's price: at
    /// the block size the request was counted with.
    fn tokens_of(&self, blocks: u32, facts: &RequestFacts<'_>) -> f32 {
        let units = blocks as f32 * self.block_size_of(facts) as f32;
        tokens_within(units, facts.hash_kind)
    }

    /// A lent tree's match of `matched` units in tokens, for the held
    /// prefix's price ([`TreeMatch`]): its whole blocks of the tree's unit
    /// (tokens for a token tree, UTF-8 bytes for a string tree) at the view's
    /// block size, as the classic policy prices a tree's match.
    fn tokens_in_tree(&self, matched: u32, kind: HashKind) -> f32 {
        let block = self.block_size.max(1);
        tokens_within((matched / block * block) as f32, kind)
    }
}

/// `units` of a request hashed in `kind` in tokens: tokens, and under the
/// text kind UTF-8 bytes at [`TEXT_BYTES_PER_TOKEN`] a token.
fn tokens_within(units: f32, kind: HashKind) -> f32 {
    match kind {
        HashKind::Token => units,
        HashKind::Text => units / TEXT_BYTES_PER_TOKEN as f32,
    }
}

/// A request's size and the size of one of its blocks, in one unit
/// ([`Gates::whole`]).
#[derive(Clone, Copy, Debug)]
struct Whole {
    block: u32,
    size: u32,
}

impl Whole {
    /// Whether `blocks` blocks sent to a worker are more than the share
    /// `threshold` of the request. The share is one division of two whole
    /// numbers, the blocks' size over the request's: the two the classic
    /// policy divides, its matched tokens over the prompt's. Blocks over a
    /// count of blocks would round the request's size first.
    fn clears(self, blocks: u32, threshold: f32) -> bool {
        blocks.saturating_mul(self.block) as f32 / self.size as f32 > threshold
    }
}

/// The spill gate at one mean and one held prefix ([`Gates::spill`]).
#[derive(Clone, Copy, Debug)]
struct Spill {
    rel: f32,
    abs: f32,
}

impl Spill {
    /// Whether `load` requests in flight are over the gate, as
    /// [`Gates::over`] answers. Both bounds are tested whatever the first
    /// says: over rows a draw chose, a test that stops at the first is a
    /// branch nothing predicts.
    #[inline]
    fn over(self, load: f32) -> bool {
        (load > self.rel) & (load > self.abs)
    }
}

/// How a pass of the warm-up stage tells a warming row: by the stage's own
/// rule over a host's column, or by the rows the host named.
#[derive(Clone, Copy)]
enum Warm<'a> {
    /// Over a column: the fleet's index level, whether any row is thin
    /// against it, and whether every row is young.
    Ruled {
        level: u32,
        thin_any: bool,
        young_all: bool,
    },
    /// The host's warming rows, ascending, and whether they are the thin.
    Named { rows: &'a [u32], thin: bool },
}

impl Warm<'_> {
    /// Whether the warming rows are thin ones: a hit is diverted to no
    /// other.
    fn thin(self) -> bool {
        match self {
            Self::Ruled { thin_any, .. } => thin_any,
            Self::Named { thin, .. } => thin,
        }
    }
}

/// What one pass of the warm-up stage over a decision reads: the rows, what
/// they hold, how a warming row is told, the request's deepest index match
/// and size, and the decision's draw.
struct Pass<'a> {
    facts: &'a RequestFacts<'a>,
    candidates: &'a [Candidate],
    kept: &'a [u32],
    feed: Feed<'a>,
    warm: Warm<'a>,
    best: u32,
    request_blocks: u32,
    draw: Draw,
}

impl Pass<'_> {
    /// The slot of the least-loaded kept row `wanted` admits, equal loads
    /// drawn uniformly from the decision's seed. `wanted` is asked with
    /// the row's requests in flight, the decision's one number for the
    /// row.
    fn least_loaded(
        &mut self,
        mut wanted: impl FnMut(u32, &Candidate, u32) -> bool,
    ) -> Option<usize> {
        let mut pick: Option<(usize, u32)> = None;
        let mut tied = 0usize;
        for (slot, &i) in self.kept.iter().enumerate() {
            let c = &self.candidates[i as usize];
            let held = self.facts.in_flight(c);
            if !wanted(i, c, held) {
                continue;
            }
            match pick {
                Some((_, load)) if held > load => {}
                Some((_, load)) if held == load => {
                    tied += 1;
                    if self.draw.below(tied + 1) == 0 {
                        pick = Some((slot, load));
                    }
                }
                _ => {
                    pick = Some((slot, held));
                    tied = 0;
                }
            }
        }
        pick.map(|(slot, _)| slot)
    }
}

/// The mean in flight the spill gate reads: the drawn rows' where the engine set it
/// ([`AffinityRows::mean_in_flight`]), else the kept rows'.
// Forced into the stage's passes with the mean it reads
// ([`mean_in_flight`]): out of line the mean's walk costs a pass a call.
#[inline(always)]
fn spill_mean(
    drawn: Option<f32>,
    facts: &RequestFacts<'_>,
    candidates: &[Candidate],
    kept: &[u32],
) -> f32 {
    drawn.unwrap_or_else(|| mean_in_flight(facts, candidates, kept))
}

/// Scope the queue veto to the measured blind spot: a locally idle holder
/// against a verified idle peer, not arbitrary relative backend queue pressure.
#[derive(Clone, Copy, Default)]
struct QueueGate {
    idle_peer: bool,
    max: u32,
}

impl QueueGate {
    fn observe(&mut self, local: u32, load: Option<&LoadRow>) {
        if local == 0 {
            if let Some(load) = load {
                self.idle_peer |= load.queue_idle();
                self.max = self.max.max(load.complete_queue_tokens().unwrap_or(0));
            }
        }
    }

    fn over<'a>(self, local: u32, load: impl FnOnce() -> Option<&'a LoadRow>, held: f32) -> bool {
        // Only fix the host-local count blind spot; a nonzero local count
        // remains under the existing affinity/count policy.
        local == 0
            && self.idle_peer
            && load()
                .and_then(LoadRow::complete_queue_tokens)
                .is_some_and(|queue| queue as f32 > held.max(DEFAULT_MEAN_PREFILL_TOKENS as f32))
    }

    fn balanced(self) -> bool {
        !self.idle_peer || self.max <= DEFAULT_MEAN_PREFILL_TOKENS
    }
}

/// Every row scores alike: the stage has nothing to say about this request.
fn neutral(out: &mut [f32]) -> TieBand {
    out.fill(1.0);
    TieBand(0.0)
}

/// Clamp a proportional runner-up score strictly inside `(0.5, 1.0)` so
/// floating-point rounding can neither tie the `1.0` ceiling nor collapse to
/// the `0.5` cold floor.
#[inline(always)]
fn clamp_runner_up(raw: f64) -> f32 {
    (raw as f32).clamp(0.5_f32.next_up(), 1.0_f32.next_down())
}

/// Score for a strictly shallower holder (`0 < matched < best`) under
/// proportional mode: `0.5 + 0.5 * (matched / best)`, clamped strictly inside
/// `(0.5, 1.0)`.
#[inline(always)]
fn runner_up_score(matched: u32, best: u32) -> f32 {
    clamp_runner_up(0.5 + 0.5 * (f64::from(matched) / f64::from(best)))
}

/// The prefix stage's scores where no row is over the spill gate, from the matches the first pass
/// of [`PrefixAffinity::rank`] left in the slots: `1.0` where a slot holds `best` bit for bit (the
/// deepest match, or the one a tempered stage drew), else `0.5` (or proportionally between `0.5`
/// and `1.0` for shallower holders `0 < matched < best` when `proportional` is enabled); every row
/// `0.5` where `best` is zero. It reads every slot handed and no row, so the caller hands one slot
/// a kept row. Returns the count of rows written `1.0`.
fn under_gate(out: &mut [f32], best: u32, proportional: bool) -> u32 {
    if best == 0 {
        out.fill(0.5);
        return 0;
    }
    let mut ceilings = 0u32;
    for o in out.iter_mut() {
        let matched = o.to_bits();
        let deepest = matched == best;
        ceilings += u32::from(deepest);
        *o = if deepest {
            1.0
        } else if proportional && matched > 0 && matched < best {
            runner_up_score(matched, best)
        } else {
            0.5
        };
    }
    ceilings
}

// ---------------------------------------------------------------- prefix affinity

/// The holders of the request's prefix first: `1.0` for rows holding the deepest match (under
/// `TEMPERED`, the match drawn or the leading decayed standing) under the spill gate, `0.5` for
/// other rows under the gate (or proportionally in `(0.5, 1.0)` for non-leading holders when
/// `proportional` is enabled), `0.0` for the rest; under the fleet KV gate every row alike. A
/// match is the index overlap at any depth and, where the source reads placements, a predicted
/// placement whose share of the whole prompt clears the threshold, as the classic policy takes
/// it. A tree's match ([`AffinityRows::tree`]) is held alike by every row it names, in the tree's
/// unit, unrounded. `TEMPERED` adds the classic policy's selection temperature (`drawn`), decay
/// (`rank_decayed`) and accounting time; each weighs all holders ([`Scorer::weighs_every_holder`]).
#[derive(Debug)]
pub struct PrefixAffinity<const TEMPERED: bool = false> {
    threshold: f32,
    source: AffinitySource,
    gates: Gates,
    /// The stage's own number, by which what its pass measured is told from
    /// another stage's.
    id: PrefixStageId,
    /// The temperature of the holders' draw: read under `TEMPERED` alone.
    temperature: f32,
    /// The decay of a holder's match by its waiting backlog: read under
    /// `TEMPERED` alone.
    decay: f32,
    /// Whether the params write an accounting time above zero: read under `TEMPERED` alone. The
    /// time itself is the engine's to read ([`PrefixAffinityParams::accounting_time`]).
    accounts: bool,
    /// Whether runner-up holders (`0 < matched < best`) are scored proportionally in `(0.5, 1.0)`.
    proportional: bool,
    /// Enabled only for the typed cache-aware composition at profile build.
    backend_queue: bool,
}

impl PrefixAffinity {
    /// The stage from its parameters and its profile's gates. It draws
    /// nothing and decays nothing: the deepest holders take its ceiling,
    /// whatever temperature and decay the parameters write
    /// ([`PrefixAffinity::tempered`]).
    pub fn new(params: &PrefixAffinityParams, gates: Gates) -> Self {
        Self::built(params, gates)
    }
}

impl PrefixAffinity<true> {
    /// The stage that draws which holders take its ceiling, by the
    /// temperature its parameters write, and decays a holder's match by
    /// its waiting backlog, by the decay they write: under both it draws
    /// among the decayed matches. With neither written, or neither above
    /// zero, it draws nothing and decays nothing.
    pub fn tempered(params: &PrefixAffinityParams, gates: Gates) -> Self {
        Self::built(params, gates)
    }
}

/// The odd number a tempered stage multiplies a holder's id by to open the holder's own stream:
/// ids that lie close together open streams that lie apart.
const ID_SPREAD: u64 = 0x9e37_79b9_7f4a_7c15;

/// The slot bit that says a row's match takes no decay: under an accounting time, a depth the
/// record states past the index's. No match reaches it.
const SPARED: u32 = 1 << 31;

impl<const TEMPERED: bool> PrefixAffinity<TEMPERED> {
    fn built(params: &PrefixAffinityParams, gates: Gates) -> Self {
        Self {
            threshold: params.threshold.unwrap_or(DEFAULT_THRESHOLD),
            source: params.source.unwrap_or_default(),
            gates,
            id: PrefixStageId::next(),
            temperature: params.temperature.unwrap_or(0.0).max(0.0),
            // A decay past the largest number stands at the largest: the
            // division then stays a number for a holder at the floor.
            decay: params.decay.unwrap_or(0.0).clamp(0.0, f32::MAX),
            accounts: params.accounting_time() != 0,
            proportional: params.proportional.unwrap_or(false),
            backend_queue: false,
        }
    }

    /// A load-aware composition opts this instance into using complete backend queues.
    pub(crate) fn with_backend_queue(mut self, enabled: bool) -> Self {
        self.backend_queue = enabled;
        self
    }

    /// The match that takes the ceiling under the stage's temperature: the drawn holder's. `out`
    /// holds each kept row's match, bit for bit; `low` and `best` are the shallowest and deepest
    /// matches above zero, and differ. A holder weighs `exp((match - best) / ((best - low) *
    /// temperature))` ([`tempered_key`]), from a stream of its own (the stage's stream of the
    /// seed under the holder's id), so its value turns on no order the rows are asked in.
    #[inline(never)]
    fn drawn(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &[f32],
        low: u32,
        best: u32,
    ) -> u32 {
        if self.temperature <= 0.0 {
            return best;
        }
        let scale = (f64::from(best - low) * f64::from(self.temperature)).recip();
        let stream = Draw::for_stage(facts.seed, "prefix-affinity").state();
        let mut drawn = (f64::NEG_INFINITY, best);
        for (o, &i) in out.iter().zip(kept) {
            let matched = o.to_bits();
            if matched == 0 {
                continue;
            }
            let term = (f64::from(matched) - f64::from(best)) * scale;
            let own = candidates[i as usize].id.0.wrapping_mul(ID_SPREAD);
            let key = tempered_key(term, Draw::new(stream ^ own).next_u64());
            if key > drawn.0 {
                drawn = (key, matched);
            }
        }
        drawn.1
    }

    /// Whether the stage decays a holder's match: the second type under a
    /// decay above zero. The plain type answers no at no test.
    fn decays(&self) -> bool {
        TEMPERED && self.decay > 0.0
    }

    /// Whether a held prefix is priced for this request: the document
    /// prices the margin, and a decode worker prefills nothing again.
    fn priced(&self, facts: &RequestFacts<'_>) -> bool {
        self.gates.prefix_margin_tokens > 0 && facts.phase != Phase::Decode
    }

    fn queue_price(&self, matched: u32, facts: &RequestFacts<'_>) -> f32 {
        if facts.phase == Phase::Decode {
            0.0
        } else {
            self.gates.tokens_of(matched, facts)
        }
    }

    /// Leaves what this pass judges by for the word of the pick
    /// ([`keep_prefix_pass`]). The first stage to judge on a thread keeps
    /// the slot, and a later pass of its own writes over it.
    fn judge(&self, best: u32, mean: f32) {
        keep_prefix_pass(self.id, best, mean);
    }

    /// This pass orders nothing: what an earlier pass of this stage left
    /// is no word of the pick.
    fn unjudge(&self) {
        withdraw_prefix_pass(self.id);
    }

    /// The blocks of the request a candidate holds by this stage's source; `whole` is what a
    /// predicted placement's share is taken of ([`Gates::whole`]). Under an accounting time a
    /// predicted placement counts at any share, as an index hit does: the classic policy stands a
    /// placement it booked in for the blocks the index holds, whatever its depth.
    fn matched(&self, held: AffinityFacts, whole: Whole) -> u32 {
        let index = match self.source {
            AffinitySource::Predictor => 0,
            AffinitySource::Index | AffinitySource::Merged => held.overlap_blocks,
        };
        let predicted = match self.source {
            AffinitySource::Index => 0,
            // A candidate that predicts no block holds none by this
            // source whichever way its share reads: the share is not
            // divided for it.
            AffinitySource::Predictor | AffinitySource::Merged
                if held.predicted_blocks > 0
                    && (whole.clears(held.predicted_blocks, self.threshold)
                        || (TEMPERED && self.accounts)) =>
            {
                held.predicted_blocks
            }
            AffinitySource::Predictor | AffinitySource::Merged => 0,
        };
        index.max(predicted)
    }

    /// The stage's scores over the kept rows, `out` holding one slot a kept row. `feed` says
    /// whether anybody holds anything and carries the drawn rows' mean where the engine set one;
    /// `reads` hands the first pass its reader. Each row's entry is read once: its match rides the
    /// row's slot, bit for bit, to the pass that scores. Returns the band and the count of rows
    /// written the ceiling, which [`Scorer::score_front`] reads; other entries drop it.
    #[expect(
        clippy::too_many_arguments,
        reason = "the scoring inputs plus separate readers for affinity and age-limited loads"
    )]
    #[inline(always)]
    fn rank<R: FnMut(u32) -> AffinityFacts>(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
        feed: Feed<'_>,
        load: impl Fn(&Candidate) -> Option<&LoadRow>,
        reads: impl FnOnce() -> R,
    ) -> (TieBand, u32) {
        debug_assert_eq!(out.len(), kept.len(), "one score slot a kept row");
        let whole = self.gates.whole(facts);
        // The kept rows' counts in flight: their sum (for the mean [`mean_in_flight`] takes)
        // and the largest.
        let (mut in_flight, mut most) = (0u64, 0u32);
        let mut queue = QueueGate::default();
        let mut count = |row: u32| {
            let candidate = &candidates[row as usize];
            let local = facts.in_flight(candidate);
            in_flight += u64::from(local);
            most = most.max(local);
        };
        let mut best = 0;
        // The shallowest match above zero: read where the stage draws.
        let mut low = u32::MAX;
        if feed.is_empty() {
            // Nobody holding anything, the deepest match is zero and no
            // entry is read.
            for &i in kept {
                count(i);
            }
        } else {
            // Any other feed answers for every kept row.
            let mut entry = reads();
            for (o, &i) in out.iter_mut().zip(kept) {
                let matched = self.matched(entry(i), whole);
                *o = f32::from_bits(matched);
                best = best.max(matched);
                if TEMPERED && matched > 0 {
                    low = low.min(matched);
                }
                count(i);
                if self.backend_queue {
                    let candidate = &candidates[i as usize];
                    queue.observe(facts.in_flight(candidate), load(candidate));
                }
            }
        }
        // Holders of two matches or more: the one that takes the ceiling
        // is drawn, and what follows reads it as the deepest: the price of
        // the held prefix, and each way the pool is scored.
        if TEMPERED && low < best {
            best = self.drawn(facts, candidates, kept, out, low, best);
        }
        // The mean of the kept rows, zero over none, where no draw set one.
        let avg = feed.drawn_mean().unwrap_or_else(|| {
            if kept.is_empty() {
                0.0
            } else {
                in_flight as f32 / kept.len() as f32
            }
        });
        let held = if self.priced(facts) {
            self.judge(best, avg);
            self.gates.tokens_of(best, facts)
        } else {
            0.0
        };
        // Both bounds test a row's count alone and a held prefix only widens the margin
        // ([`Gates::margin`]): where the most loaded row is not over the gate at no held prefix,
        // no row is over it at any. Other pools read the counts again.
        if !self.gates.over(most as f32, avg, 0.0) && (best == 0 || queue.balanced()) {
            return (TieBand(0.0), under_gate(out, best, self.proportional));
        }
        let mut ceilings = 0u32;
        // Without a queue veto, prefix price or proportional scores, the
        // same local count limit applies to holders and non-holders.
        let common_limit = (best > 0 && queue.balanced() && held == 0.0 && !self.proportional)
            .then(|| {
                let spill = self.gates.spill(avg, 0.0);
                spill.rel.max(spill.abs)
            });
        let priced = self.priced(facts);
        for (o, &i) in out.iter_mut().zip(kept) {
            let c = &candidates[i as usize];
            let in_flight = facts.in_flight(c);
            let local = in_flight as f32;
            if let Some(limit) = common_limit {
                *o = if local > limit {
                    0.0
                } else if o.to_bits() == best {
                    ceilings += 1;
                    1.0
                } else {
                    0.5
                };
                continue;
            }
            // Where the deepest match is above zero, the pass above wrote
            // this row's match into its slot.
            let matched = if best > 0 { o.to_bits() } else { 0 };
            if matched > 0
                && (matched == best || self.proportional)
                && queue.over(in_flight, || load(c), self.queue_price(matched, facts))
            {
                *o = 0.0;
                continue;
            }
            *o = if best > 0 && matched == best && !self.gates.over(local, avg, held) {
                // Counted where it is written: a row under the ceiling
                // adds nothing to the pass.
                ceilings += 1;
                1.0
            } else if self.proportional && best > 0 && matched > 0 && matched < best {
                let runner_held = if priced {
                    self.gates.tokens_of(matched, facts)
                } else {
                    0.0
                };
                if self.gates.over(local, avg, runner_held) {
                    0.0
                } else {
                    runner_up_score(matched, best)
                }
            } else if !self.gates.over(local, avg, 0.0) {
                0.5
            } else {
                0.0
            };
        }
        (TieBand(0.0), ceilings)
    }

    /// [`Self::rank`] over the rows a host named behind a draw. They come in the draw's order, and
    /// a processor predicts none of their tests: each entry is found once by a search, both gate
    /// bounds are taken once and tested, and a table chooses the score (with proportional runner-up
    /// scoring handled on a separate loop when enabled); a pool read whole keeps `rank`. Under a
    /// temperature the draw weighs every holder, each among the rows
    /// ([`Scorer::weighs_every_holder`]). Only `FRONT` counts the rows written the ceiling.
    #[inline(never)]
    fn rank_drawn<const FRONT: bool>(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
        named: AffinityRows<'_>,
        load: impl Fn(&Candidate) -> Option<&LoadRow>,
    ) -> (TieBand, u32) {
        let whole = self.gates.whole(facts);
        // Nobody holding anything, the deepest match is zero without a
        // pass.
        let mut best = 0;
        // The shallowest match above zero: read where the stage draws.
        let mut low = u32::MAX;
        if !named.holders.is_empty() {
            for (o, &i) in out.iter_mut().zip(kept) {
                let matched = self.matched(named.entry(i), whole);
                *o = f32::from_bits(matched);
                best = best.max(matched);
                if TEMPERED && matched > 0 {
                    low = low.min(matched);
                }
            }
        }
        // Holders of two matches or more: the one that takes the ceiling
        // is drawn among every holder, each of which stands among the
        // rows handed.
        if TEMPERED && low < best {
            best = self.drawn(facts, candidates, kept, out, low, best);
        }
        let avg = spill_mean(named.mean_in_flight, facts, candidates, kept);
        let held = if self.priced(facts) {
            self.judge(best, avg);
            self.gates.tokens_of(best, facts)
        } else {
            0.0
        };
        let (holder, anyone) = (self.gates.spill(avg, held), self.gates.spill(avg, 0.0));
        let queue = QueueGate {
            idle_peer: self.backend_queue && named.drawn_idle_peer,
            ..QueueGate::default()
        };
        let queue_price = self.queue_price(best, facts);
        let mut ceilings = 0u32;
        if !self.proportional {
            for (o, &i) in out.iter_mut().zip(kept) {
                let candidate = &candidates[i as usize];
                let in_flight = facts.in_flight(candidate);
                let local = in_flight as f32;
                let deepest = (best > 0) & (o.to_bits() == best);
                if deepest && queue.over(in_flight, || load(candidate), queue_price) {
                    *o = 0.0;
                    continue;
                }
                let own = deepest & !holder.over(local);
                if FRONT {
                    ceilings += u32::from(own);
                }
                let under = !anyone.over(local);
                let index = (usize::from(own) << 1) | usize::from(under);
                *o = [0.0, 0.5, 1.0, 1.0][index];
            }
            return (TieBand(0.0), ceilings);
        }
        let priced = self.priced(facts);
        for (o, &i) in out.iter_mut().zip(kept) {
            let candidate = &candidates[i as usize];
            let in_flight = facts.in_flight(candidate);
            let local = in_flight as f32;
            // A match above zero was read into this slot.
            let matched = if best > 0 { o.to_bits() } else { 0 };
            let deepest = best > 0 && matched == best;
            if matched > 0
                && queue.over(
                    in_flight,
                    || load(candidate),
                    self.queue_price(matched, facts),
                )
            {
                *o = 0.0;
                continue;
            }
            let own = deepest && !holder.over(local);
            if FRONT {
                ceilings += u32::from(own);
            }
            *o = if own {
                1.0
            } else if best > 0 && matched > 0 && matched < best {
                let runner_held = if priced {
                    self.gates.tokens_of(matched, facts)
                } else {
                    0.0
                };
                if self.gates.over(local, avg, runner_held) {
                    0.0
                } else {
                    runner_up_score(matched, best)
                }
            } else if !anyone.over(local) {
                0.5
            } else {
                0.0
            };
        }
        (TieBand(0.0), ceilings)
    }

    /// A tree's match as this stage reads it ([`AffinityRows::tree`]): what every row it named
    /// holds, in the tree's unit, and that prefix's price in tokens. Followed only where the
    /// source reads placements and the share clears the threshold ([`TreeMatch::clears`],
    /// nothing rounded, as the classic policy tests it); else nobody holds anything. A match
    /// priced by its whole count ([`TreeMatch::counted`]) is in tokens whatever the hash kind.
    fn followed(&self, tree: TreeMatch, kind: HashKind) -> (u32, f32) {
        if self.source == AffinitySource::Index || !tree.clears(self.threshold) {
            return (0, 0.0);
        }
        let price = if tree.counted {
            tree.matched as f32
        } else {
            self.gates.tokens_in_tree(tree.matched, kind)
        };
        (tree.matched, price)
    }

    /// The stage's scores over the rows a tree's match named, as the classic policy reads it:
    /// where the match is followed ([`Self::followed`]) every row named holds it alike, whatever
    /// its whole blocks, and scores `1.0` under the spill gate at the match's price. One pass,
    /// reading no row's entry. Rows are found as in [`Self::rank_drawn`] behind a draw, else by a
    /// walk beside the kept rows; `FRONT` as there.
    #[expect(
        clippy::too_many_arguments,
        reason = "the drawn scoring inputs plus the tree match shared by its holders"
    )]
    #[inline(never)]
    fn rank_tree<const FRONT: bool>(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
        named: AffinityRows<'_>,
        tree: TreeMatch,
        load: impl Fn(&Candidate) -> Option<&LoadRow>,
    ) -> (TieBand, u32) {
        let (units, price) = self.followed(tree, facts.hash_kind);
        let mut queue = QueueGate {
            idle_peer: self.backend_queue && named.drawn_idle_peer,
            ..QueueGate::default()
        };
        let avg = named.mean_in_flight.unwrap_or_else(|| {
            if units == 0 {
                return mean_in_flight(facts, candidates, kept);
            }
            let mut sum = 0u64;
            for &i in kept {
                let candidate = &candidates[i as usize];
                let local = facts.in_flight(candidate);
                sum += u64::from(local);
                if self.backend_queue {
                    queue.observe(local, load(candidate));
                }
            }
            sum as f32 / kept.len().max(1) as f32
        });
        let queue_price = if facts.phase == Phase::Decode {
            0.0
        } else {
            price
        };
        let held = if self.priced(facts) {
            self.judge(units, avg);
            price
        } else {
            0.0
        };
        let (holder, anyone) = (self.gates.spill(avg, held), self.gates.spill(avg, 0.0));
        let (drawn, mut walk) = (named.drawn(), named.walk());
        let mut ceilings = 0u32;
        for (o, &i) in out.iter_mut().zip(kept) {
            let candidate = &candidates[i as usize];
            let in_flight = facts.in_flight(candidate);
            let local = in_flight as f32;
            let holds = units > 0 && if drawn { named.names(i) } else { walk.names(i) };
            if holds && queue.over(in_flight, || load(candidate), queue_price) {
                *o = 0.0;
                continue;
            }
            let own = holds & !holder.over(local);
            if FRONT {
                ceilings += u32::from(own);
            }
            let under = !anyone.over(local);
            *o = [0.0, 0.5, 1.0, 1.0][usize::from(own) << 1 | usize::from(under)];
        }
        (TieBand(0.0), ceilings)
    }

    /// The stage's scores under a decay, whatever feeds the decision. A holder stands at its match
    /// (one, for a row a tree's match names) over `1 + decay * x`: `x` is its waiting uncached
    /// tokens above the least among the holders that report, in blocks, over the request's blocks;
    /// a holder with no report is not decayed. As the classic policy's `apply_overlap_decay`, in
    /// its order of operations and in `f64`, so two holders stand alike here where they do there.
    #[inline(never)]
    fn rank_decayed(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
        load: impl Fn(&Candidate) -> Option<&LoadRow>,
    ) -> (TieBand, u32) {
        debug_assert_eq!(out.len(), kept.len(), "one score slot a kept row");
        let feed = facts.feed();
        // A lent tree's match as the stage follows it: every row it names
        // holds it alike, and no row's own entry is read.
        let tree = facts
            .named_alone()
            .and_then(|named| Some((named, self.followed(named.tree?, facts.hash_kind))));
        let whole = self.gates.whole(facts);
        // Each kept row's match into its slot, bit for bit, and the least backlog among the
        // holders that report. Under an accounting time a depth the record states past the
        // index's takes no decay (`SPARED`), and only a holder with an index hit sets the floor.
        let mut least: Option<u32> = None;
        let drawn = facts.named_alone().filter(|named| named.drawn());
        let mut queue = QueueGate {
            idle_peer: self.backend_queue && drawn.is_some_and(|named| named.drawn_idle_peer),
            ..QueueGate::default()
        };
        for (o, &i) in out.iter_mut().zip(kept) {
            let candidate = &candidates[i as usize];
            let report = load(candidate);
            if self.backend_queue && drawn.is_none() {
                queue.observe(facts.in_flight(candidate), report);
            }
            let (matched, floors, spared) = match tree {
                Some((named, (units, _))) if named.names(i) => (units, units > 0, false),
                Some(_) => (0, false, false),
                None if feed.is_empty() => (0, false, false),
                None if self.accounts => {
                    let held = feed.entry(i);
                    let matched = self.matched(held, whole).min(SPARED - 1);
                    (
                        matched,
                        held.overlap_blocks > 0,
                        matched > held.overlap_blocks,
                    )
                }
                None => {
                    let matched = self.matched(feed.entry(i), whole);
                    (matched, matched > 0, false)
                }
            };
            *o = f32::from_bits(if spared { matched | SPARED } else { matched });
            if floors {
                if let Some(row) = report {
                    let waiting = row.waiting_uncached_tokens;
                    least = Some(least.map_or(waiting, |least| least.min(waiting)));
                }
            }
        }
        // A holder's standing: its excess backlog in blocks, over the
        // request's blocks, times the decay, divides its match.
        let block = f64::from(self.gates.block_size_of(facts));
        let request = f64::from(self.gates.request_blocks(facts));
        let decay = f64::from(self.decay);
        let standing = |slot: u32, candidate: &Candidate| -> f64 {
            let undecayed = if tree.is_some() {
                1.0
            } else {
                f64::from(slot & !SPARED)
            };
            match (least, load(candidate)) {
                (Some(least), Some(row)) if slot & SPARED == 0 => {
                    let backlog = f64::from(row.waiting_uncached_tokens) - f64::from(least);
                    undecayed / (1.0 + decay * (backlog / block / request))
                }
                _ => undecayed,
            }
        };
        let (mut top, mut low) = (f64::NEG_INFINITY, f64::INFINITY);
        for (o, &i) in out.iter().zip(kept) {
            let slot = o.to_bits();
            if slot > 0 {
                let stands = standing(slot, &candidates[i as usize]);
                top = top.max(stands);
                low = low.min(stands);
            }
        }
        // The standing that takes the ceiling: the highest, or the one a temperature draws, as
        // [`Self::drawn`] does, among holders of two standings or more.
        let mut lead = top;
        if self.temperature > 0.0 && low < top {
            let scale = ((top - low) * f64::from(self.temperature)).recip();
            let stream = Draw::for_stage(facts.seed, "prefix-affinity").state();
            let mut highest = f64::NEG_INFINITY;
            for (o, &i) in out.iter().zip(kept) {
                let slot = o.to_bits();
                if slot == 0 {
                    continue;
                }
                let candidate = &candidates[i as usize];
                let stands = standing(slot, candidate);
                let own = candidate.id.0.wrapping_mul(ID_SPREAD);
                let key = tempered_key((stands - top) * scale, Draw::new(stream ^ own).next_u64());
                if key > highest {
                    (highest, lead) = (key, stands);
                }
            }
        }
        let avg = spill_mean(feed.drawn_mean(), facts, candidates, kept);
        let priced = self.priced(facts);
        let (mut ceilings, mut deepest) = (0u32, 0u32);
        for (o, &i) in out.iter_mut().zip(kept) {
            let candidate = &candidates[i as usize];
            let in_flight = facts.in_flight(candidate);
            let count = in_flight as f32;
            let slot = o.to_bits();
            let matched = slot & !SPARED;
            let stands = if slot > 0 {
                standing(slot, candidate)
            } else {
                0.0
            };
            let leads = slot > 0 && stands == lead;
            // A holder that leads is held to the gate at its own match's
            // price, as the classic policy gates each holder of the group.
            let held = match tree {
                _ if !(leads && priced) => 0.0,
                Some((_, (_, price))) => price,
                None => self.gates.tokens_of(matched, facts),
            };
            let queue_price = match tree {
                _ if facts.phase == Phase::Decode => 0.0,
                Some((_, (_, price))) => price,
                None => self.queue_price(matched, facts),
            };
            if slot > 0
                && (leads || self.proportional)
                && queue.over(in_flight, || load(candidate), queue_price)
            {
                *o = 0.0;
                continue;
            }
            *o = if leads && !self.gates.over(count, avg, held) {
                ceilings += 1;
                1.0
            } else if self.proportional && slot > 0 && stands > 0.0 && stands < lead {
                let runner_held = match tree {
                    _ if !priced => 0.0,
                    Some((_, (_, price))) => price,
                    None => self.gates.tokens_of(matched, facts),
                };
                if self.gates.over(count, avg, runner_held) {
                    0.0
                } else {
                    clamp_runner_up(0.5 + 0.5 * (stands / lead))
                }
            } else if !self.gates.over(count, avg, 0.0) {
                0.5
            } else {
                0.0
            };
            if leads {
                deepest = deepest.max(matched);
            }
        }
        if priced {
            // The deepest match among the holders that lead is the pass's
            // word.
            self.judge(deepest, avg);
        }
        (TieBand(0.0), ceilings)
    }

    /// The stage's scores over the rows a host named, the pool read whole: the first pass walks
    /// the holders beside the kept rows. Rows behind a draw and a tree's match go to
    /// [`Self::rank_drawn`] and [`Self::rank_tree`]. `FRONT` as in [`Self::rank_drawn`].
    #[inline(never)]
    fn rank_named<const FRONT: bool>(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
        named: AffinityRows<'_>,
        load: impl Fn(&Candidate) -> Option<&LoadRow>,
    ) -> (TieBand, u32) {
        let (band, ceilings) = self.rank(
            facts,
            candidates,
            kept,
            out,
            Feed::Named(named),
            load,
            || {
                let mut walk = named.walk();
                move |i: u32| walk.entry(i)
            },
        );
        (band, if FRONT { ceilings } else { 0 })
    }

    /// The stage's scores over the rows a host named: a tree's match by its own two numbers, any
    /// other naming by what each row holds, behind a draw by one search a row. The count of the
    /// rows written the ceiling comes back where `FRONT`, zero where not.
    #[inline(always)]
    fn rank_rows<const FRONT: bool>(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
        named: AffinityRows<'_>,
        load: impl Fn(&Candidate) -> Option<&LoadRow>,
    ) -> (TieBand, u32) {
        match named.tree {
            Some(tree) => self.rank_tree::<FRONT>(facts, candidates, kept, out, named, tree, load),
            None if named.drawn() => {
                self.rank_drawn::<FRONT>(facts, candidates, kept, out, named, load)
            }
            None => self.rank_named::<FRONT>(facts, candidates, kept, out, named, load),
        }
    }

    /// The scores over the rows a host named, and the count at the ceiling only where under a
    /// decision's targets ([`MAX_TARGETS`]) and not every row: a rank fronts so few rows only for a
    /// caller of the first target, who would read the count off the scores ([`ScoreFront::of`]),
    /// and asks a caller of more as if nothing were said. Said, a larger count would change which
    /// rows a caller of more is asked of. Under the fleet's KV gate nothing is said.
    #[inline(never)]
    fn front_named(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
        named: AffinityRows<'_>,
        load: impl Fn(&Candidate) -> Option<&LoadRow> + Copy,
    ) -> (TieBand, ScoreFront) {
        if self.gates.kv_imbalanced(candidates, kept, load) {
            self.unjudge();
            return (neutral(out), ScoreFront::Unsaid);
        }
        let (band, ceilings) = if self.decays() {
            // One pass of its own, whatever feeds the decision.
            self.rank_decayed(facts, candidates, kept, out, load)
        } else {
            self.rank_rows::<true>(facts, candidates, kept, out, named, load)
        };
        let said = if self.proportional {
            ScoreFront::Unsaid
        } else if (ceilings as usize) < MAX_TARGETS.min(out.len()) {
            ScoreFront::At(ceilings)
        } else {
            ScoreFront::Unsaid
        };
        (band, said)
    }
}

impl<const TEMPERED: bool> Lifecycle for PrefixAffinity<TEMPERED> {}

impl<const TEMPERED: bool> Scorer for PrefixAffinity<TEMPERED> {
    fn name(&self) -> &'static str {
        "prefix-affinity"
    }

    // Scores by the affinity column. Its spill gate reads the mean count and places elsewhere.
    fn refuses_by_reports(&self) -> bool {
        false
    }

    /// The spill gate (`Gates::spill`) moves a request off a holder that
    /// stands over it: one loaded past the pool's mean by both its bounds.
    fn balances_load_against_affinity(&self) -> bool {
        true
    }

    /// Row by row, unless the fleet's KV gate is configured: that gate
    /// reads every row.
    fn row_wise(&self) -> bool {
        !self.gates.kv_configured()
    }

    /// Yes: the spill gate holds a holder against the mean of the requests
    /// in flight of the rows handed, and a configured KV gate reads the
    /// hottest and the coldest of them.
    fn orders_by_its_rows(&self) -> bool {
        true
    }

    /// Yes under proportional runner-up scoring, a temperature, a decay or an accounting time:
    /// under each the policy reads holders past a sample's cap, which names the deepest alone.
    /// Handed every holder, the stage scores runner-ups proportionally, takes its draw and decay
    /// floor over all, and sees an unreported placement that may be deeper than any the cap names.
    /// Under the fleet's KV gate the profile reads the pool whole whatever is said here
    /// ([`Self::row_wise`]).
    fn weighs_every_holder(&self) -> bool {
        self.proportional
            || (TEMPERED && (self.temperature > 0.0 || self.accounts))
            || self.decays()
    }

    /// A holder of the deepest match, a row under the gate, a row over it
    /// (or continuous scores in `(0.5, 1.0)` for runner-up holders when
    /// proportional mode is enabled).
    fn spread(&self) -> ScoreSpread {
        if self.proportional {
            ScoreSpread::Any
        } else {
            ScoreSpread::Levels(0.5)
        }
    }

    fn states_overlap(&self) -> bool {
        true
    }

    fn match_threshold(&self) -> Option<f32> {
        Some(self.threshold)
    }

    /// The row's match by the stage's source, of the request's blocks (`Overlap::of` halves both
    /// while the request's is too large), and whether the held prefix's price kept it in front
    /// (never under the fleet's KV gate): a deepest holder of the deciding pass, over the swing's
    /// margin and under the priced one at its mean. A followed tree's match is said to the rows it
    /// named ([`OverlapSource::Tree`](crate::engine::OverlapSource::Tree)), a miss to others.
    fn said(&self, facts: &RequestFacts<'_>, candidates: &[Candidate], row: u32) -> Overlap {
        let held = facts.feed().entry_or_default(row);
        let tree = facts
            .named_alone()
            .and_then(|named| Some((named, named.tree?)));
        // What the row holds as the pass that decided read it, and that
        // prefix's price in tokens.
        let (depth, price) = match tree {
            Some((named, tree)) if named.names(row) => self.followed(tree, facts.hash_kind),
            Some(_) => (0, 0.0),
            None => {
                let blocks = self.matched(held, self.gates.whole(facts));
                (blocks, self.gates.tokens_of(blocks, facts))
            }
        };
        // The pass's word is taken whichever row is asked about: it is
        // the word of one decision.
        let judged = take_prefix_pass(self.id);
        let margin_held = depth > 0
            && judged.is_some_and(|(best, mean)| {
                best == depth
                    && candidates.get(row as usize).is_some_and(|candidate| {
                        let load = facts.in_flight(candidate) as f32;
                        self.gates.over(load, mean, 0.0) && !self.gates.over(load, mean, price)
                    })
            });
        if let Some((_, tree)) = tree.filter(|_| depth > 0) {
            return Overlap::in_tree(depth, tree.of, margin_held);
        }
        let request_blocks = self.gates.request_blocks(facts);
        let indexed = self.source != AffinitySource::Predictor && held.overlap_blocks == depth;
        // In blocks: the source is read from the two block readings.
        Overlap::of(depth, indexed, request_blocks, margin_held)
    }

    fn score_front(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        asked: &[u32],
        out: &mut [f32],
    ) -> (TieBand, ScoreFront) {
        self.score_front_with(facts, candidates, kept, asked, out, |c| c.load.as_ref())
    }

    fn score(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
    ) -> TieBand {
        self.score_with(facts, candidates, kept, out, |c| c.load.as_ref())
    }

    fn needs(&self) -> Needs {
        let placements = self.source != AffinitySource::Index;
        Needs {
            // Every source reads the column: the index's overlap and the
            // predictor's placement are fields of a candidate's entry. What
            // feeds the entry differs by source and is declared beside it.
            affinity: true,
            token_hashes: true,
            events: self.source != AffinitySource::Predictor,
            // The record of sent prefixes holds text windows beside token
            // blocks, and the events' index holds token blocks alone: a
            // host hashes its text for a source that reads the record.
            sent_prefixes: placements,
            text_hashes: placements,
            // A sent prefix's share is taken of the prompt's size: a host
            // that can send a request on unread reads it under this stage.
            prompt_size: true,
            // A stage without the composition's queue gate still only reads
            // reports for its own KV gate or decay.
            loads: self.backend_queue || self.gates.kv_configured() || self.decays(),
            ..Needs::default()
        }
    }
}

impl<const TEMPERED: bool> ReadsLoad for PrefixAffinity<TEMPERED> {
    /// The pass counts the rows it writes the ceiling. Under the fleet's
    /// KV gate every row stands alike. Of the rows a host named the stage
    /// says a count under a decision's targets alone
    /// ([`PrefixAffinity::front_named`]).
    fn score_front_with(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        _: &[u32],
        asked: &[u32],
        out: &mut [f32],
        load: impl Fn(&Candidate) -> Option<&LoadRow> + Copy,
    ) -> (TieBand, ScoreFront) {
        if let Some(named) = facts.named_alone() {
            return self.front_named(facts, candidates, asked, out, named, load);
        }
        if self.gates.kv_imbalanced(candidates, asked, load) {
            self.unjudge();
            return (neutral(out), ScoreFront::Alike);
        }
        let column = facts.affinity;
        let (band, ceilings) = if self.decays() {
            self.rank_decayed(facts, candidates, asked, out, load)
        } else {
            self.rank(
                facts,
                candidates,
                asked,
                out,
                Feed::Column(column),
                load,
                || |i: u32| column[i as usize],
            )
        };
        // The values are the ceiling, a half and nothing: every row not
        // counted stands a level or more under the rows that are.
        let said = if self.proportional {
            ScoreFront::Unsaid
        } else if ceilings as usize == out.len() {
            ScoreFront::Alike
        } else {
            ScoreFront::At(ceilings)
        };
        (band, said)
    }

    // Out of line: the plain entry's whole body, one call behind the
    // trait's method, so a change around that caller leaves this code
    // as it is.
    #[inline(never)]
    fn score_with(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
        load: impl Fn(&Candidate) -> Option<&LoadRow> + Copy,
    ) -> TieBand {
        if self.gates.kv_imbalanced(candidates, kept, load) {
            self.unjudge();
            return neutral(out);
        }
        if self.decays() {
            // One pass of its own, whatever feeds the decision.
            return self.rank_decayed(facts, candidates, kept, out, load).0;
        }
        // The feed is chosen once a pass, not tested at each row's read. The rows a host named
        // answer out of line, so a pass over a column keeps its code.
        if let Some(named) = facts.named_alone() {
            return self
                .rank_rows::<false>(facts, candidates, kept, out, named, load)
                .0;
        }
        let column = facts.affinity;
        self.rank(
            facts,
            candidates,
            kept,
            out,
            Feed::Column(column),
            load,
            || |i: u32| column[i as usize],
        )
        .0
    }
}

// ---------------------------------------------------------------- kv pressure

/// The fleet KV gate: its parameters configure the gate every affinity stage
/// of the profile reads (affinity yields to load past the usage spread or the
/// ceiling), and the stage itself orders nothing.
#[derive(Debug)]
#[expect(clippy::exhaustive_structs, reason = "no field: its name is its value")]
pub struct KvPressure;

impl Lifecycle for KvPressure {}

impl Scorer for KvPressure {
    fn name(&self) -> &'static str {
        "kv-pressure"
    }

    // Scores by the pressure its feed reports.
    fn refuses_by_reports(&self) -> bool {
        false
    }

    /// The stage orders nothing: the gate it configures is read by the
    /// profile's affinity stages, which answer for it.
    fn row_wise(&self) -> bool {
        true
    }

    /// Every row reads alike: the stage configures the gate and orders
    /// nothing.
    fn spread(&self) -> ScoreSpread {
        ScoreSpread::Alike
    }

    fn score(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &[u32], out: &mut [f32]) -> TieBand {
        neutral(out)
    }

    fn needs(&self) -> Needs {
        Needs {
            loads: true,
            ..Needs::default()
        }
    }
}

// ---------------------------------------------------------------- warm-up slice

/// The warm-up slice. One eligible miss in `1 / share` goes to a warming worker (thin against
/// the fleet's index level, or young and short of its first blocks) tied for the fewest in
/// flight among the kept rows; a miss with no such row moves no counter. One hit in
/// `divert_every` goes to the least-loaded thin worker though another holds its prefix (shallow
/// hits first, a deep hit only away from a holder with more in flight), each thin worker at most
/// once a window while it has anything in flight. The worker taken scores `1.0`, every other
/// `0.0`; otherwise every row alike. It warms where the classic policy does: a request with
/// token ids (`score_with`) over a model whose index holds a block, but see `ruled`.
#[derive(Debug)]
pub struct WarmupSlice {
    secs_micros: u64,
    share: f32,
    blocks: u32,
    thin_ratio: f32,
    divert_every: u64,
    miss_share: f32,
    gates: Gates,
    /// Eligible misses the slice saw; every `period`th goes to a warming worker.
    misses: AtomicU64,
    /// Hits since the last diversion, and whether a shallow one was among
    /// them.
    hits: AtomicU64,
    shallow_seen: AtomicBool,
    /// The decision clock before which a thin worker with requests in flight
    /// takes no further diverted hit, by worker id.
    divert_until: Mutex<FxHashMap<WorkerId, u64>>,
    /// The fleet's index sizes, for the level: one buffer, reused.
    sizes: Mutex<Vec<u32>>,
}

impl WarmupSlice {
    /// The stage from its parameters and its profile's gates.
    pub fn new(params: &WarmupSliceParams, gates: Gates) -> Self {
        Self {
            secs_micros: params
                .secs
                .unwrap_or(DEFAULT_WARMUP_SECS)
                .saturating_mul(1_000_000),
            share: params.share.unwrap_or(DEFAULT_WARMUP_SHARE),
            blocks: u32::try_from(params.blocks.unwrap_or(DEFAULT_WARMUP_BLOCKS))
                .unwrap_or(u32::MAX),
            thin_ratio: params.thin_ratio.unwrap_or(DEFAULT_WARMUP_THIN_RATIO),
            divert_every: params.divert_every.unwrap_or(DEFAULT_WARMUP_DIVERT_EVERY),
            miss_share: params.miss_share.unwrap_or(DEFAULT_THRESHOLD),
            gates,
            misses: AtomicU64::new(0),
            hits: AtomicU64::new(0),
            shallow_seen: AtomicBool::new(false),
            divert_until: Mutex::new(FxHashMap::default()),
            sizes: Mutex::new(Vec::new()),
        }
    }

    /// The stage's ruling of who warms, as a host enters it.
    #[inline]
    fn rule(&self) -> WarmUpRule {
        WarmUpRule {
            window_micros: self.secs_micros,
            blocks: self.blocks,
            thin_ratio: self.thin_ratio,
        }
    }

    /// Every how many misses one goes to a warming worker.
    fn period(&self) -> u64 {
        if self.share <= 0.0 {
            return u64::MAX;
        }
        ((1.0 / f64::from(self.share)).round() as u64).max(1)
    }

    /// Whether an index of `indexed` blocks is thin against the fleet's
    /// `level`: empty, or below the ratio of the level, once the fleet holds
    /// a cache worth catching up to.
    fn is_thin(&self, indexed: u32, level: u32) -> bool {
        self.rule().is_thin(indexed, level)
    }

    /// Whether a worker is young: admitted within the window and short of
    /// its first blocks.
    fn is_young(&self, held: AffinityFacts) -> bool {
        let age = u64::from(held.admitted_age_ms).saturating_mul(1_000);
        self.rule().is_young(age, held.indexed_growth)
    }

    /// The fleet's index level: the upper median of the index sizes in the
    /// decision's column, so one emptied worker does not drag it down.
    fn fleet_level(&self, column: &[AffinityFacts]) -> u32 {
        let mut sizes = self.sizes.lock();
        sizes.clear();
        sizes.extend(column.iter().map(|held| held.indexed_blocks));
        WarmUpRule::level(&mut sizes)
    }

    /// The stage over the rows a host named: it ruled the warming rows
    /// where it wrote, and none named slices nothing. Out of line, so a
    /// pass over a column keeps the code it had.
    #[inline(never)]
    fn score_named(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
        named: AffinityRows<'_>,
    ) -> TieBand {
        if named.warming.is_empty() {
            return neutral(out);
        }
        let warm = Warm::Named {
            rows: named.warming,
            thin: named.thin,
        };
        // Behind a draw the pass reads the rows named by a search: one
        // body a read, the read chosen where the body is entered.
        if named.drawn() {
            return self.turn::<true>(facts, candidates, kept, out, Feed::Named(named), warm);
        }
        self.turn::<false>(facts, candidates, kept, out, Feed::Named(named), warm)
    }

    /// One pass where somebody warms: the request is a miss the slice may
    /// take or a hit the divert may take, and the row that takes it scores
    /// alone. `DRAWN` is a pass behind a draw: it reads the rows named by a
    /// search and keeps no cursor.
    #[inline(always)]
    fn turn<const DRAWN: bool>(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
        feed: Feed<'_>,
        warm: Warm<'_>,
    ) -> TieBand {
        let request_blocks = self.gates.request_blocks(facts);
        let mut reads = feed.reads();
        let best = kept
            .iter()
            .map(|&i| feed.read::<DRAWN>(&mut reads, i).overlap_blocks)
            .max()
            .unwrap_or(0);
        let thin_overlap = best as f32 / request_blocks as f32 <= self.miss_share
            || (best <= WARMUP_MISS_BLOCKS && best * 2 < request_blocks);
        let mut pass = Pass {
            facts,
            candidates,
            kept,
            feed,
            warm,
            best,
            request_blocks,
            draw: Draw::new(facts.seed ^ 0x77a7_2d5e_6f1c_3b09),
        };
        let slot = if thin_overlap {
            self.slice::<DRAWN>(&mut pass)
        } else if warm.thin() {
            self.divert::<DRAWN>(&mut pass, facts.now_micros)
        } else {
            None
        };
        let Some(slot) = slot else {
            return neutral(out);
        };
        out.fill(0.0);
        out[slot] = 1.0;
        TieBand(0.0)
    }

    /// How a pass tells a warming row over a host's column, in one pass: `None` when nobody warms.
    /// The fleet's median is read only where the smallest index is thin against the largest. Nobody
    /// warms where no worker of the column has an indexed block, whatever their ages, even where
    /// workers outside it do and the classic policy slices a miss to a young one. A host that names
    /// its rows rules such a list by [`Scorer::warm_up_rule`], and its young rows warm.
    #[inline(always)]
    fn ruled(&self, column: &[AffinityFacts]) -> Option<Warm<'static>> {
        let mut smallest = u32::MAX;
        let mut largest = 0;
        let mut young = 0usize;
        for &held in column {
            smallest = smallest.min(held.indexed_blocks);
            largest = largest.max(held.indexed_blocks);
            young += usize::from(self.is_young(held));
        }
        if largest == 0 {
            return None;
        }
        // Even the largest index is too low a level to make anyone thin
        // if the smallest index passes at that level.
        let (level, thin_any) = if self.is_thin(smallest, largest) {
            let level = self.fleet_level(column);
            (level, self.is_thin(smallest, level))
        } else {
            (0, false)
        };
        if !thin_any && (young == 0 || young == column.len()) {
            return None;
        }
        Some(Warm::Ruled {
            level,
            thin_any,
            young_all: young == column.len(),
        })
    }

    /// Whether a row warms, asked in the pass's own order. A thin worker warms whatever the fleet's
    /// age, a merely young one only where the fleet is not all young. A host that named the rows
    /// ruled the same where it derived them, and names the young rows of a list whose index holds
    /// no block ([`Self::ruled`]). Named rows are walked beside the kept rows of a pool read whole,
    /// and searched behind a draw (`DRAWN`).
    fn warming<'a, const DRAWN: bool>(
        &'a self,
        warm: Warm<'a>,
        feed: Feed<'a>,
    ) -> impl FnMut(u32) -> bool + 'a {
        let mut reads = feed.reads();
        let mut named = Walk::new(match warm {
            Warm::Named { rows, .. } => rows,
            Warm::Ruled { .. } => &[],
        });
        move |i| match warm {
            Warm::Ruled {
                level,
                thin_any,
                young_all,
            } => {
                let held = reads.entry(i);
                if thin_any {
                    self.is_thin(held.indexed_blocks, level)
                } else {
                    !young_all && self.is_young(held)
                }
            }
            Warm::Named { rows, .. } if DRAWN => rows.binary_search(&i).is_ok(),
            Warm::Named { .. } => named.find(i, |&row| row).is_some(),
        }
    }

    /// The slot of the kept row the slice sends this miss to, if it is due: a warming row tied
    /// for the fewest requests in flight among the kept rows, equal ones drawn uniformly. A miss
    /// with no such row moves no counter, so the period counts the misses a warming row can take.
    fn slice<const DRAWN: bool>(&self, pass: &mut Pass<'_>) -> Option<usize> {
        let mut warming = self.warming::<DRAWN>(pass.warm, pass.feed);
        let (mut min_load, mut pick, mut tied) = (u32::MAX, None, 0usize);
        for (slot, &i) in pass.kept.iter().enumerate() {
            let load = pass.facts.in_flight(&pass.candidates[i as usize]);
            if load < min_load {
                (min_load, pick, tied) = (load, warming(i).then_some(slot), 0);
            } else if load == min_load && warming(i) {
                if pick.is_none() {
                    pick = Some(slot);
                } else {
                    tied += 1;
                    if pass.draw.below(tied + 1) == 0 {
                        pick = Some(slot);
                    }
                }
            }
        }
        let slot = pick?;
        let seen = self.misses.fetch_add(1, Ordering::Relaxed);
        seen.is_multiple_of(self.period()).then_some(slot)
    }

    /// The slot of the kept row a hit is diverted to, if one is due.
    fn divert<const DRAWN: bool>(&self, pass: &mut Pass<'_>, now: u64) -> Option<usize> {
        if self.divert_every == 0 {
            return None;
        }
        let Pass {
            facts,
            candidates,
            kept,
            feed,
            warm,
            best,
            request_blocks,
            ..
        } = *pass;
        let shallow = best as f32 / request_blocks as f32 <= DIVERT_SHALLOW_SHARE;
        if shallow {
            self.shallow_seen.store(true, Ordering::Relaxed);
        }
        let hits = self.hits.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
        let shallow_seen = self.shallow_seen.load(Ordering::Relaxed);
        let due = (hits >= self.divert_every && (shallow || !shallow_seen))
            || hits >= self.divert_every.saturating_mul(2);
        if !due {
            return None;
        }
        // What a deep hit's thin worker is measured against: the least
        // loaded of the request's deepest holders. A thin worker among them
        // recomputes nothing and is exempt.
        let holder_load = if shallow {
            None
        } else {
            let mut reads = feed.reads();
            kept.iter()
                .filter(|&&i| feed.read::<DRAWN>(&mut reads, i).overlap_blocks == best)
                .map(|&i| facts.in_flight(&candidates[i as usize]))
                .min()
        };
        // Eligibility and the window's reservation under one lock: two decisions due together
        // cannot both divert to one thin worker inside one window. A hit is diverted only where
        // the warming rows are the thin, so a warming row here is thin.
        let slot = {
            let mut until = self.divert_until.lock();
            let (mut warming, mut held) = (self.warming::<DRAWN>(warm, feed), feed.reads());
            let slot = pass.least_loaded(|i, c, load| {
                warming(i)
                    && !(load > 0 && until.get(&c.id).is_some_and(|&t| now < t))
                    && !(holder_load.is_some_and(|h| load >= h)
                        && feed.read::<DRAWN>(&mut held, i).overlap_blocks != best)
            })?;
            until.insert(
                candidates[kept[slot] as usize].id,
                now + DIVERT_WINDOW_MICROS,
            );
            slot
        };
        self.hits.store(0, Ordering::Relaxed);
        self.shallow_seen.store(false, Ordering::Relaxed);
        Some(slot)
    }
}

impl Lifecycle for WarmupSlice {
    fn on_membership(&self, change: &Membership<'_>) {
        match change {
            Membership::Removed(id)
            | Membership::Replaced { old: id, .. }
            | Membership::Resized(id) => {
                self.divert_until.lock().remove(id);
            }
            Membership::Snapshot(ids) => {
                self.divert_until
                    .lock()
                    .retain(|worker, _| ids.contains(worker));
            }
            Membership::Added(_) | Membership::Relabelled(_) | Membership::Left { .. } => {}
        }
    }
}

impl Scorer for WarmupSlice {
    fn name(&self) -> &'static str {
        "warmup-slice"
    }

    // Scores by the warm-up state. Its divert reads a holder's count and places elsewhere.
    fn refuses_by_reports(&self) -> bool {
        false
    }

    /// The slice sends a miss only to a warming worker at or under the
    /// least-loaded kept peer, and diverts a deep hit only to a worker with
    /// less in flight than the hit's holder.
    fn balances_load_against_affinity(&self) -> bool {
        true
    }

    /// Row by row, unless the fleet's KV gate is configured: that gate
    /// reads every row. What the stage reads of the pool (its level, who
    /// warms) comes from the host's feed, never from the rows handed.
    fn row_wise(&self) -> bool {
        !self.gates.kv_configured()
    }

    /// Yes: the slice holds a warming worker against the fewest requests in
    /// flight among the rows handed, and a configured KV gate reads the
    /// hottest and the coldest of them.
    fn orders_by_its_rows(&self) -> bool {
        true
    }

    /// The row that takes the request scores alone, or every row alike.
    fn spread(&self) -> ScoreSpread {
        ScoreSpread::Levels(1.0)
    }

    fn score_front(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        asked: &[u32],
        out: &mut [f32],
    ) -> (TieBand, ScoreFront) {
        self.score_front_with(facts, candidates, kept, asked, out, |c| c.load.as_ref())
    }

    fn score(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
    ) -> TieBand {
        self.score_with(facts, candidates, kept, out, |c| c.load.as_ref())
    }

    fn needs(&self) -> Needs {
        Needs {
            // The admitted age, the index's growth and size and the overlap
            // are all read from a candidate's entry of the column.
            affinity: true,
            events: true,
            loads: true,
            // A miss is an overlap that is thin against the prompt's size.
            prompt_size: true,
            ..Needs::default()
        }
    }

    fn warm_up_rule(&self) -> Option<WarmUpRule> {
        Some(self.rule())
    }
}

impl ReadsLoad for WarmupSlice {
    /// A slice either scores every row alike or gives one row the ceiling.
    /// The first two scores tell those answers apart. A lone row stands at
    /// the ceiling either way. The rows a host named say nothing.
    fn score_front_with(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        _: &[u32],
        asked: &[u32],
        out: &mut [f32],
        load: impl Fn(&Candidate) -> Option<&LoadRow> + Copy,
    ) -> (TieBand, ScoreFront) {
        let band = self.score_with(facts, candidates, asked, out, load);
        if facts.named_alone().is_some() {
            return (band, ScoreFront::Unsaid);
        }
        let alike = match *out {
            [first, second, ..] => first >= 1.0 && second >= 1.0,
            _ => true,
        };
        (
            band,
            if alike {
                ScoreFront::Alike
            } else {
                ScoreFront::At(1)
            },
        )
    }

    fn score_with(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
        load: impl Fn(&Candidate) -> Option<&LoadRow> + Copy,
    ) -> TieBand {
        // No turn without token ids: a request hashed by its text, or with neither a prompt size
        // nor a block (ids under one block keep their turn). The classic policy warms only on its
        // cache events, and the index's blocks would make such a request a miss on every row.
        let no_ids = facts.hash_kind == HashKind::Text
            || (facts.prompt_size() == 0 && facts.block_hashes.is_empty());
        if self.share <= 0.0 || no_ids || self.gates.kv_imbalanced(candidates, kept, load) {
            return neutral(out);
        }
        // The rows a host named answer out of line, so a pass over a column
        // keeps the code it had.
        if let Some(named) = facts.named_alone() {
            return self.score_named(facts, candidates, kept, out, named);
        }
        // A decision fed no column has nothing to slice: every row reads as
        // just admitted with nothing indexed, a young fleet, and a young
        // fleet slices nothing.
        if facts.affinity.is_empty() {
            return neutral(out);
        }
        // The column is taken once: one entry a candidate, walked by the pool's passes and indexed
        // by a kept row's reads. One shorter than the candidates is a host's mistake and fails
        // here, as an index past its end does.
        let column = &facts.affinity[..candidates.len()];
        let Some(warm) = self.ruled(column) else {
            return neutral(out);
        };
        self.turn::<false>(facts, candidates, kept, out, Feed::Column(column), warm)
    }
}

#[cfg(test)]
#[path = "../../tests/unit/policies/cache_aware/tests/mod.rs"]
mod tests;
