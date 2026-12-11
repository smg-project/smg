//! The `cache_aware` policy's composition and its affinity stages:
//! - `prefix-affinity`: the holders of the request's prefix first, with the match threshold and
//!   the spill gate;
//! - `warmup-slice`: a slice of the misses, and some diverted hits, for a worker with a thin or
//!   young cache;
//! - `kv-pressure`: orders nothing; it configures the fleet gate under which affinity yields to
//!   load.
//!
//! The three read one [`Gates`], so a profile's spill and KV-pressure parameters configure all
//! of them; the slice checks its candidates against the affinity stage's spill gate. What they
//! read of a candidate beyond its row (blocks held, age in the pool, index size) is the affinity
//! column ([`RequestFacts::affinity`]) or the rows the host names in its place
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
            blocks_within, reported_queued_tokens, spill_cutoff, spill_load, spill_stats_with,
            units_within, AffinityFacts, AffinityRows, Candidate, HashKind, LoadReportCutoff,
            LoadRow, Phase, RequestFacts, SpillAcc, SpillStats, TreeMatch, WorkerId,
            TEXT_BYTES_PER_TOKEN,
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
        self.kv_imbalanced_scan(candidates, kept, load)
    }

    #[inline(never)]
    fn kv_imbalanced_scan(
        &self,
        candidates: &[Candidate],
        kept: &[u32],
        load: impl Fn(&Candidate) -> Option<&LoadRow>,
    ) -> bool {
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
        let swing = ceil_nonneg_f32(2.0 * avg.sqrt());
        let price = if self.prefix_margin_tokens == 0 || held_tokens <= 0.0 {
            0.0
        } else {
            ceil_nonneg_f32(held_tokens / self.prefix_margin_tokens as f32)
        };
        (self.abs as f32).min(swing.max(MIN_ABSOLUTE_MARGIN).max(price))
    }

    /// The spill gate at the mean `avg` for a candidate holding
    /// `held_tokens` of the request: the two bounds a pass takes once.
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
    /// Largest integer effective load that stays at or under both bounds of
    /// [`Spill`], so candidate loops compare with one integer test.
    #[inline(always)]
    fn limit(self) -> u32 {
        let limit = if self.rel >= self.abs {
            self.rel
        } else {
            self.abs
        };
        if limit.is_nan() || limit >= u32::MAX as f32 {
            u32::MAX
        } else if limit <= 0.0 {
            0
        } else {
            // Non-negative `f32` truncation toward zero equals `floor`.
            limit as u32
        }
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

/// Narrows `load` by the spill freshness `cutoff`.
#[inline(always)]
fn fresh_spill_load(
    load: impl Fn(&Candidate) -> Option<&LoadRow> + Copy,
    cutoff: LoadReportCutoff,
) -> impl Fn(&Candidate) -> Option<&LoadRow> + Copy {
    move |c| load(c).filter(|_| cutoff.keeps(c))
}

/// Apply drawn-row overrides (`drawn_spill` or legacy `drawn_mean`) over
/// computed pool baselines.
#[inline(always)]
fn resolve_spill_stats(
    drawn_mean: Option<f32>,
    drawn_spill: Option<SpillStats>,
    computed: SpillStats,
) -> SpillStats {
    if let Some(stats) = drawn_spill {
        return stats;
    }
    if let Some(avg) = drawn_mean {
        return SpillStats {
            avg_local: avg,
            avg_reported: computed.avg_reported.map(|_| avg),
            all_reported: computed.all_reported,
            min_backlog: computed.min_backlog,
        };
    }
    computed
}

/// Pool-level spill baselines the spill gate reads: the drawn rows' where the
/// engine set them, else computed over `kept` in one pass.
#[inline(always)]
fn spill_stats(
    drawn_mean: Option<f32>,
    drawn_spill: Option<SpillStats>,
    facts: &RequestFacts<'_>,
    candidates: &[Candidate],
    kept: &[u32],
    load: impl Fn(&Candidate) -> Option<&LoadRow> + Copy,
) -> SpillStats {
    if let Some(stats) = drawn_spill {
        return stats;
    }
    let computed = spill_stats_with(facts, candidates, kept, load);
    resolve_spill_stats(drawn_mean, None, computed)
}

/// Resolve `(has_report, effective_load, queued_tokens)` for one candidate.
#[inline(always)]
fn row_spill_metrics(
    c: &Candidate,
    local: u32,
    load: impl Fn(&Candidate) -> Option<&LoadRow>,
) -> (bool, u32, u64) {
    match load(c) {
        Some(report) => (
            true,
            spill_load(local, report),
            reported_queued_tokens(report),
        ),
        None => (false, local, 0),
    }
}

/// Inline `f32::ceil` for non-negative values (`avg.sqrt()`, token ratio),
/// avoiding a `libm::ceilf` PLT call and integer-conversion saturation checks
/// on the decision hot path. Every finite `f32 >= 2^23` (`8_388_608.0`) is
/// already an exact integer; for `(0, 2^23)` adding and subtracting `2^23`
/// rounds to the nearest integer in two SSE instructions.
#[inline(always)]
fn ceil_nonneg_f32(x: f32) -> f32 {
    const TWO_23: f32 = 8_388_608.0;
    if x <= 0.0 || x >= TWO_23 || x.is_nan() {
        return x;
    }
    let rounded = (x + TWO_23) - TWO_23;
    if rounded < x {
        rounded + 1.0
    } else {
        rounded
    }
}

/// Largest `queued_tokens` that stays at or under the queue-spill gate
/// (`min_backlog + max(held_tokens, DEFAULT_MEAN_PREFILL_TOKENS)`).
#[inline(always)]
fn queue_limit(min_backlog: u64, held_tokens: f32) -> u64 {
    if held_tokens.is_nan() || held_tokens <= DEFAULT_MEAN_PREFILL_TOKENS as f32 {
        return min_backlog.saturating_add(u64::from(DEFAULT_MEAN_PREFILL_TOKENS));
    }
    if held_tokens.is_finite() {
        // `held_tokens > 1024.0 > 0.0`, so truncation toward zero equals `floor`.
        min_backlog.saturating_add(f64::from(held_tokens) as u64)
    } else {
        u64::MAX
    }
}

/// Precomputed integer spill-gate bounds for one held-prefix price under a
/// pool's separated fresh-reporter and local-load baselines.
#[derive(Clone, Copy)]
struct DualLimits {
    reported: u32,
    local_for_reported: u32,
    local_for_unreported: u32,
    queue: u64,
}

impl DualLimits {
    #[inline(always)]
    fn of(gates: &Gates, stats: SpillStats, priced_held: f32, held_tokens: f32) -> Self {
        let reported = stats
            .avg_reported
            .map_or(u32::MAX, |avg| gates.spill(avg, priced_held).limit());
        let local_for_unreported = gates.spill(stats.avg_local, priced_held).limit();
        let local_for_reported = if stats.all_reported {
            u32::MAX
        } else {
            local_for_unreported
        };
        let queue = stats
            .min_backlog
            .map_or(u64::MAX, |mb| queue_limit(mb, held_tokens));
        Self {
            reported,
            local_for_reported,
            local_for_unreported,
            queue,
        }
    }

    #[inline(always)]
    fn allows_count(self, local: u32, has_report: bool, eff: u32) -> bool {
        if has_report {
            (eff <= self.reported) & (local <= self.local_for_reported)
        } else {
            local <= self.local_for_unreported
        }
    }

    #[inline(always)]
    fn allows(self, local: u32, has_report: bool, eff: u32, queued: u64) -> bool {
        if has_report {
            (eff <= self.reported) & (local <= self.local_for_reported) & (queued <= self.queue)
        } else {
            local <= self.local_for_unreported
        }
    }
}

/// Every row scores alike: the stage has nothing to say about this request.
fn neutral(out: &mut [f32]) -> TieBand {
    out.fill(1.0);
    TieBand(0.0)
}

/// The prefix stage's scores where no row is over the spill gate, from the matches the first pass
/// of [`PrefixAffinity::rank`] left in the slots: `1.0` where a slot holds `best` bit for bit (the
/// deepest match, or the one a tempered stage drew), else `0.5`; every row `0.5` where `best` is
/// zero. It reads every slot handed and no row, so the caller hands one slot a kept row. Returns
/// the count of rows written `1.0`.
fn under_gate(out: &mut [f32], best: u32) -> u32 {
    if best == 0 {
        out.fill(0.5);
        return 0;
    }
    let mut ceilings = 0u32;
    for o in out.iter_mut() {
        let deepest = o.to_bits() == best;
        ceilings += u32::from(deepest);
        *o = if deepest { 1.0 } else { 0.5 };
    }
    ceilings
}

/// Pass 2 over packed `out` slots when every row is already known to be under
/// both spill gates and `best > 0`: reads only the low 16-bit match depth and
/// writes `1.0` for `best`, `0.5` otherwise.
#[inline(always)]
fn under_gate_packed(out: &mut [f32], best: u32) -> u32 {
    let mut ceilings = 0u32;
    for o in out.iter_mut() {
        let deepest = (o.to_bits() & 0xFFFF) == best;
        ceilings += u32::from(deepest);
        *o = f32::from_bits(0x3F00_0000 | (u32::from(deepest) << 23));
    }
    ceilings
}

/// Pass 2 over packed `out` slots when `best == 0` and every row is already
/// known to be under the count spill gate: checks only `(bits >> 8) <= q_cap`.
#[inline(never)]
fn score_packed_empty_queue(out: &mut [f32], anyone_q_reqs: u32) {
    let q_cap = anyone_q_reqs.min(0xFF);
    for o in out.iter_mut() {
        let ok = (o.to_bits() >> 8) <= q_cap;
        *o = f32::from_bits(if ok { 0x3F00_0000 } else { 0 });
    }
}

/// Pass 2 over packed `out` slots when `best == 0` (empty column or zero
/// matches): `SHIFT = 0` reads `eff | (queued << 8)` from [`pack_empty`], and
/// `SHIFT = 16` reads the upper half written by [`pack_column`].
#[inline(never)]
fn score_packed_empty<const SHIFT: u32>(out: &mut [f32], anyone_cnt: u32, anyone_q_reqs: u32) {
    let cnt_cap = anyone_cnt.min(0xFF);
    let q_cap = anyone_q_reqs.min(0xFF);
    for o in out.iter_mut() {
        let bits = o.to_bits() >> SHIFT;
        let ok = ((bits & 0xFF) <= cnt_cap) & ((bits >> 8) <= q_cap);
        *o = f32::from_bits(if ok { 0x3F00_0000 } else { 0 });
    }
}

/// Uniform-bound Pass 2 over packed `out` slots (`holder == anyone`, `best > 0`).
/// Encodes `0.0` (`0`), `0.5` (`0x3F00_0000`), and `1.0` (`0x3F80_0000`) via
/// branchless bitmask OR so both the SSE2 loop and scalar tail stay branchless.
#[inline(never)]
fn score_packed_uniform(out: &mut [f32], best: u32, anyone_cnt: u32, anyone_q_reqs: u32) -> u32 {
    let cnt_cap = anyone_cnt.min(0xFF);
    let q_cap = anyone_q_reqs.min(0xFF);
    let mut ceilings = 0u32;
    for o in out.iter_mut() {
        let bits = o.to_bits();
        let ok = (((bits >> 16) & 0xFF) <= cnt_cap) & ((bits >> 24) <= q_cap);
        let deepest = ok & ((bits & 0xFFFF) == best);
        ceilings += u32::from(deepest);
        let base = if ok { 0x3F00_0000u32 } else { 0 };
        let top = if deepest { 0x0080_0000u32 } else { 0 };
        *o = f32::from_bits(base | top);
    }
    ceilings
}

/// Pass 2 over packed `out` slots when `best > 0` and holder bounds differ
/// from non-holder bounds.
#[inline(never)]
fn score_packed_split(
    out: &mut [f32],
    best: u32,
    holder_cnt: u32,
    holder_q_reqs: u32,
    anyone_cnt: u32,
    anyone_q_reqs: u32,
) -> u32 {
    let h_cnt = holder_cnt.min(0xFF);
    let h_q = holder_q_reqs.min(0xFF);
    let a_cnt = anyone_cnt.min(0xFF);
    let a_q = anyone_q_reqs.min(0xFF);
    let mut ceilings = 0u32;
    for o in out.iter_mut() {
        let bits = o.to_bits();
        let eff = (bits >> 16) & 0xFF;
        let q = bits >> 24;
        let is_best = (bits & 0xFFFF) == best;
        let deepest = is_best & (eff <= h_cnt) & (q <= h_q);
        let ok = !is_best & (eff <= a_cnt) & (q <= a_q);
        ceilings += u32::from(deepest);
        *o = if deepest {
            1.0
        } else if ok {
            0.5
        } else {
            0.0
        };
    }
    ceilings
}

/// Compact two-register summary from [`pack_empty`] / [`pack_column`]:
/// `meta` packs `best` (`0..=15`), `min_backlog_reqs` (`16..=23`), and
/// `reported_sum` (`24..=55`), using `u64::MAX` as the `None` sentinel;
/// `hi_eq` holds the bitwise-OR upper bound of `eff | (queued << 8)` when
/// every row stayed in Loop 1 (`min_backlog_reqs > 0`), or `u32::MAX` when
/// Loop 2 ran (where `hi_eq >> 8 == 0x00FF_FFFF` exceeds every possible
/// `anyone_q_reqs <= 256`).
#[derive(Clone, Copy)]
struct PackedSummary {
    meta: u64,
    hi_eq: u32,
}

impl PackedSummary {
    const NONE: Self = Self {
        meta: u64::MAX,
        hi_eq: u32::MAX,
    };
    /// Largest pool length whose `reported_sum` (`<= len * 255`) fits in `u32`
    /// without a per-row overflow check.
    const MAX_ROWS: usize = u32::MAX as usize / 0xFF;

    #[inline(always)]
    const fn new(best: u32, min_backlog_reqs: u32, reported_sum: u32, hi_eq: u32) -> Self {
        Self {
            meta: (best as u64) | ((min_backlog_reqs as u64) << 16) | ((reported_sum as u64) << 24),
            hi_eq,
        }
    }

    #[inline(always)]
    const fn is_some(self) -> bool {
        self.meta != u64::MAX
    }

    #[inline(always)]
    const fn best(self) -> u32 {
        (self.meta & 0xFFFF) as u32
    }

    #[inline(always)]
    const fn min_backlog_reqs(self) -> u32 {
        ((self.meta >> 16) & 0xFF) as u32
    }

    #[inline(always)]
    const fn reported_sum(self) -> u32 {
        (self.meta >> 24) as u32
    }

    #[inline(always)]
    const fn hi_eff(self) -> u32 {
        self.hi_eq & 0xFF
    }

    #[inline(always)]
    const fn hi_q(self) -> u32 {
        self.hi_eq >> 8
    }

    #[inline(always)]
    const fn all_under(self, cnt_limit: u32, q_limit: u32) -> bool {
        self.hi_eff() <= cnt_limit && self.hi_q() <= q_limit
    }
}

/// Small-pool (`kept.len() <= 16`, unpriced) leaf fast path for an empty
/// affinity column: verifies all rows are fresh, complete, and under both
/// `avg * gates_rel` and `min_bl + 1`, then writes `out.fill(0.5)` directly
/// without packing `out` or computing `sqrt`/`ceil`.
#[inline(never)]
fn under_empty_small(
    cutoff_micros: u64,
    candidates: &[Candidate],
    kept: &[u32],
    out: &mut [f32],
    gates_rel: f32,
) -> bool {
    let len = kept.len().min(out.len());
    if len == 0 || len > 16 {
        return false;
    }
    let kept = &kept[..len];
    let mut sum = 0u32;
    let mut min_bl = u32::MAX;
    let mut hi_eff = 0u32;
    let mut hi_q = 0u32;
    for &row in kept {
        let Some(c) = candidates.get(row as usize) else {
            return false;
        };
        let Some(report) = &c.load else {
            return false;
        };
        if (u32::from(report.partial_ranks) | report.waiting_uncached_tokens) != 0
            || c.load_sampled_at_micros < cutoff_micros
        {
            return false;
        }
        let running = report.running;
        let queued = report.queued;
        let Some(reported) = running.checked_add(queued) else {
            return false;
        };
        let eff = c.in_flight.max(reported);
        sum = sum.wrapping_add(eff);
        hi_eff |= eff;
        hi_q |= queued;
        min_bl = min_bl.min(eff - running);
    }
    // `hi_eff <= 2^24` guarantees both exact `hi_eff as f32` and no `sum`
    // overflow (`16 * 2^24 = 2^28 < u32::MAX`).
    if hi_eff <= (1 << 24)
        && hi_q <= min_bl.saturating_add(1)
        && (hi_eff as f32) <= (sum as f32 / len as f32) * gates_rel
    {
        out[..len].fill(0.5);
        return true;
    }
    false
}

/// Small-pool (`kept.len() <= 16`, unpriced) leaf fast path for a non-empty
/// column feed (`Index` or `Merged`): writes raw matches into `out` and
/// finishes via [`under_gate`] when every row stays under `avg * gates_rel`
/// and `min_bl + 1`. Returns `ceilings`, or `u32::MAX` to fall through.
#[inline(never)]
fn under_column_small<const MERGED: bool>(
    cutoff_micros: u64,
    candidates: &[Candidate],
    kept: &[u32],
    out: &mut [f32],
    column: &[AffinityFacts],
    gates_rel: f32,
) -> u32 {
    let len = kept.len().min(out.len());
    if len == 0 || len > 16 || column.len() != candidates.len() {
        return u32::MAX;
    }
    let col = &column[..candidates.len()];
    let kept = &kept[..len];
    let out = &mut out[..len];
    let mut best = 0u32;
    let mut sum = 0u32;
    let mut min_bl = u32::MAX;
    let mut hi_eff = 0u32;
    let mut hi_q = 0u32;
    for (slot, &row) in out.iter_mut().zip(kept) {
        let row = row as usize;
        let Some(c) = candidates.get(row) else {
            return u32::MAX;
        };
        let Some(report) = &c.load else {
            return u32::MAX;
        };
        if (u32::from(report.partial_ranks) | report.waiting_uncached_tokens) != 0
            || c.load_sampled_at_micros < cutoff_micros
        {
            return u32::MAX;
        }
        let held = &col[row];
        let matched = held.overlap_blocks;
        if MERGED && held.predicted_blocks > matched {
            return u32::MAX;
        }
        let running = report.running;
        let queued = report.queued;
        let Some(reported) = running.checked_add(queued) else {
            return u32::MAX;
        };
        let eff = c.in_flight.max(reported);
        *slot = f32::from_bits(matched);
        best = best.max(matched);
        sum = sum.wrapping_add(eff);
        hi_eff |= eff;
        hi_q |= queued;
        min_bl = min_bl.min(eff - running);
    }
    if hi_eff <= (1 << 24)
        && hi_q <= min_bl.saturating_add(1)
        && (hi_eff as f32) <= (sum as f32 / len as f32) * gates_rel
    {
        return under_gate(out, best);
    }
    u32::MAX
}

/// Lean Loop 2 tail for [`pack_empty`] once `min_backlog_reqs` hits `0`:
/// isolated in its own leaf frame so LLVM allocates all pointers in GP
/// registers with zero stack reloads. Continues accumulating `hi_eff` so the
/// caller can skip `sqrt`/`ceil` and count comparisons when all rows satisfy
/// `eff <= avg * rel`.
#[inline(never)]
fn pack_empty_tail(
    cutoff_micros: u64,
    candidates: &[Candidate],
    kept: &[u32],
    out: &mut [f32],
    mut reported_sum: u32,
    mut hi_eff: u32,
) -> PackedSummary {
    let len = kept.len().min(out.len());
    let kept = &kept[..len];
    let out = &mut out[..len];
    for i in 0..len {
        let row = kept[i] as usize;
        let Some(c) = candidates.get(row) else {
            return PackedSummary::NONE;
        };
        let Some(report) = &c.load else {
            return PackedSummary::NONE;
        };
        if (u32::from(report.partial_ranks) | report.waiting_uncached_tokens) != 0
            || c.load_sampled_at_micros < cutoff_micros
        {
            return PackedSummary::NONE;
        }
        let local = c.in_flight;
        let running = report.running;
        let queued = report.queued;
        let eff = local.max(running.wrapping_add(queued));
        if ((running | queued | eff) >> 8) != 0 {
            return PackedSummary::NONE;
        }
        out[i] = f32::from_bits(eff | (queued << 8));
        reported_sum += eff;
        hi_eff |= eff;
    }
    // Upper 24 bits all 1s (`hi_q == 0x00FF_FFFF > 256`) so queue-under checks
    // stay false while `hi_eff` remains exact across the whole pool.
    PackedSummary::new(0, 0, reported_sum, 0xFFFF_FF00 | hi_eff)
}

/// Pure-integer single-pass leaf scan for an empty affinity column
/// (`best == 0`). Ordering `cutoff_micros` first keeps all in-loop inputs in
/// the six System V argument registers; once `min_backlog_reqs` hits `0`,
/// remaining rows tail-call [`pack_empty_tail`] so neither loop spills.
#[inline(never)]
fn pack_empty(
    cutoff_micros: u64,
    candidates: &[Candidate],
    kept: &[u32],
    out: &mut [f32],
) -> PackedSummary {
    let len = kept.len().min(out.len());
    if len == 0 || len > PackedSummary::MAX_ROWS {
        return PackedSummary::NONE;
    }
    let kept = &kept[..len];
    let out = &mut out[..len];
    let mut reported_sum = 0u32;
    let mut min_backlog_reqs = 0xFFu32;
    let mut hi_eq = 0u32;
    for i in 0..len {
        let row = kept[i] as usize;
        let Some(c) = candidates.get(row) else {
            return PackedSummary::NONE;
        };
        let Some(report) = &c.load else {
            return PackedSummary::NONE;
        };
        if (u32::from(report.partial_ranks) | report.waiting_uncached_tokens) != 0
            || c.load_sampled_at_micros < cutoff_micros
        {
            return PackedSummary::NONE;
        }
        let local = c.in_flight;
        let running = report.running;
        let queued = report.queued;
        let eff = local.max(running.wrapping_add(queued));
        if ((running | queued | eff) >> 8) != 0 {
            return PackedSummary::NONE;
        }
        let eq = eff | (queued << 8);
        out[i] = f32::from_bits(eq);
        reported_sum += eff;
        hi_eq |= eq;
        // Since `eff = max(local, running + queued)` with all three <= 255,
        // `queued + local.saturating_sub(running + queued) == eff - running`.
        let bl = eff - running;
        if bl == 0 {
            return pack_empty_tail(
                cutoff_micros,
                candidates,
                &kept[i + 1..],
                &mut out[i + 1..],
                reported_sum,
                hi_eq & 0xFF,
            );
        }
        min_backlog_reqs = min_backlog_reqs.min(bl);
    }
    PackedSummary::new(0, min_backlog_reqs, reported_sum, hi_eq)
}

/// Lean Loop 2 tail for [`pack_column`] once `min_backlog_reqs` hits `0`:
/// isolated in its own leaf frame so LLVM keeps loop pointers in registers.
#[inline(never)]
fn pack_column_tail<const MERGED: bool>(
    cutoff_micros: u64,
    candidates: &[Candidate],
    kept: &[u32],
    out: &mut [f32],
    column: &[AffinityFacts],
    mut best: u32,
    mut reported_sum: u32,
) -> PackedSummary {
    let len = kept.len().min(out.len());
    if column.len() != candidates.len() {
        return PackedSummary::NONE;
    }
    let col = &column[..candidates.len()];
    let kept = &kept[..len];
    let out = &mut out[..len];
    for i in 0..len {
        let row = kept[i] as usize;
        let Some(c) = candidates.get(row) else {
            return PackedSummary::NONE;
        };
        let Some(report) = &c.load else {
            return PackedSummary::NONE;
        };
        if (u32::from(report.partial_ranks) | report.waiting_uncached_tokens) != 0
            || c.load_sampled_at_micros < cutoff_micros
        {
            return PackedSummary::NONE;
        }
        let held = &col[row];
        let matched = held.overlap_blocks;
        if MERGED && held.predicted_blocks > matched {
            return PackedSummary::NONE;
        }
        let local = c.in_flight;
        let running = report.running;
        let queued = report.queued;
        let eff = local.max(running.wrapping_add(queued));
        if ((running | queued | eff) >> 8) != 0 || matched > 0xFFFF {
            return PackedSummary::NONE;
        }
        out[i] = f32::from_bits(matched | ((eff | (queued << 8)) << 16));
        best = best.max(matched);
        reported_sum += eff;
    }
    PackedSummary::new(best, 0, reported_sum, u32::MAX)
}

/// Pure-integer single-pass leaf scan for a non-empty column feed on
/// non-tempered `PrefixAffinity` (`Index` or `Merged`). Ordering
/// `cutoff_micros` first keeps `cutoff_micros`, `candidates`, `kept`, and
/// `out.ptr` in registers; once `min_backlog_reqs` hits `0`, remaining rows
/// tail-call [`pack_column_tail`] so Loop 1 and Loop 2 do not fight for
/// registers.
#[inline(never)]
fn pack_column<const MERGED: bool>(
    cutoff_micros: u64,
    candidates: &[Candidate],
    kept: &[u32],
    out: &mut [f32],
    column: &[AffinityFacts],
) -> PackedSummary {
    let len = kept.len().min(out.len());
    if len == 0 || len > PackedSummary::MAX_ROWS || column.len() != candidates.len() {
        return PackedSummary::NONE;
    }
    let col = &column[..candidates.len()];
    let kept = &kept[..len];
    let out = &mut out[..len];
    let mut best = 0u32;
    let mut reported_sum = 0u32;
    let mut min_backlog_reqs = 0xFFu32;
    let mut hi_eq = 0u32;
    for i in 0..len {
        let row = kept[i] as usize;
        let Some(c) = candidates.get(row) else {
            return PackedSummary::NONE;
        };
        let Some(report) = &c.load else {
            return PackedSummary::NONE;
        };
        if (u32::from(report.partial_ranks) | report.waiting_uncached_tokens) != 0
            || c.load_sampled_at_micros < cutoff_micros
        {
            return PackedSummary::NONE;
        }
        let held = &col[row];
        let matched = held.overlap_blocks;
        if MERGED && held.predicted_blocks > matched {
            return PackedSummary::NONE;
        }
        let local = c.in_flight;
        let running = report.running;
        let queued = report.queued;
        let eff = local.max(running.wrapping_add(queued));
        if ((running | queued | eff) >> 8) != 0 || matched > 0xFFFF {
            return PackedSummary::NONE;
        }
        let eq = eff | (queued << 8);
        out[i] = f32::from_bits(matched | (eq << 16));
        best = best.max(matched);
        reported_sum += eff;
        hi_eq |= eq;
        let bl = eff - running;
        if bl == 0 {
            return pack_column_tail::<MERGED>(
                cutoff_micros,
                candidates,
                &kept[i + 1..],
                &mut out[i + 1..],
                col,
                best,
                reported_sum,
            );
        }
        min_backlog_reqs = min_backlog_reqs.min(bl);
    }
    PackedSummary::new(best, min_backlog_reqs, reported_sum, hi_eq)
}

// ---------------------------------------------------------------- prefix affinity

/// The holders of the request's prefix first: `1.0` for rows holding the deepest match (under
/// `TEMPERED`, the match drawn or the leading decayed standing) under the spill gate, `0.5` for
/// other rows under the gate, `0.0` for the rest; under the fleet KV gate every row alike. A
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
        }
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

    /// Leaves what this pass judges by for the word of the pick
    /// ([`keep_prefix_pass`]). The first stage to judge on a thread keeps
    /// the slot, and a later pass of its own writes over it.
    fn judge(&self, best: u32, stats: SpillStats) {
        keep_prefix_pass(self.id, best, stats);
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
    /// whether anybody holds anything and carries the drawn rows' baselines where the engine set
    /// them; `reads` hands the first pass its reader. Each row's entry is read once: its match
    /// rides the row's slot, bit for bit, to the pass that scores. Returns the band and the count
    /// of rows written the ceiling, which [`Scorer::score_front`] reads; other entries drop it.
    #[expect(
        clippy::too_many_arguments,
        reason = "internal pass helper threading load-report inputs beside the decision slices"
    )]
    #[inline(always)]
    fn rank<R: FnMut(u32) -> AffinityFacts>(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
        feed: Feed<'_>,
        spill_cutoff: Option<LoadReportCutoff>,
        load: impl Fn(&Candidate) -> Option<&LoadRow> + Copy,
        reads: impl FnOnce() -> R,
    ) -> (TieBand, u32) {
        debug_assert_eq!(out.len(), kept.len(), "one score slot a kept row");
        // Single-pass leaf fast path for non-tempered column feeds where
        // every row is complete, fresh, reports queue depth without explicit
        // `waiting_uncached_tokens` or deeper predicted placements, and fits
        // in the packed 32-bit slot. Computing `whole` is deferred to
        // `rank_general`, and Pass 2 (`score_packed`) scores solely from `out`.
        if !TEMPERED {
            if let (Some(cutoff), Feed::Column(column)) = (spill_cutoff, feed) {
                if column.is_empty() {
                    if !kept.is_empty()
                        && kept.len() <= 16
                        && !self.priced(facts)
                        && under_empty_small(
                            cutoff.as_micros(),
                            candidates,
                            kept,
                            out,
                            self.gates.rel,
                        )
                    {
                        return (TieBand(0.0), 0);
                    }
                    let packed = pack_empty(cutoff.as_micros(), candidates, kept, out);
                    if packed.is_some() {
                        let avg_reported = packed.reported_sum() as f32 / kept.len() as f32;
                        let min_backlog_reqs = packed.min_backlog_reqs();
                        let anyone_q_reqs = min_backlog_reqs.saturating_add(1);
                        if self.priced(facts) {
                            self.judge(
                                0,
                                SpillStats {
                                    avg_local: 0.0,
                                    avg_reported: Some(avg_reported),
                                    all_reported: true,
                                    min_backlog: Some(
                                        u64::from(min_backlog_reqs)
                                            * u64::from(DEFAULT_MEAN_PREFILL_TOKENS),
                                    ),
                                },
                            );
                        }
                        // `hi_eff <= avg * rel` already implies every row is
                        // under the count spill gate without `sqrt`/`ceil`.
                        if (packed.hi_eff() as f32) <= avg_reported * self.gates.rel {
                            if packed.hi_q() <= anyone_q_reqs {
                                out.fill(0.5);
                            } else {
                                score_packed_empty_queue(out, anyone_q_reqs);
                            }
                            return (TieBand(0.0), 0);
                        }
                        let anyone_cnt = self.gates.spill(avg_reported, 0.0).limit();
                        if packed.all_under(anyone_cnt, anyone_q_reqs) {
                            out.fill(0.5);
                        } else {
                            score_packed_empty::<0>(out, anyone_cnt, anyone_q_reqs);
                        }
                        return (TieBand(0.0), 0);
                    }
                } else {
                    if !kept.is_empty() && kept.len() <= 16 && !self.priced(facts) {
                        let ceilings = match self.source {
                            AffinitySource::Merged => under_column_small::<true>(
                                cutoff.as_micros(),
                                candidates,
                                kept,
                                out,
                                column,
                                self.gates.rel,
                            ),
                            AffinitySource::Index => under_column_small::<false>(
                                cutoff.as_micros(),
                                candidates,
                                kept,
                                out,
                                column,
                                self.gates.rel,
                            ),
                            AffinitySource::Predictor => u32::MAX,
                        };
                        if ceilings != u32::MAX {
                            return (TieBand(0.0), ceilings);
                        }
                    }
                    let packed = match self.source {
                        AffinitySource::Merged => {
                            pack_column::<true>(cutoff.as_micros(), candidates, kept, out, column)
                        }
                        AffinitySource::Index => {
                            pack_column::<false>(cutoff.as_micros(), candidates, kept, out, column)
                        }
                        AffinitySource::Predictor => PackedSummary::NONE,
                    };
                    if packed.is_some() {
                        let avg_reported = packed.reported_sum() as f32 / kept.len() as f32;
                        let min_backlog_reqs = packed.min_backlog_reqs();
                        let best = packed.best();
                        let anyone_q_reqs = min_backlog_reqs.saturating_add(1);
                        let priced = self.priced(facts);
                        // Fast rel-only under-gate check: skips `sqrt`, `ceil`,
                        // and `Spill::limit` whenever every row stays under
                        // `avg * rel` and `anyone_q_reqs` (since holder bounds
                        // are always >= non-holder bounds).
                        if packed.hi_q() <= anyone_q_reqs
                            && (packed.hi_eff() as f32) <= avg_reported * self.gates.rel
                        {
                            if priced {
                                self.judge(
                                    best,
                                    SpillStats {
                                        avg_local: 0.0,
                                        avg_reported: Some(avg_reported),
                                        all_reported: true,
                                        min_backlog: Some(
                                            u64::from(min_backlog_reqs)
                                                * u64::from(DEFAULT_MEAN_PREFILL_TOKENS),
                                        ),
                                    },
                                );
                            }
                            let ceilings = if best == 0 {
                                out.fill(0.5);
                                0
                            } else {
                                under_gate_packed(out, best)
                            };
                            return (TieBand(0.0), ceilings);
                        }
                        let anyone_cnt = self.gates.spill(avg_reported, 0.0).limit();
                        let (holder_cnt, holder_q_reqs) = if !priced
                            && (facts.phase == Phase::Decode
                                || best.saturating_mul(self.gates.block_size_of(facts))
                                    <= DEFAULT_MEAN_PREFILL_TOKENS)
                        {
                            (anyone_cnt, anyone_q_reqs)
                        } else {
                            let min_backlog = u64::from(min_backlog_reqs)
                                * u64::from(DEFAULT_MEAN_PREFILL_TOKENS);
                            let held_tokens = if facts.phase == Phase::Decode {
                                0.0
                            } else {
                                self.gates.tokens_of(best, facts)
                            };
                            let h_cnt = if priced {
                                self.judge(
                                    best,
                                    SpillStats {
                                        avg_local: 0.0,
                                        avg_reported: Some(avg_reported),
                                        all_reported: true,
                                        min_backlog: Some(min_backlog),
                                    },
                                );
                                if held_tokens > 0.0 {
                                    self.gates.spill(avg_reported, held_tokens).limit()
                                } else {
                                    anyone_cnt
                                }
                            } else {
                                anyone_cnt
                            };
                            let h_q = if held_tokens > DEFAULT_MEAN_PREFILL_TOKENS as f32 {
                                (queue_limit(min_backlog, held_tokens)
                                    / u64::from(DEFAULT_MEAN_PREFILL_TOKENS))
                                .min(u64::from(u32::MAX)) as u32
                            } else {
                                anyone_q_reqs
                            };
                            (h_cnt, h_q)
                        };
                        let ceilings = if packed
                            .all_under(anyone_cnt.min(holder_cnt), anyone_q_reqs.min(holder_q_reqs))
                        {
                            if best == 0 {
                                out.fill(0.5);
                                0
                            } else {
                                under_gate_packed(out, best)
                            }
                        } else if best == 0 {
                            score_packed_empty::<16>(out, anyone_cnt, anyone_q_reqs);
                            0
                        } else if holder_cnt == anyone_cnt && holder_q_reqs == anyone_q_reqs {
                            score_packed_uniform(out, best, anyone_cnt, anyone_q_reqs)
                        } else {
                            score_packed_split(
                                out,
                                best,
                                holder_cnt,
                                holder_q_reqs,
                                anyone_cnt,
                                anyone_q_reqs,
                            )
                        };
                        return (TieBand(0.0), ceilings);
                    }
                }
            }
        }
        let whole = self.gates.whole(facts);
        self.rank_general(facts, candidates, kept, out, feed, whole, load, reads)
    }

    #[inline(never)]
    #[expect(
        clippy::too_many_arguments,
        reason = "out-of-line general ranking path for tempered, named, partial, stale, or wide-range pools"
    )]
    fn rank_general<R: FnMut(u32) -> AffinityFacts>(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
        feed: Feed<'_>,
        whole: Whole,
        load: impl Fn(&Candidate) -> Option<&LoadRow> + Copy,
        reads: impl FnOnce() -> R,
    ) -> (TieBand, u32) {
        let mut best = 0;
        // The shallowest match above zero: read where the stage draws.
        let mut low = u32::MAX;
        if !feed.is_empty() {
            // Any non-empty feed answers for every kept row.
            let mut entry = reads();
            for (o, &i) in out.iter_mut().zip(kept) {
                let matched = self.matched(entry(i), whole);
                *o = f32::from_bits(matched);
                best = best.max(matched);
                if TEMPERED && matched > 0 {
                    low = low.min(matched);
                }
            }
        }
        let acc = SpillAcc::gather_with::<false>(facts, candidates, kept, load);
        // Holders of two matches or more: the one that takes the ceiling
        // is drawn, and what follows reads it as the deepest: the price of
        // the held prefix, and each way the pool is scored.
        if TEMPERED && low < best {
            best = self.drawn(facts, candidates, kept, out, low, best);
        }
        let stats = resolve_spill_stats(feed.drawn_mean(), feed.drawn_spill(), acc.finish());
        // A decode worker prefills nothing again: its held prefix is neither
        // priced in the count margin nor weighed against a waiting queue.
        let held_tokens = if facts.phase == Phase::Decode {
            0.0
        } else {
            self.gates.tokens_of(best, facts)
        };
        let priced_held = if self.priced(facts) {
            self.judge(best, stats);
            held_tokens
        } else {
            0.0
        };
        let all_complete = acc.unreported_count() == 0 && stats.all_reported;
        let uniform_reporting = (acc.reported_count() == 0 && !acc.has_partial()) || all_complete;
        if uniform_reporting {
            let (most_cnt, anyone_cnt) = if acc.reported_count() == 0 {
                (
                    acc.most_unreported(),
                    self.gates.spill(stats.avg_local, 0.0).limit(),
                )
            } else {
                (
                    acc.most_reported(),
                    stats
                        .avg_reported
                        .map_or(u32::MAX, |avg| self.gates.spill(avg, 0.0).limit()),
                )
            };
            let anyone_q = stats
                .min_backlog
                .map_or(u64::MAX, |mb| queue_limit(mb, 0.0));
            if most_cnt <= anyone_cnt && acc.most_queued() <= anyone_q {
                return (TieBand(0.0), under_gate(out, best));
            }
        }
        let anyone = DualLimits::of(&self.gates, stats, 0.0, 0.0);
        if best == 0 {
            for (o, &i) in out.iter_mut().zip(kept) {
                let c = &candidates[i as usize];
                let local = facts.in_flight(c);
                let (has_report, eff, queued) = row_spill_metrics(c, local, load);
                *o = if anyone.allows(local, has_report, eff, queued) {
                    0.5
                } else {
                    0.0
                };
            }
            return (TieBand(0.0), 0);
        }
        let holder = DualLimits::of(&self.gates, stats, priced_held, held_tokens);
        let mut ceilings = 0u32;
        for (o, &i) in out.iter_mut().zip(kept) {
            let c = &candidates[i as usize];
            let local = facts.in_flight(c);
            let (has_report, eff, queued) = row_spill_metrics(c, local, load);
            // Where the deepest match is above zero, the pass above wrote
            // this row's match into its slot.
            if o.to_bits() == best {
                if holder.allows(local, has_report, eff, queued) {
                    ceilings += 1;
                    *o = 1.0;
                } else {
                    *o = 0.0;
                }
            } else {
                *o = if anyone.allows(local, has_report, eff, queued) {
                    0.5
                } else {
                    0.0
                };
            }
        }
        (TieBand(0.0), ceilings)
    }

    /// [`Self::rank`] over the rows a host named behind a draw. They come in the draw's order, and
    /// a processor predicts none of their tests: each entry is found once by a search, both gate
    /// bounds are taken once and tested, and a table chooses the score; a pool read whole keeps
    /// `rank`. Under a temperature the draw weighs every holder, each among the rows
    /// ([`Scorer::weighs_every_holder`]). Only `FRONT` counts the rows written the ceiling.
    #[inline(never)]
    fn rank_drawn<const FRONT: bool>(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
        named: AffinityRows<'_>,
        load: impl Fn(&Candidate) -> Option<&LoadRow> + Copy,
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
        let stats = spill_stats(
            named.mean_in_flight,
            named.drawn_spill.copied(),
            facts,
            candidates,
            kept,
            load,
        );
        let held_tokens = if facts.phase == Phase::Decode {
            0.0
        } else {
            self.gates.tokens_of(best, facts)
        };
        let priced_held = if self.priced(facts) {
            self.judge(best, stats);
            held_tokens
        } else {
            0.0
        };
        let holder = DualLimits::of(&self.gates, stats, priced_held, held_tokens);
        let anyone = DualLimits::of(&self.gates, stats, 0.0, 0.0);
        let mut ceilings = 0u32;
        for (o, &i) in out.iter_mut().zip(kept) {
            let c = &candidates[i as usize];
            let local = facts.in_flight(c);
            let (has_report, eff, queued) = row_spill_metrics(c, local, load);
            // A match above zero was read into this slot.
            let deepest = (best > 0) & (o.to_bits() == best);
            let own = deepest & holder.allows(local, has_report, eff, queued);
            if FRONT {
                ceilings += u32::from(own);
            }
            *o = [0.0, 0.5, 1.0, 1.0][usize::from(own) << 1
                | usize::from(anyone.allows(local, has_report, eff, queued))];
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
        reason = "internal pass helper threading load-report inputs beside the tree match"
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
        load: impl Fn(&Candidate) -> Option<&LoadRow> + Copy,
    ) -> (TieBand, u32) {
        let (units, price) = self.followed(tree, facts.hash_kind);
        let stats = spill_stats(
            named.mean_in_flight,
            named.drawn_spill.copied(),
            facts,
            candidates,
            kept,
            load,
        );
        // A decode worker prefills nothing again: its held prefix is neither
        // priced in the count margin nor weighed against a waiting queue.
        let held_tokens = if facts.phase == Phase::Decode {
            0.0
        } else {
            price
        };
        let priced_held = if self.priced(facts) {
            self.judge(units, stats);
            held_tokens
        } else {
            0.0
        };
        let holder = DualLimits::of(&self.gates, stats, priced_held, held_tokens);
        let anyone = DualLimits::of(&self.gates, stats, 0.0, 0.0);
        let (drawn, mut walk) = (named.drawn(), named.walk());
        let mut ceilings = 0u32;
        for (o, &i) in out.iter_mut().zip(kept) {
            let c = &candidates[i as usize];
            let local = facts.in_flight(c);
            let (has_report, eff, queued) = row_spill_metrics(c, local, load);
            let holds = units > 0 && if drawn { named.names(i) } else { walk.names(i) };
            let own = holds & holder.allows(local, has_report, eff, queued);
            if FRONT {
                ceilings += u32::from(own);
            }
            *o = [0.0, 0.5, 1.0, 1.0][usize::from(own) << 1
                | usize::from(anyone.allows(local, has_report, eff, queued))];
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
        load: impl Fn(&Candidate) -> Option<&LoadRow> + Copy,
        spill_report: impl Fn(&Candidate) -> Option<&LoadRow> + Copy,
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
        for (o, &i) in out.iter_mut().zip(kept) {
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
                if let Some(row) = load(&candidates[i as usize]) {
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
        let stats = spill_stats(
            feed.drawn_mean(),
            feed.drawn_spill(),
            facts,
            candidates,
            kept,
            spill_report,
        );
        let anyone = DualLimits::of(&self.gates, stats, 0.0, 0.0);
        // A decode worker prefills nothing again: its held prefix is neither
        // priced in the count margin nor weighed against a waiting queue.
        let priced = self.priced(facts);
        let is_decode = facts.phase == Phase::Decode;
        let (mut ceilings, mut deepest) = (0u32, 0u32);
        for (o, &i) in out.iter_mut().zip(kept) {
            let candidate = &candidates[i as usize];
            let local = facts.in_flight(candidate);
            let (has_report, eff, queued) = row_spill_metrics(candidate, local, spill_report);
            let slot = o.to_bits();
            let matched = slot & !SPARED;
            let leads = slot > 0 && standing(slot, candidate) == lead;
            // A holder that leads is held to the gate at its own match's
            // price, as the classic policy gates each holder of the group.
            let held_tokens = match tree {
                _ if !leads || is_decode => 0.0,
                Some((_, (_, price))) => price,
                None => self.gates.tokens_of(matched, facts),
            };
            let priced_held = if priced { held_tokens } else { 0.0 };
            let allowed_holder = leads
                && DualLimits::of(&self.gates, stats, priced_held, held_tokens)
                    .allows(local, has_report, eff, queued);
            *o = if allowed_holder {
                ceilings += 1;
                1.0
            } else if anyone.allows(local, has_report, eff, queued) {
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
            self.judge(deepest, stats);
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
        load: impl Fn(&Candidate) -> Option<&LoadRow> + Copy,
    ) -> (TieBand, u32) {
        let (band, ceilings) = self.rank(
            facts,
            candidates,
            kept,
            out,
            Feed::Named(named),
            None,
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
        load: impl Fn(&Candidate) -> Option<&LoadRow> + Copy,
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
    #[expect(
        clippy::too_many_arguments,
        reason = "internal pass helper threading load and spill closures beside the named rows"
    )]
    #[inline(never)]
    fn front_named(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
        named: AffinityRows<'_>,
        load: impl Fn(&Candidate) -> Option<&LoadRow> + Copy,
        spill_report: impl Fn(&Candidate) -> Option<&LoadRow> + Copy,
    ) -> (TieBand, ScoreFront) {
        if self.gates.kv_imbalanced(candidates, kept, load) {
            self.unjudge();
            return (neutral(out), ScoreFront::Unsaid);
        }
        let (band, ceilings) = if self.decays() {
            // One pass of its own, whatever feeds the decision.
            self.rank_decayed(facts, candidates, kept, out, load, spill_report)
        } else {
            self.rank_rows::<true>(facts, candidates, kept, out, named, spill_report)
        };
        let said = if (ceilings as usize) < MAX_TARGETS.min(out.len()) {
            ScoreFront::At(ceilings)
        } else {
            ScoreFront::Unsaid
        };
        (band, said)
    }

    fn said_in(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        row: u32,
        spill_report: impl Fn(&Candidate) -> Option<&LoadRow> + Copy,
    ) -> Overlap {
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
            && judged.is_some_and(|(best, stats)| {
                best == depth
                    && candidates.get(row as usize).is_some_and(|candidate| {
                        let local = facts.in_flight(candidate);
                        let (has_report, eff, queued) =
                            row_spill_metrics(candidate, local, spill_report);
                        let held_tokens = if facts.phase == Phase::Decode {
                            0.0
                        } else {
                            price
                        };
                        let swing = DualLimits::of(&self.gates, stats, 0.0, 0.0);
                        let priced = DualLimits::of(&self.gates, stats, price, held_tokens);
                        !swing.allows_count(local, has_report, eff)
                            && priced.allows(local, has_report, eff, queued)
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

    #[inline(always)]
    #[expect(
        clippy::too_many_arguments,
        reason = "internal front scorer threading optional direct cutoff beside load closures"
    )]
    fn score_front_in(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        asked: &[u32],
        out: &mut [f32],
        load: impl Fn(&Candidate) -> Option<&LoadRow> + Copy,
        spill_cut: Option<LoadReportCutoff>,
        spill_report: impl Fn(&Candidate) -> Option<&LoadRow> + Copy,
    ) -> (TieBand, ScoreFront) {
        if let Some(named) = facts.named_alone() {
            return self.front_named(facts, candidates, asked, out, named, load, spill_report);
        }
        if self.gates.kv_imbalanced(candidates, asked, load) {
            self.unjudge();
            return (neutral(out), ScoreFront::Alike);
        }
        let column = facts.affinity;
        let (band, ceilings) = if self.decays() {
            self.rank_decayed(facts, candidates, asked, out, load, spill_report)
        } else {
            self.rank(
                facts,
                candidates,
                asked,
                out,
                Feed::Column(column),
                spill_cut,
                spill_report,
                || |i: u32| column[i as usize],
            )
        };
        // The values are the ceiling, a half and nothing: every row not
        // counted stands a level or more under the rows that are.
        let said = if ceilings as usize == out.len() {
            ScoreFront::Alike
        } else {
            ScoreFront::At(ceilings)
        };
        (band, said)
    }

    #[inline(never)]
    #[expect(
        clippy::too_many_arguments,
        reason = "internal scorer threading optional direct cutoff beside load closures"
    )]
    fn score_in(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
        load: impl Fn(&Candidate) -> Option<&LoadRow> + Copy,
        spill_cut: Option<LoadReportCutoff>,
        spill_report: impl Fn(&Candidate) -> Option<&LoadRow> + Copy,
    ) -> TieBand {
        if self.gates.kv_imbalanced(candidates, kept, load) {
            self.unjudge();
            return neutral(out);
        }
        if self.decays() {
            // One pass of its own, whatever feeds the decision.
            return self
                .rank_decayed(facts, candidates, kept, out, load, spill_report)
                .0;
        }
        // What the rows hold is taken once a pass: a read by index tests
        // the feed and its bound for every row. The rows a host named
        // answer out of line, so a pass over a column keeps the code it
        // had: one entry a candidate, and a kept row reads its own.
        if let Some(named) = facts.named_alone() {
            return self
                .rank_rows::<false>(facts, candidates, kept, out, named, spill_report)
                .0;
        }
        let column = facts.affinity;
        self.rank(
            facts,
            candidates,
            kept,
            out,
            Feed::Column(column),
            spill_cut,
            spill_report,
            || |i: u32| column[i as usize],
        )
        .0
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

    /// Yes under a temperature, a decay or an accounting time: under each the classic policy reads
    /// holders past a sample's cap, which names the deepest alone. Handed every holder, the stage
    /// takes its draw and decay floor over all, and sees an unreported placement that may be deeper
    /// than any the cap names. Under the fleet's KV gate the profile reads the pool whole whatever
    /// is said here ([`Self::row_wise`]).
    fn weighs_every_holder(&self) -> bool {
        (TEMPERED && (self.temperature > 0.0 || self.accounts)) || self.decays()
    }

    /// A holder of the deepest match, a row under the gate, a row over it.
    fn spread(&self) -> ScoreSpread {
        ScoreSpread::Levels(0.5)
    }

    fn states_overlap(&self) -> bool {
        true
    }

    /// The row's match by the stage's source, of the request's blocks (`Overlap::of` halves both
    /// while the request's is too large), and whether the held prefix's price kept it in front
    /// (never under the fleet's KV gate): a deepest holder of the deciding pass, over the swing's
    /// margin and under the priced one at the baselines that pass judged by. A followed tree's
    /// match is said to the rows it named
    /// ([`OverlapSource::Tree`](crate::engine::OverlapSource::Tree)), a miss to others.
    fn said(&self, facts: &RequestFacts<'_>, candidates: &[Candidate], row: u32) -> Overlap {
        self.said_with_cutoff(facts, candidates, row, LoadReportCutoff::ANY_AGE)
    }

    fn score_front(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        asked: &[u32],
        out: &mut [f32],
    ) -> (TieBand, ScoreFront) {
        self.score_front_with_cutoff(
            facts,
            candidates,
            kept,
            asked,
            out,
            LoadReportCutoff::ANY_AGE,
        )
    }

    fn score(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
    ) -> TieBand {
        self.score_with_cutoff(facts, candidates, kept, out, LoadReportCutoff::ANY_AGE)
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
            // The spill gate reads each row's backend concurrency and waiting
            // queue alongside the KV gate and decay.
            loads: true,
            ..Needs::default()
        }
    }
}

impl<const TEMPERED: bool> ReadsLoad for PrefixAffinity<TEMPERED> {
    fn said_with(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        row: u32,
        load: impl Fn(&Candidate) -> Option<&LoadRow> + Copy,
    ) -> Overlap {
        let spill_cut = spill_cutoff(facts.now_micros, None);
        self.said_in(facts, candidates, row, fresh_spill_load(load, spill_cut))
    }

    fn said_with_cutoff(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        row: u32,
        cutoff: LoadReportCutoff,
    ) -> Overlap {
        let spill_cut = spill_cutoff(facts.now_micros, None).strictest(cutoff);
        self.said_in(facts, candidates, row, |c| spill_cut.load(c))
    }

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
        let spill_cut = spill_cutoff(facts.now_micros, None);
        self.score_front_in(
            facts,
            candidates,
            asked,
            out,
            load,
            None,
            fresh_spill_load(load, spill_cut),
        )
    }

    #[inline(always)]
    fn score_front_with_cutoff(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        _: &[u32],
        asked: &[u32],
        out: &mut [f32],
        cutoff: LoadReportCutoff,
    ) -> (TieBand, ScoreFront) {
        let spill_cut = spill_cutoff(facts.now_micros, None).strictest(cutoff);
        self.score_front_in(
            facts,
            candidates,
            asked,
            out,
            |c| cutoff.load(c),
            Some(spill_cut),
            |c| spill_cut.load(c),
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
        let spill_cut = spill_cutoff(facts.now_micros, None);
        self.score_in(
            facts,
            candidates,
            kept,
            out,
            load,
            None,
            fresh_spill_load(load, spill_cut),
        )
    }

    fn score_with_cutoff(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
        cutoff: LoadReportCutoff,
    ) -> TieBand {
        let spill_cut = spill_cutoff(facts.now_micros, None).strictest(cutoff);
        self.score_in(
            facts,
            candidates,
            kept,
            out,
            |c| cutoff.load(c),
            Some(spill_cut),
            |c| spill_cut.load(c),
        )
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

/// The warm-up slice. One miss in `1 / share` goes to the least-loaded warming worker (thin
/// against the fleet's index level, or young and short of its first blocks), so a returned, new or
/// emptied worker builds a cache; one hit in `divert_every` goes to the least-loaded thin worker
/// though another holds its prefix (shallow hits first, a deep hit only away from a holder with
/// more in flight), each thin worker at most once a window while it has anything in flight. The
/// worker taken scores `1.0`, every other `0.0`; otherwise every row alike. A fleet with no
/// warming worker returns before any counter moves. It warms where the classic policy does: a
/// request with token ids (`score_with`) over a model whose index holds a block, but see `ruled`.
#[derive(Debug)]
pub struct WarmupSlice {
    secs_micros: u64,
    share: f32,
    blocks: u32,
    thin_ratio: f32,
    divert_every: u64,
    miss_share: f32,
    gates: Gates,
    /// Misses the slice saw; every `period`th goes to a warming worker.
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
        spill_report: impl Fn(&Candidate) -> Option<&LoadRow> + Copy,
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
            return self.turn::<true>(
                facts,
                candidates,
                kept,
                out,
                Feed::Named(named),
                warm,
                spill_report,
            );
        }
        self.turn::<false>(
            facts,
            candidates,
            kept,
            out,
            Feed::Named(named),
            warm,
            spill_report,
        )
    }

    /// One pass where somebody warms: the request is a miss the slice may
    /// take or a hit the divert may take, and the row that takes it scores
    /// alone. `DRAWN` is a pass behind a draw: it reads the rows named by a
    /// search and keeps no cursor.
    #[expect(
        clippy::too_many_arguments,
        reason = "internal pass helper threading spill load closure beside the decision slices"
    )]
    #[inline(always)]
    fn turn<const DRAWN: bool>(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
        feed: Feed<'_>,
        warm: Warm<'_>,
        spill_report: impl Fn(&Candidate) -> Option<&LoadRow> + Copy,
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
            self.slice::<DRAWN>(&mut pass, spill_report)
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

    /// The slot of the kept row the slice sends this miss to, if it is due.
    fn slice<const DRAWN: bool>(
        &self,
        pass: &mut Pass<'_>,
        spill_report: impl Fn(&Candidate) -> Option<&LoadRow> + Copy,
    ) -> Option<usize> {
        let stats = spill_stats(
            pass.feed.drawn_mean(),
            pass.feed.drawn_spill(),
            pass.facts,
            pass.candidates,
            pass.kept,
            spill_report,
        );
        let anyone = DualLimits::of(&self.gates, stats, 0.0, 0.0);
        let mut warming = self.warming::<DRAWN>(pass.warm, pass.feed);
        let facts = pass.facts;
        let slot = pass.least_loaded(|i, c, _| {
            if !warming(i) {
                return false;
            }
            let local = facts.in_flight(c);
            let (has_report, eff, queued) = row_spill_metrics(c, local, spill_report);
            anyone.allows(local, has_report, eff, queued)
        })?;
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

    /// The slice sends a miss only to a warming worker under the spill gate
    /// (`Gates::over`), and diverts a deep hit only to a worker with less
    /// in flight than the hit's holder.
    fn balances_load_against_affinity(&self) -> bool {
        true
    }

    /// Row by row, unless the fleet's KV gate is configured: that gate
    /// reads every row. What the stage reads of the pool (its level, who
    /// warms) comes from the host's feed, never from the rows handed.
    fn row_wise(&self) -> bool {
        !self.gates.kv_configured()
    }

    /// Yes: the spill gate holds a warming worker against the mean of the
    /// requests in flight of the rows handed, and a configured KV gate
    /// reads the hottest and the coldest of them.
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
        self.score_front_with_cutoff(
            facts,
            candidates,
            kept,
            asked,
            out,
            LoadReportCutoff::ANY_AGE,
        )
    }

    fn score(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
    ) -> TieBand {
        self.score_with_cutoff(facts, candidates, kept, out, LoadReportCutoff::ANY_AGE)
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

impl WarmupSlice {
    #[inline(always)]
    fn score_in(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
        load: impl Fn(&Candidate) -> Option<&LoadRow> + Copy,
        spill_report: impl Fn(&Candidate) -> Option<&LoadRow> + Copy,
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
            return self.score_named(facts, candidates, kept, out, named, spill_report);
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
        self.turn::<false>(
            facts,
            candidates,
            kept,
            out,
            Feed::Column(column),
            warm,
            spill_report,
        )
    }

    #[inline(always)]
    fn score_front_in(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        asked: &[u32],
        out: &mut [f32],
        load: impl Fn(&Candidate) -> Option<&LoadRow> + Copy,
        spill_report: impl Fn(&Candidate) -> Option<&LoadRow> + Copy,
    ) -> (TieBand, ScoreFront) {
        let band = self.score_in(facts, candidates, asked, out, load, spill_report);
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
        let spill_cut = spill_cutoff(facts.now_micros, None);
        self.score_front_in(
            facts,
            candidates,
            asked,
            out,
            load,
            fresh_spill_load(load, spill_cut),
        )
    }

    #[inline(always)]
    fn score_front_with_cutoff(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        _: &[u32],
        asked: &[u32],
        out: &mut [f32],
        cutoff: LoadReportCutoff,
    ) -> (TieBand, ScoreFront) {
        let spill_cut = spill_cutoff(facts.now_micros, None).strictest(cutoff);
        self.score_front_in(
            facts,
            candidates,
            asked,
            out,
            |c| cutoff.load(c),
            |c| spill_cut.load(c),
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
        let spill_cut = spill_cutoff(facts.now_micros, None);
        self.score_in(
            facts,
            candidates,
            kept,
            out,
            load,
            fresh_spill_load(load, spill_cut),
        )
    }

    fn score_with_cutoff(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
        cutoff: LoadReportCutoff,
    ) -> TieBand {
        let spill_cut = spill_cutoff(facts.now_micros, None).strictest(cutoff);
        self.score_in(
            facts,
            candidates,
            kept,
            out,
            |c| cutoff.load(c),
            |c| spill_cut.load(c),
        )
    }
}

#[cfg(test)]
#[path = "../../tests/unit/policies/cache_aware/tests/mod.rs"]
mod tests;
