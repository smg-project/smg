//! The `cache_aware` policy: how it is composed, and the affinity stages
//! written for it.
//!
//! The affinity stages of a profile: `prefix-affinity` (the holders of the
//! request's prefix, with the match threshold and the spill gate),
//! `warmup-slice` (the slice of misses and the diverted hits a worker with a
//! thin or young cache takes) and `kv-pressure` (the fleet gate under which
//! affinity yields to load). The three read one set of [`Gates`], so a
//! profile's spill and KV-pressure parameters configure all of them: the
//! `kv-pressure` stage orders nothing itself, and the spill gate the slice
//! checks its candidates against is the affinity stage's. What they read of
//! a candidate beyond its row (the request's blocks it holds, its age in the
//! pool, its index size) is the affinity column the host fills beside the
//! rows ([`RequestFacts::affinity`]) or the rows it names in the column's
//! place ([`AffinityRows`]), never the row. A stateful part (the
//! slice's period, the diversion's window per worker) keeps its state behind
//! the lifecycle alone, and no stage allocates per decision.
//!
//! The affinity score is a rank, not a share: the candidates holding the
//! deepest match of the request and under the spill gate come first, the
//! rows under the gate next, the rest last, so the profile's load scorer
//! orders within the group as the expected wait orders among equal holders
//! today. A share-weighted sum cannot hold a deeper holder ahead of a lighter
//! one, which is the rule the preset keeps.

use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering},
    Arc,
};

use parking_lot::Mutex;
use rustc_hash::FxHashMap;

#[cfg(test)]
use crate::engine::view::mean_in_flight;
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
            blocks_within, eval_multi_rank_spill, has_multi_rank_spill, reported_queued_tokens_of,
            spill_backlog, spill_cutoff, spill_load, spill_reading_backlog, spill_reading_eff,
            spill_reading_queued, spill_stats_with, units_within, with_spill_sends, AffinityFacts,
            AffinityRows, Candidate, HashKind, LoadReportCutoff, LoadRow, MultiRankEval,
            NoSpillSends, Phase, RequestFacts, SpillSends, SpillStats, TreeMatch, WorkerId,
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
    tracking::{dispatch_credit::DispatchCredit, lease::Membership},
    Draw,
};

/// How the `cache_aware` policy is composed: its filters, its scorers and its
/// picker.
pub(crate) fn profile() -> ProfileSpec {
    // Affinity first, the expected wait within the group: the slice
    // and the diversion over everything when due, the holder tiers
    // over the load, the fleet gate configuring both. The weights
    // are ranks: each stage's values are 0, 0.5 or 1, so a stage
    // outweighs everything after it.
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

/// A match of at most this many blocks counts as a miss for the slice when
/// it is under half the request: a chat template's head, shared by every
/// holder, which costs less to recompute than keeping a warming worker idle.
const WARMUP_MISS_BLOCKS: u32 = 4;

/// A hit whose deepest match is at most this share of the request is a
/// shallow one: diverting it to a thin worker recomputes little, so these
/// go first.
const DIVERT_SHALLOW_SHARE: f32 = 0.5;

/// A thin worker with requests in flight takes no second diverted hit
/// sooner than this after its last one.
const DIVERT_WINDOW_MICROS: u64 = 2_000_000;

/// Tokens per block when the document names none: the block size of record
/// of the common engines.
const DEFAULT_BLOCK_SIZE: u32 = 16;

/// The matched share under which a request is balanced instead of pinned,
/// when the document names no threshold. The warm-up slice counts a hit as
/// a miss at or under the same share when it names none.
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
    /// A holder loaded past this multiple of the mean in flight (the kept
    /// rows', or the drawn rows' behind a draw) AND past the absolute
    /// margin above it spills.
    pub rel: f32,
    /// The absolute margin's configured part, in requests; the margin is
    /// capped at the larger of the count's natural swing at the mean and
    /// the held prefix's price, and never under four unless this is lower.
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

    /// What a sent prefix's share of the request is taken of
    /// ([`Whole::clears`]): one of the request's blocks and the request's
    /// size, both in the unit the request was counted in ([`units_within`]).
    /// The size is the whole prompt's, not its whole blocks': a prompt that
    /// ends inside a block is larger than they say. It is never under one
    /// block and never under the block hashes the host sent, as
    /// [`Self::request_blocks`] holds its count.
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
    /// [`Spill`], so candidate loops compare with one integer test and no
    /// floating-point instructions.
    #[inline(always)]
    fn limit(self) -> u32 {
        let limit = self.rel.max(self.abs);
        if limit.is_nan() || limit >= u32::MAX as f32 {
            u32::MAX
        } else if limit <= 0.0 {
            0
        } else {
            limit.floor() as u32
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

/// Narrows `load` by the spill freshness `cutoff` with a higher-ranked
/// lifetime bound so callers can pass the closure into `spill_stats` / `rank`.
#[inline(always)]
fn fresh_spill_load(
    load: impl Fn(&Candidate) -> Option<&LoadRow> + Copy,
    cutoff: LoadReportCutoff,
) -> impl Fn(&Candidate) -> Option<&LoadRow> + Copy {
    move |c| load(c).filter(|_| cutoff.keeps(c))
}

/// Pool-level spill baselines the spill gate reads: the drawn rows' where the
/// engine set them ([`AffinityRows::drawn_spill`]), else computed over the kept
/// rows in one pass.
// Forced into the stage's passes with the walk it reads
// ([`spill_stats_with`]): out of line the walk costs a pass a call.
#[expect(
    clippy::too_many_arguments,
    reason = "internal spill-baseline helper threading drawn overrides, load closure, cutoff and dispatch credit"
)]
#[inline(always)]
fn spill_stats<S: SpillSends>(
    drawn_mean: Option<f32>,
    drawn_spill: Option<SpillStats>,
    facts: &RequestFacts<'_>,
    candidates: &[Candidate],
    kept: &[u32],
    load: impl Fn(&Candidate) -> Option<&LoadRow>,
    cutoff: LoadReportCutoff,
    sends: S,
) -> SpillStats {
    if let Some(stats) = drawn_spill {
        return stats;
    }
    if let Some(avg) = drawn_mean {
        let computed = spill_stats_with(facts, candidates, kept, load, cutoff, sends);
        return SpillStats {
            avg_local: avg,
            avg_reported: computed.avg_reported.map(|_| avg),
            all_reported: computed.all_reported,
            min_backlog: computed.min_backlog,
        };
    }
    spill_stats_with(facts, candidates, kept, load, cutoff, sends)
}

/// Resolve `(has_report, eff, queued)` for one candidate under `load`,
/// `spill_cut`, and `sends`, honoring decision-time multi-rank evaluation when
/// `multi_rank` is true.
#[inline(always)]
fn candidate_spill_metrics<S: SpillSends>(
    c: &Candidate,
    local: u32,
    load: impl Fn(&Candidate) -> Option<&LoadRow>,
    spill_cut: LoadReportCutoff,
    sends: S,
    multi_rank: bool,
) -> (bool, u32, u64) {
    if multi_rank {
        match eval_multi_rank_spill(c, spill_cut, sends) {
            MultiRankEval::SingleRank => {}
            MultiRankEval::AllStale => return (false, local, 0),
            MultiRankEval::Fresh(reading) => {
                return (
                    true,
                    spill_reading_eff(local, reading),
                    spill_reading_queued(reading),
                );
            }
        }
    }
    match load(c) {
        Some(report) => {
            let eff = if S::EMPTY {
                local.max(report.running.saturating_add(report.queued))
            } else {
                let since = sends.reqs(c).min(local);
                local.max(
                    report
                        .running
                        .saturating_add(report.queued)
                        .saturating_add(since),
                )
            };
            (true, eff, reported_queued_tokens_of(report))
        }
        None => (false, local, 0),
    }
}

/// Largest `queued_tokens` that stays at or under the queue-spill gate
/// (`min_backlog + max(held_tokens, DEFAULT_MEAN_PREFILL_TOKENS)`),
/// precomputed once per decision so the candidate loop uses one integer
/// comparison with no `f64` conversion.
#[inline(always)]
fn queue_limit(min_backlog: u64, held_tokens: f32) -> u64 {
    let floor = f64::from(held_tokens).max(f64::from(DEFAULT_MEAN_PREFILL_TOKENS));
    if floor.is_finite() {
        min_backlog.saturating_add(floor.floor() as u64)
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

/// The prefix stage's scores over a pool none of whose rows stands over
/// the spill gate, from what the first pass of [`PrefixAffinity::rank`]
/// left in the slots: the ceiling for a row whose slot holds the match
/// `best`, bit for bit, and the half for every other row. `best` is the
/// match that takes the ceiling: the deepest, or the one a tempered stage
/// drew, under which a holder of a deeper match scores the half. A match
/// of zero is nobody's, whatever the slots hold: every row scores the
/// half. Returns the count of the rows written the ceiling. No row is read:
/// the pass walks the slots alone, every slot it is handed, so its caller
/// hands it one slot a kept row.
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

// ---------------------------------------------------------------- prefix affinity

/// The holders of the request's prefix first. A candidate's match is its
/// index overlap at any depth and, when the source reads placements too, a
/// predicted placement whose share of the request clears the threshold. The
/// share is of the whole prompt, as the classic policy takes it: the size
/// of the placement's blocks over the prompt's size. The rows holding the
/// deepest match and under the spill gate score `1.0`, the rows under the
/// gate `0.5`, the rest `0.0`; under the fleet KV gate every row scores
/// alike and the load scorer decides. The values are exact, so the band is
/// zero.
///
/// Rows a lent tree's match named carry the match's own two numbers
/// ([`AffinityRows::tree`]), and the stage reads those in place of the
/// rows' blocks: the share is the match's size over the request's in the
/// tree's unit, nothing rounded to a block, and every row named holds the
/// match alike, though it is under one block.
///
/// Under a temperature (`TEMPERED`) the match that takes the ceiling is
/// drawn among the holders, as the classic policy draws under a selection
/// temperature: a holder weighs `exp((held - deepest) / (spread *
/// temperature))`, `spread` being the deepest match less the shallowest,
/// and the holder drawn names the match. `held` is the match the stage
/// ranks a holder by, in blocks: under a decay the decayed match, as the
/// classic policy's effective score is. Every holder of the
/// match drawn scores as the deepest holders do with no temperature, and
/// the profile's load scorer orders among them. Holders of one match are
/// one group, and the rows a tree's match named hold one match: nothing
/// is drawn among them, nor where nobody holds anything, nor under the
/// fleet KV gate. The draw weighs every holder of the request, as the
/// classic policy reads each holder under its temperature: a stage that
/// draws says so ([`Scorer::weighs_every_holder`]). Its profile keeps its
/// sample and is named every holder. A request named no more of them than
/// the sample is decided behind the draw, where each joins the rows
/// drawn, and a request named more is read whole. A stage with no
/// temperature holds none of this: its passes are the ones it had.
///
/// Under a decay the same type (`TEMPERED`) stands a holder at its match
/// divided by `1 + decay * x`, as the classic policy decays an overlap:
/// `x` is the holder's waiting uncached tokens above the least among the
/// holders that report, in blocks, over the request's blocks. A holder
/// with no report is not decayed. The holders of the highest standing take
/// the ceiling, and under a temperature the standing that leads is drawn:
/// one pass of its own does both (`rank_decayed`). A decay weighs every
/// holder too, and the stage says the same word under one. A stage with
/// no decay holds none of it.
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
    /// The stage reads an accounting time above zero
    /// ([`PrefixAffinityParams::accounting_time`]): read under `TEMPERED`
    /// alone. The time itself is the engine's to read.
    accounts: bool,
    /// Shared post-sample dispatch credit, when the profile carries one:
    /// lets the spill gate include local dispatches made after a worker's
    /// latest load sample without double counting.
    sent: Option<Arc<DispatchCredit>>,
    /// Profile-configured load-report maximum age (ms), capped at
    /// [`SPILL_REPORT_MAX_AGE_MS`](crate::engine::view::SPILL_REPORT_MAX_AGE_MS)
    /// when evaluating decision-time multi-rank spill freshness.
    max_age_ms: Option<u64>,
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

/// The odd number a holder's id is multiplied by where a tempered stage
/// opens the holder's own stream: ids that lie close together open streams
/// that lie apart.
const ID_SPREAD: u64 = 0x9e37_79b9_7f4a_7c15;

/// The bit of a row's slot that says its match takes no decay: under an
/// accounting time, a depth the record states past the index's. No match
/// reaches it.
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
            sent: None,
            max_age_ms: None,
        }
    }

    /// Share the profile's post-sample dispatch credit with the spill gate.
    pub(crate) fn with_sent(mut self, sent: Arc<DispatchCredit>) -> Self {
        self.sent = Some(sent);
        self
    }

    /// Record the profile's configured load-report maximum age (ms) for
    /// decision-time spill freshness.
    pub(crate) fn with_max_age_ms(mut self, max_age_ms: Option<u64>) -> Self {
        self.max_age_ms = max_age_ms;
        self
    }

    /// The match that takes the ceiling under the stage's temperature.
    /// `out` holds each kept row's match, bit for bit. `low` and `best`
    /// are the shallowest and the deepest match above zero, and they
    /// differ. Each holder is keyed by its match's term and one value of a
    /// stream of its own, the stage's stream of the seed under the
    /// holder's id ([`tempered_key`]): the holder of the highest key names
    /// the match. A holder's value turns on no order the rows are asked
    /// in.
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

    /// The blocks of the request a candidate holds by this stage's source,
    /// `whole` being what a predicted placement's share is taken of
    /// ([`Gates::whole`]). Under an accounting time a predicted placement
    /// counts at any share, as a hit of the index does: the classic policy
    /// stands a placement it booked in for the blocks the index holds,
    /// whatever its depth.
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

    /// The stage's scores over the kept rows. `feed` says whether anybody
    /// holds anything and carries the drawn rows' mean where the engine
    /// set one. `reads` hands the first pass its reader: a column's is a
    /// read by index, and the rows a host named are walked beside the kept
    /// rows. A row's entry is read once: its match rides the row's score
    /// slot to the pass that scores, so `out` holds a slot for every kept
    /// row. The first pass reads each row's count in flight beside its
    /// entry: the sum is the mean's, as [`spill_stats_with`] takes it, and
    /// the largest count is tested against the spill gate at no held
    /// prefix, whose margin is the smallest a row is held to. Where it is
    /// not over that gate no row is over its own, and the pool is scored
    /// from its slots alone ([`under_gate`]). Every other pool reads its
    /// rows' counts again: among them a pool whose most loaded row holds
    /// the deepest prefix and stands under its own wider gate. Under a
    /// temperature the match drawn ([`Self::drawn`]) stands for the deepest
    /// in both: it is drawn ahead of the gate's test. One body a
    /// feed, the feed chosen where the body is entered. The rows of a draw
    /// are scored by [`Self::rank_drawn`].
    /// The count of the rows written the ceiling comes back beside the
    /// band: the entry that says the stage's word reads it
    /// ([`Scorer::score_front`]), and an entry that does not carries no
    /// count.
    #[expect(
        clippy::too_many_arguments,
        reason = "internal pass helper threading load-report and post-sample dispatch inputs beside the decision slices"
    )]
    #[inline(always)]
    fn rank<R: FnMut(u32) -> AffinityFacts, S: SpillSends>(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
        feed: Feed<'_>,
        load: impl Fn(&Candidate) -> Option<&LoadRow> + Copy,
        spill_cut: LoadReportCutoff,
        sends: S,
        reads: impl FnOnce() -> R,
    ) -> (TieBand, u32) {
        if feed.is_empty() {
            return self.rank_empty(facts, candidates, kept, out, feed, load, spill_cut, sends);
        }
        if kept.len() <= 64 {
            let mut cache = [0u32; 64];
            self.rank_hits::<true, _, _>(
                facts,
                candidates,
                kept,
                out,
                feed,
                load,
                spill_cut,
                sends,
                reads,
                &mut cache[..kept.len()],
            )
        } else {
            self.rank_hits_large(
                facts, candidates, kept, out, feed, load, spill_cut, sends, reads,
            )
        }
    }

    /// Specialized [`Self::rank`] for empty affinity feeds (misses): packs
    /// `(eff << 20) | queued` directly into `out` during Pass 1 with zero stack
    /// buffer, and skips prefix matching and holder limit calculation entirely.
    #[expect(
        clippy::too_many_arguments,
        reason = "internal pass helper threading load-report and post-sample dispatch inputs beside the decision slices"
    )]
    #[inline(never)]
    fn rank_empty<S: SpillSends>(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
        feed: Feed<'_>,
        load: impl Fn(&Candidate) -> Option<&LoadRow> + Copy,
        spill_cut: LoadReportCutoff,
        sends: S,
    ) -> (TieBand, u32) {
        const PACK_EFF_MAX: u32 = 0xFFF;
        const PACK_QUEUED_MASK: u32 = 0xF_FFFF;
        const PACK_QUEUED_MAX: u64 = PACK_QUEUED_MASK as u64;

        debug_assert_eq!(out.len(), kept.len(), "one score slot a kept row");
        let multi_rank = has_multi_rank_spill();
        let (mut local_sum, mut unreported_count, mut most_unreported) = (0u64, 0usize, 0u32);
        let (mut reported_sum, mut most_reported) = (0u64, 0u32);
        let mut most_queued = 0u64;
        let mut min_backlog = u64::MAX;
        for (o, &row) in out.iter_mut().zip(kept) {
            let candidate = &candidates[row as usize];
            let local = facts.in_flight(candidate);
            local_sum += u64::from(local);
            if multi_rank {
                match eval_multi_rank_spill(candidate, spill_cut, sends) {
                    MultiRankEval::SingleRank => {}
                    MultiRankEval::AllStale => {
                        unreported_count += 1;
                        most_unreported = most_unreported.max(local);
                        *o = f32::from_bits(local << 20);
                        continue;
                    }
                    MultiRankEval::Fresh(reading) => {
                        if reading.all_fresh {
                            let queued = spill_reading_queued(reading);
                            most_queued = most_queued.max(queued);
                            if min_backlog > 0 {
                                min_backlog =
                                    min_backlog.min(spill_reading_backlog(local, reading));
                            }
                            let eff = spill_reading_eff(local, reading);
                            reported_sum += u64::from(eff);
                            most_reported = most_reported.max(eff);
                            *o = f32::from_bits((eff << 20) | (queued as u32));
                        } else {
                            unreported_count += 1;
                            most_unreported = most_unreported.max(local);
                            *o = f32::from_bits(local << 20);
                        }
                        continue;
                    }
                }
            }
            let packed = if let Some(report) = load(candidate) {
                let queued = reported_queued_tokens_of(report);
                most_queued = most_queued.max(queued);
                let eff = if S::EMPTY {
                    let rep = report.running.saturating_add(report.queued);
                    if min_backlog > 0 {
                        let unaccounted = local.saturating_sub(rep);
                        let backlog = queued.saturating_add(
                            u64::from(unaccounted) * u64::from(DEFAULT_MEAN_PREFILL_TOKENS),
                        );
                        min_backlog = min_backlog.min(backlog);
                    }
                    local.max(rep)
                } else {
                    let (since_tokens, since_reqs) = sends.sends(candidate);
                    if min_backlog > 0 {
                        let backlog =
                            spill_backlog(facts, candidate, report, since_tokens, since_reqs);
                        min_backlog = min_backlog.min(backlog);
                    }
                    spill_load(facts, candidate, Some(report), since_reqs)
                };
                reported_sum += u64::from(eff);
                most_reported = most_reported.max(eff);
                (eff << 20) | (queued as u32)
            } else {
                unreported_count += 1;
                most_unreported = most_unreported.max(local);
                local << 20
            };
            *o = f32::from_bits(packed);
        }
        let reported_count = kept.len() - unreported_count;
        let stats = if let Some(drawn) = feed.drawn_spill() {
            drawn
        } else {
            let computed = SpillStats {
                avg_local: if kept.is_empty() {
                    0.0
                } else {
                    local_sum as f32 / kept.len() as f32
                },
                avg_reported: (reported_count > 0)
                    .then(|| reported_sum as f32 / reported_count as f32),
                all_reported: !kept.is_empty() && unreported_count == 0,
                min_backlog: (reported_count > 0).then_some(min_backlog),
            };
            if let Some(avg) = feed.drawn_mean() {
                SpillStats {
                    avg_local: avg,
                    avg_reported: computed.avg_reported.map(|_| avg),
                    all_reported: computed.all_reported,
                    min_backlog: computed.min_backlog,
                }
            } else {
                computed
            }
        };
        if self.priced(facts) {
            self.judge(0, stats);
        }
        let uniform_reporting =
            reported_count == 0 || (unreported_count == 0 && stats.all_reported);
        if uniform_reporting {
            let (most_cnt, anyone_cnt) = if reported_count == 0 {
                (
                    most_unreported,
                    self.gates.spill(stats.avg_local, 0.0).limit(),
                )
            } else {
                (
                    most_reported,
                    stats
                        .avg_reported
                        .map_or(u32::MAX, |avg| self.gates.spill(avg, 0.0).limit()),
                )
            };
            let anyone_queue = stats
                .min_backlog
                .map_or(u64::MAX, |mb| queue_limit(mb, 0.0));
            if most_cnt <= anyone_cnt && most_queued <= anyone_queue {
                out.fill(0.5);
                return (TieBand(0.0), 0);
            }
            if most_cnt <= PACK_EFF_MAX && most_queued <= PACK_QUEUED_MAX {
                let anyone_q = anyone_queue.min(u64::from(u32::MAX)) as u32;
                for o in out.iter_mut() {
                    let packed = o.to_bits();
                    let cnt = packed >> 20;
                    let q = packed & PACK_QUEUED_MASK;
                    *o = if (cnt <= anyone_cnt) & (q <= anyone_q) {
                        0.5
                    } else {
                        0.0
                    };
                }
                return (TieBand(0.0), 0);
            }
        }
        let anyone = DualLimits::of(&self.gates, stats, 0.0, 0.0);
        for (o, &i) in out.iter_mut().zip(kept) {
            let c = &candidates[i as usize];
            let local = facts.in_flight(c);
            let (has_report, eff, queued) =
                candidate_spill_metrics(c, local, load, spill_cut, sends, multi_rank);
            *o = if anyone.allows(local, has_report, eff, queued) {
                0.5
            } else {
                0.0
            };
        }
        (TieBand(0.0), 0)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "out-of-line large-pool helper so small pools do not reserve a 2 KiB stack buffer"
    )]
    #[inline(never)]
    fn rank_hits_large<R: FnMut(u32) -> AffinityFacts, S: SpillSends>(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
        feed: Feed<'_>,
        load: impl Fn(&Candidate) -> Option<&LoadRow> + Copy,
        spill_cut: LoadReportCutoff,
        sends: S,
        reads: impl FnOnce() -> R,
    ) -> (TieBand, u32) {
        if kept.len() <= 512 {
            let mut cache = [0u32; 512];
            self.rank_hits::<true, _, _>(
                facts,
                candidates,
                kept,
                out,
                feed,
                load,
                spill_cut,
                sends,
                reads,
                &mut cache[..kept.len()],
            )
        } else {
            self.rank_hits::<false, _, _>(
                facts,
                candidates,
                kept,
                out,
                feed,
                load,
                spill_cut,
                sends,
                reads,
                &mut [],
            )
        }
    }

    /// Core body of [`Self::rank`] for non-empty affinity feeds: packs
    /// `(eff << 20) | queued` into `cache` (`[u32; 64]` inline for `<= 64`
    /// rows, `[u32; 512]` out of line for `65..=512`, uncached fallback above
    /// `512`) during Pass 1 whenever every count fits in 12 bits (`<= 4,095`)
    /// and every queued token total fits in 20 bits (`<= 1,048,575`), so Pass 2
    /// never re-reads `candidates` or `LoadRow`.
    #[expect(
        clippy::too_many_arguments,
        reason = "internal pass helper threading stack-cached row stats beside the decision slices"
    )]
    #[inline(always)]
    fn rank_hits<const CACHED: bool, R: FnMut(u32) -> AffinityFacts, S: SpillSends>(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
        feed: Feed<'_>,
        load: impl Fn(&Candidate) -> Option<&LoadRow> + Copy,
        spill_cut: LoadReportCutoff,
        sends: S,
        reads: impl FnOnce() -> R,
        cache: &mut [u32],
    ) -> (TieBand, u32) {
        const PACK_EFF_MAX: u32 = 0xFFF;
        const PACK_QUEUED_MASK: u32 = 0xF_FFFF;
        const PACK_QUEUED_MAX: u64 = PACK_QUEUED_MASK as u64;

        debug_assert_eq!(out.len(), kept.len(), "one score slot a kept row");
        if CACHED {
            debug_assert_eq!(cache.len(), kept.len(), "one cache slot a kept row");
        }
        let multi_rank = has_multi_rank_spill();
        let whole = self.gates.whole(facts);
        // Single first pass collects local load sum, unreported count/max,
        // reported effective load sum/max, max queue, and the reporting-only
        // minimum backlog together so we never scan `candidates` a third time.
        let (mut local_sum, mut unreported_count, mut most_unreported) = (0u64, 0usize, 0u32);
        let (mut reported_sum, mut most_reported) = (0u64, 0u32);
        let mut most_queued = 0u64;
        let mut min_backlog = u64::MAX;
        let mut count = |row: u32| -> u32 {
            let candidate = &candidates[row as usize];
            let local = facts.in_flight(candidate);
            local_sum += u64::from(local);
            if multi_rank {
                match eval_multi_rank_spill(candidate, spill_cut, sends) {
                    MultiRankEval::SingleRank => {}
                    MultiRankEval::AllStale => {
                        unreported_count += 1;
                        most_unreported = most_unreported.max(local);
                        return local << 20;
                    }
                    MultiRankEval::Fresh(reading) => {
                        if reading.all_fresh {
                            let queued = spill_reading_queued(reading);
                            most_queued = most_queued.max(queued);
                            if min_backlog > 0 {
                                min_backlog =
                                    min_backlog.min(spill_reading_backlog(local, reading));
                            }
                            let eff = spill_reading_eff(local, reading);
                            reported_sum += u64::from(eff);
                            most_reported = most_reported.max(eff);
                            return (eff << 20) | (queued as u32);
                        }
                        unreported_count += 1;
                        most_unreported = most_unreported.max(local);
                        return local << 20;
                    }
                }
            }
            if let Some(report) = load(candidate) {
                let queued = reported_queued_tokens_of(report);
                most_queued = most_queued.max(queued);
                let eff = if S::EMPTY {
                    let rep = report.running.saturating_add(report.queued);
                    if min_backlog > 0 {
                        let unaccounted = local.saturating_sub(rep);
                        let backlog = queued.saturating_add(
                            u64::from(unaccounted) * u64::from(DEFAULT_MEAN_PREFILL_TOKENS),
                        );
                        min_backlog = min_backlog.min(backlog);
                    }
                    local.max(rep)
                } else {
                    let (since_tokens, since_reqs) = sends.sends(candidate);
                    if min_backlog > 0 {
                        let backlog =
                            spill_backlog(facts, candidate, report, since_tokens, since_reqs);
                        min_backlog = min_backlog.min(backlog);
                    }
                    spill_load(facts, candidate, Some(report), since_reqs)
                };
                reported_sum += u64::from(eff);
                most_reported = most_reported.max(eff);
                (eff << 20) | (queued as u32)
            } else {
                unreported_count += 1;
                most_unreported = most_unreported.max(local);
                local << 20
            }
        };
        let mut best = 0;
        // The shallowest match above zero: read where the stage draws.
        let mut low = u32::MAX;
        // Each row's entry is read once: its match rides the row's score slot,
        // bit for bit, to the pass that scores.
        let mut entry = reads();
        if CACHED {
            for ((slot, o), &i) in cache.iter_mut().zip(out.iter_mut()).zip(kept) {
                let matched = self.matched(entry(i), whole);
                *o = f32::from_bits(matched);
                best = best.max(matched);
                if TEMPERED && matched > 0 {
                    low = low.min(matched);
                }
                *slot = count(i);
            }
        } else {
            for (o, &i) in out.iter_mut().zip(kept) {
                let matched = self.matched(entry(i), whole);
                *o = f32::from_bits(matched);
                best = best.max(matched);
                if TEMPERED && matched > 0 {
                    low = low.min(matched);
                }
                let _ = count(i);
            }
        }
        let reported_count = kept.len() - unreported_count;
        // Holders of two matches or more: the one that takes the ceiling
        // is drawn, and what follows reads it as the deepest: the price of
        // the held prefix, and each way the pool is scored.
        if TEMPERED && low < best {
            best = self.drawn(facts, candidates, kept, out, low, best);
        }
        let stats = if let Some(drawn) = feed.drawn_spill() {
            drawn
        } else {
            let computed = SpillStats {
                avg_local: if kept.is_empty() {
                    0.0
                } else {
                    local_sum as f32 / kept.len() as f32
                },
                avg_reported: (reported_count > 0)
                    .then(|| reported_sum as f32 / reported_count as f32),
                all_reported: !kept.is_empty() && unreported_count == 0,
                min_backlog: (reported_count > 0).then_some(min_backlog),
            };
            if let Some(avg) = feed.drawn_mean() {
                SpillStats {
                    avg_local: avg,
                    avg_reported: computed.avg_reported.map(|_| avg),
                    all_reported: computed.all_reported,
                    min_backlog: computed.min_backlog,
                }
            } else {
                computed
            }
        };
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
        // Homogeneous fleets (every row reported freshly, or none reported)
        // need only a single count limit (one `sqrt` instead of two) and skip
        // recomputing holder count limits whenever the prefix is unpriced.
        let uniform_reporting =
            reported_count == 0 || (unreported_count == 0 && stats.all_reported);
        if uniform_reporting {
            let (most_cnt, anyone_cnt) = if reported_count == 0 {
                (
                    most_unreported,
                    self.gates.spill(stats.avg_local, 0.0).limit(),
                )
            } else {
                (
                    most_reported,
                    stats
                        .avg_reported
                        .map_or(u32::MAX, |avg| self.gates.spill(avg, 0.0).limit()),
                )
            };
            let anyone_queue = stats
                .min_backlog
                .map_or(u64::MAX, |mb| queue_limit(mb, 0.0));
            // Both count and queue gates are strictest at zero held prefix: where
            // the most loaded and most queued rows stay under those bounds on a
            // homogeneous pool, no row can trip either gate at any held prefix.
            if most_cnt <= anyone_cnt && most_queued <= anyone_queue {
                return (TieBand(0.0), under_gate(out, best));
            }
            if CACHED && most_cnt <= PACK_EFF_MAX && most_queued <= PACK_QUEUED_MAX {
                let anyone_q = anyone_queue.min(u64::from(u32::MAX)) as u32;
                if best == 0 {
                    for (o, &packed) in out.iter_mut().zip(cache.iter()) {
                        let cnt = packed >> 20;
                        let q = packed & PACK_QUEUED_MASK;
                        *o = if (cnt <= anyone_cnt) & (q <= anyone_q) {
                            0.5
                        } else {
                            0.0
                        };
                    }
                    return (TieBand(0.0), 0);
                }
                let holder_cnt = if priced_held > 0.0 {
                    if reported_count == 0 {
                        self.gates.spill(stats.avg_local, priced_held).limit()
                    } else {
                        stats
                            .avg_reported
                            .map_or(u32::MAX, |avg| self.gates.spill(avg, priced_held).limit())
                    }
                } else {
                    anyone_cnt
                };
                let holder_q = stats
                    .min_backlog
                    .map_or(u64::MAX, |mb| queue_limit(mb, held_tokens))
                    .min(u64::from(u32::MAX)) as u32;
                let mut ceilings = 0u32;
                if holder_cnt == anyone_cnt && holder_q == anyone_q {
                    for (o, &packed) in out.iter_mut().zip(cache.iter()) {
                        let ok = ((packed >> 20) <= anyone_cnt)
                            & ((packed & PACK_QUEUED_MASK) <= anyone_q);
                        let deepest = ok & (o.to_bits() == best);
                        ceilings += u32::from(deepest);
                        *o = if deepest {
                            1.0
                        } else if ok {
                            0.5
                        } else {
                            0.0
                        };
                    }
                } else {
                    for (o, &packed) in out.iter_mut().zip(cache.iter()) {
                        let cnt = packed >> 20;
                        let q = packed & PACK_QUEUED_MASK;
                        let deepest = (o.to_bits() == best) & (cnt <= holder_cnt) & (q <= holder_q);
                        let ok = deepest | ((cnt <= anyone_cnt) & (q <= anyone_q));
                        ceilings += u32::from(deepest);
                        *o = if deepest {
                            1.0
                        } else if ok {
                            0.5
                        } else {
                            0.0
                        };
                    }
                }
                return (TieBand(0.0), ceilings);
            }
        }
        let anyone = DualLimits::of(&self.gates, stats, 0.0, 0.0);
        if best == 0 {
            for (o, &i) in out.iter_mut().zip(kept) {
                let c = &candidates[i as usize];
                let local = facts.in_flight(c);
                let (has_report, eff, queued) =
                    candidate_spill_metrics(c, local, load, spill_cut, sends, multi_rank);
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
            let (has_report, eff, queued) =
                candidate_spill_metrics(c, local, load, spill_cut, sends, multi_rank);
            // Where the deepest match is above zero, the pass above wrote
            // this row's match into its slot.
            if o.to_bits() == best && holder.allows(local, has_report, eff, queued) {
                ceilings += 1;
                *o = 1.0;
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

    /// The stage's scores behind a draw, as [`Self::rank`] says them over
    /// the rows a host named. The rows come in the draw's order, and no
    /// test of a row is one a processor predicts: each row's entry is
    /// found once, by a search (its match rides the row's score slot, bit
    /// for bit, to the pass that scores), the spill gate's bounds are
    /// taken once and both tested, and the score is chosen by a table. A
    /// pool read whole keeps [`Self::rank`]: its rows come in the host's
    /// order decision after decision, its tests are predicted, and this
    /// body costs it more instructions a row. Under a temperature the
    /// match that takes the ceiling is drawn as that pass draws it
    /// ([`Self::drawn`]): every holder joined the rows drawn
    /// ([`Scorer::weighs_every_holder`]), so the draw weighs each. Out of
    /// line, apart from [`Self::rank_named`]: in one function with the
    /// passes of a pool read whole, a pass behind a draw costs more
    /// instructions. `FRONT` is the entry that says the stage's word
    /// ([`Self::front_named`]): its pass counts the rows it writes the
    /// ceiling, and the plain entry's pass holds no count.
    #[expect(
        clippy::too_many_arguments,
        reason = "internal pass helper threading load-report and post-sample dispatch inputs beside the drawn rows"
    )]
    #[inline(never)]
    fn rank_drawn<const FRONT: bool, S: SpillSends>(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
        named: AffinityRows<'_>,
        load: impl Fn(&Candidate) -> Option<&LoadRow> + Copy,
        spill_cut: LoadReportCutoff,
        sends: S,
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
            named.drawn_spill(),
            facts,
            candidates,
            kept,
            load,
            spill_cut,
            sends,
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
        let multi_rank = has_multi_rank_spill();
        let mut ceilings = 0u32;
        for (o, &i) in out.iter_mut().zip(kept) {
            let candidate = &candidates[i as usize];
            let local = facts.in_flight(candidate);
            let (has_report, eff, queued) =
                candidate_spill_metrics(candidate, local, load, spill_cut, sends, multi_rank);
            // A match above zero was read into this slot.
            let deepest = (best > 0) & (o.to_bits() == best);
            let own = deepest & holder.allows(local, has_report, eff, queued);
            let under = anyone.allows(local, has_report, eff, queued);
            if FRONT {
                ceilings += u32::from(own);
            }
            *o = [0.0, 0.5, 1.0, 1.0][usize::from(own) << 1 | usize::from(under)];
        }
        (TieBand(0.0), ceilings)
    }

    /// A lent tree's match as this stage reads it ([`AffinityRows::tree`]):
    /// how much every row the match named holds, in the tree's unit, and
    /// that prefix's price in tokens. The match is followed where the
    /// source reads placements and its share of the request is over the
    /// threshold ([`TreeMatch::clears`]): the two counts divided, nothing
    /// rounded to a block, as the classic policy tests a tree's match.
    /// Where it is not followed nobody holds anything. The pass that scores
    /// and the word of the pick both read here.
    ///
    /// A match its maker says is priced by its whole count
    /// ([`TreeMatch::counted`]) is priced so: a head a placement map holds,
    /// which the classic policy prices by its boundary's tokens. Such a
    /// count is in tokens whatever the request's hash kind, so nothing
    /// converts it.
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

    /// The stage's scores over the rows a lent tree's match named, as the
    /// classic policy reads a tree's match: where the match is followed
    /// ([`Self::followed`]) every row named holds it alike, whatever its
    /// whole blocks, and scores `1.0` under the spill gate at the match's
    /// price. One pass: the deepest match is the tree's, and no row's
    /// entry is read. Behind a draw each row is looked for by a search, as
    /// [`Self::rank_drawn`] reads, and a pool read whole walks the holders
    /// beside its rows; the score is chosen by that body's table. Out of
    /// line, as [`Self::rank_named`] is: the passes over any other naming
    /// keep the code they had. `FRONT` counts the rows written the
    /// ceiling, as [`Self::rank_drawn`] says.
    #[expect(
        clippy::too_many_arguments,
        reason = "internal pass helper threading load-report and post-sample dispatch inputs beside the tree match"
    )]
    #[inline(never)]
    fn rank_tree<const FRONT: bool, S: SpillSends>(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
        named: AffinityRows<'_>,
        tree: TreeMatch,
        load: impl Fn(&Candidate) -> Option<&LoadRow> + Copy,
        spill_cut: LoadReportCutoff,
        sends: S,
    ) -> (TieBand, u32) {
        let (units, price) = self.followed(tree, facts.hash_kind);
        let stats = spill_stats(
            named.mean_in_flight,
            named.drawn_spill(),
            facts,
            candidates,
            kept,
            load,
            spill_cut,
            sends,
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
            price
        } else {
            0.0
        };
        let holder = DualLimits::of(&self.gates, stats, priced_held, held_tokens);
        let anyone = DualLimits::of(&self.gates, stats, 0.0, 0.0);
        let (drawn, mut walk) = (named.drawn(), named.walk());
        let multi_rank = has_multi_rank_spill();
        let mut ceilings = 0u32;
        for (o, &i) in out.iter_mut().zip(kept) {
            let candidate = &candidates[i as usize];
            let local = facts.in_flight(candidate);
            let (has_report, eff, queued) =
                candidate_spill_metrics(candidate, local, load, spill_cut, sends, multi_rank);
            let holds = units > 0 && if drawn { named.names(i) } else { walk.names(i) };
            let own = holds & holder.allows(local, has_report, eff, queued);
            let under = anyone.allows(local, has_report, eff, queued);
            if FRONT {
                ceilings += u32::from(own);
            }
            *o = [0.0, 0.5, 1.0, 1.0][usize::from(own) << 1 | usize::from(under)];
        }
        (TieBand(0.0), ceilings)
    }

    /// The stage's scores under a decay, whatever feeds the decision. A
    /// holder stands at its match divided by `1 + decay * x`: `x` is the
    /// holder's waiting uncached tokens above the least among the holders
    /// that report, in blocks, over the request's blocks. A holder with no
    /// report is not decayed, and where no holder reports nobody is. It is
    /// how the classic policy decays an overlap (`apply_overlap_decay`,
    /// `model_gateway/src/policies/cache_aware.rs`), in that policy's
    /// order of operations and in double precision: two holders stand
    /// alike here where they do there. The rows a lent tree's match named
    /// stand at one each before the decay, as that policy stands them.
    ///
    /// The holders of the highest standing take the ceiling, each within
    /// the spill gate at the price of its own match. Under a temperature
    /// the standing that leads is drawn: a holder weighs by its standing
    /// as [`Self::drawn`] weighs it by its match, from the same stream.
    ///
    /// Out of line and plain: four passes over the kept rows at most, a
    /// holder's report read in each. A stage with no decay never comes
    /// here.
    #[expect(
        clippy::too_many_arguments,
        reason = "internal pass helper threading decay load, fresh spill load and post-sample dispatch inputs"
    )]
    #[inline(never)]
    fn rank_decayed<S: SpillSends>(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
        load: impl Fn(&Candidate) -> Option<&LoadRow>,
        spill_report: impl Fn(&Candidate) -> Option<&LoadRow> + Copy,
        spill_cut: LoadReportCutoff,
        sends: S,
    ) -> (TieBand, u32) {
        debug_assert_eq!(out.len(), kept.len(), "one score slot a kept row");
        let feed = facts.feed();
        // A lent tree's match as the stage follows it: every row it names
        // holds it alike, and no row's own entry is read.
        let tree = facts
            .named_alone()
            .and_then(|named| Some((named, self.followed(named.tree?, facts.hash_kind))));
        let whole = self.gates.whole(facts);
        // Each kept row's match into its slot, bit for bit, and the least
        // backlog among the holders that report. Under an accounting time a
        // depth the record states past the index's is a placement the
        // engines have not reported. It takes no decay, and the worker
        // sets the floor by what the index holds of it alone.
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
        // The standing that takes the ceiling: the highest, or the one a
        // temperature draws among holders of two standings or more.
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
            spill_cut,
            sends,
        );
        let anyone = DualLimits::of(&self.gates, stats, 0.0, 0.0);
        // A decode worker prefills nothing again: its held prefix is neither
        // priced in the count margin nor weighed against a waiting queue.
        let decode = facts.phase == Phase::Decode;
        let priced = self.priced(facts);
        let multi_rank = has_multi_rank_spill();
        let (mut ceilings, mut deepest) = (0u32, 0u32);
        for (o, &i) in out.iter_mut().zip(kept) {
            let candidate = &candidates[i as usize];
            let local = facts.in_flight(candidate);
            let (has_report, eff, queued) = candidate_spill_metrics(
                candidate,
                local,
                spill_report,
                spill_cut,
                sends,
                multi_rank,
            );
            let slot = o.to_bits();
            let matched = slot & !SPARED;
            let leads = slot > 0 && standing(slot, candidate) == lead;
            // A holder that leads is held to the gate at its own match's
            // price, as the classic policy gates each holder of the group.
            let held_tokens = match tree {
                _ if !(leads && !decode) => 0.0,
                Some((_, (_, price))) => price,
                None => self.gates.tokens_of(matched, facts),
            };
            let priced_held = if priced { held_tokens } else { 0.0 };
            let holder = DualLimits::of(&self.gates, stats, priced_held, held_tokens);
            *o = if leads && holder.allows(local, has_report, eff, queued) {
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

    /// The stage's scores over the rows a host named, the pool read whole:
    /// a holder reads its depth, and the first pass walks the holders
    /// beside the kept rows. The rows behind a draw and the rows of a lent
    /// tree's match do not come here: their one caller hands them to
    /// [`Self::rank_drawn`] and to [`Self::rank_tree`]. Out of line: see
    /// [`Scorer::score`] of this stage. `FRONT` hands back the count of
    /// the rows written the ceiling, as [`Self::rank_drawn`] says.
    #[expect(
        clippy::too_many_arguments,
        reason = "internal pass helper threading load-report and post-sample dispatch inputs beside the named rows"
    )]
    #[inline(never)]
    fn rank_named<const FRONT: bool, S: SpillSends>(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
        named: AffinityRows<'_>,
        load: impl Fn(&Candidate) -> Option<&LoadRow> + Copy,
        spill_cut: LoadReportCutoff,
        sends: S,
    ) -> (TieBand, u32) {
        let (band, ceilings) = self.rank(
            facts,
            candidates,
            kept,
            out,
            Feed::Named(named),
            load,
            spill_cut,
            sends,
            || {
                let mut walk = named.walk();
                move |i: u32| walk.entry(i)
            },
        );
        (band, if FRONT { ceilings } else { 0 })
    }

    /// The stage's scores over the rows a host named, by their naming.
    /// The rows of a lent tree's match are scored by the match's own two
    /// numbers, any other naming by what each row holds. Behind a draw
    /// the rows stand in the draw's order: each is read by a search,
    /// once, and no cursor is kept. The count of the rows written the
    /// ceiling comes back beside the band where `FRONT`, and zero where
    /// not.
    #[expect(
        clippy::too_many_arguments,
        reason = "internal pass helper threading load-report and post-sample dispatch inputs beside the named rows"
    )]
    #[inline(always)]
    fn rank_rows<const FRONT: bool, S: SpillSends>(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
        named: AffinityRows<'_>,
        load: impl Fn(&Candidate) -> Option<&LoadRow> + Copy,
        spill_cut: LoadReportCutoff,
        sends: S,
    ) -> (TieBand, u32) {
        match named.tree {
            Some(tree) => self.rank_tree::<FRONT, _>(
                facts, candidates, kept, out, named, tree, load, spill_cut, sends,
            ),
            None if named.drawn() => self.rank_drawn::<FRONT, _>(
                facts, candidates, kept, out, named, load, spill_cut, sends,
            ),
            None => self.rank_named::<FRONT, _>(
                facts, candidates, kept, out, named, load, spill_cut, sends,
            ),
        }
    }

    /// The front's answer over the rows a host named: the scores of the
    /// plain entry and the stage's word of them. The stage says its count
    /// of the rows at the ceiling only where the count is under a
    /// decision's targets ([`MAX_TARGETS`]) and not every row. A decision
    /// by rank puts so few rows in front only for a caller of the first
    /// target, who would read the word off the scores
    /// ([`ScoreFront::of`]), and asks a caller of more as if nothing were
    /// said. A count of the targets or more, and rows that stand alike,
    /// stay unsaid: said, they would change which rows a caller of more
    /// is asked of. Under the fleet's KV gate every row stands alike. Out
    /// of line, so the pass over a column keeps the code it had.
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
        let spill_cut = spill_cutoff(facts.now_micros, self.max_age_ms);
        let spill_report = fresh_spill_load(load, spill_cut);
        let (band, ceilings) = with_spill_sends!(self.sent.as_deref(), facts, |sends| {
            if self.decays() {
                // One pass of its own, whatever feeds the decision.
                self.rank_decayed(
                    facts,
                    candidates,
                    kept,
                    out,
                    load,
                    spill_report,
                    spill_cut,
                    sends,
                )
            } else {
                self.rank_rows::<true, _>(
                    facts,
                    candidates,
                    kept,
                    out,
                    named,
                    spill_report,
                    spill_cut,
                    sends,
                )
            }
        });
        let said = if (ceilings as usize) < MAX_TARGETS.min(out.len()) {
            ScoreFront::At(ceilings)
        } else {
            ScoreFront::Unsaid
        };
        (band, said)
    }
    /// Score the front column with a concrete `load` closure and `sends`
    /// lookup; split into a helper so the `ActiveSpillSends` arms stay out of
    /// line from the hot `NoSpillSends` path.
    #[expect(
        clippy::too_many_arguments,
        reason = "internal front-scoring dispatch helper"
    )]
    #[inline(always)]
    fn score_front_column<S: SpillSends>(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        asked: &[u32],
        out: &mut [f32],
        load: impl Fn(&Candidate) -> Option<&LoadRow> + Copy,
        spill_report: impl Fn(&Candidate) -> Option<&LoadRow> + Copy,
        spill_cut: LoadReportCutoff,
        sends: S,
    ) -> (TieBand, u32) {
        let column = facts.affinity;
        if self.decays() {
            self.rank_decayed(
                facts,
                candidates,
                asked,
                out,
                load,
                spill_report,
                spill_cut,
                sends,
            )
        } else {
            self.rank(
                facts,
                candidates,
                asked,
                out,
                Feed::Column(column),
                spill_report,
                spill_cut,
                sends,
                || |i: u32| column[i as usize],
            )
        }
    }

    #[inline(never)]
    fn score_front_column_active(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        asked: &[u32],
        out: &mut [f32],
        load: impl Fn(&Candidate) -> Option<&LoadRow> + Copy,
        spill_cut: LoadReportCutoff,
    ) -> (TieBand, u32) {
        let spill_report = fresh_spill_load(load, spill_cut);
        with_spill_sends!(self.sent.as_deref(), facts, |sends| {
            self.score_front_column(
                facts,
                candidates,
                asked,
                out,
                load,
                spill_report,
                spill_cut,
                sends,
            )
        })
    }

    /// Score a whole pass with a concrete `load` closure and `sends` lookup.
    #[expect(
        clippy::too_many_arguments,
        reason = "internal whole-pass dispatch helper"
    )]
    #[inline(always)]
    fn score_whole_pass<S: SpillSends>(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
        load: impl Fn(&Candidate) -> Option<&LoadRow> + Copy,
        spill_report: impl Fn(&Candidate) -> Option<&LoadRow> + Copy,
        spill_cut: LoadReportCutoff,
        sends: S,
    ) -> TieBand {
        if self.decays() {
            return self
                .rank_decayed(
                    facts,
                    candidates,
                    kept,
                    out,
                    load,
                    spill_report,
                    spill_cut,
                    sends,
                )
                .0;
        }
        if let Some(named) = facts.named_alone() {
            return self
                .rank_rows::<false, _>(
                    facts,
                    candidates,
                    kept,
                    out,
                    named,
                    spill_report,
                    spill_cut,
                    sends,
                )
                .0;
        }
        let column = facts.affinity;
        self.rank(
            facts,
            candidates,
            kept,
            out,
            Feed::Column(column),
            spill_report,
            spill_cut,
            sends,
            || |i: u32| column[i as usize],
        )
        .0
    }

    #[inline(never)]
    fn score_whole_pass_active(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
        load: impl Fn(&Candidate) -> Option<&LoadRow> + Copy,
        spill_cut: LoadReportCutoff,
    ) -> TieBand {
        let spill_report = fresh_spill_load(load, spill_cut);
        with_spill_sends!(self.sent.as_deref(), facts, |sends| {
            self.score_whole_pass(
                facts,
                candidates,
                kept,
                out,
                load,
                spill_report,
                spill_cut,
                sends,
            )
        })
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

    /// Yes where the stage draws under a temperature or decays under a
    /// decay: each weighs every holder of the request, as the classic
    /// policy reads each holder under its selection temperature and under
    /// its decay, and a sample's cap names the deepest holders alone.
    /// Behind a draw the stage is then handed every holder beside the
    /// rows drawn, and takes its draw and its decay's floor over them.
    /// Yes under an accounting time too: a placement the engines have not
    /// reported may be deeper than every holder a sample's cap names, and
    /// the classic policy reads its sample beside the holders under its
    /// accounting. The stage is then handed each worker the index or the
    /// record of sent prefixes names for the request.
    /// Under the fleet's KV gate the stage is not row-wise
    /// ([`Self::row_wise`]): its profile then reads the pool whole,
    /// whatever is said here.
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

    fn dispatch_credit(&self) -> Option<&Arc<DispatchCredit>> {
        self.sent.as_ref()
    }

    fn reads_outstanding_sends(&self) -> bool {
        self.sent.is_some()
    }

    /// The row's match by the stage's source, of the request's blocks, and
    /// whether the held prefix's price kept the row in front: it is a
    /// deepest holder of the pass that decided, and at the mean that pass
    /// judged by it stands over the swing's margin and under the priced
    /// one. Under the fleet's KV gate the stage ordered nothing: the row's
    /// match is said all the same, and no margin.
    ///
    /// A request of more than 65,535 blocks halves both counts until its
    /// own fits, so the share they say stays true.
    ///
    /// A row a lent tree's match named is said the match's own two numbers
    /// where the stage follows the match, in the tree's unit
    /// ([`OverlapSource::Tree`](crate::engine::OverlapSource::Tree)), and
    /// any other row of such a request a miss of the request's blocks.
    fn said(&self, facts: &RequestFacts<'_>, candidates: &[Candidate], row: u32) -> Overlap {
        self.said_with(facts, candidates, row, |c| c.load.as_ref())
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
        let spill_cut = spill_cutoff(facts.now_micros, self.max_age_ms);
        let spill_report = fresh_spill_load(load, spill_cut);
        let multi_rank = has_multi_rank_spill();
        let margin_held = depth > 0
            && judged.is_some_and(|(best, stats)| {
                best == depth
                    && candidates.get(row as usize).is_some_and(|candidate| {
                        let local = facts.in_flight(candidate);
                        let (has_report, eff, queued) =
                            with_spill_sends!(self.sent.as_deref(), facts, |sends| {
                                candidate_spill_metrics(
                                    candidate,
                                    local,
                                    spill_report,
                                    spill_cut,
                                    sends,
                                    multi_rank,
                                )
                            });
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
        let spill_cut = spill_cutoff(facts.now_micros, self.max_age_ms);
        let (band, ceilings) = if self
            .sent
            .as_deref()
            .is_some_and(DispatchCredit::has_entries)
        {
            self.score_front_column_active(facts, candidates, asked, out, load, spill_cut)
        } else {
            let spill_report = fresh_spill_load(load, spill_cut);
            self.score_front_column(
                facts,
                candidates,
                asked,
                out,
                load,
                spill_report,
                spill_cut,
                NoSpillSends,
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
        let spill_cut = spill_cutoff(facts.now_micros, self.max_age_ms);
        if self
            .sent
            .as_deref()
            .is_some_and(DispatchCredit::has_entries)
        {
            return self.score_whole_pass_active(facts, candidates, kept, out, load, spill_cut);
        }
        let spill_report = fresh_spill_load(load, spill_cut);
        self.score_whole_pass(
            facts,
            candidates,
            kept,
            out,
            load,
            spill_report,
            spill_cut,
            NoSpillSends,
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

/// The warm-up slice. One miss in `1 / share` goes to the least-loaded
/// warming worker (one with a thin index against the fleet's level, or a
/// young one short of its first blocks), so a returned, new or emptied worker
/// builds a cache instead of idling behind the fleet's affinity; one hit in
/// `divert_every` goes to the least-loaded thin worker although another
/// holds its prefix (shallow hits first, a deep hit only away from a holder
/// with more in flight), each thin worker at most once per window while it
/// has anything in flight. When the stage takes a request its worker scores
/// `1.0` and every other `0.0`; otherwise every row scores alike. A fleet
/// with no warming worker returns before any counter moves.
///
/// The stage takes its turn where the classic policy warms: on that
/// policy's road of cache events, which a request with token ids takes
/// over a model whose index holds a block. A request hashed by its text
/// scores every row alike, and so does one that states no prompt: the
/// stage tells a miss by the blocks the index's events state, and such a
/// request states none on any row. Over a column none of whose workers
/// the index holds a block for, nobody warms.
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
    /// Shared post-sample dispatch credit, when the profile carries one.
    sent: Option<Arc<DispatchCredit>>,
    /// Profile-configured load-report maximum age (ms), capped at
    /// [`SPILL_REPORT_MAX_AGE_MS`](crate::engine::view::SPILL_REPORT_MAX_AGE_MS)
    /// when evaluating decision-time multi-rank spill freshness.
    max_age_ms: Option<u64>,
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
            sent: None,
            max_age_ms: None,
        }
    }

    /// Share the profile's post-sample dispatch credit with the spill gate.
    pub(crate) fn with_sent(mut self, sent: Arc<DispatchCredit>) -> Self {
        self.sent = Some(sent);
        self
    }

    /// Record the profile's configured load-report maximum age (ms) for
    /// decision-time spill freshness.
    pub(crate) fn with_max_age_ms(mut self, max_age_ms: Option<u64>) -> Self {
        self.max_age_ms = max_age_ms;
        self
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
        load: impl Fn(&Candidate) -> Option<&LoadRow> + Copy,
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
            return self.turn::<true>(facts, candidates, kept, out, Feed::Named(named), warm, load);
        }
        self.turn::<false>(facts, candidates, kept, out, Feed::Named(named), warm, load)
    }

    /// One pass where somebody warms: the request is a miss the slice may
    /// take or a hit the divert may take, and the row that takes it scores
    /// alone. `DRAWN` is a pass behind a draw: it reads the rows named by a
    /// search and keeps no cursor.
    #[expect(
        clippy::too_many_arguments,
        reason = "internal pass helper threading the load-report cutoff closure beside the warm-up pass inputs"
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
        load: impl Fn(&Candidate) -> Option<&LoadRow> + Copy,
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
            self.slice::<DRAWN>(&mut pass, load)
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

    /// How a pass tells a warming row over a host's column: `None` when
    /// nobody warms. It takes one pass over the column. The fleet's median
    /// is read only where its smallest index is thin against its largest.
    ///
    /// Nobody warms over a column none of whose workers the index holds a
    /// block for, whatever their ages. A column says nothing of its
    /// model's index, and a list whose model's index holds no block is on
    /// the classic policy's tree roads, which warm nobody: a pair's side
    /// reads such a column. One other list reads the same: its workers
    /// hold no block while workers outside it do. The classic policy is on
    /// its road of cache events there and slices a miss to a young worker,
    /// and this pass does not. A host that names its rows knows its index,
    /// and rules such a list by the rule it is handed
    /// ([`Scorer::warm_up_rule`]): its young rows warm.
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

    /// How one pass tells its warming rows, asked in the pass's own order.
    /// A thin worker is one whatever the fleet's age; workers warming only
    /// because they are young are ones only when the fleet is not all
    /// young. A host that named the rows ruled the same where it derived
    /// them, but over a list of no size, whose young rows it names and a
    /// column's pass does not ([`Self::ruled`]). Or it named none (the
    /// in-process engine, for a single request under an index that holds
    /// no block): the pass walks its list beside the kept rows of a pool
    /// read whole, and searches it a row behind a draw (`DRAWN`).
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
        load: impl Fn(&Candidate) -> Option<&LoadRow> + Copy,
    ) -> Option<usize> {
        let spill_cut = spill_cutoff(pass.facts.now_micros, self.max_age_ms);
        let spill_report = fresh_spill_load(load, spill_cut);
        let multi_rank = has_multi_rank_spill();
        let slot = with_spill_sends!(self.sent.as_deref(), pass.facts, |sends| {
            let stats = spill_stats(
                pass.feed.drawn_mean(),
                pass.feed.drawn_spill(),
                pass.facts,
                pass.candidates,
                pass.kept,
                spill_report,
                spill_cut,
                sends,
            );
            let anyone = DualLimits::of(&self.gates, stats, 0.0, 0.0);
            let mut warming = self.warming::<DRAWN>(pass.warm, pass.feed);
            let facts = pass.facts;
            pass.least_loaded(|i, c, _| {
                if !warming(i) {
                    return false;
                }
                let local = facts.in_flight(c);
                let (has_report, eff, queued) =
                    candidate_spill_metrics(c, local, spill_report, spill_cut, sends, multi_rank);
                anyone.allows(local, has_report, eff, queued)
            })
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
        // The eligibility read and the window's reservation on one lock
        // turn: two decisions due together cannot both divert to the same
        // thin worker inside one window. A hit is diverted only where the
        // warming rows are the thin, so a warming row here is a thin one.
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

    fn dispatch_credit(&self) -> Option<&Arc<DispatchCredit>> {
        self.sent.as_ref()
    }

    fn reads_outstanding_sends(&self) -> bool {
        self.sent.is_some()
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
        // A request that gives no token ids takes no turn: one hashed by
        // its text, and one that states no prompt, neither a size nor a
        // block. The classic policy warms on its road of cache events
        // alone, and sends such a request to its string tree. The stage
        // tells a miss by the blocks the index's events state, so the
        // request would be a miss on every row, whatever was sent. Token
        // ids under one block state their size and keep their turn, as
        // that policy warms them.
        let no_ids = facts.hash_kind == HashKind::Text
            || (facts.prompt_size() == 0 && facts.block_hashes.is_empty());
        if self.share <= 0.0 || no_ids || self.gates.kv_imbalanced(candidates, kept, load) {
            return neutral(out);
        }
        // The rows a host named answer out of line, so a pass over a column
        // keeps the code it had.
        if let Some(named) = facts.named_alone() {
            return self.score_named(facts, candidates, kept, out, named, load);
        }
        // A decision fed no column has nothing to slice: every row reads as
        // just admitted with nothing indexed, a young fleet, and a young
        // fleet slices nothing.
        if facts.affinity.is_empty() {
            return neutral(out);
        }
        // The column is taken once: one entry a candidate, walked by the
        // passes over the pool and indexed by the reads of a kept row. One
        // that ends before the candidates is a host's mistake and fails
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
            load,
        )
    }
}

#[cfg(test)]
#[path = "../../tests/unit/policies/cache_aware/tests/mod.rs"]
mod tests;
