//! The `cache_aware` policy's composition and its affinity stages (`prefix-affinity`,
//! `warmup-slice`, `kv-pressure`); the affinity score is a rank, not a share.

#[cfg(test)]
use std::cell::Cell;
use std::{
    cell::RefCell,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc,
    },
};

use parking_lot::Mutex;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::{
    document::spec::{
        AffinitySource, BestParams, KvPressureParams, Needs, PickStage, PrefixAffinityParams,
        ProfileSpec, ScoreStage, WarmupSliceParams, MAX_SAMPLE,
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
    stages::{lifecycle::Lifecycle, pickers::tempered_key, scorers::DEFAULT_MEAN_PREFILL_TOKENS},
    tracking::{dispatch_credit::DispatchCredit, lease::Membership},
    Draw,
};

pub(crate) fn profile() -> ProfileSpec {
    // The weights are ranks: each stage scores 0, 0.5 or 1, so a stage outweighs everything after
    // it.
    ProfileSpec {
        filter: standard_filters(),
        score: vec![
            ScoreStage::PrefixAffinity(PrefixAffinityParams {
                weight: 4.0,
                ..PrefixAffinityParams::default()
            })
            .into(),
            "kv-pressure".into(),
            "least-load".into(),
        ],
        pick: PickStage::Best(BestParams { sample: 16 }).into(),
        sent_ttl_ms: None,
        sent_report_delay_ms: None,
    }
}

const MIN_ABSOLUTE_MARGIN: f32 = 4.0;

/// A match of at most this many blocks and under half the request is a miss for the slice.
const WARMUP_MISS_BLOCKS: u32 = 4;

const DIVERT_SHALLOW_SHARE: f32 = 0.5;

const DIVERT_WINDOW_MICROS: u64 = 2_000_000;

thread_local! {
    static SIZES: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
}

/// Tokens per block when the document names none: the block size of record of the common engines.
const DEFAULT_BLOCK_SIZE: u32 = 16;

/// The default match threshold, and the slice's default share at or under which a hit is a miss.
pub(crate) const DEFAULT_THRESHOLD: f32 = 0.3;

pub(crate) const DEFAULT_WARMUP_SECS: u64 = 60;

pub(crate) const DEFAULT_WARMUP_SHARE: f32 = 0.25;

pub(crate) const DEFAULT_WARMUP_BLOCKS: u64 = 1024;

pub(crate) const DEFAULT_WARMUP_THIN_RATIO: f32 = 0.5;

pub(crate) const DEFAULT_WARMUP_DIVERT_EVERY: u64 = 8;

#[cfg(test)]
thread_local! {
    static LOAD_READS: Cell<usize> = const { Cell::new(0) };
}

// Every read of a row's load in this file goes through here, so the test that a stage reads no
// load it does not declare sees each one.
#[inline(always)]
fn read_load(candidate: &Candidate) -> Option<&LoadRow> {
    #[cfg(test)]
    LOAD_READS.set(LOAD_READS.get() + 1);
    candidate.load.as_ref()
}

/// The gates the affinity stages of one profile share: the spill gate of `prefix-affinity`, the
/// KV limits of `kv-pressure`, and the block size a held prefix is priced by.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct Gates {
    /// A holder spills when loaded past this multiple of the mean in flight (the kept rows', or
    /// the drawn rows' behind a draw) AND past the absolute margin above that mean.
    pub rel: f32,
    /// The absolute margin's configured part, in requests: the margin is the smaller of this and
    /// the largest of the count's natural swing at the mean, the held prefix's price, and four.
    pub abs: u32,
    /// `0` leaves the margin to the swing.
    pub prefix_margin_tokens: u32,
    /// A row's usage above the coldest row's, as a ratio; `1.0` and above is off.
    pub kv_spread: f32,
    /// A row's own usage; `1.0` and above is off.
    pub kv_ceiling: f32,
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
    /// The gates of a profile from the parameters its affinity stages wrote and the view's block
    /// size.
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

    fn kv_configured(&self) -> bool {
        self.kv_spread < 1.0 || self.kv_ceiling < 1.0
    }

    /// The lowest active usage a kept row reports; `None` where both limits are off.
    fn coldest(&self, candidates: &[Candidate], kept: &[u32]) -> Option<f32> {
        let used = |&i: &u32| Some(read_load(&candidates[i as usize])?.active_kv());
        self.kv_configured()
            .then(|| kept.iter().filter_map(used).fold(f32::INFINITY, f32::min))
    }

    /// A row without a report is past no limit.
    fn past_kv(&self, candidate: &Candidate, coldest: Option<f32>) -> bool {
        coldest.is_some_and(|coldest| {
            read_load(candidate).is_some_and(|load| {
                let used = load.active_kv();
                used > self.kv_ceiling || used - coldest > self.kv_spread
            })
        })
    }

    /// The swing is two standard deviations of a Poisson count, rounded up.
    fn margin(&self, avg: f32, held_tokens: f32) -> f32 {
        let swing = (2.0 * avg.sqrt()).ceil();
        let price = if self.prefix_margin_tokens == 0 || held_tokens <= 0.0 {
            0.0
        } else {
            (held_tokens / self.prefix_margin_tokens as f32).ceil()
        };
        (self.abs as f32).min(swing.max(MIN_ABSOLUTE_MARGIN).max(price))
    }

    fn over(&self, load: f32, avg: f32, held_tokens: f32) -> bool {
        load > avg * self.rel && load > avg + self.margin(avg, held_tokens)
    }

    fn spill(&self, avg: f32, held_tokens: f32) -> Spill {
        Spill {
            rel: avg * self.rel,
            abs: avg + self.margin(avg, held_tokens),
        }
    }

    fn block_size_of(&self, facts: &RequestFacts<'_>) -> u32 {
        facts.block_size_or(self.block_size)
    }

    pub(crate) fn whole_blocks(&self, tokens: u32, facts: &RequestFacts<'_>) -> u32 {
        blocks_within(tokens, facts.hash_kind, self.block_size_of(facts))
    }

    fn request_blocks(&self, facts: &RequestFacts<'_>) -> u32 {
        facts.blocks(self.block_size)
    }

    fn whole(&self, facts: &RequestFacts<'_>) -> Whole {
        let block = self.block_size_of(facts);
        let hashed = u32::try_from(facts.block_hashes.len()).unwrap_or(u32::MAX);
        let size = units_within(facts.prompt_size(), facts.hash_kind);
        Whole {
            block,
            size: size.max(block).max(hashed.saturating_mul(block)),
        }
    }

    fn tokens_of(&self, blocks: u32, facts: &RequestFacts<'_>) -> f32 {
        let units = blocks as f32 * self.block_size_of(facts) as f32;
        tokens_within(units, facts.hash_kind)
    }

    fn tokens_in_tree(&self, matched: u32, kind: HashKind) -> f32 {
        let block = self.block_size.max(1);
        tokens_within((matched / block * block) as f32, kind)
    }
}

fn tokens_within(units: f32, kind: HashKind) -> f32 {
    match kind {
        HashKind::Token => units,
        HashKind::Text => units / TEXT_BYTES_PER_TOKEN as f32,
    }
}

#[derive(Clone, Copy, Debug)]
struct Whole {
    block: u32,
    size: u32,
}

impl Whole {
    /// The share is one division of whole numbers, blocks' size over the request's, as the classic
    /// policy divides; blocks over a count of blocks would round the request's size first.
    fn clears(self, blocks: u32, threshold: f32) -> bool {
        blocks.saturating_mul(self.block) as f32 / self.size as f32 > threshold
    }
}

#[derive(Clone, Copy, Debug)]
struct Spill {
    rel: f32,
    abs: f32,
}

impl Spill {
    /// Both bounds are tested whatever the first says: over rows a draw chose, a test that stops at
    /// the first is a branch nothing predicts.
    #[inline]
    fn over(self, load: f32) -> bool {
        (load > self.rel) & (load > self.abs)
    }
}

#[derive(Clone, Copy)]
enum Warm<'a> {
    Ruled {
        level: u32,
        thin_any: bool,
        young_all: bool,
    },
    /// The host's warming rows, ascending, and whether they are the thin.
    Named { rows: &'a [u32], thin: bool },
}

impl Warm<'_> {
    fn thin(self) -> bool {
        match self {
            Self::Ruled { thin_any, .. } => thin_any,
            Self::Named { thin, .. } => thin,
        }
    }
}

struct Pass<'a> {
    facts: &'a RequestFacts<'a>,
    candidates: &'a [Candidate],
    kept: &'a [u32],
    feed: Feed<'a>,
    warm: Warm<'a>,
    best: u32,
    request_blocks: u32,
    draw: Draw,
    /// The usage the KV spread counts from; `None` where the KV limits are off.
    coldest: Option<f32>,
}

impl Pass<'_> {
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

// Forced inline: out of line the mean's walk costs a pass a call.
#[inline(always)]
fn spill_mean(
    drawn: Option<f32>,
    facts: &RequestFacts<'_>,
    candidates: &[Candidate],
    kept: &[u32],
) -> f32 {
    drawn.unwrap_or_else(|| mean_in_flight(facts, candidates, kept))
}

/// Multiple of held prefix tokens that must wait at a holder before a loaded peer takes the hit.
const READ_AGAIN: f64 = 8.0;

#[inline]
fn row_wait(c: &Candidate) -> u32 {
    read_load(c).map_or(0, |l| l.complete_queue_tokens().unwrap_or(0))
}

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

    #[inline(always)]
    fn see(&mut self, at: (usize, u32), load: Option<&LoadRow>, p: Option<&mut (u64, u64)>) -> u32 {
        let Some(l) = load.filter(|l| l.queue_complete) else {
            return 0;
        };
        let w = l.waiting_uncached_tokens;
        let empty = l.queued == 0 && w == 0;
        self.idle_peer |= at.1 == 0 && l.running == 0 && empty;
        self.max = self.max.max(if at.1 == 0 { w } else { 0 });
        if let Some(p) = p {
            *if empty { &mut p.0 } else { &mut p.1 } |= 1u64.wrapping_shl(at.0 as u32);
            return w;
        }
        0
    }

    fn over(self, local: u32, candidate: &Candidate, held: f32) -> bool {
        local == 0
            && self.idle_peer
            && read_load(candidate)
                .and_then(LoadRow::complete_queue_tokens)
                .is_some_and(|queue| queue as f32 > held.max(DEFAULT_MEAN_PREFILL_TOKENS as f32))
    }

    fn balanced(self) -> bool {
        !self.idle_peer || self.max <= DEFAULT_MEAN_PREFILL_TOKENS
    }
}

fn neutral(out: &mut [f32]) -> TieBand {
    out.fill(1.0);
    TieBand(0.0)
}

#[inline(always)]
fn clamp_runner_up(raw: f64) -> f32 {
    (raw as f32).clamp(0.5_f32.next_up(), 1.0_f32.next_down())
}

#[inline(always)]
fn runner_up_score(matched: u32, best: u32) -> f32 {
    clamp_runner_up(0.5 + 0.5 * (f64::from(matched) / f64::from(best)))
}

/// `out` holds each kept row's match as f32 bits from the first pass of [`PrefixAffinity::rank`];
/// returns the count of rows written `1.0`.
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

/// Scores rows under the spill gate above those past it, and among them the deepest prefix match
/// highest; where a row that leads is past a KV limit it scores every row alike.
#[derive(Debug)]
pub struct PrefixAffinity<const TEMPERED: bool = false> {
    threshold: f32,
    source: AffinitySource,
    gates: Gates,
    id: PrefixStageId,
    temperature: f32,
    decay: f32,
    accounts: bool,
    proportional: bool,
    backend_queue: bool,
    sent: Option<Arc<DispatchCredit>>,
}

impl PrefixAffinity {
    /// The stage from its parameters and its profile's gates.
    pub fn new(params: &PrefixAffinityParams, gates: Gates) -> Self {
        Self::built(params, gates)
    }
}

impl PrefixAffinity<true> {
    /// The stage that draws which holder takes its ceiling by the temperature in `params`, and
    /// decays a holder's match by its waiting backlog by the decay in `params`.
    pub fn tempered(params: &PrefixAffinityParams, gates: Gates) -> Self {
        Self::built(params, gates)
    }
}

/// The odd number a tempered stage multiplies a holder's id by to open the holder's own stream:
/// ids that lie close together open streams that lie apart.
const ID_SPREAD: u64 = 0x9e37_79b9_7f4a_7c15;

/// No match reaches this bit.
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
            sent: None,
        }
    }

    pub(crate) fn with_backend_queue(mut self, sent: Option<Arc<DispatchCredit>>) -> Self {
        let plain = !TEMPERED && !self.proportional && self.gates.prefix_margin_tokens == 0;
        self.backend_queue = sent.is_some();
        self.sent = sent.filter(|_| plain && !self.gates.kv_configured());
        self
    }

    #[inline(always)]
    fn lim(&self, facts: &RequestFacts<'_>, kept: &[u32], held: f32, active: bool) -> u32 {
        let ok = active && !TEMPERED && self.sent.is_some() && facts.phase == Phase::Single;
        if !ok || kept.len() > MAX_SAMPLE as usize {
            return u32::MAX;
        }
        let raw = (READ_AGAIN * f64::from(held)).max(f64::from(DEFAULT_MEAN_PREFILL_TOKENS));
        raw.min(f64::from(u32::MAX)) as u32
    }

    #[cold]
    #[inline(never)]
    fn spill(
        &self,
        facts: &RequestFacts<'_>,
        (rows, kept): (&[Candidate], &[u32]),
        out: &mut [f32],
        (hot, seen): (u64, Option<(u64, u64)>),
        ceilings: u32,
    ) -> u32 {
        const { assert!(MAX_SAMPLE <= u64::BITS) };
        let (mut holders, mut half, mut peers) = (0u64, 0u64, seen.unwrap_or((0, 0)));
        for (slot, (&s, &i)) in out.iter().zip(kept).enumerate() {
            holders |= u64::from(s == 1.0) << slot;
            half |= u64::from(s == 0.5) << slot;
            if seen.is_none() && s == 0.5 {
                QueueGate::default().see((slot, 1), read_load(&rows[i as usize]), Some(&mut peers));
            }
        }
        let (hot, empty) = (hot & holders, peers.0 & half);
        let Some(sent) = self.sent.as_deref().filter(|_| hot != 0 && empty != 0) else {
            return ceilings;
        };
        let (pass, mut free) = (sent.pass(facts), empty);
        let mut probe = if pass.holds_any() { free } else { 0 };
        while probe != 0 {
            let slot = probe.trailing_zeros() as usize;
            probe &= probe - 1;
            free &= !(u64::from(pass.of(&rows[kept[slot] as usize]).requests > 0) << slot);
        }
        if free == 0 {
            return ceilings;
        }
        let (cool, drop) = (holders & !hot, hot | ((peers.1 | (empty & !free)) & half));
        let lift = if cool == 0 { free } else { 0 };
        for (slot, o) in out.iter_mut().enumerate() {
            if (drop >> slot) & 1 != 0 {
                *o = 0.0;
            } else if (lift >> slot) & 1 != 0 {
                *o = 1.0;
            }
        }
        (cool | lift).count_ones()
    }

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

    fn decays(&self) -> bool {
        TEMPERED && self.decay > 0.0
    }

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

    /// The first stage to judge on a thread keeps the slot, and a later pass of its own writes over
    /// it.
    fn judge(&self, best: u32, mean: f32) {
        keep_prefix_pass(self.id, best, mean);
    }

    fn unjudge(&self) {
        withdraw_prefix_pass(self.id);
    }

    /// Under an accounting time a predicted placement counts at any share, as an index hit does in
    /// the classic policy.
    fn matched(&self, held: AffinityFacts, whole: Whole) -> u32 {
        let index = match self.source {
            AffinitySource::Predictor => 0,
            AffinitySource::Index | AffinitySource::Merged => held.overlap_blocks,
        };
        let predicted = match self.source {
            AffinitySource::Index => 0,
            AffinitySource::Predictor | AffinitySource::Merged
                if held.predicted_blocks > 0
                    && (held.cut && self.threshold < 1.0
                        || whole.clears(held.predicted_blocks, self.threshold)
                        || (TEMPERED && self.accounts)) =>
            {
                held.predicted_blocks
            }
            AffinitySource::Predictor | AffinitySource::Merged => 0,
        };
        index.max(predicted)
    }

    /// Each row's match rides the row's slot, bit for bit, to the pass that scores; returns the
    /// band and the count of rows written the ceiling.
    #[inline(always)]
    fn rank<R: FnMut(u32) -> AffinityFacts>(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
        feed: Feed<'_>,
        reads: impl FnOnce() -> R,
    ) -> (TieBand, u32) {
        debug_assert_eq!(out.len(), kept.len(), "one score slot a kept row");
        let whole = self.gates.whole(facts);
        let (mut in_flight, mut most) = (0u64, 0u32);
        let mut queue = QueueGate::default();
        let (mut hot, mut peers) = (0u64, (0u64, 0u64));
        let mut count = |row: u32| {
            let candidate = &candidates[row as usize];
            let local = facts.in_flight(candidate);
            in_flight += u64::from(local);
            most = most.max(local);
        };
        let mut best = 0;
        let mut low = u32::MAX;
        if feed.is_empty() {
            for &i in kept {
                count(i);
            }
        } else {
            let track = self.lim(facts, kept, 0.0, true) < u32::MAX;
            let mut entry = reads();
            for (slot, (o, &i)) in out.iter_mut().zip(kept).enumerate() {
                let matched = self.matched(entry(i), whole);
                *o = f32::from_bits(matched);
                if matched > best {
                    hot = 0;
                }
                best = best.max(matched);
                if TEMPERED && matched > 0 {
                    low = low.min(matched);
                }
                count(i);
                if self.backend_queue {
                    let candidate = &candidates[i as usize];
                    let p = track.then_some(&mut peers);
                    let w = queue.see((slot, facts.in_flight(candidate)), read_load(candidate), p);
                    if w > DEFAULT_MEAN_PREFILL_TOKENS && matched == best && best > 0 {
                        let l = self.lim(facts, kept, self.queue_price(best, facts), true);
                        hot |= u64::from(w > l) << slot;
                    }
                }
            }
        }
        if TEMPERED && low < best {
            best = self.drawn(facts, candidates, kept, out, low, best);
        }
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
        // A held prefix only widens the margin: where the most loaded row is not over the gate at
        // no held prefix, no row is over it at any.
        if !self.gates.over(most as f32, avg, 0.0) && (best == 0 || queue.balanced()) {
            let mut ceilings = under_gate(out, best, self.proportional);
            if ceilings > 0 && hot != 0 && peers.0 != 0 {
                ceilings = self.spill(facts, (candidates, kept), out, (hot, Some(peers)), ceilings);
            }
            return (TieBand(0.0), ceilings);
        }
        let mut ceilings = 0u32;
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
                && queue.over(in_flight, c, self.queue_price(matched, facts))
            {
                *o = 0.0;
                continue;
            }
            *o = if best > 0 && matched == best && !self.gates.over(local, avg, held) {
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
        if ceilings > 0 && hot != 0 && peers.0 != 0 {
            ceilings = self.spill(facts, (candidates, kept), out, (hot, Some(peers)), ceilings);
        }
        (TieBand(0.0), ceilings)
    }

    #[inline(never)]
    fn rank_drawn<const FRONT: bool>(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
        named: AffinityRows<'_>,
    ) -> (TieBand, u32) {
        let whole = self.gates.whole(facts);
        let mut best = 0;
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
        if best == 0 {
            for (o, &i) in out.iter_mut().zip(kept) {
                let local = facts.in_flight(&candidates[i as usize]) as f32;
                *o = if anyone.over(local) { 0.0 } else { 0.5 };
            }
            return (TieBand(0.0), 0);
        }
        let queue = QueueGate {
            idle_peer: self.backend_queue && named.drawn_idle_peer,
            ..QueueGate::default()
        };
        let queue_price = self.queue_price(best, facts);
        let mut ceilings = 0u32;
        if !self.proportional {
            let (lim, mut hot) = (self.lim(facts, kept, queue_price, true), 0u64);
            for (slot, (o, &i)) in out.iter_mut().zip(kept).enumerate() {
                let candidate = &candidates[i as usize];
                let in_flight = facts.in_flight(candidate);
                let local = in_flight as f32;
                let deepest = (best > 0) & (o.to_bits() == best);
                if deepest && queue.over(in_flight, candidate, queue_price) {
                    *o = 0.0;
                    continue;
                }
                let own = deepest & !holder.over(local);
                if own && lim < u32::MAX && row_wait(candidate) > lim {
                    hot |= 1u64 << slot;
                }
                if FRONT {
                    ceilings += u32::from(own);
                }
                let under = !anyone.over(local);
                let index = (usize::from(own) << 1) | usize::from(under);
                *o = [0.0, 0.5, 1.0, 1.0][index];
            }
            if hot != 0 {
                ceilings = self.spill(facts, (candidates, kept), out, (hot, None), ceilings);
            }
            return (TieBand(0.0), ceilings);
        }
        let priced = self.priced(facts);
        for (o, &i) in out.iter_mut().zip(kept) {
            let candidate = &candidates[i as usize];
            let in_flight = facts.in_flight(candidate);
            let local = in_flight as f32;
            let matched = if best > 0 { o.to_bits() } else { 0 };
            let deepest = best > 0 && matched == best;
            if matched > 0 && queue.over(in_flight, candidate, self.queue_price(matched, facts)) {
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

    #[inline(never)]
    fn rank_tree<const FRONT: bool>(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
        named: AffinityRows<'_>,
        tree: TreeMatch,
    ) -> (TieBand, u32) {
        let (units, price) = self.followed(tree, facts.hash_kind);
        let lim = self.lim(facts, kept, price, units > 0);
        let (mut hot, mut peers) = (0u64, (0u64, 0u64));
        let scanned = lim < u32::MAX && named.mean_in_flight.is_none();
        let mut queue = QueueGate {
            idle_peer: self.backend_queue && named.drawn_idle_peer,
            ..QueueGate::default()
        };
        let avg = named.mean_in_flight.unwrap_or_else(|| {
            if units == 0 {
                return mean_in_flight(facts, candidates, kept);
            }
            let mut sum = 0u64;
            for (slot, &i) in kept.iter().enumerate() {
                let candidate = &candidates[i as usize];
                let local = facts.in_flight(candidate);
                sum += u64::from(local);
                if self.backend_queue {
                    let p = scanned.then_some(&mut peers);
                    let w = queue.see((slot, local), read_load(candidate), p);
                    if w > lim {
                        hot |= 1u64 << slot;
                    }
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
        for (slot, (o, &i)) in out.iter_mut().zip(kept).enumerate() {
            let candidate = &candidates[i as usize];
            let in_flight = facts.in_flight(candidate);
            let local = in_flight as f32;
            let holds = units > 0 && if drawn { named.names(i) } else { walk.names(i) };
            if holds && queue.over(in_flight, candidate, queue_price) {
                *o = 0.0;
                continue;
            }
            let own = holds & !holder.over(local);
            if own && lim < u32::MAX && !scanned && row_wait(candidate) > lim {
                hot |= 1u64 << slot;
            }
            if FRONT {
                ceilings += u32::from(own);
            }
            let under = !anyone.over(local);
            *o = [0.0, 0.5, 1.0, 1.0][usize::from(own) << 1 | usize::from(under)];
        }
        if hot != 0 && (!scanned || peers.0 != 0) {
            let s = (hot, scanned.then_some(peers));
            ceilings = self.spill(facts, (candidates, kept), out, s, ceilings);
        }
        (TieBand(0.0), ceilings)
    }

    /// As the classic policy's `apply_overlap_decay`, in its order of operations and in `f64`, so
    /// two holders stand alike here where they do there.
    #[inline(never)]
    fn rank_decayed(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
    ) -> (TieBand, u32) {
        debug_assert_eq!(out.len(), kept.len(), "one score slot a kept row");
        let feed = facts.feed();
        let tree = facts
            .named_alone()
            .and_then(|named| Some((named, self.followed(named.tree?, facts.hash_kind))));
        let whole = self.gates.whole(facts);
        let mut least: Option<u32> = None;
        let drawn = facts.named_alone().filter(|named| named.drawn());
        let mut queue = QueueGate {
            idle_peer: self.backend_queue && drawn.is_some_and(|named| named.drawn_idle_peer),
            ..QueueGate::default()
        };
        for (o, &i) in out.iter_mut().zip(kept) {
            let candidate = &candidates[i as usize];
            let report = read_load(candidate);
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
        let block = f64::from(self.gates.block_size_of(facts));
        let request = f64::from(self.gates.request_blocks(facts));
        let decay = f64::from(self.decay);
        let standing = |slot: u32, candidate: &Candidate| -> f64 {
            let undecayed = if tree.is_some() {
                1.0
            } else {
                f64::from(slot & !SPARED)
            };
            match (least, read_load(candidate)) {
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
                && queue.over(in_flight, candidate, queue_price)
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
            self.judge(deepest, avg);
        }
        (TieBand(0.0), ceilings)
    }

    #[inline(never)]
    fn rank_named<const FRONT: bool>(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
        named: AffinityRows<'_>,
    ) -> (TieBand, u32) {
        let (band, ceilings) = self.rank(facts, candidates, kept, out, Feed::Named(named), || {
            let mut walk = named.walk();
            move |i: u32| walk.entry(i)
        });
        (band, if FRONT { ceilings } else { 0 })
    }

    #[inline(always)]
    fn rank_rows<const FRONT: bool>(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
        named: AffinityRows<'_>,
    ) -> (TieBand, u32) {
        match named.tree {
            Some(tree) => self.rank_tree::<FRONT>(facts, candidates, kept, out, named, tree),
            None if named.drawn() => self.rank_drawn::<FRONT>(facts, candidates, kept, out, named),
            None => self.rank_named::<FRONT>(facts, candidates, kept, out, named),
        }
    }

    /// Whether a row that leads for its match is past a KV limit.
    #[inline(never)]
    fn hot_lead(&self, candidates: &[Candidate], kept: &[u32], out: &[f32]) -> bool {
        let lead = out.iter().copied().fold(0.5, f32::max);
        if lead <= 0.5 {
            return false;
        }
        let coldest = self.gates.coldest(candidates, kept);
        out.iter().zip(kept).any(|(&score, &i)| {
            score == lead && self.gates.past_kv(&candidates[i as usize], coldest)
        })
    }

    /// The count is said only under a decision's targets ([`MAX_TARGETS`]) and not every row; a
    /// larger count would change which rows a caller of more is asked of.
    #[inline(never)]
    fn front_named(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
        named: AffinityRows<'_>,
    ) -> (TieBand, ScoreFront) {
        let (band, ceilings) = if self.decays() {
            self.rank_decayed(facts, candidates, kept, out)
        } else {
            self.rank_rows::<true>(facts, candidates, kept, out, named)
        };
        if self.gates.kv_configured() && self.hot_lead(candidates, kept, out) {
            self.unjudge();
            return (neutral(out), ScoreFront::Unsaid);
        }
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

    fn refuses_by_reports(&self) -> bool {
        false
    }

    fn balances_load_against_affinity(&self) -> bool {
        true
    }

    fn row_wise(&self) -> bool {
        !self.gates.kv_configured()
    }

    fn orders_by_its_rows(&self) -> bool {
        true
    }

    fn weighs_every_holder(&self) -> bool {
        self.proportional
            || (TEMPERED && (self.temperature > 0.0 || self.accounts))
            || self.decays()
    }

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
    /// (never past a KV limit): a deepest holder of the deciding pass, over the swing's
    /// margin and under the priced one at its mean. A followed tree's match is said to the rows it
    /// named ([`OverlapSource::Tree`](crate::engine::OverlapSource::Tree)), a miss to others.
    fn said(&self, facts: &RequestFacts<'_>, candidates: &[Candidate], row: u32) -> Overlap {
        let held = facts.feed().entry_or_default(row);
        let tree = facts
            .named_alone()
            .and_then(|named| Some((named, named.tree?)));
        let (depth, price) = match tree {
            Some((named, tree)) if named.names(row) => self.followed(tree, facts.hash_kind),
            Some(_) => (0, 0.0),
            None => {
                let blocks = self.matched(held, self.gates.whole(facts));
                (blocks, self.gates.tokens_of(blocks, facts))
            }
        };
        // The pass's word is taken whichever row is asked about: it is the word of one decision.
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
        Overlap::of(depth, indexed, request_blocks, margin_held)
    }

    fn score_front(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        _: &[u32],
        asked: &[u32],
        out: &mut [f32],
    ) -> (TieBand, ScoreFront) {
        if let Some(named) = facts.named_alone() {
            return self.front_named(facts, candidates, asked, out, named);
        }
        let column = facts.affinity;
        let (band, ceilings) = if self.decays() {
            self.rank_decayed(facts, candidates, asked, out)
        } else {
            self.rank(facts, candidates, asked, out, Feed::Column(column), || {
                |i: u32| column[i as usize]
            })
        };
        if self.gates.kv_configured() && self.hot_lead(candidates, asked, out) {
            self.unjudge();
            return (neutral(out), ScoreFront::Alike);
        }
        let said = if self.proportional {
            ScoreFront::Unsaid
        } else if ceilings as usize == out.len() {
            ScoreFront::Alike
        } else {
            ScoreFront::At(ceilings)
        };
        (band, said)
    }

    #[inline(never)]
    fn score(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
    ) -> TieBand {
        let (band, _) = if self.decays() {
            self.rank_decayed(facts, candidates, kept, out)
        } else if let Some(named) = facts.named_alone() {
            self.rank_rows::<false>(facts, candidates, kept, out, named)
        } else {
            let column = facts.affinity;
            self.rank(facts, candidates, kept, out, Feed::Column(column), || {
                |i: u32| column[i as usize]
            })
        };
        if self.gates.kv_configured() && self.hot_lead(candidates, kept, out) {
            self.unjudge();
            return neutral(out);
        }
        band
    }

    fn needs(&self) -> Needs {
        let placements = self.source != AffinitySource::Index;
        Needs {
            affinity: true,
            token_hashes: true,
            events: self.source != AffinitySource::Predictor,
            // The events' index holds token blocks alone: a host hashes its text for a source that
            // reads the record of sent prefixes.
            sent_prefixes: placements,
            text_hashes: placements,
            prompt_size: true,
            loads: self.backend_queue || self.gates.kv_configured() || self.decays(),
            ..Needs::default()
        }
    }
}

/// The KV limits: its parameters set those the profile's affinity stages read, and the stage
/// itself orders nothing.
#[derive(Debug)]
#[expect(clippy::exhaustive_structs, reason = "no field: its name is its value")]
pub struct KvPressure;

impl Lifecycle for KvPressure {}

impl Scorer for KvPressure {
    fn name(&self) -> &'static str {
        "kv-pressure"
    }

    fn refuses_by_reports(&self) -> bool {
        false
    }

    fn row_wise(&self) -> bool {
        true
    }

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

#[derive(Debug)]
pub struct WarmupSlice {
    secs_micros: u64,
    share: f32,
    blocks: u32,
    thin_ratio: f32,
    divert_every: u64,
    miss_share: f32,
    gates: Gates,
    misses: AtomicU64,
    hits: AtomicU64,
    shallow_seen: AtomicBool,
    divert_until: Mutex<FxHashMap<WorkerId, u64>>,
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
        }
    }

    #[inline]
    fn rule(&self) -> WarmUpRule {
        WarmUpRule {
            window_micros: self.secs_micros,
            blocks: self.blocks,
            thin_ratio: self.thin_ratio,
        }
    }

    fn period(&self) -> u64 {
        if self.share <= 0.0 {
            return u64::MAX;
        }
        ((1.0 / f64::from(self.share)).round() as u64).max(1)
    }

    fn is_thin(&self, indexed: u32, level: u32) -> bool {
        self.rule().is_thin(indexed, level)
    }

    fn is_young(&self, held: AffinityFacts) -> bool {
        let age = u64::from(held.admitted_age_ms).saturating_mul(1_000);
        self.rule().is_young(age, held.indexed_growth)
    }

    /// The upper median, so one emptied worker does not drag the level down.
    fn fleet_level(column: &[AffinityFacts]) -> u32 {
        SIZES.with_borrow_mut(|sizes| {
            sizes.clear();
            sizes.reserve_exact(column.len());
            sizes.extend(column.iter().map(|held| held.indexed_blocks));
            WarmUpRule::level(sizes)
        })
    }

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
        if named.drawn() {
            return self.turn::<true>(facts, candidates, kept, out, Feed::Named(named), warm);
        }
        self.turn::<false>(facts, candidates, kept, out, Feed::Named(named), warm)
    }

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
        let coldest = self.gates.coldest(candidates, kept);
        let mut reads = feed.reads();
        let best = kept
            .iter()
            .filter(|&&i| !self.gates.past_kv(&candidates[i as usize], coldest))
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
            coldest,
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

    /// Nobody warms where no worker of the column has an indexed block, even where workers outside
    /// it do and the classic policy slices a miss to a young one.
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
        let (level, thin_any) = if self.is_thin(smallest, largest) {
            let level = Self::fleet_level(column);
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

    /// A miss with no warming row moves no counter, so the period counts the misses a warming row
    /// can take. A row past a KV limit is passed over, however few requests it has.
    fn slice<const DRAWN: bool>(&self, pass: &mut Pass<'_>) -> Option<usize> {
        let mut warming = self.warming::<DRAWN>(pass.warm, pass.feed);
        let (mut min_load, mut pick, mut tied) = (u32::MAX, None, 0usize);
        for (slot, &i) in pass.kept.iter().enumerate() {
            let candidate = &pass.candidates[i as usize];
            if self.gates.past_kv(candidate, pass.coldest) {
                continue;
            }
            let load = pass.facts.in_flight(candidate);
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
            coldest,
            ..
        } = *pass;
        let past = |c: &Candidate| self.gates.past_kv(c, coldest);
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
        let holder_load = if shallow {
            None
        } else {
            let mut reads = feed.reads();
            kept.iter()
                .filter(|&&i| feed.read::<DRAWN>(&mut reads, i).overlap_blocks == best)
                .map(|&i| &candidates[i as usize])
                .filter(|c| !past(c))
                .map(|c| facts.in_flight(c))
                .min()
        };
        // Eligibility and the window's reservation under one lock: two decisions due together
        // cannot both divert to one thin worker inside one window.
        let slot = {
            let mut until = self.divert_until.lock();
            let (mut warming, mut held) = (self.warming::<DRAWN>(warm, feed), feed.reads());
            let slot = pass.least_loaded(|i, c, load| {
                warming(i)
                    && !past(c)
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
                if ids.is_empty() {
                    self.divert_until.lock().clear();
                    return;
                }
                if self.divert_until.lock().is_empty() {
                    return;
                }
                let live: FxHashSet<WorkerId> = ids.iter().copied().collect();
                self.divert_until
                    .lock()
                    .retain(|worker, _| live.contains(worker));
            }
            Membership::Added(_) | Membership::Relabelled(_) | Membership::Left { .. } => {}
        }
    }
}

impl Scorer for WarmupSlice {
    fn name(&self) -> &'static str {
        "warmup-slice"
    }

    fn refuses_by_reports(&self) -> bool {
        false
    }

    fn balances_load_against_affinity(&self) -> bool {
        true
    }

    fn row_wise(&self) -> bool {
        !self.gates.kv_configured()
    }

    fn orders_by_its_rows(&self) -> bool {
        true
    }

    fn spread(&self) -> ScoreSpread {
        ScoreSpread::Levels(1.0)
    }

    fn score_front(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        _: &[u32],
        asked: &[u32],
        out: &mut [f32],
    ) -> (TieBand, ScoreFront) {
        let band = self.score(facts, candidates, asked, out);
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

    fn score(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
    ) -> TieBand {
        // The classic policy warms only on its cache events, and the index's blocks would make a
        // request without token ids a miss on every row.
        let no_ids = facts.hash_kind == HashKind::Text
            || (facts.prompt_size() == 0 && facts.block_hashes.is_empty());
        if self.share <= 0.0 || no_ids {
            return neutral(out);
        }
        if let Some(named) = facts.named_alone() {
            return self.score_named(facts, candidates, kept, out, named);
        }
        if facts.affinity.is_empty() {
            return neutral(out);
        }
        // One shorter than the candidates is a host's mistake and fails here, as an index past its
        // end does.
        let column = &facts.affinity[..candidates.len()];
        let Some(warm) = self.ruled(column) else {
            return neutral(out);
        };
        self.turn::<false>(facts, candidates, kept, out, Feed::Column(column), warm)
    }

    fn needs(&self) -> Needs {
        Needs {
            affinity: true,
            events: true,
            loads: true,
            prompt_size: true,
            ..Needs::default()
        }
    }

    fn warm_up_rule(&self) -> Option<WarmUpRule> {
        Some(self.rule())
    }
}

#[cfg(test)]
#[path = "../../tests/unit/policies/cache_aware/tests/mod.rs"]
mod tests;
