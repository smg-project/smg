//! Cache-aware spill pressure. Only complete, fresh workers set the
//! reported baseline. A partial report can still prove its own worker busy.
use super::Gates;
use crate::{
    engine::view::{Candidate, Phase, RequestFacts},
    stages::DEFAULT_MEAN_PREFILL_TOKENS,
};

const PREFILL: u64 = DEFAULT_MEAN_PREFILL_TOKENS as u64;

/// The worker's count and queue at the decision, including local arrivals
/// since its sample. Only a complete queue can earn a prefix discount.
struct Pressure {
    requests: u64,
    running: u64,
    queued_tokens: u64,
    backlog: u64,
    complete: bool,
}

impl Pressure {
    /// Read the same sample for the pool pass and the candidate test.
    #[inline]
    fn read(row: &Candidate, pool: &SpillPool) -> Option<Self> {
        let cutoff = pool.cutoff;
        let report = row.load.as_ref()?;
        let measured = |complete| {
            let waiting = u64::from(report.queued);
            let tokens = match report.waiting_uncached_tokens {
                0 => waiting * PREFILL,
                n => u64::from(n),
            };
            (u64::from(report.running), waiting, tokens, complete)
        };
        let sample = row.spill;
        let baseline = sample.local;
        #[cfg(feature = "in-process")]
        let (running, waiting, queued_tokens, complete) = {
            use crate::engine::view::SpillSource;
            // A fresh subset was projected at this decision's cutoff. Its
            // full load row still carries the oldest rank's sample time.
            if row.load_sampled_at_micros < cutoff && sample.source != SpillSource::FreshSubset {
                return None;
            }
            match sample.source {
                SpillSource::Unavailable
                | SpillSource::History
                | SpillSource::HistoryRow
                | SpillSource::PartialHistoryRow => return None,
                SpillSource::LoadRow => measured(true),
                SpillSource::PartialRow => measured(false),
                SpillSource::FreshSubset => {
                    // A host may pass a projected row to another scorer.
                    // Require the same window before using its aggregate.
                    if sample.waiting != pool.window_micros {
                        return None;
                    }
                    (u64::from(sample.running), 0, sample.tokens, false)
                }
                source => (
                    u64::from(sample.running),
                    u64::from(sample.waiting),
                    sample.tokens,
                    source == SpillSource::Complete,
                ),
            }
        };
        #[cfg(not(feature = "in-process"))]
        let (running, waiting, queued_tokens, complete) = {
            if row.load_sampled_at_micros < cutoff {
                return None;
            }
            measured(true)
        };
        let local = u64::from(row.in_flight);
        let growth = local.saturating_sub(u64::from(baseline));
        let requests = local.max(running + waiting + growth);
        Some(Self {
            requests,
            running: local.max(running + growth),
            queued_tokens,
            backlog: queued_tokens.saturating_add((requests - running - waiting) * PREFILL),
            complete,
        })
    }
}

/// Two independent count baselines and the smallest reported backlog.
/// No worker missing from the report set supplies a zero to either statistic.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct SpillPool {
    cutoff: u64,
    #[cfg(feature = "in-process")]
    window_micros: u32,
    local: f64,
    mean: f64,
    reports: usize,
    all: bool,
    min_backlog: u64,
    max_local: u32,
    pub(super) drawn: usize,
}

/// Accumulate the pool while reading matches. Joined holders are scored
/// but did not take part in the draw that supplies the comparison.
pub(super) struct SpillTotals {
    pool: SpillPool,
    count: usize,
    local: u64,
    reported: u64,
    given_mean: Option<f32>,
}

impl SpillTotals {
    /// The draw, or the kept rows when the engine supplied no draw.
    pub(super) fn new(gates: &Gates, facts: &RequestFacts<'_>, kept: &[u32]) -> Self {
        let named = facts.named_alone();
        let drawn = named
            .map_or(0, |rows| usize::from(rows.drawn_count))
            .min(kept.len());
        let cutoff = facts.now_micros.saturating_sub(gates.spill_age_ms * 1000);
        Self {
            pool: SpillPool {
                cutoff,
                #[cfg(feature = "in-process")]
                window_micros: (facts.now_micros - cutoff) as u32,
                min_backlog: u64::MAX,
                drawn,
                ..SpillPool::default()
            },
            count: if drawn == 0 { kept.len() } else { drawn },
            local: 0,
            reported: 0,
            given_mean: named
                .filter(|_| drawn == 0)
                .and_then(|rows| rows.mean_in_flight),
        }
    }

    /// Observe one match slot before the scorer writes its score.
    #[inline]
    pub(super) fn add(&mut self, slot: usize, row: &Candidate) {
        if slot >= self.count {
            return;
        }
        self.local += u64::from(row.in_flight);
        let pool = &mut self.pool;
        pool.max_local = pool.max_local.max(row.in_flight);
        if let Some(load) = Pressure::read(row, pool).filter(|load| load.complete) {
            self.reported += load.requests;
            pool.min_backlog = pool.min_backlog.min(load.backlog);
            pool.reports += 1;
        }
    }

    /// A missing report contributes to the local mean alone.
    pub(super) fn finish(self) -> SpillPool {
        let mut pool = self.pool;
        pool.mean = self.reported as f64 / pool.reports.max(1) as f64;
        pool.local = self
            .given_mean
            .map_or_else(|| self.local as f64 / self.count.max(1) as f64, f64::from);
        pool.all = pool.reports == self.count;
        pool
    }
}

impl SpillPool {
    /// A tree or an empty feed has no per-row match pass to accumulate in.
    pub(super) fn gather(
        gates: &Gates,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
    ) -> Self {
        let mut totals = SpillTotals::new(gates, facts, kept);
        for (slot, &i) in kept[..totals.count].iter().enumerate() {
            totals.add(slot, &candidates[i as usize]);
        }
        totals.finish()
    }

    /// Shortcut when even the busiest local row clears the unpriced gate
    /// and there is no backend baseline.
    pub(super) fn under(&self, gates: &Gates) -> bool {
        self.reports == 0 && !gates.over(f64::from(self.max_local), self.local, 0.0)
    }

    /// Test both count margins and the queue difference. Decode never
    /// prefills the prefix. Other holders save that work even when the
    /// optional count margin is disabled.
    #[inline]
    pub(super) fn over(
        &self,
        gates: &Gates,
        facts: &RequestFacts<'_>,
        slot: usize,
        row: &Candidate,
        held: f32,
    ) -> bool {
        let held = if facts.phase == Phase::Decode {
            0.0
        } else {
            held
        };
        self.exceeds(gates, row, held, || self.drawn == 0 || slot < self.drawn)
    }

    /// Subtract a holder's discount from the comparison sum only if its
    /// undiscounted count contributed to that sum.
    #[inline]
    pub(super) fn exceeds(
        &self,
        gates: &Gates,
        row: &Candidate,
        held: f32,
        sampled: impl FnOnce() -> bool,
    ) -> bool {
        let local_over = || gates.over(f64::from(row.in_flight), self.local, held);
        if self.reports == 0 {
            return local_over();
        }
        let Some(load) = Pressure::read(row, self) else {
            return local_over();
        };
        if !self.all && local_over() {
            return true;
        }
        if load.queued_tokens.saturating_sub(self.min_backlog) > PREFILL.max(held as u64) {
            return true;
        }
        let discount = if load.complete && load.queued_tokens <= held as u64 {
            load.requests - load.running
        } else {
            0
        };
        // Match the classic gate's order of operations at strict thresholds.
        let mean = if discount > 0 && sampled() {
            (self.mean - discount as f64 / self.reports as f64).max(0.0)
        } else {
            self.mean
        };
        gates.over((load.requests - discount) as f64, mean, held)
    }
}
