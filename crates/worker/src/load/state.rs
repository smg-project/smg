//! Shared, immutable worker-load snapshots: readers clone one `Arc` and look up a worker by URL and
//! identity, and a publish admits a report only while the registry holds that incarnation as Ready.

#[cfg(any(test, feature = "test-util"))]
use std::collections::HashMap;
use std::{
    any::Any,
    num::{NonZeroU32, NonZeroU64},
    ptr,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Weak,
    },
    time::Instant,
};

use parking_lot::Mutex;
use tokio::sync::{watch, Notify};

#[cfg(any(test, feature = "test-util"))]
pub use super::map::URL_LOOKUPS;
#[doc(inline)]
pub use super::overflow::OverflowSideIndex;
pub use super::scored::{load_clock_packed, LoadKey, ScoredRow, ScoredRowTable, ScoredSummary};
#[doc(inline)]
pub use super::scored::{OverlapTable, UnreadTable};
use super::{
    gauges::{EngineGauges, GaugeUpdate},
    map::PersistentMap,
    monitor::{KEPT_REPORT_LIFE, PUSHED_ONE_WAY_MARGIN},
    overflow::{OverflowPools, OverflowSample, OverflowSide},
    scored::{ScoredRowCell, ScoredRows},
};
use crate::{
    identity::{
        basic::{BasicWorker, Worker},
        running_window::{StatedWindow, WindowAccumulator},
    },
    labels::{shadow_set, supports_local_overflow},
    registry::{Generation, WorkerRegistry},
    runtime::DecodeMembers,
    value_bounds::MAX_RANKS,
    worker::{
        ConnectionMode, LoadReportSource, SchedulerLoadSnapshot, WorkerLoadResponse, WorkerStatus,
        WorkerType,
    },
    UNKNOWN_MODEL_ID,
};

/// Scored `(publication, published_at, complete_ranks)` for O(1) completion-credit checks.
pub type ScoredCoverage = (u64, Instant, Option<(usize, Instant)>);
/// Live worker report with sample anchor, local baseline, and optional per-rank freshness instants.
pub type FreshLoadReport<'a> = (
    &'a WorkerLoadResponse,
    Instant,
    Option<usize>,
    Option<&'a [Option<Instant>]>,
);
/// Live worker report with sample anchor, monotonic revision, and optional per-rank freshness.
pub type RevisionedReport<'a> = (
    &'a WorkerLoadResponse,
    Instant,
    u64,
    Option<&'a [Option<Instant>]>,
);
/// Worker load update with monotonic revision and optional per-rank freshness.
pub type RevisionedUpdate<'a> = (LoadUpdate<'a>, u64, Option<&'a [Option<Instant>]>);
/// Live or kept-for-scoring report with sample anchor and optional per-rank freshness.
pub type KeptFreshReport<'a> = (
    &'a WorkerLoadResponse,
    Instant,
    Option<&'a [Option<Instant>]>,
);
/// The watch guard must not be held across a scan.
pub type LoadReceiver = watch::Receiver<Arc<LoadSnapshot>>;

#[cfg_attr(test, derive(Clone, Copy, Debug))]
#[derive(Default)]
enum DecodeWindow {
    #[default]
    Unbuffered,
    Constant(u32),
    Changed,
}

#[cfg_attr(test, derive(Clone, Debug))]
#[derive(Default)]
pub(super) struct ReadBaselines {
    baseline: Option<LocalBaseline>,
    decode_window: DecodeWindow,
}

/// A placeholder's rank, when it was observed, and whether its servicer states that rank alone.
pub(super) type PlaceholderObserve = (i32, Instant, bool);
/// Whether a pushed rank fed an excluded-complete poll's window (`None`: not excluded-complete),
/// and the window the queued push stated.
pub(super) type PollWindow = (Option<bool>, Option<StatedWindow>);

#[cfg_attr(test, derive(Clone, Debug))]
pub(super) enum LoadOutcome {
    Start,
    Report(Reading, ReadBaselines),
    Empty,
    Failed,
}

impl LoadOutcome {
    #[cfg(test)]
    pub(super) fn report(load: Arc<WorkerLoadResponse>) -> Self {
        Self::report_with_observe(load, &[])
    }

    pub(super) fn report_with_observe(
        load: Arc<WorkerLoadResponse>,
        placeholder_observe: &[PlaceholderObserve],
    ) -> Self {
        let sampled_at = load
            .sampled_at
            .unwrap_or_else(|| tokio::time::Instant::now().into_std());
        Self::Report(
            Reading::with_observe(load, sampled_at, SampleState::Live, placeholder_observe),
            ReadBaselines::default(),
        )
    }

    pub(super) fn with_push_report(
        mut self,
        revision: u64,
        rank_fresh_at: Option<Arc<[Option<Instant>]>>,
        report_fresh_at: Option<Instant>,
    ) -> Self {
        if let Self::Report(sample, _) = &mut self {
            sample.revision = revision;
            sample.rank_fresh_at = rank_fresh_at;
            sample.update_retention(report_fresh_at);
        }
        self
    }

    pub(super) fn replayed(mut self) -> Self {
        if let Self::Report(sample, _) = &mut self {
            sample.replayed = true;
        }
        self
    }

    pub(super) fn with_poll_context(mut self, keep: bool, (complete, queued): PollWindow) -> Self {
        if let Self::Report(s, _) = &mut self {
            s.keep_demoted = keep;
            if let Some(pushed) = complete {
                let mut acc = WindowAccumulator::default();
                let ranks = s.load.current_ranks();
                ranks.for_each(|r| acc.push(r.max_running_requests));
                let w = acc.finish();
                s.window_incomplete = matches!(w, StatedWindow::Incomplete);
                if let StatedWindow::Known(n) = w {
                    s.running_window = NonZeroU32::new(n);
                    s.retained_window = s.running_window;
                    s.retained_window_pushed = pushed;
                }
            }
            if s.window_transient || s.running_window.is_none() {
                s.retained_window_pushed = !matches!(queued, None | Some(StatedWindow::Incomplete));
                if let Some(StatedWindow::Known(n)) = queued {
                    s.retained_window = NonZeroU32::new(n);
                }
            }
        }
        self
    }

    /// A failure can reach the publisher ahead of a buffered report.
    pub(super) fn retired(mut self) -> Self {
        if let Self::Report(sample, _) = &mut self {
            sample.replayed = false;
            sample.retain(Some(tokio::time::Instant::now().into_std()));
        }
        self
    }

    /// Pair a remap union's row window with this sample while keeping the prior retained window.
    pub(super) fn transient_window(mut self) -> Self {
        if let Self::Report(sample, _) = &mut self {
            if sample.window_incomplete {
                let mut acc = WindowAccumulator::default();
                for rank in sample.load.current_ranks() {
                    acc.push(rank.max_running_requests);
                }
                if let StatedWindow::Known(window) = acc.finish() {
                    sample.running_window = NonZeroU32::new(window);
                    sample.window_incomplete = false;
                }
            }
            sample.window_transient = true;
            sample.retained_window = None;
            sample.retained_window_pushed = false;
        }
        self
    }

    pub(super) fn with_pushed(mut self) -> Self {
        if let Self::Report(sample, _) = &mut self {
            sample.has_pushed = true;
            sample.retained_window_pushed = sample.retained_window.is_some();
        }
        self
    }
}

#[cfg_attr(test, derive(Debug))]
#[derive(Clone, Copy, PartialEq, Eq)]
enum SampleState {
    Starting,
    Live,
    KeptForScoring,
    AdmissionOnly,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct DecodeContribution {
    active_tokens: u32,
    denom: u64,
    clean: bool,
}

/// One decode worker's active KV tokens and request denominator in [`LoadSnapshot::decode_pages`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DecodeSlot {
    active_tokens: u32,
    clean: bool,
    denom: u64,
}

impl DecodeSlot {
    /// Active KV tokens for this decode worker's slot.
    #[inline]
    pub const fn active_tokens(self) -> u32 {
        self.active_tokens
    }

    #[cfg(any(test, feature = "test-util"))]
    #[inline]
    pub const fn with_active_tokens(active_tokens: u32) -> Self {
        Self {
            active_tokens,
            clean: false,
            denom: 0,
        }
    }

    const fn pack(active_tokens: u32, contrib: Option<DecodeContribution>) -> Self {
        match contrib {
            Some(c) => Self {
                active_tokens,
                clean: c.clean,
                denom: c.denom,
            },
            None => Self {
                active_tokens,
                clean: false,
                denom: 0,
            },
        }
    }

    const fn free_next(next: u32) -> Self {
        Self {
            active_tokens: next,
            clean: false,
            denom: 0,
        }
    }
}

/// 64-bit tag of a worker handle's address, the identity [`LoadSnapshot::scored_for`] checks, so a
/// same-URL replacement never matches its predecessor. A new handle cannot reuse the address of a
/// counted tag: the entry that counts it holds a `Weak`, which keeps that allocation alive.
#[inline]
pub(crate) fn decode_member_tag(worker: &dyn Worker) -> u64 {
    let mut h = (worker as *const dyn Worker as *const () as usize) as u64;
    h ^= h >> 30;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^ (h >> 31)
}

/// Accumulator for mean active KV tokens per decode request across a subset of snapshot slots.
/// Uses the same clean-sample preference and fallback as [`LoadSnapshot::decode_active_kv_mean`].
#[derive(Default, Debug, Clone, Copy)]
pub struct DecodeActiveKvMean(DecodeModelTotals);

impl DecodeActiveKvMean {
    /// Fold one [`DecodeSlot`] read from [`LoadSnapshot::decode_pages`].
    #[inline]
    pub fn record_slot(&mut self, slot: DecodeSlot) {
        if slot.denom == 0 {
            return;
        }
        self.0.add_contrib(DecodeContribution {
            active_tokens: slot.active_tokens,
            denom: slot.denom,
            clean: slot.clean,
        });
    }

    /// Mean active KV tokens per decode request over recorded slots, or `0` when none is active.
    #[inline]
    pub fn mean_active_tokens(&self) -> u32 {
        self.0.mean_active_tokens()
    }
}

#[cfg_attr(test, derive(Debug))]
#[derive(Clone)]
struct DecodeMeanSample {
    contrib: DecodeContribution,
    models: Arc<[Arc<str>]>,
    member_tag: u64,
}

#[cfg_attr(test, derive(Debug))]
#[derive(Clone)]
pub(super) struct Reading {
    load: Arc<WorkerLoadResponse>,
    sampled_at: Instant,
    rank_fresh_at: Option<Arc<[Option<Instant>]>>,
    revision: u64,
    baseline_slot: Option<NonZeroU32>,
    running_window: Option<NonZeroU32>,
    /// The window later reports inherit; a remap union keeps the one from before it.
    retained_window: Option<NonZeroU32>,
    /// True when `retained_window` came from a pushed report or pushed-affected poll; only this
    /// flag propagates through `inherit_window` (`false` when `retained_window` is `None`).
    retained_window_pushed: bool,
    window_incomplete: bool,
    window_transient: bool,
    /// True when this sample carries pushed stream data: an `Events` report, a poll affected by
    /// its pushed file's rows or metadata (including poll-history width recorded in
    /// `file.coverage`), or a report that inherited a pushed `retained_window`.
    /// `retire_pushed_loads_if` withdraws such a sample even after eviction removes the file.
    has_pushed: bool,
    state: SampleState,
    /// Effective retention timestamp: the older of the report's and newest busy rank's freshness
    /// instants (`None` when all current ranks are idle or the reading was not built `Live`).
    retention_at: Option<Instant>,
    placeholder_waiting: bool,
    prefill_pending: bool,
    replayed: bool,
    keep_demoted: bool,
    decode_slot: Option<NonZeroU32>,
    decode_mean: Option<DecodeMeanSample>,
    unmeasured_decode: bool,
    overlap: Option<Arc<[OverlapRank]>>,
    lone_estimate_lead_ms: u8,
    unread_lead_ms: u8,
    complete_at: Option<Instant>,
    complete_ranks: u32,
}

impl Reading {
    fn new(load: Arc<WorkerLoadResponse>, sampled_at: Instant, state: SampleState) -> Self {
        Self::with_observe(load, sampled_at, state, &[])
    }

    fn with_observe(
        load: Arc<WorkerLoadResponse>,
        sampled_at: Instant,
        state: SampleState,
        placeholder_observe: &[PlaceholderObserve],
    ) -> Self {
        // A gateway rollup can hold a whole fleet. Classify it once before publication.
        let has_pushed = load.source == LoadReportSource::Events;
        let mut window = WindowAccumulator::default();
        let (busy_at, n, lo, has_ph, has_wait, prefill_pending) = load.current_ranks().fold(
            (None, 0, None, false, false, false),
            |(busy_at, n, lo, has_ph, has_wait, has_pp), r| {
                let at = r.sampled_at.unwrap_or(sampled_at);
                let busy_at = if r.num_running_reqs > 0 || r.num_waiting_reqs > 0 {
                    Some(busy_at.map_or(at, |p: Instant| p.max(at)))
                } else {
                    busy_at
                };
                let wait = r.num_waiting_uncached_tokens > 0
                    || (!r.is_placeholder && r.num_waiting_reqs > 0);
                window.push(r.max_running_requests);
                (
                    busy_at,
                    n + 1,
                    Some(lo.map_or(at, |p: Instant| p.min(at))),
                    has_ph || r.is_placeholder,
                    has_wait || wait,
                    has_pp || r.prefill_pending_tokens.is_some(),
                )
            },
        );
        let retention_at = busy_at
            .filter(|_| state == SampleState::Live)
            .map(|busy| sampled_at.min(busy));
        let complete = load.lists_every_rank() && n == load.loads.len();
        let (complete_ranks, complete_at) = if complete {
            (
                u32::try_from(n).unwrap_or(u32::MAX),
                Some(lo.unwrap_or(sampled_at)),
            )
        } else {
            (0, None)
        };
        let (running_window, window_incomplete) = if state == SampleState::Starting {
            (None, false)
        } else if complete {
            match window.finish() {
                StatedWindow::Known(w) => (NonZeroU32::new(w), false),
                StatedWindow::None => (None, false),
                StatedWindow::Incomplete => (None, true),
            }
        } else {
            (None, true)
        };
        let placeholder_waiting = has_ph && has_wait;
        let overlap = placeholder_waiting.then(|| {
            load.current_ranks()
                .map(|row| {
                    let s_at = row.sampled_at.unwrap_or(sampled_at);
                    let observe_at = if row.is_placeholder {
                        placeholder_observe
                            .iter()
                            .find_map(|&(rank, at, _)| (rank == row.dp_rank).then_some(at))
                            .unwrap_or(s_at)
                    } else {
                        s_at
                    };
                    OverlapRank {
                        dp_rank: row.dp_rank,
                        observe_at,
                        sampled_at: s_at,
                        waiting_tokens: row.num_waiting_uncached_tokens.max(0) as u32,
                        waiting_reqs: row.num_waiting_reqs.max(0) as u32,
                        is_placeholder: row.is_placeholder,
                    }
                })
                .collect::<Vec<_>>()
                .into()
        });
        // A servicer of one rank reads an estimate and hands it to the stream in one poll; one of
        // several reads them all first. A placeholder states no age, so a wait for a full HTTP/2
        // window to open does not show here, nor does the trip.
        let lone_estimate_lead_ms = match (load.loads.as_slice(), placeholder_observe) {
            ([row], &[(_, at, true)])
                if row.num_waiting_reqs == 0 && row.num_waiting_uncached_tokens > 0 =>
            {
                let lead = at.saturating_duration_since(row.sampled_at.unwrap_or(sampled_at));
                u8::try_from(lead.as_millis()).unwrap_or(0)
            }
            _ => 0,
        };
        Self {
            load,
            sampled_at,
            rank_fresh_at: None,
            revision: 0,
            baseline_slot: None,
            running_window,
            retained_window: running_window,
            retained_window_pushed: running_window.is_some() && has_pushed,
            window_incomplete,
            window_transient: false,
            has_pushed,
            state,
            retention_at,
            placeholder_waiting,
            prefill_pending,
            replayed: false,
            keep_demoted: false,
            decode_slot: None,
            decode_mean: None,
            unmeasured_decode: false,
            overlap,
            lone_estimate_lead_ms,
            unread_lead_ms: 0,
            complete_at,
            complete_ranks,
        }
    }

    fn complete(&self) -> Option<(usize, Instant)> {
        self.complete_at
            .map(|at| (self.complete_ranks as usize, at))
    }

    fn scored_complete_at(&self) -> Option<Instant> {
        self.scored().then_some(self.complete_at).flatten()
    }

    fn decode_sampled_at(&self) -> Instant {
        match self.load.loads.as_slice() {
            [rank] if rank.worker.is_none() && !rank.is_placeholder && !rank.verdict_excluded => {
                rank.sampled_at.unwrap_or(self.sampled_at)
            }
            _ => self.sampled_at,
        }
    }

    fn decode_sample_window(&self) -> (Instant, Instant) {
        let start = self.decode_sampled_at();
        let end = match (self.load.loads.as_slice(), self.rank_fresh_at.as_deref()) {
            ([rank], Some([Some(fresh)]))
                if rank.worker.is_none() && !rank.is_placeholder && !rank.verdict_excluded =>
            {
                (*fresh).max(start)
            }
            _ => start,
        };
        (start, end)
    }

    fn baseline_at(&self, worker: &dyn Worker) -> Instant {
        if worker.worker_type() == &WorkerType::Decode {
            self.decode_sampled_at()
        } else {
            self.sampled_at
        }
    }

    fn measure_decode_with_models(
        &mut self,
        worker: &dyn Worker,
        counts: &mut DecodeCounts,
        models: Arc<[Arc<str>]>,
        local_at_sample: Option<usize>,
    ) {
        if worker.worker_type() == &WorkerType::Decode {
            if let Some(tokens) = self.load.decode_active_kv_tokens(&worker.metadata().spec) {
                let contrib = if self.scored() {
                    let reported = u64::try_from(self.load.total_running_reqs().max(0))
                        .unwrap_or(0)
                        + u64::try_from(self.load.total_waiting_reqs().max(0)).unwrap_or(0);
                    let (local, known_baseline) = match local_at_sample {
                        Some(local) => (local as u64, true),
                        None => (worker.load() as u64, false),
                    };
                    let effective = reported.max(local);
                    let clean = known_baseline && reported > 0 && local <= reported;
                    (effective > 0).then_some(DecodeContribution {
                        active_tokens: tokens,
                        denom: effective,
                        clean,
                    })
                } else {
                    None
                };
                self.decode_slot = counts.insert(DecodeSlot::pack(tokens, contrib));
                if self.decode_slot.is_some() && self.scored() {
                    self.decode_mean = Some(counts.add_mean(
                        contrib.unwrap_or_default(),
                        models,
                        decode_member_tag(worker),
                    ));
                }
            } else {
                self.decode_slot = None;
            }
            self.unmeasured_decode = self.decode_slot.is_none();
            counts.unmeasured += usize::from(self.unmeasured_decode);
        }
    }

    #[cfg(any(test, feature = "test-util"))]
    fn measure_decode(
        &mut self,
        worker: &dyn Worker,
        counts: &mut DecodeCounts,
        local_at_sample: Option<usize>,
    ) {
        self.measure_decode_with_models(
            worker,
            counts,
            worker_registered_models(worker),
            local_at_sample,
        );
    }

    fn eligible_unread(&self) -> Option<(u32, u8)> {
        let [row] = self.load.loads.as_slice() else {
            return None;
        };
        (self.scored()
            && self.load.source == LoadReportSource::Events
            && self.load.dp_rank_count == 1
            && !row.verdict_excluded
            && row.worker.is_none())
        .then_some((row.prefill_pending_tokens?, self.unread_lead_ms))
    }

    fn retained_window_origin(&self) -> Option<(NonZeroU32, bool)> {
        self.retained_window
            .map(|window| (window, self.retained_window_pushed))
    }

    fn inherit_window(&mut self, earlier: Option<(NonZeroU32, bool)>) {
        let (window, pushed) = earlier.map_or((None, false), |(w, p)| (Some(w), p));
        if self.window_incomplete {
            self.running_window = window;
            self.retained_window = window;
            self.retained_window_pushed = pushed;
            self.has_pushed |= pushed;
        } else if self.window_transient {
            self.retained_window = window;
            self.retained_window_pushed = pushed;
            self.has_pushed |= pushed;
        }
    }

    fn scored(&self) -> bool {
        matches!(self.state, SampleState::Live | SampleState::KeptForScoring)
    }

    fn update_retention(&mut self, report_fresh_at: Option<Instant>) {
        let Some(fresh) = self.rank_fresh_at.as_deref() else {
            return;
        };
        if self.retention_at.is_none() {
            return;
        }
        let mut busy_fresh: Option<Instant> = None;
        for (i, r) in self.load.loads.iter().enumerate() {
            if r.verdict_excluded {
                continue;
            }
            if r.num_running_reqs > 0 || r.num_waiting_reqs > 0 {
                let at = fresh.get(i).copied().flatten();
                let row_at = r.sampled_at.max(at).unwrap_or(self.sampled_at);
                busy_fresh = Some(busy_fresh.map_or(row_at, |p| p.max(row_at)));
            }
        }
        let report_at = report_fresh_at.unwrap_or(self.sampled_at);
        self.retention_at = busy_fresh.map(|busy| report_at.min(busy));
    }

    fn retained_state(&self, failed_at: Option<Instant>) -> Option<SampleState> {
        if !self.scored() {
            return None;
        }
        let recent = failed_at
            .zip(self.retention_at)
            .is_some_and(|(now, at)| now.saturating_duration_since(at) < KEPT_REPORT_LIFE);
        let next = if recent {
            SampleState::KeptForScoring
        } else {
            SampleState::AdmissionOnly
        };
        (next != self.state).then_some(next)
    }

    // Rebuilds stop scoring every report. A failed poll keeps recent busy
    // reports eligible, but cannot bring back a report already set aside.
    fn retain(&mut self, failed_at: Option<Instant>) -> bool {
        let Some(next) = self.retained_state(failed_at) else {
            return false;
        };
        self.state = next;
        true
    }
}

fn key_for_worker(worker: &dyn Worker) -> LoadKey {
    let object: &dyn Any = worker;
    if let Some(basic) = object.downcast_ref::<BasicWorker>() {
        return basic.load_key().clone();
    }
    LoadKey::for_url(worker.url())
}

/// One publication per URL. A withdrawal keeps its owner and sequence
/// number so an older snapshot cannot restore the withdrawn sample.
#[derive(Clone)]
struct LoadEntry {
    source: Weak<dyn Worker>,
    key: LoadKey,
    publication: u64,
    published_at: Instant,
    unread: Option<Arc<[Arc<str>]>>,
    sample: Option<Reading>,
    overflow_sample: Option<Arc<OverflowSample>>,
}

impl LoadEntry {
    fn scored_cell(&self) -> Option<ScoredRowCell> {
        let sample = self.sample.as_ref().filter(|s| s.scored())?;
        let publication = NonZeroU64::new(self.publication)?;
        let (mut summary, oldest) = ScoredSummary::from_report(&sample.load, sample.sampled_at);
        summary.lone_estimate_lead_ms = sample.lone_estimate_lead_ms;
        #[cfg(any(test, feature = "test-util"))]
        let source_addr = if Weak::ptr_eq(&self.source, &LoadSnapshot::no_source()) {
            0
        } else {
            self.source.as_ptr() as *const () as usize
        };
        #[cfg(not(any(test, feature = "test-util")))]
        let source_addr = self.source.as_ptr() as *const () as usize;
        Some(ScoredRowCell {
            source_addr,
            row: ScoredRow {
                publication,
                oldest_packed: load_clock_packed(oldest).unwrap_or(i64::MIN),
                summary,
                decode_slot: sample.decode_slot,
            },
        })
    }

    fn scored_overlap(&self) -> Option<Arc<[OverlapRank]>> {
        let sample = self.sample.as_ref().filter(|s| s.scored())?;
        sample.overlap.as_ref().map(Arc::clone)
    }

    fn eligible_unread(&self) -> Option<(u32, u8)> {
        self.unread
            .as_ref()
            .and_then(|_| self.sample.as_ref()?.eligible_unread())
    }

    fn came_from(&self, worker: &Arc<dyn Worker>) -> bool {
        ptr::addr_eq(self.source.as_ptr(), Arc::as_ptr(worker))
    }

    fn matches_worker(&self, worker: &dyn Worker) -> bool {
        #[cfg(any(test, feature = "test-util"))]
        if Weak::ptr_eq(&self.source, &LoadSnapshot::no_source()) {
            return true;
        }
        ptr::addr_eq(self.source.as_ptr(), worker)
    }

    fn update(&self) -> LoadUpdate<'_> {
        let Some(sample) = &self.sample else {
            return LoadUpdate::Withdrawn(self.publication);
        };
        LoadUpdate::Sample(LoadSample {
            load: &sample.load,
            sampled_at: sample.sampled_at,
            publication: self.publication,
            starting: sample.state == SampleState::Starting,
            running_window: sample.running_window.map(NonZeroU32::get),
            overlap: sample.overlap.as_deref(),
        })
    }

    fn live(&self) -> Option<&Reading> {
        self.sample
            .as_ref()
            .filter(|s| s.state == SampleState::Live)
    }

    fn is_scored(&self) -> bool {
        self.sample.as_ref().is_some_and(Reading::scored)
    }

    fn has_placeholder_waiting(&self) -> bool {
        self.sample
            .as_ref()
            .is_some_and(|s| s.scored() && s.placeholder_waiting)
    }

    fn has_prefill_pending(&self) -> bool {
        self.sample
            .as_ref()
            .is_some_and(|s| s.scored() && s.prefill_pending)
    }
}

// A late rank can move the sample time back. Keep publication order across monitor changes.
fn next_publication() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

static PUBLISHED_LOADS: AtomicU64 = AtomicU64::new(0);

/// Process-wide counter across all load feeds: a value read before borrowing a feed, if still
/// equal later, means that feed published nothing newer. Compare for equality only.
pub fn published_loads() -> u64 {
    PUBLISHED_LOADS.load(Ordering::Acquire)
}

/// A worker's latest publication: its sample, or the publication number of an empty answer that
/// withdrew its sample.
#[derive(Clone, Copy, Debug)]
pub enum LoadUpdate<'a> {
    Sample(LoadSample<'a>),
    Withdrawn(u64),
}

impl<'a> LoadUpdate<'a> {
    pub fn publication(&self) -> u64 {
        match self {
            Self::Sample(sample) => sample.publication,
            Self::Withdrawn(publication) => *publication,
        }
    }

    pub fn sample(self) -> Option<LoadSample<'a>> {
        match self {
            Self::Sample(sample) => Some(sample),
            Self::Withdrawn(_) => None,
        }
    }
}

/// One worker's sample as admission reads it ([`LoadSnapshot::sample_for`]).
#[derive(Clone, Copy, Debug)]
pub struct LoadSample<'a> {
    pub load: &'a WorkerLoadResponse,
    pub sampled_at: Instant,
    /// Orders samples across monitor runs. Retained samples and exact push replays keep it.
    pub publication: u64,
    /// A starting record says the worker is idle, but not which sends its engine has seen.
    pub starting: bool,
    /// The window admission holds this sample to: the last complete report's, kept across
    /// incomplete reports and failed polls. A report that lists a remapped worker's old and new
    /// rank IDs together states its current ranks' sum when each states a window, and later
    /// reports keep the window from before it.
    pub running_window: Option<u32>,
    /// Current-rank overlap metadata when the sample mixes a placeholder with waiting work.
    /// Kept on `AdmissionOnly` samples too; scoring gates on [`LoadSnapshot::overlap_ranks_for`].
    pub overlap: Option<&'a [OverlapRank]>,
}

/// Current-rank overlap metadata for a report mixing a placeholder with waiting work
/// ([`LoadSnapshot::has_placeholder_waiting`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OverlapRank {
    /// Data-parallel rank identifier (`SchedulerLoadSnapshot::dp_rank`).
    pub dp_rank: i32,
    /// Conservative gateway-clock observation anchor: un-margined `min(received_at, sent_by) - age`
    /// for pushed non-ZMQ placeholders (may precede a burst sample), and `sampled_at` otherwise.
    pub observe_at: Instant,
    /// Row sample instant on the gateway clock (`SchedulerLoadSnapshot::sampled_at`), margin included.
    pub sampled_at: Instant,
    /// Queued uncached tokens clamped at zero (`SchedulerLoadSnapshot::num_waiting_uncached_tokens`).
    pub waiting_tokens: u32,
    /// Queued request count clamped at zero (`SchedulerLoadSnapshot::num_waiting_reqs`).
    pub waiting_reqs: u32,
    /// Whether this row is a servicer placeholder (`SchedulerLoadSnapshot::is_placeholder`).
    pub is_placeholder: bool,
}

/// Active-KV totals summed O(1) over scored decode reports.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct DecodeModelTotals {
    clean_active_tokens: u128,
    clean_requests: u64,
    all_active_tokens: u128,
    all_requests: u64,
    workers: u32,
    member_xor: u64,
    member_sum: u64,
}

impl DecodeModelTotals {
    fn from_member(c: DecodeContribution, member_tag: u64) -> Self {
        let mut totals = Self::default();
        totals.add_member(c, member_tag);
        totals
    }

    fn add_contrib(&mut self, c: DecodeContribution) {
        if c.clean {
            self.clean_active_tokens += u128::from(c.active_tokens);
            self.clean_requests += c.denom;
        }
        self.all_active_tokens += u128::from(c.active_tokens);
        self.all_requests += c.denom;
    }

    fn add_member(&mut self, c: DecodeContribution, member_tag: u64) {
        self.add_contrib(c);
        self.workers += 1;
        self.member_xor ^= member_tag;
        self.member_sum = self.member_sum.wrapping_add(member_tag);
    }

    fn sub_member(&mut self, c: DecodeContribution, member_tag: u64) {
        if c.clean {
            self.clean_active_tokens = self
                .clean_active_tokens
                .saturating_sub(u128::from(c.active_tokens));
            self.clean_requests = self.clean_requests.saturating_sub(c.denom);
        }
        self.all_active_tokens = self
            .all_active_tokens
            .saturating_sub(u128::from(c.active_tokens));
        self.all_requests = self.all_requests.saturating_sub(c.denom);
        self.workers = self.workers.saturating_sub(1);
        self.member_xor ^= member_tag;
        self.member_sum = self.member_sum.wrapping_sub(member_tag);
    }

    fn matches_members(&self, count: u32, xor: u64, sum: u64) -> bool {
        self.workers == count && self.member_xor == xor && self.member_sum == sum
    }

    /// Prefers clean workers (local load constant over the sample window and `<= reported`, see
    /// `Reading::decode_sample_window`); otherwise divides by `reported.max(local)`, where an
    /// unknown window reads the current load.
    fn mean_active_tokens(&self) -> u32 {
        let (tokens, reqs) = if self.clean_requests > 0 {
            (self.clean_active_tokens, self.clean_requests)
        } else if self.all_requests > 0 {
            (self.all_active_tokens, self.all_requests)
        } else {
            return 0;
        };
        let reqs = u128::from(reqs);
        u32::try_from((tokens + reqs / 2) / reqs).unwrap_or(u32::MAX)
    }
}

fn add_model_totals(
    by_model: &mut PersistentMap<DecodeModelTotals>,
    model: &str,
    contrib: DecodeContribution,
    member_tag: u64,
) {
    if let Some(totals) = by_model.get_mut(model) {
        totals.add_member(contrib, member_tag);
        return;
    }
    by_model.upsert(
        model,
        DecodeModelTotals::from_member(contrib, member_tag),
        |_| {},
    );
}

fn sub_model_totals(
    by_model: &mut PersistentMap<DecodeModelTotals>,
    model: &str,
    contrib: DecodeContribution,
    member_tag: u64,
) {
    let empty = if let Some(totals) = by_model.get_mut(model) {
        totals.sub_member(contrib, member_tag);
        totals.workers == 0
    } else {
        false
    };
    if empty {
        by_model.remove(model);
    }
}

/// Vacant positions link to the next vacant position (zero ends the list).
#[derive(Clone, Default)]
struct DecodeCounts {
    pages: Arc<Vec<Arc<[DecodeSlot; 256]>>>,
    used: u32,
    free: Option<NonZeroU32>,
    unmeasured: usize,
    fleet: DecodeModelTotals,
    by_model: PersistentMap<DecodeModelTotals>,
}

impl DecodeCounts {
    #[inline]
    fn get(&self, slot: NonZeroU32) -> Option<DecodeSlot> {
        let i = (slot.get() - 1) as usize;
        self.pages.get(i / 256).map(|page| page[i % 256])
    }

    fn cell(&mut self, slot: NonZeroU32) -> &mut DecodeSlot {
        let i = (slot.get() - 1) as usize;
        let pages = Arc::make_mut(&mut self.pages);
        if i / 256 == pages.len() {
            pages.push(Arc::new([DecodeSlot::default(); 256]));
        }
        &mut Arc::make_mut(&mut pages[i / 256])[i % 256]
    }

    fn insert(&mut self, value: DecodeSlot) -> Option<NonZeroU32> {
        let slot = if let Some(slot) = self.free {
            self.free = NonZeroU32::new(self.cell(slot).active_tokens);
            slot
        } else {
            self.used = self.used.checked_add(1)?;
            NonZeroU32::new(self.used)?
        };
        *self.cell(slot) = value;
        Some(slot)
    }

    fn add_mean(
        &mut self,
        contrib: DecodeContribution,
        models: Arc<[Arc<str>]>,
        member_tag: u64,
    ) -> DecodeMeanSample {
        self.fleet.add_member(contrib, member_tag);
        for model_id in models.iter() {
            add_model_totals(&mut self.by_model, model_id, contrib, member_tag);
        }
        DecodeMeanSample {
            contrib,
            models,
            member_tag,
        }
    }

    fn subtract_mean(&mut self, sample: &DecodeMeanSample) {
        self.fleet.sub_member(sample.contrib, sample.member_tag);
        for model_id in sample.models.iter() {
            sub_model_totals(
                &mut self.by_model,
                model_id,
                sample.contrib,
                sample.member_tag,
            );
        }
    }

    /// Retires a sample's mean contribution when it leaves scored state before eviction.
    fn retire_mean(&mut self, sample: &mut Reading) {
        if let Some(mean) = sample.decode_mean.take() {
            self.subtract_mean(&mean);
        }
        if let Some(slot) = sample.decode_slot {
            let cell = self.cell(slot);
            cell.denom = 0;
            cell.clean = false;
        }
    }

    /// Every replacement and eviction retires the old sample's position.
    fn remove(&mut self, entry: &LoadEntry) {
        let Some(sample) = &entry.sample else { return };
        self.unmeasured -= usize::from(sample.unmeasured_decode);
        if let Some(mean) = &sample.decode_mean {
            self.subtract_mean(mean);
        }
        if let Some(slot) = sample.decode_slot {
            *self.cell(slot) = DecodeSlot::free_next(self.free.map_or(0, NonZeroU32::get));
            self.free = Some(slot);
        }
    }
}

/// Slots per copy-on-write page in [`LoadSnapshot::local_baseline_pages`].
pub const LOCAL_BASELINE_PAGE: usize = 64;

/// Reconciled local in-flight count at a worker report's sample instant
/// (the latest busy DP rank's instant when any DP rank reports work).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LocalBaseline {
    pub local_at_sample: u32,
    pub sampled_at: Instant,
}

/// One worker's scored report with its one-based column positions in
/// [`LoadSnapshot::decode_pages`] and [`LoadSnapshot::local_baseline_pages`].
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct ScoredLoad<'a> {
    pub sample: LoadSample<'a>,
    pub decode_slot: Option<NonZeroU32>,
    /// One-based slot in [`LoadSnapshot::local_baseline_pages`] and
    /// [`LoadSnapshot::local_baseline`]; valid in later snapshots only while
    /// [`LoadSnapshot::changed_since`] does not report this worker.
    pub baseline_slot: Option<NonZeroU32>,
}

const SAMPLED_SUBPAGE: usize = 8;
const SAMPLED_SUBPAGES: usize = LOCAL_BASELINE_PAGE / SAMPLED_SUBPAGE;

const _: () = assert!(LOCAL_BASELINE_PAGE.is_multiple_of(SAMPLED_SUBPAGE));

type SampledSubpage = Arc<[Option<Instant>; SAMPLED_SUBPAGE]>;
type SampledPage = Arc<[Option<SampledSubpage>; SAMPLED_SUBPAGES]>;

/// Vacant positions link to the next vacant position in `local_pages` (zero ends the list)
/// and hold `None` in `sampled_pages`.
#[derive(Clone, Default)]
struct LocalBaselines {
    local_pages: Arc<[Arc<[u32; LOCAL_BASELINE_PAGE]>]>,
    sampled_pages: Arc<[SampledPage]>,
    used: u32,
    free: Option<NonZeroU32>,
}

#[inline]
fn baseline_pos(slot: NonZeroU32) -> (usize, usize) {
    let i = (slot.get() - 1) as usize;
    (i / LOCAL_BASELINE_PAGE, i % LOCAL_BASELINE_PAGE)
}

fn mutate_page<P: Clone>(
    pages: &mut Arc<[P]>,
    page: usize,
    mut make_page: impl FnMut() -> P,
    edit: impl FnOnce(&mut P),
) {
    if let Some(slot) = Arc::get_mut(pages).and_then(|slice| slice.get_mut(page)) {
        edit(slot);
        return;
    }
    let old_len = pages.len();
    let new_len = old_len.max(page + 1);
    let mut updated = pages.get(page).cloned().unwrap_or_else(&mut make_page);
    edit(&mut updated);
    let mut slot = Some(updated);
    *pages = Arc::from_iter((0..new_len).map(|i| {
        if i == page {
            slot.take().unwrap_or_else(&mut make_page)
        } else {
            pages.get(i).cloned().unwrap_or_else(&mut make_page)
        }
    }));
}

fn write_local_cell(
    pages: &mut Arc<[Arc<[u32; LOCAL_BASELINE_PAGE]>]>,
    (page, offset): (usize, usize),
    value: u32,
) {
    if pages.get(page).is_some_and(|p| p[offset] == value) {
        return;
    }
    mutate_page(
        pages,
        page,
        || Arc::new([0; LOCAL_BASELINE_PAGE]),
        |leaf| {
            Arc::make_mut(leaf)[offset] = value;
        },
    );
}

fn write_sampled_cell(
    pages: &mut Arc<[SampledPage]>,
    (page, offset): (usize, usize),
    value: Option<Instant>,
) {
    let sub = offset / SAMPLED_SUBPAGE;
    let sub_off = offset % SAMPLED_SUBPAGE;
    let current = pages
        .get(page)
        .and_then(|p| p[sub].as_deref())
        .and_then(|leaf| leaf[sub_off]);
    if current == value {
        return;
    }
    mutate_page(
        pages,
        page,
        || Arc::new([const { None }; SAMPLED_SUBPAGES]),
        |mid| {
            let leaf =
                Arc::make_mut(mid)[sub].get_or_insert_with(|| Arc::new([None; SAMPLED_SUBPAGE]));
            Arc::make_mut(leaf)[sub_off] = value;
        },
    );
}

impl LocalBaselines {
    fn alloc(&mut self) -> Option<NonZeroU32> {
        if let Some(slot) = self.free {
            let (page, offset) = baseline_pos(slot);
            let next = self.local_pages.get(page).map_or(0, |p| p[offset]);
            self.free = NonZeroU32::new(next);
            return Some(slot);
        }
        self.used = self.used.checked_add(1)?;
        NonZeroU32::new(self.used)
    }

    fn update(&mut self, slot: Option<NonZeroU32>, b: LocalBaseline) -> Option<NonZeroU32> {
        let slot = slot.or_else(|| self.alloc())?;
        let pos = baseline_pos(slot);
        write_local_cell(&mut self.local_pages, pos, b.local_at_sample);
        write_sampled_cell(&mut self.sampled_pages, pos, Some(b.sampled_at));
        Some(slot)
    }

    fn remove(&mut self, entry: &LoadEntry) {
        if let Some(slot) = entry.sample.as_ref().and_then(|s| s.baseline_slot) {
            self.free_slot(slot);
        }
    }

    fn free_slot(&mut self, slot: NonZeroU32) {
        let pos = baseline_pos(slot);
        let next = self.free.map_or(0, NonZeroU32::get);
        write_sampled_cell(&mut self.sampled_pages, pos, None);
        write_local_cell(&mut self.local_pages, pos, next);
        self.free = Some(slot);
    }

    #[inline]
    fn get(&self, slot: NonZeroU32) -> Option<LocalBaseline> {
        let (page, offset) = baseline_pos(slot);
        let sub = offset / SAMPLED_SUBPAGE;
        let sub_off = offset % SAMPLED_SUBPAGE;
        Some(LocalBaseline {
            local_at_sample: self.local_pages.get(page)?[offset],
            sampled_at: self.sampled_pages.get(page)?[sub].as_deref()?[sub_off]?,
        })
    }
}

/// Must be a power of two.
const DELTA_HISTORY: usize = 8;

const MAX_CHANGED_KEYS: usize = 1024;

fn next_stream_id() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// Position of a [`LoadSnapshot`] in its publisher's stream, passed to
/// [`LoadSnapshot::changed_since`] to read only the workers that changed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LoadCursor {
    stream: u64,
    sequence: u64,
}

impl LoadCursor {
    /// Whether `self` is strictly later than `other` on the same non-zero publisher stream.
    #[inline]
    pub fn is_after(self, other: Self) -> bool {
        self.stream != 0 && self.stream == other.stream && self.sequence > other.sequence
    }
}

#[derive(Clone, Default)]
enum ChangedKeys {
    #[default]
    All,
    One(Arc<str>),
    Many(Arc<[Arc<str>]>),
}

impl ChangedKeys {
    fn as_slice(&self) -> &[Arc<str>] {
        match self {
            Self::All => &[],
            Self::One(key) => std::slice::from_ref(key),
            Self::Many(keys) => keys,
        }
    }
}

enum ChangedBuilder {
    Empty,
    One(Arc<str>),
    Many(Vec<Arc<str>>),
    All,
}

impl ChangedBuilder {
    fn record(&mut self, key: Arc<str>) {
        match self {
            Self::Empty => *self = Self::One(key),
            Self::One(first) => {
                if **first != *key {
                    let first = Arc::clone(first);
                    *self = Self::Many(vec![first, key]);
                }
            }
            Self::Many(keys) => {
                if keys.len() >= MAX_CHANGED_KEYS {
                    *self = Self::All;
                } else {
                    keys.push(key);
                }
            }
            Self::All => {}
        }
    }

    fn record_all(&mut self) {
        *self = Self::All;
    }

    fn is_empty(&self) -> bool {
        matches!(self, Self::Empty)
    }

    fn finish(self) -> ChangedKeys {
        match self {
            Self::Empty | Self::All => ChangedKeys::All,
            Self::One(key) => ChangedKeys::One(key),
            Self::Many(mut keys) => {
                keys.sort_unstable();
                keys.dedup();
                if keys.len() == 1 {
                    ChangedKeys::One(keys.swap_remove(0))
                } else {
                    ChangedKeys::Many(Arc::from(keys))
                }
            }
        }
    }
}

/// Iterator over worker URLs that changed between snapshots.
pub struct ChangedKeysIter<'a> {
    deltas: &'a [ChangedKeys; DELTA_HISTORY],
    next_seq: u64,
    remaining: u8,
    current: std::slice::Iter<'a, Arc<str>>,
}

impl<'a> Iterator for ChangedKeysIter<'a> {
    type Item = &'a str;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if let Some(key) = self.current.next() {
                return Some(key.as_ref());
            }
            if self.remaining == 0 {
                return None;
            }
            let slot = &self.deltas[(self.next_seq as usize) & (DELTA_HISTORY - 1)];
            self.next_seq = self.next_seq.wrapping_add(1);
            self.remaining -= 1;
            self.current = slot.as_slice().iter();
        }
    }
}

/// An immutable point-in-time view of every published worker load.
#[derive(Clone, Default)]
pub struct LoadSnapshot {
    entries: PersistentMap<LoadEntry>,
    scored_rows: ScoredRows,
    counts: DecodeCounts,
    overflow: OverflowPools,
    placeholder_waiting: usize,
    prefill_pending: usize,
    unread: UnreadModels,
    baselines: LocalBaselines,
    latest_complete_at: Option<Instant>,
    stream: u64,
    sequence: u64,
    delta_len: u8,
    deltas: [ChangedKeys; DELTA_HISTORY],
}

fn advance_complete(slot: &mut Option<Instant>, sample: Option<&Reading>) {
    if let Some(at) = sample.and_then(Reading::scored_complete_at) {
        *slot = Some(slot.map_or(at, |prev| prev.max(at)));
    }
}

impl std::fmt::Debug for LoadSnapshot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LoadSnapshot")
            .field("entries", &self.entries.len())
            .finish()
    }
}

impl LoadSnapshot {
    pub fn get(&self, url: &str) -> Option<&WorkerLoadResponse> {
        Some(self.entries.get(url)?.live()?.load.as_ref())
    }

    /// A worker's report with the instant its sample was taken.
    pub fn report(&self, url: &str) -> Option<(&WorkerLoadResponse, Instant)> {
        let sample = self.entries.get(url)?.live()?;
        Some((sample.load.as_ref(), sample.sampled_at))
    }

    /// Live report of `url` with sample instant, monotonic revision, and per-rank freshness.
    pub fn report_with_revision(&self, url: &str) -> Option<RevisionedReport<'_>> {
        let s = self.entries.get(url)?.live()?;
        Some((
            &s.load,
            s.sampled_at,
            s.revision,
            s.rank_fresh_at.as_deref(),
        ))
    }

    /// Like [`Self::update_for`], returning revision and per-rank freshness in the same lookup.
    pub fn update_with_revision_for(&self, w: &Arc<dyn Worker>) -> Option<RevisionedUpdate<'_>> {
        let e = self
            .entries
            .get(w.url())
            .filter(|e| e.matches_worker(&**w))?;
        let (rev, fresh) = e
            .sample
            .as_ref()
            .map_or((0, None), |s| (s.revision, s.rank_fresh_at.as_deref()));
        Some((e.update(), rev, fresh))
    }

    /// Like [`Self::report_or_kept_for_worker`], with per-rank receipt freshness when buffered.
    #[inline]
    pub fn report_or_kept_fresh_for_worker(
        &self,
        w: &Arc<dyn Worker>,
    ) -> Option<KeptFreshReport<'_>> {
        let e = self
            .entries
            .get(w.url())
            .filter(|e| e.matches_worker(&**w))?;
        let s = e.sample.as_ref()?;
        s.scored()
            .then_some((&s.load, s.sampled_at, s.rank_fresh_at.as_deref()))
    }

    /// Like [`Self::report_for_worker`], with per-rank receipt freshness when newer than `sampled_at`.
    #[inline]
    pub fn report_fresh_for_worker(&self, w: &Arc<dyn Worker>) -> Option<FreshLoadReport<'_>> {
        let e = self
            .entries
            .get(w.url())
            .filter(|e| e.matches_worker(&**w))?;
        let s = e.live()?;
        let local_at_sample = s
            .baseline_slot
            .and_then(|slot| self.baselines.get(slot))
            .map(|b| b.local_at_sample as usize);
        Some((
            &s.load,
            s.sampled_at,
            local_at_sample,
            s.rank_fresh_at.as_deref(),
        ))
    }

    /// The live or retained report of `worker`, only if `worker` produced it; a failed poll retains
    /// any report, idle or not.
    pub fn report_for(&self, worker: &Arc<dyn Worker>) -> Option<(&WorkerLoadResponse, Instant)> {
        self.sample_for(worker)
            .map(|sample| (sample.load, sample.sampled_at))
    }

    /// Live report of `worker` with its sample instant and reconciled local in-flight baseline,
    /// verified against `worker`'s incarnation.
    #[inline]
    pub fn report_for_worker(
        &self,
        worker: &Arc<dyn Worker>,
    ) -> Option<(&WorkerLoadResponse, Instant, Option<usize>)> {
        let entry = self.entries.get(worker.url())?;
        let sample = entry
            .live()
            .filter(|_| entry.matches_worker(worker.as_ref()))?;
        let local_at_sample = sample
            .baseline_slot
            .and_then(|slot| self.baselines.get(slot))
            .map(|b| b.local_at_sample as usize);
        Some((sample.load.as_ref(), sample.sampled_at, local_at_sample))
    }

    /// Live report of `worker` with its sample instant and decode slot (if measured as a decoder),
    /// verified against `worker`'s incarnation.
    #[inline]
    pub fn live_report_with_decode_slot(
        &self,
        worker: &Arc<dyn Worker>,
    ) -> Option<(&WorkerLoadResponse, Instant, Option<DecodeSlot>)> {
        let entry = self.entries.get(worker.url())?;
        let sample = entry
            .live()
            .filter(|_| entry.matches_worker(worker.as_ref()))?;
        let slot = sample.decode_slot.and_then(|s| self.counts.get(s));
        Some((sample.load.as_ref(), sample.sampled_at, slot))
    }

    /// After a failed poll, only a report whose running or waiting work was sampled in the last 30
    /// seconds remains eligible, until an answer, departure, rebuild or a poll finding either the
    /// report or that work 30 seconds old.
    pub fn report_or_kept(&self, url: &str) -> Option<(&WorkerLoadResponse, Instant)> {
        let sample = self.entries.get(url)?.sample.as_ref()?;
        sample
            .scored()
            .then_some((sample.load.as_ref(), sample.sampled_at))
    }

    /// Borrow the column once. Positions returned by [`Self::decode_report`]
    /// are one-based offsets into this snapshot's pages; each [`DecodeSlot`] carries both active
    /// KV tokens and the request denominator for [`DecodeActiveKvMean::record_slot`].
    pub fn decode_pages(&self) -> &[Arc<[DecodeSlot; 256]>] {
        &self.counts.pages
    }

    /// Borrow the reconciled local-load baseline column once. Only one-based
    /// positions from [`Self::scored_with_baseline_for`] on this snapshot (or an
    /// earlier one not reported by [`Self::changed_since`]) hold counts; vacant
    /// cells hold free-list links and never-used cells hold `0`.
    #[inline]
    pub fn local_baseline_pages(&self) -> &[Arc<[u32; LOCAL_BASELINE_PAGE]>] {
        &self.baselines.local_pages
    }

    /// Reconciled local count and baseline instant for a one-based slot from
    /// [`Self::scored_with_baseline_for`]. Stays valid in later snapshots only
    /// for workers not reported by [`Self::changed_since`]; freed slots are
    /// reused LIFO for other workers.
    #[inline]
    pub fn local_baseline(&self, slot: NonZeroU32) -> Option<LocalBaseline> {
        self.baselines.get(slot)
    }

    /// A sufficient condition for any subset to have comparable decoder
    /// reports. Retired reports awaiting eviction can only make this conservative.
    pub fn all_decodes_measured(&self) -> bool {
        self.counts.unmeasured == 0 && !self.counts.pages.is_empty()
    }

    /// Whether any scored report mixes a current placeholder rank with waiting queue work.
    #[inline]
    pub fn has_placeholder_waiting(&self) -> bool {
        self.placeholder_waiting > 0
    }

    /// Whether a current rank of any scored report carries `prefill_pending_tokens`.
    #[inline]
    pub fn has_prefill_pending(&self) -> bool {
        self.prefill_pending > 0
    }

    fn decode_bucket(&self, model: &str) -> Option<&DecodeModelTotals> {
        if model.is_empty() || model == UNKNOWN_MODEL_ID {
            Some(&self.counts.fleet)
        } else {
            self.counts.by_model.get(model)
        }
    }

    /// Pool-wide mean active KV tokens per decode request for `model` (or across the whole decode
    /// fleet for wildcard placement), or `0` when none is active.
    pub fn decode_active_kv_mean(&self, model: &str) -> u32 {
        self.decode_bucket(model)
            .map_or(0, DecodeModelTotals::mean_active_tokens)
    }

    /// O(1) lookup returning `(mean_active_tokens, exact_membership)` for `model`: `exact_membership`
    /// is true when the bucket's scored decode members match `members`.
    pub fn decode_active_kv_mean_for_pool(
        &self,
        model: &str,
        members: DecodeMembers,
    ) -> (u32, bool) {
        let (count, xor, sum) = members.parts();
        match self.decode_bucket(model) {
            Some(totals) => (
                totals.mean_active_tokens(),
                totals.matches_members(count, xor, sum),
            ),
            None => (0, count == 0),
        }
    }

    /// O(1) lookup of the precomputed overflow pressure and target index for `(model, side)`
    /// when the bucket's scored membership matches `members`.
    #[inline]
    pub fn overflow_side_index(
        &self,
        model: &str,
        worker_type: WorkerType,
        members: DecodeMembers,
    ) -> Option<&OverflowSideIndex> {
        self.overflow.side_index(model, worker_type, members)
    }

    /// Mean active KV tokens per decode request across the given one-based `slots` in
    /// [`Self::decode_pages`], preferring clean samples just like [`Self::decode_active_kv_mean`].
    #[cfg(test)]
    fn decode_active_kv_mean_for_slots(&self, slots: impl IntoIterator<Item = NonZeroU32>) -> u32 {
        let mut mean = DecodeActiveKvMean::default();
        for slot in slots {
            let Some(cell) = self.counts.get(slot) else {
                continue;
            };
            mean.record_slot(cell);
        }
        mean.mean_active_tokens()
    }

    /// `worker`'s live or retained report for scoring, with its sample instant and its one-based
    /// position in [`Self::decode_pages`].
    pub fn decode_report(
        &self,
        worker: &dyn Worker,
    ) -> Option<(&WorkerLoadResponse, Instant, Option<NonZeroU32>)> {
        let (sample, slot) = self.scored_for(worker)?;
        Some((sample.load, sample.sampled_at, slot))
    }

    /// The registry can replace a worker at the same URL before its report is evicted.
    pub fn report_or_kept_for(&self, worker: &Arc<dyn Worker>) -> Option<&WorkerLoadResponse> {
        let entry = self
            .entries
            .get(worker.url())
            .filter(|e| e.came_from(worker))?;
        let sample = entry.sample.as_ref()?;
        sample.scored().then_some(sample.load.as_ref())
    }

    /// The live or retained report available for scoring with its sample instant, verified against
    /// `worker`'s incarnation.
    #[inline]
    pub fn report_or_kept_for_worker(
        &self,
        worker: &Arc<dyn Worker>,
    ) -> Option<(&WorkerLoadResponse, Instant)> {
        let entry = self
            .entries
            .get(worker.url())
            .filter(|e| e.matches_worker(worker.as_ref()))?;
        let sample = entry.sample.as_ref()?;
        sample
            .scored()
            .then_some((sample.load.as_ref(), sample.sampled_at))
    }

    /// Authoritative scored-sample gate for current-rank overlap metadata: `Some` only when
    /// `worker` holds a scored report mixing a placeholder with waiting work (`None` for
    /// `AdmissionOnly` samples, even though [`LoadSample::overlap`] remains populated).
    #[inline]
    pub fn overlap_ranks_for(&self, worker: &dyn Worker) -> Option<&[OverlapRank]> {
        self.scored_for(worker)?.0.overlap
    }

    /// Borrow the precomputed scored-load column once for O(1) lookups by [`LoadKey`].
    #[inline(always)]
    pub fn scored_rows(&self) -> ScoredRowTable<'_> {
        self.scored_rows.table()
    }

    /// Borrow the placeholder overlap column once for O(1) lookups by [`LoadKey::slot`].
    #[inline(always)]
    pub fn overlap_table(&self) -> OverlapTable<'_> {
        self.scored_rows.overlap_table()
    }

    /// Whether any scored regular worker carries an eligible single-rank pushed unread count.
    #[inline(always)]
    pub fn has_unread(&self) -> bool {
        self.unread.total > 0
    }

    /// Whether any scored regular worker for `model` (or the fleet when unspecified) states unread.
    #[inline]
    pub fn has_unread_for_model(&self, model: &str) -> bool {
        match model {
            "" | UNKNOWN_MODEL_ID => self.unread.total > 0,
            _ => self.unread.wildcard > 0 || self.unread.by_model.contains_key(model),
        }
    }

    /// Borrow the eligible single-rank unread prompt column once for O(1) lookups by [`LoadKey`].
    #[inline(always)]
    pub fn unread_table(&self) -> UnreadTable<'_> {
        self.scored_rows.unread_table()
    }

    /// Slot-less fallback for eligible `(prefill_pending_tokens, observe_lead_ms)`.
    #[inline]
    pub fn unread_for(&self, worker: &dyn Worker) -> Option<(u32, u8)> {
        self.entries
            .get(worker.url())
            .filter(|e| e.matches_worker(worker))?
            .eligible_unread()
    }

    /// Precomputed scored load row for `worker` via its [`LoadKey`], verified against `worker`'s
    /// incarnation.
    #[inline]
    pub fn scored_row_by_key(&self, key: &LoadKey, worker: &dyn Worker) -> Option<&ScoredRow> {
        if key.slot().is_none() {
            return self.scored_row_for(worker);
        }
        self.scored_rows.table().get(key, worker)
    }

    /// Precomputed scored load row for `worker` looked up by URL, verified against `worker`'s
    /// incarnation.
    #[inline]
    pub fn scored_row_for(&self, worker: &dyn Worker) -> Option<&ScoredRow> {
        self.scored_row_with_slot_for(worker).map(|(row, _)| row)
    }

    /// Precomputed scored load row and slot for `worker` looked up by URL, verified against
    /// `worker`'s incarnation.
    #[inline]
    pub fn scored_row_with_slot_for(
        &self,
        worker: &dyn Worker,
    ) -> Option<(&ScoredRow, NonZeroU32)> {
        let entry = self
            .entries
            .get(worker.url())
            .filter(|entry| entry.matches_worker(worker))?;
        let slot = entry.key.slot()?;
        Some((self.scored_rows.get_by_slot(Some(slot))?, slot))
    }

    /// The live or kept-for-scoring report, only if `worker` produced it, with its publication
    /// number and its decode position in [`Self::decode_pages`].
    #[inline]
    pub fn scored_for(&self, worker: &dyn Worker) -> Option<(LoadSample<'_>, Option<NonZeroU32>)> {
        let scored = self.scored_with_baseline_for(worker)?;
        Some((scored.sample, scored.decode_slot))
    }

    /// [`Self::scored_for`] with the worker's one-based baseline position in
    /// [`Self::local_baseline_pages`] and [`Self::local_baseline`].
    #[inline]
    pub fn scored_with_baseline_for(&self, worker: &dyn Worker) -> Option<ScoredLoad<'_>> {
        let entry = self
            .entries
            .get(worker.url())
            .filter(|entry| entry.matches_worker(worker))?;
        let scored = entry.sample.as_ref().filter(|s| s.scored())?;
        Some(ScoredLoad {
            sample: entry.update().sample()?,
            decode_slot: scored.decode_slot,
            baseline_slot: scored.baseline_slot,
        })
    }

    /// `worker`'s scored row and the running window kept for it, scored or not: by the slot of
    /// `key`, or by one lookup by URL without one.
    #[inline]
    pub fn scored_row_and_window(
        &self,
        key: Option<&LoadKey>,
        worker: &dyn Worker,
    ) -> (Option<&ScoredRow>, Option<NonZeroU32>) {
        let Some((key, slot)) = key.and_then(|key| Some((key, key.slot()?))) else {
            let entry = self.entries.get(worker.url());
            let entry = entry.filter(|entry| entry.matches_worker(worker));
            let row = entry.and_then(|entry| self.scored_rows.get_by_slot(entry.key.slot()));
            return (row, entry.and_then(|e| e.sample.as_ref()?.running_window));
        };
        let row = self.scored_rows.table().get(key, worker);
        let stated = row.and_then(|row| NonZeroU32::new(row.summary.max_running));
        let kept = || self.scored_rows.window(slot, worker);
        (row, stated.or_else(kept))
    }

    /// `worker`'s scored `(publication, published_at, complete_ranks)` for O(1) credit checks.
    #[inline]
    pub fn scored_coverage_for(&self, worker: &dyn Worker) -> Option<ScoredCoverage> {
        let e = self.entries.get(worker.url())?;
        let s = e.matches_worker(worker).then_some(e.sample.as_ref()?)?;
        s.scored()
            .then_some((e.publication, e.published_at, s.complete()))
    }

    /// Newest complete scored sample instant published since the last clear.
    #[inline]
    pub fn latest_complete_at(&self) -> Option<Instant> {
        self.latest_complete_at
    }

    /// [`Self::report_for`] with the report's publication number and whether
    /// it is a starting record.
    pub fn sample_for(&self, worker: &Arc<dyn Worker>) -> Option<LoadSample<'_>> {
        self.update_for(worker)?.sample()
    }

    pub(super) fn sample_has_pushed(&self, worker: &Arc<dyn Worker>) -> Option<bool> {
        self.entries
            .get(worker.url())
            .filter(|entry| entry.matches_worker(worker.as_ref()))
            .and_then(|entry| entry.sample.as_ref())
            .map(|sample| sample.has_pushed)
    }

    /// The latest publication for `worker`'s registration, a withdrawal by an answer that omitted
    /// its rank included; `None` when the snapshot holds nothing from that registration.
    pub fn update_for(&self, worker: &Arc<dyn Worker>) -> Option<LoadUpdate<'_>> {
        self.entries
            .get(worker.url())
            .filter(|entry| entry.matches_worker(worker.as_ref()))
            .map(LoadEntry::update)
    }

    /// The latest publication number for `worker`'s registration filed at `url`, withdrawals
    /// included; `None` when the snapshot holds nothing from that registration at `url`.
    pub fn publication_at(&self, url: &str, worker: &dyn Worker) -> Option<u64> {
        self.entries
            .get(url)
            .filter(|entry| entry.matches_worker(worker))
            .map(|entry| entry.publication)
    }

    #[cfg(test)]
    pub(crate) fn contains(&self, url: &str) -> bool {
        self.get(url).is_some()
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn for_stream(stream: u64) -> Self {
        Self {
            stream,
            ..Self::default()
        }
    }

    fn record_change(&mut self, changed: ChangedKeys) {
        self.sequence = self.sequence.wrapping_add(1);
        match changed {
            ChangedKeys::All => {
                self.delta_len = 0;
                self.deltas = Default::default();
            }
            keys => {
                let slot = (self.sequence as usize) & (DELTA_HISTORY - 1);
                self.deltas[slot] = keys;
                self.delta_len = self.delta_len.saturating_add(1).min(DELTA_HISTORY as u8);
            }
        }
    }

    /// Position of this snapshot in its publisher's stream, for incremental reads through
    /// [`Self::changed_since`].
    #[inline]
    pub fn cursor(&self) -> LoadCursor {
        LoadCursor {
            stream: self.stream,
            sequence: self.sequence,
        }
    }

    /// `None` for initial, reset, or unbounded snapshots.
    #[inline]
    pub fn changed(&self) -> Option<ChangedKeysIter<'_>> {
        if self.delta_len == 0 {
            return None;
        }
        Some(ChangedKeysIter {
            deltas: &self.deltas,
            next_seq: self.sequence,
            remaining: 1,
            current: [].iter(),
        })
    }

    /// `None` when the reader must scan every worker; may yield a URL more than once if multiple
    /// publishes coalesced.
    #[inline]
    pub fn changed_since(&self, since: LoadCursor) -> Option<ChangedKeysIter<'_>> {
        if self.stream == 0 || since.stream != self.stream {
            return None;
        }
        let missed = self.sequence.checked_sub(since.sequence)?;
        if missed > u64::from(self.delta_len) {
            return None;
        }
        Some(ChangedKeysIter {
            deltas: &self.deltas,
            next_seq: since.sequence.wrapping_add(1),
            remaining: missed as u8,
            current: [].iter(),
        })
    }

    #[cfg(any(test, feature = "test-util"))]
    fn no_source() -> Weak<dyn Worker> {
        Weak::<BasicWorker>::new()
    }

    #[cfg(any(test, feature = "test-util"))]
    fn prior_window(&self, url: &str) -> Option<(NonZeroU32, bool)> {
        self.entries
            .get(url)
            .and_then(|entry| entry.sample.as_ref())
            .and_then(Reading::retained_window_origin)
    }

    /// A test snapshot of `loads` with no worker behind any report, so `sample_for` matches by URL.
    #[cfg(any(test, feature = "test-util"))]
    pub fn from_loads_for_test(loads: Vec<(String, WorkerLoadResponse)>) -> Arc<Self> {
        Self::from_loads_with_sources_for_test(loads, |_| None)
    }

    /// A test snapshot that records the worker behind each report at publication.
    /// A report carrying a sample instant (on the report or on a rank row) gets a baseline
    /// only if the worker's load timeline retains that instant (so with the timeline off its
    /// decode slot is never clean); an unstamped report reads the worker's current load.
    #[cfg(any(test, feature = "test-util"))]
    pub fn from_loads_with_sources_for_test(
        loads: Vec<(String, WorkerLoadResponse)>,
        source: impl Fn(&str) -> Option<Arc<dyn Worker>>,
    ) -> Arc<Self> {
        let mut seen = HashMap::new();
        let published_at = tokio::time::Instant::now().into_std();
        let publication = next_publication();
        let mut counts = DecodeCounts::default();
        let mut overflow = OverflowPools::default();
        let mut placeholder_waiting = 0usize;
        let mut prefill_pending = 0usize;
        let mut unread = UnreadModels::default();
        let mut baselines = LocalBaselines::default();
        let mut scored_rows = ScoredRows::default();
        let mut latest_complete_at = None;
        let entries = loads
            .into_iter()
            .rev()
            .filter(|(u, _)| seen.insert(u.clone(), ()).is_none())
            .map(|(url, load)| {
                let worker_ref = source(&url);
                let source: Weak<dyn Worker> = match &worker_ref {
                    Some(worker) => Arc::downgrade(worker),
                    None => Self::no_source(),
                };
                let at = load.sampled_at.unwrap_or(published_at);
                let mut sample = Reading::new(Arc::new(load), at, SampleState::Live);
                let key = if let Some(worker) = worker_ref.as_ref() {
                    sample.unread_lead_ms = unread_lead_ms(worker.as_ref(), sample.load.source);
                    let baseline_at = sample.baseline_at(worker.as_ref());
                    let has_explicit_timestamp = sample.load.sampled_at.is_some()
                        || sample.load.loads.iter().any(|r| r.sampled_at.is_some());
                    let baseline =
                        reconcile_local_at_sample(worker.as_ref(), &sample.load, baseline_at)
                            .or_else(|| {
                                (!has_explicit_timestamp).then(|| LocalBaseline {
                                    local_at_sample: u32::try_from(worker.load())
                                        .unwrap_or(u32::MAX),
                                    sampled_at: baseline_at,
                                })
                            });
                    sample.baseline_slot = baseline.and_then(|b| baselines.update(None, b));
                    sample.measure_decode(
                        worker.as_ref(),
                        &mut counts,
                        baseline.map(|b| b.local_at_sample as usize),
                    );
                    key_for_worker(worker.as_ref())
                } else {
                    sample.unmeasured_decode = true;
                    counts.unmeasured += 1;
                    LoadKey::for_url(&url)
                };
                let mut entry = LoadEntry {
                    source,
                    key,
                    publication,
                    published_at: at,
                    unread: test_unread_models(&sample, worker_ref.as_deref()),
                    sample: Some(sample),
                    overflow_sample: None,
                };
                if let Some(summary) = sync_scored_row(&mut scored_rows, &entry) {
                    if let Some(worker) = worker_ref.as_deref() {
                        if let Some(ov) = make_overflow_sample(
                            worker,
                            entry.key.slot(),
                            worker_registered_models(worker),
                            summary,
                            None,
                        ) {
                            overflow.insert(&ov);
                            entry.overflow_sample = Some(ov);
                        }
                    }
                }
                placeholder_waiting += usize::from(entry.has_placeholder_waiting());
                prefill_pending += usize::from(entry.has_prefill_pending());
                unread.adjust(entry.unread.as_ref(), 1);
                advance_complete(&mut latest_complete_at, entry.sample.as_ref());
                (Arc::<str>::from(url.as_str()), entry)
            })
            .collect();
        PUBLISHED_LOADS.fetch_add(1, Ordering::Release);
        Arc::new(Self {
            entries,
            scored_rows,
            counts,
            overflow,
            placeholder_waiting,
            prefill_pending,
            unread,
            baselines,
            latest_complete_at,
            ..Self::default()
        })
    }
}

#[derive(Clone, Default)]
struct UnreadModels {
    by_model: PersistentMap<usize>,
    wildcard: usize,
    total: usize,
}

impl UnreadModels {
    fn adjust(&mut self, models: Option<&Arc<[Arc<str>]>>, delta: isize) {
        let Some(models) = models else { return };
        self.total = self.total.saturating_add_signed(delta);
        self.wildcard = self
            .wildcard
            .saturating_add_signed(delta * isize::from(models.is_empty()));
        for m in models.iter() {
            match self.by_model.get_mut(m.as_ref()) {
                Some(n) if *n == 1 && delta < 0 => {
                    self.by_model.remove(m.as_ref());
                }
                Some(n) => *n = n.saturating_add_signed(delta),
                None if delta > 0 => self.by_model.upsert(m.as_ref(), 1, |_| {}),
                None => {}
            }
        }
    }
}

fn worker_unread_models(w: &dyn Worker) -> Arc<[Arc<str>]> {
    let (mut out, mut saw_card) = (Vec::<Arc<str>>::new(), false);
    w.any_model(&mut |c| {
        saw_card = true;
        if !c.id.is_empty() && c.id != UNKNOWN_MODEL_ID {
            out.push(Arc::from(c.id.as_str()));
        }
        false
    });
    if !saw_card && !w.model_id().is_empty() && w.model_id() != UNKNOWN_MODEL_ID {
        out.push(Arc::from(w.model_id()));
    }
    out.sort_unstable();
    out.dedup();
    Arc::from(out)
}

#[cfg(any(test, feature = "test-util"))]
fn test_unread_models(sample: &Reading, w: Option<&dyn Worker>) -> Option<Arc<[Arc<str>]>> {
    sample.eligible_unread()?;
    let reg =
        |w: &dyn Worker| (*w.worker_type() == WorkerType::Regular).then(|| worker_unread_models(w));
    w.map_or_else(|| Some(Arc::from([])), reg)
}

fn unread_lead_ms(w: &dyn Worker, src: LoadReportSource) -> u8 {
    let on = src == LoadReportSource::Events && *w.connection_mode() != ConnectionMode::Zmq;
    u8::from(on) * u8::try_from(PUSHED_ONE_WAY_MARGIN.as_millis()).unwrap_or(u8::MAX)
}

#[cfg(any(test, feature = "test-util"))]
fn worker_registered_models(worker: &dyn Worker) -> Arc<[Arc<str>]> {
    let mut models: Vec<Arc<str>> = Vec::new();
    let mut push = |model_id: &str| {
        if !model_id.is_empty()
            && model_id != UNKNOWN_MODEL_ID
            && !models.iter().any(|existing| existing.as_ref() == model_id)
        {
            models.push(Arc::from(model_id));
        }
    };
    let mut saw_card = false;
    worker.any_model(&mut |card| {
        saw_card = true;
        push(&card.id);
        false
    });
    if !saw_card {
        push(worker.model_id());
    }
    Arc::from(models)
}

fn make_overflow_sample(
    worker: &dyn Worker,
    slot: Option<NonZeroU32>,
    models: Arc<[Arc<str>]>,
    summary: ScoredSummary,
    existing: Option<&Arc<OverflowSample>>,
) -> Option<Arc<OverflowSample>> {
    let side = OverflowSide::from_worker_type(*worker.worker_type())?;
    let slot = slot?;
    if models.is_empty() {
        return None;
    }
    let next = OverflowSample {
        side,
        models,
        member_tag: decode_member_tag(worker),
        slot,
        kv_permille: summary.kv_usage_permille,
        reported_load: summary.running.saturating_add(summary.queued),
        local_overflow: supports_local_overflow(worker),
    };
    if let Some(prev) = existing {
        if prev.same_membership(&next) && prev.same_values(&next) {
            return Some(Arc::clone(prev));
        }
    }
    Some(Arc::new(next))
}

fn retire_overflow_entry(overflow: &mut OverflowPools, entry: &mut LoadEntry) {
    if let Some(old) = entry.overflow_sample.take() {
        overflow.remove(&old);
    }
}

fn remove_overflow_entry(overflow: &mut OverflowPools, entry: &LoadEntry) {
    if let Some(old) = entry.overflow_sample.as_deref() {
        overflow.remove(old);
    }
}

fn sync_scored_row(scored_rows: &mut ScoredRows, entry: &LoadEntry) -> Option<ScoredSummary> {
    let cell = entry.scored_cell();
    let source = entry.source.as_ptr() as *const () as usize;
    let (source, stated) = cell.map_or((source, 0), |c| (c.source_addr, c.row.summary.max_running));
    let summary = match cell {
        Some(cell) => {
            let summary = cell.row.summary;
            scored_rows.set(
                entry.key.slot(),
                cell,
                entry.scored_overlap(),
                entry.eligible_unread(),
            );
            Some(summary)
        }
        None => {
            scored_rows.clear(entry.key.slot());
            None
        }
    };
    let kept = entry.sample.as_ref().and_then(|s| s.running_window);
    if let Some((slot, window)) = entry.key.slot().zip(kept).filter(|_| stated == 0) {
        scored_rows.keep_window(slot, (source, window));
    }
    summary
}

/// Publisher standing in for the monitor in tests and benchmarks: hands the feed to a reader
/// through `attach` and publishes each map of reports as the whole snapshot.
#[cfg(any(test, feature = "test-util"))]
pub struct TestFeed(watch::Sender<Arc<LoadSnapshot>>);

#[cfg(any(test, feature = "test-util"))]
impl TestFeed {
    pub fn attached_to(attach: impl FnOnce(Option<LoadReceiver>)) -> Self {
        let (tx, rx) = watch::channel(Arc::new(LoadSnapshot::default()));
        attach(Some(rx));
        Self(tx)
    }

    fn replace(&self, mut next: LoadSnapshot) {
        self.0.send_modify(|snapshot| {
            next.latest_complete_at = next.latest_complete_at.max(snapshot.latest_complete_at);
            *snapshot = Arc::new(next);
            PUBLISHED_LOADS.fetch_add(1, Ordering::Release);
        });
    }

    /// Publish `loads` as the current snapshot; a report without a sample instant is sampled now.
    pub fn publish(&self, loads: &HashMap<String, WorkerLoadResponse>) {
        let previous = self.0.borrow().clone();
        let published_at = tokio::time::Instant::now().into_std();
        let publication = next_publication();
        let mut counts = DecodeCounts::default();
        let mut placeholder_waiting = 0usize;
        let mut prefill_pending = 0usize;
        let mut unread = UnreadModels::default();
        let mut scored_rows = ScoredRows::default();
        let mut latest_complete_at = None;
        let entries = loads
            .iter()
            .map(|(url, load)| {
                let at = load.sampled_at.unwrap_or(published_at);
                let mut sample = Reading::new(Arc::new(load.clone()), at, SampleState::Live);
                sample.inherit_window(previous.prior_window(url));
                sample.unmeasured_decode = true;
                counts.unmeasured += 1;
                let entry = LoadEntry {
                    source: LoadSnapshot::no_source(),
                    key: LoadKey::for_url(url),
                    publication,
                    published_at: at,
                    unread: test_unread_models(&sample, None),
                    sample: Some(sample),
                    overflow_sample: None,
                };
                sync_scored_row(&mut scored_rows, &entry);
                placeholder_waiting += usize::from(entry.has_placeholder_waiting());
                prefill_pending += usize::from(entry.has_prefill_pending());
                unread.adjust(entry.unread.as_ref(), 1);
                advance_complete(&mut latest_complete_at, entry.sample.as_ref());
                (Arc::<str>::from(url.as_str()), entry)
            })
            .collect();
        self.replace(LoadSnapshot {
            entries,
            scored_rows,
            counts,
            placeholder_waiting,
            prefill_pending,
            unread,
            latest_complete_at,
            ..LoadSnapshot::default()
        });
    }

    /// Publish `loads`, and a starting record for each of `joined`: the snapshot of a monitor whose
    /// workers in `joined` have not reported yet.
    pub fn publish_with_starting(
        &self,
        loads: &HashMap<String, WorkerLoadResponse>,
        joined: &[&str],
    ) {
        let previous = self.0.borrow().clone();
        let now = tokio::time::Instant::now().into_std();
        let publication = next_publication();
        let idle = Arc::new(WorkerLoadResponse {
            dp_rank_count: 1,
            dp_rank_count_unverified: true,
            loads: vec![SchedulerLoadSnapshot {
                num_resident_tokens: Some(0),
                ..Default::default()
            }],
            ..Default::default()
        });
        let reported = loads.iter().map(|(url, load)| {
            let at = load.sampled_at.unwrap_or(now);
            let mut sample = Reading::new(Arc::new(load.clone()), at, SampleState::Live);
            sample.inherit_window(previous.prior_window(url));
            (url.as_str(), sample)
        });
        let starting = joined
            .iter()
            .filter(|url| !loads.contains_key(**url))
            .map(|url| {
                (
                    *url,
                    Reading::new(Arc::clone(&idle), now, SampleState::Starting),
                )
            });
        let mut placeholder_waiting = 0usize;
        let mut prefill_pending = 0usize;
        let mut unread = UnreadModels::default();
        let mut scored_rows = ScoredRows::default();
        let mut latest_complete_at = None;
        let entries = reported
            .chain(starting)
            .map(|(url, sample)| {
                let entry = LoadEntry {
                    source: LoadSnapshot::no_source(),
                    key: LoadKey::for_url(url),
                    publication,
                    published_at: sample.sampled_at,
                    unread: test_unread_models(&sample, None),
                    sample: Some(sample),
                    overflow_sample: None,
                };
                sync_scored_row(&mut scored_rows, &entry);
                placeholder_waiting += usize::from(entry.has_placeholder_waiting());
                prefill_pending += usize::from(entry.has_prefill_pending());
                unread.adjust(entry.unread.as_ref(), 1);
                advance_complete(&mut latest_complete_at, entry.sample.as_ref());
                (Arc::<str>::from(url), entry)
            })
            .collect();
        self.replace(LoadSnapshot {
            entries,
            scored_rows,
            placeholder_waiting,
            prefill_pending,
            unread,
            latest_complete_at,
            ..LoadSnapshot::default()
        });
    }

    /// Publish `loads` while reconciling each worker's `local_at_sample` against its load timeline,
    /// matching `LoadState::publish`.
    pub fn publish_with_workers(
        &self,
        workers: &[Arc<dyn Worker>],
        loads: &HashMap<String, WorkerLoadResponse>,
    ) {
        let previous = self.0.borrow().clone();
        let by_url: HashMap<&str, &Arc<dyn Worker>> = workers
            .iter()
            .inspect(|w| w.enable_load_timeline())
            .map(|w| (w.url(), w))
            .collect();
        let published_at = tokio::time::Instant::now().into_std();
        let publication = next_publication();
        let mut placeholder_waiting = 0usize;
        let mut prefill_pending = 0usize;
        let mut unread = UnreadModels::default();
        let mut counts = DecodeCounts::default();
        let mut baselines = LocalBaselines::default();
        let mut scored_rows = ScoredRows::default();
        let mut latest_complete_at = None;
        let entries = loads
            .iter()
            .map(|(url, load)| {
                let sampled_at = load.sampled_at.unwrap_or(published_at);
                let mut sample =
                    Reading::new(Arc::new(load.clone()), sampled_at, SampleState::Live);
                sample.inherit_window(previous.prior_window(url));
                let worker = by_url.get(url.as_str()).copied();
                let key = if let Some(worker) = worker {
                    sample.unread_lead_ms = unread_lead_ms(worker.as_ref(), sample.load.source);
                    let baseline_at = sample.baseline_at(worker.as_ref());
                    let baseline = reconcile_local_at_sample(worker.as_ref(), load, baseline_at);
                    sample.baseline_slot = baseline.and_then(|b| baselines.update(None, b));
                    sample.measure_decode(
                        worker.as_ref(),
                        &mut counts,
                        baseline.map(|b| b.local_at_sample as usize),
                    );
                    key_for_worker(worker.as_ref())
                } else {
                    sample.unmeasured_decode = true;
                    counts.unmeasured += 1;
                    LoadKey::for_url(url)
                };
                let entry = LoadEntry {
                    source: LoadSnapshot::no_source(),
                    key,
                    publication,
                    published_at: sampled_at,
                    unread: test_unread_models(&sample, worker.map(Arc::as_ref)),
                    sample: Some(sample),
                    overflow_sample: None,
                };
                sync_scored_row(&mut scored_rows, &entry);
                placeholder_waiting += usize::from(entry.has_placeholder_waiting());
                prefill_pending += usize::from(entry.has_prefill_pending());
                unread.adjust(entry.unread.as_ref(), 1);
                advance_complete(&mut latest_complete_at, entry.sample.as_ref());
                (Arc::<str>::from(url.as_str()), entry)
            })
            .collect();
        self.replace(LoadSnapshot {
            entries,
            scored_rows,
            counts,
            placeholder_waiting,
            prefill_pending,
            unread,
            baselines,
            latest_complete_at,
            ..LoadSnapshot::default()
        });
    }
}

/// One DP rank with the given queued uncached tokens, KV utilization and live throughput; one
/// request is running, so a rate gauge counts.
#[cfg(any(test, feature = "test-util"))]
pub fn one_rank_load(
    num_waiting_uncached_tokens: i32,
    token_usage: f64,
    gen_throughput: f64,
) -> WorkerLoadResponse {
    WorkerLoadResponse {
        timestamp: String::new(),
        dp_rank_count: 1,
        loads: vec![SchedulerLoadSnapshot {
            dp_rank: 0,
            num_running_reqs: 1,
            num_waiting_uncached_tokens,
            token_usage,
            gen_throughput,
            ..Default::default()
        }],
        ..Default::default()
    }
}

/// One DP rank reporting a queue depth with no token count for it: the shape of a backend scored
/// from Prometheus gauges, which have no waiting-token equivalent.
#[cfg(any(test, feature = "test-util"))]
pub fn one_rank_load_reqs_only(
    num_waiting_reqs: i32,
    token_usage: f64,
    gen_throughput: f64,
) -> WorkerLoadResponse {
    let mut load = one_rank_load(0, token_usage, gen_throughput);
    load.loads[0].num_waiting_reqs = num_waiting_reqs;
    load
}

fn idle_load(worker: &dyn Worker) -> WorkerLoadResponse {
    let ranks = match (worker.dp_rank(), worker.dp_size()) {
        (Some(rank), _) => rank..=rank,
        (None, size) => 0..=size.unwrap_or(1).clamp(1, MAX_RANKS) - 1,
    };
    let loads: Vec<SchedulerLoadSnapshot> = ranks
        .map(|rank| SchedulerLoadSnapshot {
            dp_rank: i32::try_from(rank).unwrap_or(i32::MAX),
            num_resident_tokens: Some(0),
            ..Default::default()
        })
        .collect();
    WorkerLoadResponse {
        dp_rank_count: i32::try_from(loads.len()).unwrap_or(i32::MAX),
        dp_rank_count_unverified: true,
        source: LoadReportSource::None,
        loads,
        ..Default::default()
    }
}

pub(crate) struct LoadState<G> {
    registry: Arc<WorkerRegistry<G>>,
    tx: watch::Sender<Arc<LoadSnapshot>>,
    gauges: Mutex<EngineGauges>,
    pending_evictions: Mutex<Vec<Arc<dyn Worker>>>,
    eviction_notify: Notify,
    publishes: AtomicU64,
}

impl<G: Generation> LoadState<G> {
    pub(crate) fn new(registry: Arc<WorkerRegistry<G>>) -> Self {
        let (tx, _rx) = watch::channel(Arc::new(LoadSnapshot::for_stream(next_stream_id())));
        Self {
            registry,
            tx,
            gauges: Mutex::new(EngineGauges::default()),
            pending_evictions: Mutex::new(Vec::new()),
            eviction_notify: Notify::new(),
            publishes: AtomicU64::new(0),
        }
    }

    pub(crate) fn subscribe(&self) -> LoadReceiver {
        self.tx.subscribe()
    }

    pub(crate) fn snapshot(&self) -> Arc<LoadSnapshot> {
        self.tx.borrow().clone()
    }

    /// Only the current registration may change a URL's load, and only while Ready unless it
    /// withdraws its own sample, checked under the writer lock; mirror scored changes to the
    /// engine gauges once the watch lock is released. Returns the rank rows of exact push replays
    /// or withdrawn placeholder-only replays it left unpublished.
    pub(super) fn publish(&self, mut outcomes: Vec<(Arc<dyn Worker>, LoadOutcome)>) -> usize {
        if outcomes.is_empty() {
            return 0;
        }
        Self::read_baselines(&mut outcomes);
        let mut gauges = self.gauges.lock();
        let mut touched = Vec::new();
        let mut skipped = 0;
        self.rebuild(|s, changed| skipped = self.apply(s, outcomes, &mut touched, changed));
        if !touched.is_empty() {
            // Every writer holds `gauges` across its rebuild: this is the snapshot it published.
            let mut updates = Vec::new();
            collect_gauge_updates(&self.snapshot(), touched, &mut updates);
            gauges.sync(&self.registry, updates);
        }
        skipped
    }

    /// Runs outside the writer lock.
    fn read_baselines(outcomes: &mut [(Arc<dyn Worker>, LoadOutcome)]) {
        for (worker, outcome) in outcomes {
            if let LoadOutcome::Report(report, read) = outcome {
                worker.enable_load_timeline();
                let baseline_at = report.baseline_at(worker.as_ref());
                read.baseline =
                    reconcile_local_at_sample(worker.as_ref(), &report.load, baseline_at);
                if worker.worker_type() == &WorkerType::Decode {
                    let (start, end) = report.decode_sample_window();
                    if end > start {
                        read.decode_window = match worker.load_at_window(start, end) {
                            Some(local) => {
                                DecodeWindow::Constant(u32::try_from(local).unwrap_or(u32::MAX))
                            }
                            None => DecodeWindow::Changed,
                        };
                    }
                }
            }
        }
    }

    fn apply(
        &self,
        snapshot: &mut LoadSnapshot,
        outcomes: Vec<(Arc<dyn Worker>, LoadOutcome)>,
        touched: &mut Vec<Arc<str>>,
        changed: &mut ChangedBuilder,
    ) -> usize {
        let now = tokio::time::Instant::now().into_std();
        let publication = next_publication();
        let mut skipped = 0;
        for (worker, outcome) in outcomes {
            // The current registration withdraws its own sample even while not Ready: its queued
            // eviction skips it once it is Ready again (`apply_pending_evictions`).
            if !self.is_current_incarnation(&worker)
                && !(matches!(outcome, LoadOutcome::Empty)
                    && self.registry.is_current_handle(&worker)
                    && snapshot.sample_for(&worker).is_some())
            {
                continue;
            }
            let url = worker.url();
            let mut unread = None;
            let mut report_models: Option<Arc<[Arc<str>]>> = None;
            let sample = match outcome {
                LoadOutcome::Start => {
                    if snapshot.update_for(&worker).is_some() {
                        self.reconcile_decode_models(snapshot, &worker, changed);
                        self.reconcile_unread(snapshot, &worker, changed);
                        continue;
                    }
                    let idle = Arc::new(idle_load(worker.as_ref()));
                    Some(Reading::new(idle, now, SampleState::Starting))
                }
                LoadOutcome::Report(mut report, read) => {
                    // Read after `is_current_incarnation`: a replace or removal in between forgets
                    // the set, and measuring without it would leave the named buckets short.
                    let registered_models = if matches!(
                        worker.worker_type(),
                        WorkerType::Prefill | WorkerType::Decode
                    ) {
                        let Some(models) = self.registry.registered_models(&worker) else {
                            continue;
                        };
                        Some(models)
                    } else {
                        None
                    };
                    let entry = snapshot
                        .entries
                        .get(url)
                        .filter(|old| old.came_from(&worker));
                    let earlier = entry.and_then(|old| old.sample.as_ref());
                    if report.keep_demoted && entry.is_some() {
                        use SampleState as S;
                        match earlier.map(|s| s.state) {
                            None => {
                                skipped += report.load.loads.len();
                                continue;
                            }
                            Some(S::AdmissionOnly) => report.state = S::AdmissionOnly,
                            Some(S::KeptForScoring) => _ = report.retain(Some(now)),
                            _ => {}
                        }
                    }
                    if report.replayed
                        && earlier.is_some_and(|old| same_published_push(old, &report))
                    {
                        if let Some(models) = registered_models {
                            Self::reconcile_decode_models_with(snapshot, &worker, models, changed);
                        }
                        self.reconcile_unread(snapshot, &worker, changed);
                        skipped += report.load.loads.len();
                        continue;
                    }
                    if *worker.worker_type() == WorkerType::Regular
                        && report.eligible_unread().is_some()
                    {
                        match self.unread_models_for(&worker) {
                            Some(models) => unread = Some(models),
                            None => continue,
                        }
                    }
                    let no_complete = !report.window_transient && report.complete_at.is_none();
                    let mut pre = no_complete.then_some(report.running_window).flatten();
                    let inherit = report.window_transient || report.running_window.is_none();
                    if inherit && report.retained_window_pushed {
                        report.retained_window_pushed = false;
                        pre = report.retained_window.take();
                        report.inherit_window(pre.map(|w| (w, true)));
                    } else if let Some(old) = earlier {
                        report.inherit_window(old.retained_window_origin());
                    }
                    if let Some(w) = pre.filter(|_| worker.metadata().running_window.is_none()) {
                        worker.record_running_window(&WorkerLoadResponse {
                            dp_rank_count: 1,
                            loads: vec![SchedulerLoadSnapshot {
                                max_running_requests: i32::try_from(w.get()).unwrap_or(i32::MAX),
                                ..Default::default()
                            }],
                            ..Default::default()
                        });
                    } else if !report.window_transient {
                        worker.record_running_window(&report.load);
                    }
                    let prev_slot = earlier.and_then(|old| old.baseline_slot);
                    let resolved = earlier.map_or(read.baseline, |old| {
                        resolve_local_at_sample(
                            worker.as_ref(),
                            old,
                            &snapshot.baselines,
                            &report,
                            read.baseline,
                        )
                    });
                    report.baseline_slot = resolved
                        .and_then(|baseline| snapshot.baselines.update(prev_slot, baseline));
                    if let Some(models) = registered_models {
                        report_models = Some(Arc::clone(&models));
                        if worker.worker_type() == &WorkerType::Decode {
                            let decode_local = match read.decode_window {
                                DecodeWindow::Unbuffered => {
                                    resolved.map(|b| b.local_at_sample as usize)
                                }
                                DecodeWindow::Constant(local) => Some(local as usize),
                                DecodeWindow::Changed => None,
                            };
                            report.measure_decode_with_models(
                                worker.as_ref(),
                                &mut snapshot.counts,
                                models,
                                decode_local,
                            );
                        }
                    }
                    report.unread_lead_ms = unread_lead_ms(worker.as_ref(), report.load.source);
                    Some(report)
                }
                LoadOutcome::Empty => {
                    if matches!(snapshot.update_for(&worker), Some(LoadUpdate::Withdrawn(_))) {
                        continue;
                    }
                    None
                }
                LoadOutcome::Failed => {
                    let Some(old) = snapshot.entries.get(url) else {
                        continue;
                    };
                    if old.came_from(&worker) {
                        if old
                            .sample
                            .as_ref()
                            .is_some_and(|s| s.retained_state(Some(now)).is_some())
                        {
                            let was_scored = old.is_scored();
                            let was_ph = old.has_placeholder_waiting();
                            let was_pp = old.has_prefill_pending();
                            let key = snapshot.entries.key(url);
                            if let Some(slot) = snapshot.entries.get_mut(url) {
                                if slot.sample.as_mut().is_some_and(|s| s.retain(Some(now))) {
                                    snapshot.placeholder_waiting -=
                                        usize::from(was_ph && !slot.has_placeholder_waiting());
                                    snapshot.prefill_pending -=
                                        usize::from(was_pp && !slot.has_prefill_pending());
                                    if was_scored && !slot.is_scored() {
                                        snapshot.unread.adjust(slot.unread.take().as_ref(), -1);
                                        if let Some(sample) = slot.sample.as_mut() {
                                            snapshot.counts.retire_mean(sample);
                                        }
                                        retire_overflow_entry(&mut snapshot.overflow, slot);
                                        sync_scored_row(&mut snapshot.scored_rows, slot);
                                        if let Some(key) = &key {
                                            touched.push(Arc::clone(key));
                                        }
                                    }
                                    if let Some(key) = key {
                                        changed.record(key);
                                    }
                                }
                            }
                        }
                        self.reconcile_unread(snapshot, &worker, changed);
                    } else {
                        let was_scored = old.is_scored();
                        if let Some(key) = snapshot.entries.key(url) {
                            snapshot.counts.remove(old);
                            remove_overflow_entry(&mut snapshot.overflow, old);
                            snapshot.placeholder_waiting -=
                                usize::from(old.has_placeholder_waiting());
                            snapshot.prefill_pending -= usize::from(old.has_prefill_pending());
                            snapshot.unread.adjust(old.unread.as_ref(), -1);
                            snapshot.baselines.remove(old);
                            snapshot.scored_rows.clear(old.key.slot());
                            snapshot.entries.remove(url);
                            if was_scored {
                                touched.push(Arc::clone(&key));
                            }
                            changed.record(key);
                        }
                    }
                    continue;
                }
            };
            let now_scored = sample.as_ref().is_some_and(Reading::scored);
            let kept_baseline_slot = sample.as_ref().and_then(|s| s.baseline_slot);
            let existing = snapshot.entries.get(url);
            let load_key =
                existing.map_or_else(|| key_for_worker(worker.as_ref()), |old| old.key.clone());
            let mut entry = LoadEntry {
                source: Arc::downgrade(&worker),
                key: load_key,
                publication,
                published_at: sample.as_ref().map_or(now, |s| now.max(s.sampled_at)),
                unread,
                sample,
                overflow_sample: None,
            };
            advance_complete(&mut snapshot.latest_complete_at, entry.sample.as_ref());
            let now_placeholder = entry.has_placeholder_waiting();
            let now_prefill_pending = entry.has_prefill_pending();
            let existing_overflow = existing.and_then(|old| old.overflow_sample.as_ref());
            let pending_overflow = sync_scored_row(&mut snapshot.scored_rows, &entry)
                .zip(report_models)
                .and_then(|(summary, models)| {
                    make_overflow_sample(
                        worker.as_ref(),
                        entry.key.slot(),
                        models,
                        summary,
                        existing_overflow,
                    )
                });
            entry.overflow_sample = pending_overflow.as_ref().map(Arc::clone);
            snapshot.unread.adjust(entry.unread.as_ref(), 1);
            let mut was_scored = false;
            let mut old_overflow: Option<Arc<OverflowSample>> = None;
            snapshot.entries.upsert(url, entry, |old| {
                snapshot.counts.remove(old);
                old_overflow.clone_from(&old.overflow_sample);
                snapshot.placeholder_waiting -= usize::from(old.has_placeholder_waiting());
                snapshot.prefill_pending -= usize::from(old.has_prefill_pending());
                snapshot.unread.adjust(old.unread.as_ref(), -1);
                if old.sample.as_ref().and_then(|s| s.baseline_slot) != kept_baseline_slot {
                    snapshot.baselines.remove(old);
                }
                was_scored = old.is_scored();
            });
            match (old_overflow.as_deref(), pending_overflow.as_deref()) {
                (Some(old), Some(new)) => snapshot.overflow.replace(old, new),
                (Some(old), None) => snapshot.overflow.remove(old),
                (None, Some(new)) => snapshot.overflow.insert(new),
                (None, None) => {}
            }
            snapshot.placeholder_waiting += usize::from(now_placeholder);
            snapshot.prefill_pending += usize::from(now_prefill_pending);
            if let Some(key) = snapshot.entries.key(url) {
                if now_scored || was_scored {
                    touched.push(Arc::clone(&key));
                }
                changed.record(key);
            }
        }
        skipped
    }

    fn reconcile_decode_models(
        &self,
        snapshot: &mut LoadSnapshot,
        worker: &Arc<dyn Worker>,
        changed: &mut ChangedBuilder,
    ) {
        if !matches!(
            worker.worker_type(),
            WorkerType::Prefill | WorkerType::Decode
        ) {
            return;
        }
        let Some(models) = self.registry.registered_models(worker) else {
            return;
        };
        Self::reconcile_decode_models_with(snapshot, worker, models, changed);
    }

    fn reconcile_decode_models_with(
        snapshot: &mut LoadSnapshot,
        worker: &Arc<dyn Worker>,
        models: Arc<[Arc<str>]>,
        changed: &mut ChangedBuilder,
    ) {
        let url = worker.url();
        let needs_update = snapshot.entries.get(url).is_some_and(|entry| {
            entry.came_from(worker)
                && (entry.sample.as_ref().is_some_and(|sample| {
                    sample.decode_mean.as_ref().is_some_and(|mean| {
                        !Arc::ptr_eq(&mean.models, &models)
                            && mean.models.as_ref() != models.as_ref()
                    })
                }) || entry.overflow_sample.as_ref().is_some_and(|ov| {
                    !Arc::ptr_eq(&ov.models, &models) && ov.models.as_ref() != models.as_ref()
                }))
        });
        if !needs_update {
            return;
        }
        let key = snapshot.entries.key(url);
        if let Some(entry) = snapshot.entries.get_mut(url) {
            let mut updated = false;
            if let Some(sample) = entry.sample.as_mut() {
                if let Some(old_mean) = sample.decode_mean.take() {
                    let contrib = old_mean.contrib;
                    let member_tag = old_mean.member_tag;
                    snapshot.counts.subtract_mean(&old_mean);
                    sample.decode_mean = Some(snapshot.counts.add_mean(
                        contrib,
                        Arc::clone(&models),
                        member_tag,
                    ));
                    updated = true;
                }
            }
            if let Some(mut ov) = entry.overflow_sample.take() {
                snapshot.overflow.remove(&ov);
                Arc::make_mut(&mut ov).models = models;
                snapshot.overflow.insert(&ov);
                entry.overflow_sample = Some(ov);
                updated = true;
            }
            if updated {
                if let Some(key) = key {
                    changed.record(key);
                }
            }
        }
    }

    fn unread_models_for(&self, w: &Arc<dyn Worker>) -> Option<Arc<[Arc<str>]>> {
        let m = self.registry.registered_models(w)?;
        if m.is_empty() && shadow_set(w.as_ref()).is_some() {
            return Some(worker_unread_models(w.as_ref()));
        }
        Some(m)
    }

    fn reconcile_unread(
        &self,
        snap: &mut LoadSnapshot,
        w: &Arc<dyn Worker>,
        ch: &mut ChangedBuilder,
    ) -> Option<()> {
        let url = w.url();
        let entry = snap.entries.get(url)?;
        let old = entry.came_from(w).then_some(entry.unread.as_ref()?)?;
        let models = self.unread_models_for(w)?;
        if Arc::ptr_eq(old, &models) || old.as_ref() == models.as_ref() {
            return None;
        }
        let prev = snap.entries.get_mut(url)?.unread.replace(models.clone());
        snap.unread.adjust(prev.as_ref(), -1);
        snap.unread.adjust(Some(&models), 1);
        ch.record(snap.entries.key(url)?);
        Some(())
    }

    pub(crate) fn is_current_incarnation(&self, worker: &Arc<dyn Worker>) -> bool {
        self.registry.is_current_handle(worker) && worker.status() == WorkerStatus::Ready
    }

    pub(crate) fn enqueue_eviction(&self, worker: Arc<dyn Worker>) {
        self.pending_evictions.lock().push(worker);
        self.eviction_notify.notify_one();
    }

    pub(crate) async fn eviction_wakeup(&self) {
        self.eviction_notify.notified().await;
    }

    /// A same-URL replacement that already published keeps its fresh entry and gauges; a worker
    /// back in `Ready` ahead of the batch is not evicted.
    pub(crate) fn apply_pending_evictions(&self) {
        let pending: Vec<Arc<dyn Worker>> = std::mem::take(&mut *self.pending_evictions.lock());
        if pending.is_empty() {
            return;
        }

        let mut gauges = self.gauges.lock();
        let mut cleared = Vec::new();
        self.rebuild(|snapshot, changed| {
            for worker in &pending {
                if self.is_current_incarnation(worker) {
                    self.reconcile_decode_models(snapshot, worker, changed);
                    self.reconcile_unread(snapshot, worker, changed);
                    continue;
                }
                let url = worker.url();
                let Some(entry) = snapshot.entries.get(url) else {
                    continue;
                };
                if !entry.came_from(worker) && entry.source.strong_count() != 0 {
                    continue;
                }
                let was_scored = entry.is_scored();
                let was_placeholder = entry.has_placeholder_waiting();
                let was_prefill_pending = entry.has_prefill_pending();
                if let Some(key) = snapshot.entries.key(url) {
                    snapshot.counts.remove(entry);
                    remove_overflow_entry(&mut snapshot.overflow, entry);
                    snapshot.baselines.remove(entry);
                    snapshot.scored_rows.clear(entry.key.slot());
                    snapshot.unread.adjust(entry.unread.as_ref(), -1);
                    if snapshot.entries.remove(url) {
                        snapshot.placeholder_waiting -= usize::from(was_placeholder);
                        snapshot.prefill_pending -= usize::from(was_prefill_pending);
                        if was_scored {
                            cleared.push(Arc::clone(&key));
                        }
                        changed.record(key);
                    }
                }
            }
        });
        for url in &cleared {
            gauges.clear_url(&self.registry, url);
        }
    }

    /// The registry read can precede a replacement's first publication.
    /// Use that list only for starts. Check ownership again under the writer lock.
    pub(super) fn recover(&self, mut starts: Vec<(Arc<dyn Worker>, LoadOutcome)>) {
        Self::read_baselines(&mut starts);
        let mut gauges = self.gauges.lock();
        let mut touched = Vec::new();
        self.rebuild(|snapshot, changed| {
            snapshot.entries.retain(|key, entry| {
                let current = entry
                    .source
                    .upgrade()
                    .is_some_and(|w| self.is_current_incarnation(&w));
                if current {
                    let was_scored = entry.is_scored();
                    let was_ph = entry.has_placeholder_waiting();
                    let was_pp = entry.has_prefill_pending();
                    if entry.sample.as_mut().is_some_and(|s| s.retain(None)) {
                        snapshot.placeholder_waiting -=
                            usize::from(was_ph && !entry.has_placeholder_waiting());
                        snapshot.prefill_pending -=
                            usize::from(was_pp && !entry.has_prefill_pending());
                        if was_scored && !entry.is_scored() {
                            snapshot.unread.adjust(entry.unread.take().as_ref(), -1);
                            if let Some(sample) = entry.sample.as_mut() {
                                snapshot.counts.retire_mean(sample);
                            }
                            retire_overflow_entry(&mut snapshot.overflow, entry);
                            sync_scored_row(&mut snapshot.scored_rows, entry);
                            touched.push(Arc::clone(key));
                        }
                        changed.record(Arc::clone(key));
                    }
                } else {
                    snapshot.counts.remove(entry);
                    remove_overflow_entry(&mut snapshot.overflow, entry);
                    snapshot.placeholder_waiting -= usize::from(entry.has_placeholder_waiting());
                    snapshot.prefill_pending -= usize::from(entry.has_prefill_pending());
                    snapshot.unread.adjust(entry.unread.as_ref(), -1);
                    snapshot.baselines.remove(entry);
                    snapshot.scored_rows.clear(entry.key.slot());
                    if entry.is_scored() {
                        touched.push(Arc::clone(key));
                    }
                    changed.record(Arc::clone(key));
                }
                current
            });
            self.apply(snapshot, starts, &mut touched, changed);
        });
        if !touched.is_empty() {
            let mut updates = Vec::new();
            collect_gauge_updates(&self.snapshot(), touched, &mut updates);
            gauges.sync(&self.registry, updates);
        }
    }

    pub(super) fn clear(&self) {
        self.pending_evictions.lock().clear();
        let mut gauges = self.gauges.lock();
        self.rebuild(|snapshot, changed| {
            if !snapshot.entries.is_empty()
                || !snapshot.scored_rows.is_empty()
                || snapshot.counts.used != 0
                || !snapshot.overflow.is_empty()
                || snapshot.baselines.used != 0
                || snapshot.latest_complete_at.is_some()
            {
                snapshot.entries = PersistentMap::default();
                snapshot.scored_rows = ScoredRows::default();
                snapshot.counts = DecodeCounts::default();
                snapshot.overflow = OverflowPools::default();
                snapshot.placeholder_waiting = 0;
                snapshot.prefill_pending = 0;
                snapshot.unread = UnreadModels::default();
                snapshot.baselines = LocalBaselines::default();
                snapshot.latest_complete_at = None;
                changed.record_all();
            }
        });
        gauges.clear_all(&self.registry);
    }

    #[cfg(test)]
    pub(crate) fn backdate_sample_for_test(&self, url: &str, by: std::time::Duration) {
        self.rebuild(|snapshot, changed| {
            let Some(key) = snapshot.entries.key(url) else {
                return;
            };
            let Some(entry) = snapshot.entries.get_mut(url) else {
                return;
            };
            let Some(sample) = entry.sample.as_mut() else {
                return;
            };
            sample.sampled_at -= by;
            sample.retention_at = sample.retention_at.map(|at| at - by);
            sync_scored_row(&mut snapshot.scored_rows, entry);
            changed.record(key);
        });
    }

    #[cfg(test)]
    pub(crate) fn publish_count(&self) -> u64 {
        self.publishes.load(Ordering::Relaxed)
    }

    /// Publishers serialize on the watch channel's internal lock; a snapshot no reader holds is
    /// edited in place, one a reader holds copies only the changed paths.
    fn rebuild(&self, mutate: impl FnOnce(&mut LoadSnapshot, &mut ChangedBuilder)) {
        self.tx.send_if_modified(|snapshot| {
            let mut builder = ChangedBuilder::Empty;
            let changed = if let Some(alone) = Arc::get_mut(snapshot) {
                mutate(alone, &mut builder);
                if builder.is_empty() {
                    false
                } else {
                    alone.record_change(builder.finish());
                    true
                }
            } else {
                let mut next = (**snapshot).clone();
                mutate(&mut next, &mut builder);
                if builder.is_empty() {
                    false
                } else {
                    next.record_change(builder.finish());
                    *snapshot = Arc::new(next);
                    true
                }
            };
            if changed {
                self.publishes.fetch_add(1, Ordering::Relaxed);
                PUBLISHED_LOADS.fetch_add(1, Ordering::Release);
            }
            changed
        });
    }
}

fn collect_gauge_updates(
    snapshot: &LoadSnapshot,
    mut touched: Vec<Arc<str>>,
    out: &mut Vec<GaugeUpdate>,
) {
    if touched.len() > 1 {
        touched.sort_unstable();
        touched.dedup();
    }
    out.reserve(touched.len());
    for url in touched {
        let next = snapshot.entries.get(&url).and_then(|entry| {
            let sample = entry.sample.as_ref().filter(|s| s.scored())?;
            let worker = entry.source.upgrade()?;
            Some((worker, Arc::clone(&sample.load)))
        });
        out.push((url, next));
    }
}

fn same_overlap(old: Option<&[OverlapRank]>, new: Option<&[OverlapRank]>) -> bool {
    match (old, new) {
        (None, None) => true,
        (Some(a), Some(b)) => {
            a.len() == b.len()
                && a.iter()
                    .enumerate()
                    .all(|(i, oa)| a[..i].iter().all(|p| p.dp_rank != oa.dp_rank) && b.contains(oa))
        }
        _ => false,
    }
}

/// Whether a replayed push repeats the live or kept-demoted report: rows pair one-to-one by
/// `dp_rank` in any order, so a rank listed twice on file never matches.
fn same_published_push(old: &Reading, new: &Reading) -> bool {
    let (ol, nl) = (&old.load, &new.load);
    old.state == new.state
        && (new.state == SampleState::Live || new.keep_demoted)
        && old.window_transient == new.window_transient
        && old.sampled_at == new.sampled_at
        && same_overlap(old.overlap.as_deref(), new.overlap.as_deref())
        && ol.source == nl.source
        && ol.dp_rank_count == nl.dp_rank_count
        && ol.dp_rank_count_unverified == nl.dp_rank_count_unverified
        && ol.loads.len() == nl.loads.len()
        && ol.loads.iter().enumerate().all(|(i, o)| {
            ol.loads[..i].iter().all(|p| p.dp_rank != o.dp_rank)
                && nl.loads.iter().any(|n| {
                    n.dp_rank == o.dp_rank
                        && o.sampled_at == n.sampled_at
                        && o.verdict_excluded == n.verdict_excluded
                        && o.is_placeholder == n.is_placeholder
                        && o.num_running_reqs == n.num_running_reqs
                        && o.num_waiting_reqs == n.num_waiting_reqs
                        && o.num_waiting_uncached_tokens == n.num_waiting_uncached_tokens
                        && o.prefill_pending_tokens == n.prefill_pending_tokens
                        && o.max_running_requests == n.max_running_requests
                })
        })
}

fn row_is_busy(row: &SchedulerLoadSnapshot) -> bool {
    !row.verdict_excluded
        && !row.is_placeholder
        && (row.num_running_reqs > 0
            || row.num_waiting_reqs > 0
            || row.num_waiting_uncached_tokens > 0)
}

fn reconcile_local_at_sample(
    worker: &dyn Worker,
    load: &WorkerLoadResponse,
    sampled_at: Instant,
) -> Option<LocalBaseline> {
    let mut busy: Option<(Instant, Instant)> = None;
    if load.ranks_are_dp_ranks() {
        for row in load.loads.iter().filter(|r| row_is_busy(r)) {
            let at = row.sampled_at.unwrap_or(sampled_at);
            busy = Some(busy.map_or((at, at), |(lo, hi)| (lo.min(at), hi.max(at))));
        }
    }
    let (earliest, at) = busy.unwrap_or((sampled_at, sampled_at));
    let local = if let Some(runtime) = worker.runtime_state() {
        runtime.load_at_if_retained(earliest, at)?
    } else {
        if earliest < at {
            worker.load_at_window(earliest, earliest)?;
        }
        worker.load_at_window(at, at)?
    };
    Some(LocalBaseline {
        local_at_sample: u32::try_from(local).unwrap_or(u32::MAX),
        sampled_at: at,
    })
}

fn resolve_local_at_sample(
    worker: &dyn Worker,
    old: &Reading,
    baselines: &LocalBaselines,
    new: &Reading,
    fresh: Option<LocalBaseline>,
) -> Option<LocalBaseline> {
    let (old_loads, new_loads) = (&old.load.loads, &new.load.loads);
    if old_loads.is_empty()
        || new_loads.is_empty()
        || !new.load.ranks_are_dp_ranks()
        || !old.load.ranks_are_dp_ranks()
    {
        return fresh;
    }
    if old_loads
        .iter()
        .any(|or| row_is_busy(or) && !new_loads.iter().any(|nr| nr.dp_rank == or.dp_rank))
    {
        return fresh;
    }
    let mut kept_older = false;
    let same_baseline_at = new.baseline_at(worker) == old.baseline_at(worker);
    for nr in new_loads {
        match old_loads.iter().find(|r| r.dp_rank == nr.dp_rank) {
            Some(or)
                if nr.sampled_at.is_some()
                    && nr.sampled_at == or.sampled_at
                    && row_is_busy(nr) == row_is_busy(or) =>
            {
                if row_is_busy(nr) || same_baseline_at {
                    kept_older = true;
                }
            }
            Some(or) if row_is_busy(nr) || row_is_busy(or) => return fresh,
            None if row_is_busy(nr) => return fresh,
            _ => {}
        }
    }
    if kept_older {
        old.baseline_slot
            .and_then(|slot| baselines.get(slot))
            .or(fresh)
    } else {
        fresh
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{atomic::AtomicUsize, Barrier};

    use tokio::time;

    use super::{
        LoadOutcome::{Empty, Failed, Start},
        *,
    };
    use crate::{
        model_card::ModelCard,
        test_support::{
            counting_url_reads, no_health_check, ready_worker, render_with_recorder,
            BasicWorkerBuilder, Members, WorkerRegistry,
        },
    };

    type LoadState = super::LoadState<Members>;

    fn start_idle(state: &LoadState, worker: &Arc<dyn Worker>) {
        state.publish(vec![(Arc::clone(worker), Start)]);
    }

    fn load(waiting: i32) -> LoadOutcome {
        LoadOutcome::report(Arc::new(WorkerLoadResponse {
            loads: vec![SchedulerLoadSnapshot {
                num_waiting_uncached_tokens: waiting,
                ..Default::default()
            }],
            ..Default::default()
        }))
    }

    fn waiting_of(snapshot: &LoadSnapshot, url: &str) -> Option<i64> {
        snapshot.get(url).map(|l| l.total_waiting_uncached_tokens())
    }

    fn setup() -> (Arc<WorkerRegistry>, LoadState) {
        let registry = Arc::new(WorkerRegistry::new());
        let state = LoadState::new(Arc::clone(&registry));
        (registry, state)
    }

    #[tokio::test(start_paused = true)]
    async fn failed_polls_use_the_activity_recorded_at_ingestion() {
        let at = time::Instant::now().into_std();
        for (running, waiting, busy) in [(1, 0, true), (0, 1, true), (0, 0, false)] {
            let mut load = WorkerLoadResponse::default();
            load.loads.resize(512, SchedulerLoadSnapshot::default());
            let last = load.loads.last_mut().expect("last downstream worker");
            last.num_running_reqs = running;
            last.num_waiting_reqs = waiting;
            let mut sample = Reading::new(Arc::new(load), at, SampleState::Live);
            sample.load = Arc::default();
            assert!(sample.retain(Some(at)));
            assert_eq!(sample.scored(), busy);
            assert!(!sample.retain(Some(at)));
            assert_eq!(sample.scored(), busy);
            assert_eq!(sample.retain(Some(at + KEPT_REPORT_LIFE)), busy);
            assert!(!sample.scored());
        }
    }

    #[test]
    fn a_failed_poll_keeps_idle_and_kv_samples_for_their_worker() {
        let (registry, state) = setup();
        let worker = ready_worker("http://w1:8080", "m");
        registry.register(Arc::clone(&worker)).expect("registered");
        for usage in [0.0, 0.8] {
            let mut report = one_rank_load_reqs_only(0, usage, 0.0);
            report.loads[0].num_running_reqs = 0;
            let sample = LoadOutcome::report(Arc::new(report));
            state.publish(vec![(Arc::clone(&worker), sample)]);
            let fresh = state.snapshot();
            let at = fresh.report_for(&worker).expect("published").1;
            let replacement = ready_worker(worker.url(), "m");
            assert!(fresh.report_for(&replacement).is_none());
            for _ in 0..2 {
                state.publish(vec![(Arc::clone(&worker), Failed)]);
                let snapshot = state.snapshot();
                assert!(snapshot.report_or_kept(worker.url()).is_none());
                let (report, time) = snapshot.report_for(&worker).expect("same worker");
                assert_eq!((report.loads[0].token_usage, time), (usage, at));
                assert!(snapshot.report_for(&replacement).is_none());
            }
            state.publish(vec![(Arc::clone(&worker), Empty)]);
            assert!(state.snapshot().report_for(&worker).is_none());
        }
    }

    #[test]
    fn scored_for_preserves_publication_and_decode_slot_across_retained_failures() {
        let (registry, state) = setup();
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://d1:8080")
                .worker_type(WorkerType::Decode)
                .model(ModelCard::new("m"))
                .health_config(no_health_check())
                .build(),
        );
        worker.set_status(WorkerStatus::Ready);
        registry.register(Arc::clone(&worker)).expect("registered");

        // Starting and withdrawn entries are not eligible for scoring.
        start_idle(&state, &worker);
        assert!(state.snapshot().scored_for(worker.as_ref()).is_none());

        let report = |running, active| {
            let mut load = one_rank_load_reqs_only(0, 0.5, 10.0);
            load.loads[0].num_running_reqs = running;
            load.loads[0].active_token_usage = active;
            load.loads[0].max_total_num_tokens = 128_000;
            LoadOutcome::report(Arc::new(load))
        };
        let read = |snapshot: &LoadSnapshot| {
            let (sample, slot) = snapshot.scored_for(worker.as_ref())?;
            assert!(!sample.starting);
            Some((sample.publication, sample.sampled_at, slot))
        };

        state.publish(vec![(Arc::clone(&worker), report(1, Some(0.5)))]);
        let live = read(&state.snapshot()).expect("live decode report");
        assert!(live.2.is_some(), "measured decode carries a slot");

        // A failed fetch retains a busy report under the same publication and slot.
        state.publish(vec![(Arc::clone(&worker), Failed)]);
        let kept = state.snapshot();
        assert!(kept.report(worker.url()).is_none(), "no live report");
        assert_eq!(read(&kept), Some(live));
        let replacement = ready_worker(worker.url(), "m");
        assert!(kept.scored_for(replacement.as_ref()).is_none());

        // A new idle report advances publication; a failed fetch drops it from scoring.
        state.publish(vec![(Arc::clone(&worker), report(0, None))]);
        let idle = read(&state.snapshot()).expect("live idle report");
        assert!(idle.0 > live.0, "fresh report advances publication");
        assert_eq!(idle.2, None);
        state.publish(vec![(Arc::clone(&worker), Failed)]);
        assert_eq!(read(&state.snapshot()), None);

        // An empty answer withdraws the entry from scoring.
        state.publish(vec![(Arc::clone(&worker), report(1, None))]);
        assert!(read(&state.snapshot()).is_some());
        state.publish(vec![(Arc::clone(&worker), Empty)]);
        assert_eq!(read(&state.snapshot()), None);
    }

    #[test]
    fn replayed_outcome_skips_exact_live_duplicate_and_publishes_any_change() {
        let (registry, state) = setup();
        let worker = ready_worker("http://w1:8080", "m");
        registry.register(Arc::clone(&worker)).expect("registered");
        let at = Instant::now();
        let make = |running, waiting, ranks, unverified| {
            let mut load = one_rank_load_reqs_only(waiting, 0.2, 10.0);
            load.source = LoadReportSource::Events;
            load.dp_rank_count = ranks;
            load.dp_rank_count_unverified = unverified;
            load.sampled_at = Some(at);
            load.loads[0].sampled_at = Some(at);
            load.loads[0].num_running_reqs = running;
            Arc::new(load)
        };
        let pub_of =
            |s: &LoadSnapshot| s.scored_for(worker.as_ref()).expect("scored").0.publication;

        let base = make(2, 1, 1, false);
        state.publish(vec![(
            Arc::clone(&worker),
            LoadOutcome::report(Arc::clone(&base)),
        )]);
        let p1 = pub_of(&state.snapshot());
        let observed1 = state.snapshot().scored_coverage_for(worker.as_ref());
        assert!(observed1.is_some());
        let count1 = state.publish_count();

        // Exact replay leaves publication, observation instant, and snapshot publish_count unchanged.
        state.publish(vec![(
            Arc::clone(&worker),
            LoadOutcome::report(Arc::clone(&base)).replayed(),
        )]);
        assert_eq!(pub_of(&state.snapshot()), p1);
        assert_eq!(
            state.snapshot().scored_coverage_for(worker.as_ref()),
            observed1
        );
        assert_eq!(state.publish_count(), count1);

        // Each case starts from `base` so only its own field differs.
        for (changed, expected_unverified, expected_waiting) in [
            (LoadOutcome::report(make(2, 1, 1, true)).replayed(), true, 1),
            (
                LoadOutcome::report(make(2, 2, 1, false)).replayed(),
                false,
                2,
            ),
            (
                LoadOutcome::report(Arc::clone(&base)).replayed().retired(),
                false,
                1,
            ),
        ] {
            state.publish(vec![(
                Arc::clone(&worker),
                LoadOutcome::report(Arc::clone(&base)),
            )]);
            let before = pub_of(&state.snapshot());
            state.publish(vec![(Arc::clone(&worker), changed)]);
            let snap = state.snapshot();
            let (sample, _) = snap.scored_for(worker.as_ref()).expect("scored");
            assert!(sample.publication > before);
            assert_eq!(sample.load.dp_rank_count_unverified, expected_unverified);
            assert_eq!(sample.load.loads[0].num_waiting_reqs, expected_waiting);
        }
    }

    #[test]
    fn scored_coverage_for_precomputes_rank_coverage_and_oldest_sample() {
        use std::time::Duration;

        let (registry, state) = setup();
        let worker = ready_worker("http://w-cov:8080", "m");
        registry.register(Arc::clone(&worker)).expect("registered");
        let base = Instant::now();
        let older = base - Duration::from_millis(50);
        let newer = base - Duration::from_millis(10);

        let complete = Arc::new(WorkerLoadResponse {
            dp_rank_count: 2,
            sampled_at: Some(newer),
            loads: vec![
                SchedulerLoadSnapshot {
                    dp_rank: 0,
                    num_running_reqs: 1,
                    sampled_at: Some(newer),
                    ..Default::default()
                },
                SchedulerLoadSnapshot {
                    dp_rank: 1,
                    num_running_reqs: 0,
                    sampled_at: Some(older),
                    ..Default::default()
                },
            ],
            ..Default::default()
        });
        state.publish(vec![(Arc::clone(&worker), LoadOutcome::report(complete))]);
        let (pub1, _, cov1) = state
            .snapshot()
            .scored_coverage_for(worker.as_ref())
            .expect("scored");
        assert_eq!(cov1, Some((2, older)));

        let omitted = Arc::new(WorkerLoadResponse {
            dp_rank_count: 2,
            sampled_at: Some(newer),
            loads: vec![SchedulerLoadSnapshot {
                dp_rank: 0,
                num_running_reqs: 1,
                sampled_at: Some(newer),
                ..Default::default()
            }],
            ..Default::default()
        });
        state.publish(vec![(Arc::clone(&worker), LoadOutcome::report(omitted))]);
        let (pub2, _, cov2) = state
            .snapshot()
            .scored_coverage_for(worker.as_ref())
            .expect("scored");
        assert!(pub2 > pub1);
        assert_eq!(cov2, None);

        let excluded = Arc::new(WorkerLoadResponse {
            dp_rank_count: 2,
            sampled_at: Some(newer),
            loads: vec![
                SchedulerLoadSnapshot {
                    dp_rank: 0,
                    sampled_at: Some(newer),
                    ..Default::default()
                },
                SchedulerLoadSnapshot {
                    dp_rank: 1,
                    verdict_excluded: true,
                    sampled_at: Some(older),
                    ..Default::default()
                },
            ],
            ..Default::default()
        });
        state.publish(vec![(Arc::clone(&worker), LoadOutcome::report(excluded))]);
        assert_eq!(
            state
                .snapshot()
                .scored_coverage_for(worker.as_ref())
                .expect("scored")
                .2,
            None
        );

        state.publish(vec![(Arc::clone(&worker), Failed)]);
        assert!(state
            .snapshot()
            .scored_coverage_for(worker.as_ref())
            .is_none());
    }

    #[test]
    fn a_failed_poll_does_not_keep_an_excluded_busy_rank_for_scoring() {
        let (registry, state) = setup();
        let worker = ready_worker("http://w1:8080", "m");
        registry.register(Arc::clone(&worker)).expect("registered");
        let withdrawn = SchedulerLoadSnapshot {
            dp_rank: 0,
            num_running_reqs: 1,
            num_waiting_reqs: 8,
            verdict_excluded: true,
            ..Default::default()
        };
        let idle = SchedulerLoadSnapshot {
            dp_rank: 1,
            ..Default::default()
        };
        let report = WorkerLoadResponse {
            dp_rank_count: 2,
            loads: vec![withdrawn, idle],
            ..Default::default()
        };
        state.publish(vec![(
            Arc::clone(&worker),
            LoadOutcome::report(Arc::new(report)),
        )]);
        state.publish(vec![(Arc::clone(&worker), Failed)]);
        let snapshot = state.snapshot();
        assert!(snapshot.report_or_kept(worker.url()).is_none());
        assert!(snapshot.report_for(&worker).is_some());
    }

    fn starts_idle(sample: &LoadSample<'_>) -> bool {
        let load = sample.load;
        sample.starting
            && load.lists_every_rank()
            && load.total_running_reqs() == 0
            && load.total_waiting_reqs() == 0
            && load.total_waiting_uncached_tokens() == 0
            && load.total_resident_tokens() == Some(0)
            && load.loads.iter().all(|rank| rank.token_usage == 0.0)
    }

    #[test]
    fn a_starting_record_stands_until_its_engine_answers_or_it_leaves() {
        #[derive(Debug)]
        enum Then {
            Poll(LoadOutcome),
            StartsAgain,
            Leaves,
        }
        let url = "http://w1:8080";
        for (history, had_report) in [
            (vec![], false),
            (vec![Start], false),
            (vec![load(7)], true),
            (vec![load(7), Failed], true),
            (
                vec![
                    LoadOutcome::report(Arc::new(one_rank_load(7, 0.0, 0.0))),
                    Failed,
                ],
                true,
            ),
            (vec![Empty], false),
        ] {
            for (then, waiting) in [
                (Then::Poll(Failed), Some(0)),
                (Then::StartsAgain, Some(0)),
                (Then::Poll(load(3)), Some(3)),
                (Then::Poll(Empty), None),
                (Then::Leaves, None),
            ] {
                let case = format!("{then:?}, predecessor: {history:?}");
                let (registry, state) = setup();
                let (old, worker) = (ready_worker(url, "m"), ready_worker(url, "m"));
                let rendered = render_with_recorder(|| {
                    if history.is_empty() {
                        registry.register(Arc::clone(&worker)).expect("registered");
                    } else {
                        let id = registry.register(Arc::clone(&old)).expect("registered");
                        for outcome in &history {
                            state.publish(vec![(Arc::clone(&old), outcome.clone())]);
                        }
                        assert!(state.snapshot().update_for(&old).is_some(), "{case}");
                        assert!(registry.replace(&id, Arc::clone(&worker)));
                        state.enqueue_eviction(Arc::clone(&old));
                    }
                    state.publish(vec![(Arc::clone(&worker), Start)]);
                });
                let joined = state.snapshot();
                let start = joined.sample_for(&worker).expect(&case);
                assert!(starts_idle(&start), "{case}");
                assert!(joined.report_or_kept_for(&worker).is_none(), "{case}");
                assert!(joined.report(url).is_none(), "{case}");
                assert!(joined.report_or_kept(url).is_none(), "{case}");
                assert!(joined.update_for(&old).is_none(), "{case}");
                let line = rendered
                    .lines()
                    .find(|l| l.starts_with("smg_engine_running_requests{") && l.contains(url));
                if had_report {
                    assert!(
                        line.is_some_and(|l| l.ends_with(" -1")),
                        "{case}:\n{rendered}"
                    );
                } else {
                    assert!(line.is_none(), "{case}:\n{rendered}");
                }

                let leaves = matches!(then, Then::Leaves);
                match then {
                    Then::StartsAgain => start_idle(&state, &worker),
                    Then::Leaves => {
                        worker.set_status(WorkerStatus::NotReady);
                        state.enqueue_eviction(Arc::clone(&worker));
                    }
                    Then::Poll(outcome) => {
                        state.publish(vec![(Arc::clone(&worker), outcome)]);
                    }
                }
                state.apply_pending_evictions();
                let after = state.snapshot();
                let sample = after.sample_for(&worker);
                let stated = sample.map(|sample| sample.load.total_waiting_uncached_tokens());
                assert_eq!(stated, waiting, "{case}");
                if let Some(kept) = sample.filter(|_| waiting == Some(0)) {
                    let at = |sample: LoadSample<'_>| (sample.sampled_at, sample.publication);
                    assert!(starts_idle(&kept) && at(kept) == at(start), "{case}");
                }
                assert!(after.sample_for(&old).is_none(), "{case}");
                assert_eq!(after.get(url).is_some(), waiting == Some(3), "{case}");
                if leaves {
                    start_idle(&state, &worker);
                    assert!(state.snapshot().sample_for(&worker).is_none(), "not Ready");
                }
            }
        }
    }

    #[test]
    fn a_late_poll_cannot_change_its_successors_sample() {
        for polls in [vec![], vec![load(3)], vec![load(3), Failed], vec![Empty]] {
            for late in [Failed, Empty, load(8)] {
                let (registry, state) = setup();
                let old = ready_worker("http://w1:8080", "m");
                let id = registry.register(Arc::clone(&old)).expect("registered");
                state.publish(vec![(Arc::clone(&old), load(7))]);
                let next = ready_worker(old.url(), "m");
                assert!(registry.replace(&id, Arc::clone(&next)));
                state.enqueue_eviction(Arc::clone(&old));
                start_idle(&state, &next);
                for poll in &polls {
                    state.publish(vec![(Arc::clone(&next), poll.clone())]);
                }
                let before = state.snapshot();
                let original = before.update_for(&next).expect("successor's publication");
                state.publish(vec![(Arc::clone(&old), late)]);
                assert!(
                    Arc::ptr_eq(&state.snapshot(), &before),
                    "late poll after {polls:?}"
                );
                state.apply_pending_evictions();
                let after = state.snapshot();
                let kept = after
                    .update_for(&next)
                    .expect("successor survives eviction");
                assert_eq!(kept.publication(), original.publication());
            }
        }
    }

    #[test]
    fn a_rebuild_keeps_publications_made_after_the_registry_read() {
        for polls in [vec![load(7)], vec![load(7), Failed], vec![Empty], vec![]] {
            let (registry, state) = setup();
            let old = ready_worker("http://w1:8080", "m");
            let id = registry.register(Arc::clone(&old)).expect("registered");
            state.publish(vec![(Arc::clone(&old), load(2))]);
            let ready = registry.get_all();
            let next = ready_worker(old.url(), "m");
            assert!(registry.replace(&id, Arc::clone(&next)));
            start_idle(&state, &next);
            for poll in &polls {
                state.publish(vec![(Arc::clone(&next), poll.clone())]);
            }
            let before = state.snapshot();
            let last = before.update_for(&next).expect("successor's publication");
            state.recover(ready.into_iter().map(|w| (w, Start)).collect());
            start_idle(&state, &next);
            let after = state.snapshot();
            let kept = after.update_for(&next).expect("still registered");
            assert_eq!(
                kept.sample()
                    .map(|s| (s.sampled_at, s.load.total_waiting_uncached_tokens())),
                last.sample()
                    .map(|s| (s.sampled_at, s.load.total_waiting_uncached_tokens())),
                "{polls:?}"
            );
            assert_eq!(kept.publication(), last.publication(), "{polls:?}");
            assert!(after.update_for(&old).is_none());
            assert!(after.report_or_kept(next.url()).is_none());
        }
    }

    #[test]
    fn a_repeat_join_or_rebuild_preserves_the_last_poll_outcome() {
        for (polls, expected) in [
            (vec![], Some((true, 0))),
            (vec![Failed], Some((true, 0))),
            (vec![load(0)], Some((false, 0))),
            (vec![load(3)], Some((false, 3))),
            (vec![load(3), Failed], Some((false, 3))),
            (vec![Empty], None),
            (vec![Empty, Failed], None),
            (vec![Empty, Empty], None),
            (vec![load(3), Empty, Failed], None),
            (vec![load(3), Failed, Empty], None),
            (vec![Empty, load(5)], Some((false, 5))),
        ] {
            let (registry, state) = setup();
            let worker = ready_worker("http://w1:8080", "m");
            registry.register(Arc::clone(&worker)).expect("registered");
            start_idle(&state, &worker);
            for poll in &polls {
                state.publish(vec![(Arc::clone(&worker), poll.clone())]);
            }
            let read = || {
                let snapshot = state.snapshot();
                let update = snapshot.update_for(&worker).expect("last publication");
                let sample = update.sample().map(|s| {
                    let waiting = s.load.total_waiting_uncached_tokens();
                    ((s.starting, waiting), s.sampled_at)
                });
                (update.publication(), sample)
            };
            let before = read();
            assert_eq!(before.1.map(|s| s.0), expected, "{polls:?}");
            start_idle(&state, &worker);
            assert_eq!(read(), before, "repeat join after {polls:?}");
            state.recover(vec![(Arc::clone(&worker), Start)]);
            assert_eq!(read(), before, "rebuild after {polls:?}");
            let other = ready_worker(worker.url(), "m");
            assert!(state.snapshot().update_for(&other).is_none(), "{polls:?}");
        }
    }

    #[test]
    fn a_starting_record_lists_the_ranks_a_report_of_its_worker_can() {
        let bound: Vec<i32> = (0..).take(MAX_RANKS).collect();
        for (pinned, width, ranks) in [
            (None, MAX_RANKS + 1000, bound),
            (Some(2), 4, vec![2]),
            (None, 4, (0..4).collect()),
            (None, 1, vec![0]),
        ] {
            let (registry, state) = setup();
            let builder =
                BasicWorkerBuilder::new("http://dp:8080").health_config(no_health_check());
            let builder = match pinned {
                Some(rank) => builder.dp_config(rank, width),
                None => builder.zmq_engine_group(width),
            };
            let worker: Arc<dyn Worker> = Arc::new(builder.build());
            worker.set_status(WorkerStatus::Ready);
            registry.register(Arc::clone(&worker)).expect("registered");
            start_idle(&state, &worker);
            let snapshot = state.snapshot();
            let start = snapshot.sample_for(&worker).expect("a starting record");
            let listed: Vec<i32> = start.load.loads.iter().map(|rank| rank.dp_rank).collect();
            assert_eq!(listed, ranks, "{pinned:?} of {width}");
            assert!(starts_idle(&start), "{pinned:?} of {width}");
        }
    }

    #[test]
    fn decode_slots_survive_reuse_in_a_newer_snapshot() {
        let (registry, state) = setup();
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://decode:1")
                .worker_type(WorkerType::Decode)
                .build(),
        );
        worker.set_status(WorkerStatus::Ready);
        registry.register(Arc::clone(&worker)).expect("registered");
        let publish = |usage| {
            let mut load = one_rank_load(0, usage, 0.0);
            load.loads[0].max_total_num_tokens = 128_000;
            state.publish(vec![(
                Arc::clone(&worker),
                LoadOutcome::report(Arc::new(load)),
            )]);
            let snapshot = state.snapshot();
            let (_, _, slot) = snapshot.decode_report(worker.as_ref()).unwrap();
            (snapshot, slot.unwrap())
        };
        state.publish(vec![(Arc::clone(&worker), load(1))]);
        assert!(!state.snapshot().all_decodes_measured());
        let (old, before) = publish(0.75);
        assert!(old.all_decodes_measured());
        let unknown = LoadSnapshot::from_loads_for_test(vec![(
            "http://unknown".into(),
            one_rank_load(0, 0.5, 0.0),
        )]);
        assert!(!unknown.all_decodes_measured());
        state.publish(vec![(Arc::clone(&worker), Empty)]);
        let (new, after) = publish(0.25);
        assert_eq!(before, after);
        assert_eq!(before.get(), 1);
        assert_eq!(old.decode_pages()[0][0].active_tokens(), 96_000);
        assert_eq!(new.decode_pages()[0][0].active_tokens(), 32_000);
        let other = ready_worker(worker.url(), "m");
        assert!(old.decode_report(other.as_ref()).is_none());
        state.clear();
        assert!(state.snapshot().decode_pages().is_empty());
        assert_eq!(new.decode_pages()[0][0].active_tokens(), 32_000);
    }

    #[test]
    fn pinned_dp_decode_ranks_publish_comparable_decode_slots() {
        let (registry, state) = setup();
        let workers: Vec<Arc<dyn Worker>> = (0..4)
            .map(|rank| {
                let worker: Arc<dyn Worker> = Arc::new(
                    BasicWorkerBuilder::new("grpc://decode:50051")
                        .worker_type(WorkerType::Decode)
                        .dp_config(rank, 4)
                        .build(),
                );
                worker.set_status(WorkerStatus::Ready);
                registry.register(Arc::clone(&worker)).expect("registered");
                worker
            })
            .collect();

        let usages = [0.65, 0.03, 0.25, 0.0];
        let whole = WorkerLoadResponse {
            dp_rank_count: 4,
            loads: usages
                .iter()
                .enumerate()
                .map(|(dp_rank, &active)| SchedulerLoadSnapshot {
                    dp_rank: dp_rank as i32,
                    num_running_reqs: if active > 0.0 { 3 } else { 0 },
                    max_total_num_tokens: 128_000,
                    token_usage: active,
                    active_token_usage: Some(active),
                    ..Default::default()
                })
                .collect(),
            ..Default::default()
        };
        let outcomes: Vec<_> = workers
            .iter()
            .enumerate()
            .map(|(rank, worker)| {
                let projected = whole.clone().for_dp_rank(Some(rank)).unwrap();
                (Arc::clone(worker), LoadOutcome::report(Arc::new(projected)))
            })
            .collect();
        state.publish(outcomes);

        let snapshot = state.snapshot();
        assert!(snapshot.all_decodes_measured());
        let expected = [83_200, 3_840, 32_000, 0];
        for (worker, tokens) in workers.iter().zip(expected) {
            let (_, _, slot) = snapshot.decode_report(worker.as_ref()).unwrap();
            let idx = (slot.expect("pinned decode rank measured").get() - 1) as usize;
            assert_eq!(
                snapshot.decode_pages()[idx / 256][idx % 256].active_tokens(),
                tokens
            );
        }

        // A grouped DP decode worker in the same snapshot stays unmeasured.
        let mut grouped_spec = crate::worker::WorkerSpec::new("grpc://grouped:50051");
        grouped_spec.worker_type = WorkerType::Decode;
        grouped_spec.dp_size = Some(4);
        let grouped: Arc<dyn Worker> =
            Arc::new(BasicWorkerBuilder::from_spec(grouped_spec).build());
        grouped.set_status(WorkerStatus::Ready);
        registry.register(Arc::clone(&grouped)).expect("registered");
        state.publish(vec![(
            Arc::clone(&grouped),
            LoadOutcome::report(Arc::new(whole)),
        )]);
        let mixed = state.snapshot();
        assert!(!mixed.all_decodes_measured());
        let (_, _, slot) = mixed.decode_report(grouped.as_ref()).unwrap();
        assert!(slot.is_none());
    }

    #[test]
    fn tokenspeed_decode_ranks_publish_resident_decode_slots() {
        use crate::{model_card::ModelCard, worker::RuntimeType};

        let (registry, state) = setup();
        let make_worker = |url: &str| -> Arc<dyn Worker> {
            let worker: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(url)
                    .models(vec![ModelCard::new("m")])
                    .worker_type(WorkerType::Decode)
                    .runtime_type(RuntimeType::TokenSpeed)
                    .build(),
            );
            worker.set_status(WorkerStatus::Ready);
            registry.register(Arc::clone(&worker)).expect("registered");
            worker
        };
        let heavy = make_worker("grpc://ts-heavy:50051");
        let light = make_worker("grpc://ts-light:50051");
        let idle = make_worker("grpc://ts-idle:50051");
        let report = |running: i32, resident: Option<i64>| {
            Arc::new(WorkerLoadResponse {
                dp_rank_count: 1,
                loads: vec![SchedulerLoadSnapshot {
                    dp_rank: 0,
                    num_running_reqs: running,
                    num_resident_tokens: resident,
                    ..Default::default()
                }],
                ..Default::default()
            })
        };
        state.publish(vec![
            (
                Arc::clone(&heavy),
                LoadOutcome::report(report(1, Some(32_000))),
            ),
            (
                Arc::clone(&light),
                LoadOutcome::report(report(2, Some(2_000))),
            ),
            (Arc::clone(&idle), LoadOutcome::report(report(0, Some(0)))),
        ]);

        let snapshot = state.snapshot();
        assert!(snapshot.all_decodes_measured());
        for (worker, expected) in [(&heavy, 32_000), (&light, 2_000), (&idle, 0)] {
            let (_, _, slot) = snapshot.decode_report(worker.as_ref()).unwrap();
            let idx = (slot.expect("tokenspeed decode measured").get() - 1) as usize;
            assert_eq!(
                snapshot.decode_pages()[idx / 256][idx % 256].active_tokens(),
                expected
            );
        }
        assert_eq!(snapshot.decode_active_kv_mean("m"), 11_333);

        let legacy = make_worker("grpc://ts-legacy:50051");
        state.publish(vec![(
            Arc::clone(&legacy),
            LoadOutcome::report(report(1, None)),
        )]);
        let mixed = state.snapshot();
        assert!(!mixed.all_decodes_measured());
        let (_, _, slot) = mixed.decode_report(legacy.as_ref()).unwrap();
        assert!(slot.is_none());
    }

    #[test]
    fn decode_active_kv_mean_prefers_clean_workers_isolates_models_and_prunes_on_eviction() {
        use std::time::Duration;

        use crate::{model_card::ModelCard, test_support::BasicWorkerBuilder};

        let (registry, state) = setup();
        let make_decode = |url: &str, models: &[&str]| -> Arc<dyn Worker> {
            let cards: Vec<ModelCard> = models.iter().map(|m| ModelCard::new(*m)).collect();
            let w: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(url)
                    .models(cards)
                    .worker_type(WorkerType::Decode)
                    .health_config(no_health_check())
                    .build(),
            );
            w.set_status(WorkerStatus::Ready);
            w.enable_load_timeline();
            registry.register(Arc::clone(&w)).expect("registered");
            w
        };
        let report_at = |running: i32, active: f64, at: Instant| {
            Arc::new(WorkerLoadResponse {
                dp_rank_count: 1,
                dp_rank_count_unverified: false,
                sampled_at: Some(at),
                loads: vec![SchedulerLoadSnapshot {
                    num_running_reqs: running,
                    max_total_num_tokens: 1_000_000,
                    token_usage: 0.9,
                    active_token_usage: Some(active),
                    ..Default::default()
                }],
                ..Default::default()
            })
        };

        let d0 = make_decode("grpc://d0:50051", &["long-model"]);
        let d1 = make_decode("grpc://d1:50051", &["long-model"]);
        let short_w = make_decode("grpc://s0:50051", &["short-model"]);
        // d0 holds 1 running + 3 allocated transfers (4 in flight, 600k active); d1 is clean.
        for _ in 0..4 {
            d0.increment_load();
            d1.increment_load();
        }
        short_w.increment_load();
        let now = Instant::now();
        state.publish(vec![
            (
                Arc::clone(&d0),
                LoadOutcome::report(report_at(1, 0.60, now)),
            ),
            (
                Arc::clone(&d1),
                LoadOutcome::report(report_at(4, 0.60, now)),
            ),
            (
                Arc::clone(&short_w),
                LoadOutcome::report(report_at(1, 0.002, now)),
            ),
        ]);
        let snap = state.snapshot();
        assert_eq!(
            snap.decode_active_kv_mean("long-model"),
            150_000,
            "clean peer d1 keeps model mean at 150k without distortion from d0's 3 transfers"
        );
        assert_eq!(
            snap.decode_active_kv_mean("short-model"),
            2_000,
            "other model pool stays isolated from long-model"
        );
        assert_eq!(
            snap.decode_active_kv_mean(UNKNOWN_MODEL_ID),
            120_400,
            "fleet-wide wildcard mean sums clean decoders once across all models (602k / 5)"
        );

        // When no worker is clean, fallback divides by reported.max(local_at_sample) = 4 + 3 = 7.
        d1.decrement_load();
        let now = Instant::now();
        state.publish(vec![(
            Arc::clone(&d1),
            LoadOutcome::report(report_at(2, 0.45, now)),
        )]);
        let unclean_snap = state.snapshot();
        assert_eq!(
            unclean_snap.decode_active_kv_mean("long-model"),
            150_000,
            "all-unclean fallback uses effective requests (4 + 3) so transfers do not inflate mean"
        );
        let slot_of = |w: &Arc<dyn Worker>| {
            unclean_snap
                .decode_report(w.as_ref())
                .and_then(|(_, _, slot)| slot)
                .expect("scored decode slot")
        };
        assert_eq!(
            unclean_snap.decode_active_kv_mean_for_slots([slot_of(&d0), slot_of(&d1)]),
            150_000,
            "unclean slots pack effective requests (4 + 3), not reported requests (1 + 2)"
        );

        // Withdrawing every worker for a model prunes its bucket back to 0.
        state.publish(vec![(Arc::clone(&d0), Empty), (Arc::clone(&d1), Empty)]);
        let after_evict = state.snapshot();
        assert_eq!(after_evict.decode_active_kv_mean("long-model"), 0);
        assert!(after_evict.counts.by_model.get("long-model").is_none());
        assert_eq!(after_evict.decode_active_kv_mean("short-model"), 2_000);

        // Multi-model decoder (A + B) contributes to both A and B alongside a drained B-only peer.
        let ab = make_decode("grpc://ab:50051", &["model-a", "model-b", "model-a"]);
        let b_only = make_decode("grpc://b0:50051", &["model-b"]);
        for _ in 0..4 {
            ab.increment_load();
        }
        state.publish(vec![
            (
                Arc::clone(&ab),
                LoadOutcome::report(report_at(4, 0.60, now)),
            ),
            (
                Arc::clone(&b_only),
                LoadOutcome::report(report_at(0, 0.0, now)),
            ),
        ]);
        let multi = state.snapshot();
        assert_eq!(multi.decode_active_kv_mean("model-a"), 150_000);
        assert_eq!(multi.decode_active_kv_mean("model-b"), 150_000);

        // Pre-retired reports and recover() demotions to AdmissionOnly leave no mean behind.
        state.recover(vec![]);
        let recovered = state.snapshot();
        assert_eq!(recovered.decode_active_kv_mean("model-a"), 0);
        assert_eq!(recovered.decode_active_kv_mean("model-b"), 0);
        assert_eq!(recovered.decode_active_kv_mean(UNKNOWN_MODEL_ID), 0);
        assert!(recovered.counts.by_model.is_empty());

        let stale = make_decode("grpc://stale:50051", &["model-b"]);
        for _ in 0..100 {
            stale.increment_load();
        }
        state.publish(vec![(
            Arc::clone(&stale),
            LoadOutcome::report(report_at(0, 0.10, now)).retired(),
        )]);
        assert_eq!(
            state.snapshot().decode_active_kv_mean("model-b"),
            0,
            "pre-retired AdmissionOnly report does not enter decode mean"
        );
        assert_eq!(
            state.snapshot().decode_active_kv_mean(UNKNOWN_MODEL_ID),
            0,
            "pre-retired AdmissionOnly report does not enter fleet mean"
        );

        // Failed poll on an old busy sample demotes it to AdmissionOnly and retires its mean.
        state.publish(vec![(
            Arc::clone(&ab),
            LoadOutcome::report(report_at(4, 0.60, now)),
        )]);
        let held_before_fail = state.snapshot();
        assert_eq!(held_before_fail.decode_active_kv_mean("model-a"), 150_000);
        state.backdate_sample_for_test(ab.url(), Duration::from_secs(60));
        state.publish(vec![(Arc::clone(&ab), Failed)]);
        assert_eq!(state.snapshot().decode_active_kv_mean("model-a"), 0);
        assert_eq!(state.snapshot().decode_active_kv_mean("model-b"), 0);
        assert_eq!(
            held_before_fail.decode_active_kv_mean("model-a"),
            150_000,
            "held older snapshot stays isolated across subsequent publishes and retirements"
        );

        // refresh_models does not reindex membership, so refreshed cards must not leak into other pools.
        let refreshed = make_decode("grpc://ref:50051", &["only-a"]);
        for _ in 0..4 {
            refreshed.increment_load();
        }
        assert!(registry.refresh_models(
            &refreshed,
            vec![ModelCard::new("only-a"), ModelCard::new("unindexed-b")],
        ));
        state.publish(vec![(
            Arc::clone(&refreshed),
            LoadOutcome::report(report_at(4, 0.60, now)),
        )]);
        assert_eq!(state.snapshot().decode_active_kv_mean("only-a"), 150_000);
        assert_eq!(
            state.snapshot().decode_active_kv_mean("unindexed-b"),
            0,
            "refreshed model card not indexed in registry must not receive decode mean"
        );

        // Runtime set_models override before registration is indexed under the discovered model.
        let discovered: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://disc:50051")
                .worker_type(WorkerType::Decode)
                .health_config(no_health_check())
                .build(),
        );
        discovered.set_models(vec![ModelCard::new("discovered-model")]);
        discovered.set_status(WorkerStatus::Ready);
        registry
            .register(Arc::clone(&discovered))
            .expect("registered");
        for _ in 0..4 {
            discovered.increment_load();
        }
        state.publish(vec![(
            Arc::clone(&discovered),
            LoadOutcome::report(report_at(4, 0.60, now)),
        )]);
        assert_eq!(
            state.snapshot().decode_active_kv_mean("discovered-model"),
            150_000,
            "set_models override before registration is indexed in the decode mean bucket"
        );

        // Concurrent registration exposes the full registration-time model set atomically.
        let concurrent: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://conc:50051")
                .models(vec![ModelCard::new("conc-a"), ModelCard::new("conc-b")])
                .worker_type(WorkerType::Decode)
                .health_config(no_health_check())
                .build(),
        );
        concurrent.set_status(WorkerStatus::Ready);
        for _ in 0..4 {
            concurrent.increment_load();
        }
        let (reached_rx, resume_tx) = registry.arm_after_model_index_write_pause();
        let reg_bg = Arc::clone(&registry);
        let conc_bg = Arc::clone(&concurrent);
        let handle = std::thread::spawn(move || reg_bg.register(conc_bg).expect("registered"));
        reached_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("registration paused after first model");
        state.publish(vec![(
            Arc::clone(&concurrent),
            LoadOutcome::report(report_at(4, 0.60, now)),
        )]);
        assert_eq!(state.snapshot().decode_active_kv_mean("conc-a"), 150_000);
        assert_eq!(
            state.snapshot().decode_active_kv_mean("conc-b"),
            150_000,
            "mid-registration publish still contributes to every model card atomically"
        );
        resume_tx.send(()).expect("resume registration");
        let _ = handle.join().expect("registration completes");

        // Fresh idle zero-KV rank reconciles local_at_sample at rank time, not older envelope time.
        let idle_rank = make_decode("grpc://idle-rank:50051", &["rank-ts"]);
        let unclean_peer = make_decode("grpc://peer-rank:50051", &["rank-ts"]);
        idle_rank.enable_load_timeline();
        unclean_peer.enable_load_timeline();
        for _ in 0..4 {
            idle_rank.increment_load();
        }
        let old_env = Instant::now();
        while Instant::now() == old_env {
            std::hint::spin_loop();
        }
        for _ in 0..4 {
            idle_rank.decrement_load();
        }
        for _ in 0..2 {
            unclean_peer.increment_load();
        }
        let fresh_rank = Instant::now();
        let mut idle_resp = (*report_at(0, 0.0, old_env)).clone();
        idle_resp.loads[0].sampled_at = Some(fresh_rank);
        state.publish(vec![
            (
                Arc::clone(&idle_rank),
                LoadOutcome::report(Arc::new(idle_resp)),
            ),
            (
                Arc::clone(&unclean_peer),
                LoadOutcome::report(report_at(1, 0.30, fresh_rank)),
            ),
        ]);
        assert_eq!(
            state.snapshot().decode_active_kv_mean("rank-ts"),
            150_000,
            "idle rank reconciled at fresh rank time does not dilute unclean peer fallback mean"
        );

        // Re-registering the same Arc via register_or_replace preserves and reconciles its model buckets.
        let same_arc = make_decode("grpc://same-arc:50051", &["same-arc-a"]);
        for _ in 0..4 {
            same_arc.increment_load();
        }
        registry.register_or_replace(Arc::clone(&same_arc));
        state.publish(vec![(
            Arc::clone(&same_arc),
            LoadOutcome::report(report_at(4, 0.60, now)),
        )]);
        assert_eq!(
            state.snapshot().decode_active_kv_mean("same-arc-a"),
            150_000
        );
        assert_eq!(state.snapshot().decode_active_kv_mean("same-arc-b"), 0);
        same_arc.set_models(vec![
            ModelCard::new("same-arc-a"),
            ModelCard::new("same-arc-b"),
        ]);
        registry.register_or_replace(Arc::clone(&same_arc));
        let _held_before_evict = state.snapshot();
        state.enqueue_eviction(Arc::clone(&same_arc));
        state.apply_pending_evictions();
        assert_eq!(
            state.snapshot().decode_active_kv_mean("same-arc-a"),
            150_000
        );
        assert_eq!(
            state.snapshot().decode_active_kv_mean("same-arc-b"),
            150_000,
            "same-Arc model refresh populates added bucket on eviction reconcile before next report"
        );
        same_arc.set_models(vec![ModelCard::new("same-arc-b")]);
        registry.register_or_replace(Arc::clone(&same_arc));
        let _held_before_start = state.snapshot();
        start_idle(&state, &same_arc);
        assert_eq!(
            state.snapshot().decode_active_kv_mean("same-arc-a"),
            0,
            "same-Arc model refresh retires removed bucket on Start before next report"
        );
        assert_eq!(
            state.snapshot().decode_active_kv_mean("same-arc-b"),
            150_000
        );

        // A sample predating retained timeline history has an unknown baseline and cannot enter the clean pool.
        let clean_peer = make_decode("grpc://known-clean:50051", &["unknown-base"]);
        let stale_transfer = make_decode("grpc://unknown-base:50051", &["unknown-base"]);
        for _ in 0..4 {
            clean_peer.increment_load();
        }
        stale_transfer.increment_load();
        let predated = Instant::now() - Duration::from_secs(60);
        clean_peer.enable_load_timeline();
        stale_transfer.enable_load_timeline();
        let fresh = Instant::now();
        state.publish(vec![
            (
                Arc::clone(&clean_peer),
                LoadOutcome::report(report_at(4, 0.60, fresh)),
            ),
            (
                Arc::clone(&stale_transfer),
                LoadOutcome::report(report_at(1, 0.60, predated)),
            ),
        ]);
        let snap = state.snapshot();
        assert_eq!(
            snap.decode_active_kv_mean("unknown-base"),
            150_000,
            "unknown sample-time baseline does not pollute clean peer mean"
        );
        let (_, _, clean_slot) = snap
            .decode_report(clean_peer.as_ref())
            .expect("clean peer scored");
        let (_, _, stale_slot) = snap
            .decode_report(stale_transfer.as_ref())
            .expect("stale transfer scored");
        assert_eq!(
            snap.decode_active_kv_mean_for_slots([clean_slot.unwrap(), stale_slot.unwrap()]),
            150_000,
            "slot-scoped mean preserves clean preference"
        );
        assert_eq!(
            snap.decode_active_kv_mean_for_slots([stale_slot.unwrap()]),
            600_000,
            "unknown baseline still participates in fallback when no clean peer is present"
        );

        // Grouped multi-rank decoders keep the envelope timestamp for unstamped ranks in both orders.
        for (url, idle_first) in [("grpc://grp-a:50051", true), ("grpc://grp-b:50051", false)] {
            let mut spec = crate::worker::WorkerSpec::new(url);
            spec.dp_size = Some(2);
            let grouped: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::from_spec(spec)
                    .models(vec![ModelCard::new("grouped-model")])
                    .worker_type(WorkerType::Decode)
                    .health_config(no_health_check())
                    .build(),
            );
            grouped.set_status(WorkerStatus::Ready);
            registry.register(Arc::clone(&grouped)).expect("registered");
            grouped.enable_load_timeline();
            let t_zero = Instant::now();
            while Instant::now() == t_zero {
                std::hint::spin_loop();
            }
            for _ in 0..4 {
                grouped.increment_load();
            }
            let t_four = Instant::now();
            let idle_row = SchedulerLoadSnapshot {
                dp_rank: if idle_first { 0 } else { 1 },
                num_running_reqs: 0,
                sampled_at: Some(t_zero),
                ..Default::default()
            };
            let busy_row = SchedulerLoadSnapshot {
                dp_rank: if idle_first { 1 } else { 0 },
                num_running_reqs: 4,
                sampled_at: None,
                ..Default::default()
            };
            let loads = if idle_first {
                vec![idle_row, busy_row]
            } else {
                vec![busy_row, idle_row]
            };
            let resp = Arc::new(WorkerLoadResponse {
                dp_rank_count: 2,
                dp_rank_count_unverified: false,
                sampled_at: Some(t_four),
                loads,
                ..Default::default()
            });
            state.publish(vec![(Arc::clone(&grouped), LoadOutcome::report(resp))]);
            assert_eq!(
                state
                    .snapshot()
                    .report_for_worker(&grouped)
                    .map(|(_, _, local)| local),
                Some(Some(4)),
                "grouped decode unstamped busy rank reconciles at envelope time (idle_first={idle_first})"
            );
        }
    }

    #[test]
    fn readers_scan_an_old_snapshot_while_a_new_one_publishes() {
        let (registry, state) = setup();
        let worker = ready_worker("http://w1:8080", "m");
        registry.register(Arc::clone(&worker)).unwrap();

        state.publish(vec![(Arc::clone(&worker), load(1))]);
        let held = state.snapshot();

        state.publish(vec![(Arc::clone(&worker), load(2))]);

        assert_eq!(waiting_of(&held, "http://w1:8080"), Some(1));
        assert_eq!(waiting_of(&state.snapshot(), "http://w1:8080"), Some(2));
    }

    #[test]
    fn a_publication_no_reader_holds_edits_the_snapshot_in_place() {
        let (registry, state) = setup();
        let worker = ready_worker("http://w1:8080", "m");
        registry.register(Arc::clone(&worker)).unwrap();
        state.publish(vec![(Arc::clone(&worker), load(1))]);
        let mut rx = state.subscribe();
        rx.borrow_and_update();
        let published = Arc::as_ptr(&state.snapshot());

        state.publish(vec![(Arc::clone(&worker), load(2))]);

        assert_eq!(Arc::as_ptr(&state.snapshot()), published);
        assert_eq!(waiting_of(&state.snapshot(), "http://w1:8080"), Some(2));
        assert!(rx.has_changed().unwrap());
        assert_eq!(state.publish_count(), 2);
    }

    #[test]
    fn concurrent_group_updates_are_both_retained() {
        let (registry, state) = setup();
        let w1 = ready_worker("http://w1:8080", "m1");
        let w2 = ready_worker("http://w2:8080", "m2");
        registry.register(Arc::clone(&w1)).unwrap();
        registry.register(Arc::clone(&w2)).unwrap();

        let state = Arc::new(state);
        let barrier = Arc::new(Barrier::new(2));
        let threads: Vec<_> = [w1, w2]
            .into_iter()
            .map(|worker| {
                let state = Arc::clone(&state);
                let barrier = Arc::clone(&barrier);
                std::thread::spawn(move || {
                    barrier.wait();
                    for round in 0..100 {
                        state.publish(vec![(Arc::clone(&worker), load(round))]);
                    }
                })
            })
            .collect();
        for thread in threads {
            thread.join().unwrap();
        }

        let snapshot = state.snapshot();
        assert_eq!(waiting_of(&snapshot, "http://w1:8080"), Some(99));
        assert_eq!(waiting_of(&snapshot, "http://w2:8080"), Some(99));
    }

    #[test]
    fn eviction_removes_the_workers_own_entry() {
        let (registry, state) = setup();
        let worker = ready_worker("http://w1:8080", "m");
        registry.register(Arc::clone(&worker)).unwrap();
        let rendered = render_with_recorder(|| {
            state.publish(vec![(Arc::clone(&worker), load(1))]);

            worker.set_status(WorkerStatus::NotReady);
            state.enqueue_eviction(Arc::clone(&worker));
            state.apply_pending_evictions();
        });

        assert!(state.snapshot().is_empty());
        assert!(rendered
            .lines()
            .any(|l| l.starts_with("smg_engine_running_requests{") && l.ends_with(" -1")));
    }

    #[test]
    fn stale_poll_cannot_resurrect_a_removed_worker() {
        let (registry, state) = setup();
        let worker = ready_worker("http://w1:8080", "m");
        let id = registry.register(Arc::clone(&worker)).unwrap();
        state.publish(vec![(Arc::clone(&worker), load(1))]);

        registry.remove(&id);
        state.enqueue_eviction(Arc::clone(&worker));
        state.apply_pending_evictions();
        assert!(state.snapshot().is_empty());

        state.publish(vec![(Arc::clone(&worker), load(2))]);
        assert!(state.snapshot().is_empty());
    }

    #[test]
    fn unready_worker_reports_are_fenced() {
        let (registry, state) = setup();
        let worker = ready_worker("http://w1:8080", "m");
        registry.register(Arc::clone(&worker)).unwrap();

        worker.set_status(WorkerStatus::NotReady);
        state.publish(vec![(Arc::clone(&worker), load(1))]);

        assert!(state.snapshot().is_empty());
    }

    #[test]
    fn same_url_replacement_does_not_inherit_the_old_incarnations_load() {
        let (registry, state) = setup();
        let old = ready_worker("http://w1:8080", "m");
        let old_id = registry.register(Arc::clone(&old)).unwrap();
        state.publish(vec![(Arc::clone(&old), load(1))]);
        let before = state.snapshot();

        registry.remove(&old_id);
        let new = ready_worker("http://w1:8080", "m");
        registry.register(Arc::clone(&new)).unwrap();

        state.enqueue_eviction(Arc::clone(&old));
        state.apply_pending_evictions();
        assert!(state.snapshot().is_empty());

        state.publish(vec![(Arc::clone(&new), load(2))]);
        state.enqueue_eviction(Arc::clone(&old));
        state.apply_pending_evictions();
        let after = state.snapshot();
        assert_eq!(waiting_of(&after, "http://w1:8080"), Some(2));
        for (snapshot, source, other) in [(before, &old, &new), (after, &new, &old)] {
            let expected = snapshot.report_or_kept(source.url()).map(|(_, at)| at);
            assert!(expected.is_some());
            let report: &WorkerLoadResponse = snapshot
                .report_or_kept_for(source)
                .expect("source worker keeps its report");
            assert_eq!(report.loads.len(), 1);
            assert!(snapshot.report_or_kept_for(other).is_none());
            assert_eq!(
                snapshot.report_or_kept_for_worker(source).map(|(_, at)| at),
                expected
            );
            assert!(snapshot.report_or_kept_for_worker(other).is_none());
            assert_eq!(
                snapshot.sample_for(source).map(|sample| sample.sampled_at),
                expected
            );
            assert!(snapshot.sample_for(other).is_none());
        }
    }

    fn windows(windows: &[i32], ranks: i32) -> LoadOutcome {
        LoadOutcome::report(Arc::new(WorkerLoadResponse {
            dp_rank_count: ranks,
            loads: (0..)
                .zip(windows)
                .map(|(dp_rank, &max_running_requests)| SchedulerLoadSnapshot {
                    dp_rank,
                    max_running_requests,
                    ..Default::default()
                })
                .collect(),
            ..Default::default()
        }))
    }

    #[test]
    fn a_worker_with_no_window_label_answers_the_window_its_record_states() {
        let (registry, state) = setup();
        let worker = ready_worker("http://w1:8080", "m");
        registry.register(Arc::clone(&worker)).unwrap();

        state.publish(vec![(Arc::clone(&worker), windows(&[4, 4], 2))]);
        assert_eq!(worker.max_running_requests(), Some(8));
    }

    #[test]
    fn a_window_label_stands_over_the_window_a_record_states() {
        let (registry, state) = setup();
        let worker = BasicWorkerBuilder::new("http://w1:8080")
            .labels(HashMap::from([(
                "max_num_seqs".to_string(),
                "16".to_string(),
            )]))
            .health_config(no_health_check())
            .build();
        worker.set_status(WorkerStatus::Ready);
        let worker: Arc<dyn Worker> = Arc::new(worker);
        registry.register(Arc::clone(&worker)).unwrap();

        state.publish(vec![(Arc::clone(&worker), windows(&[2, 2], 2))]);
        assert_eq!(worker.max_running_requests(), Some(16));
    }

    #[test]
    fn a_replacement_at_the_same_url_does_not_answer_its_predecessors_window() {
        let (registry, state) = setup();
        let old = ready_worker("http://w1:8080", "m");
        let old_id = registry.register(Arc::clone(&old)).unwrap();
        state.publish(vec![(Arc::clone(&old), windows(&[4, 4], 2))]);

        let new: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::carrying(&old).build());
        assert!(registry.replace(&old_id, Arc::clone(&new)));
        assert_eq!(old.max_running_requests(), Some(8));
        assert_eq!(new.max_running_requests(), None);
    }

    #[test]
    fn a_late_poll_of_a_replaced_worker_is_fenced_by_its_identity() {
        let (registry, state) = setup();
        let old = ready_worker("http://w1:8080", "m");
        let old_id = registry.register(Arc::clone(&old)).unwrap();
        registry.remove(&old_id);
        let new = ready_worker("http://w1:8080", "m");
        registry.register(Arc::clone(&new)).unwrap();

        state.publish(vec![(Arc::clone(&old), load(1))]);
        assert!(state.snapshot().is_empty(), "the old worker's poll is late");

        state.publish(vec![(Arc::clone(&new), load(2))]);
        assert_eq!(waiting_of(&state.snapshot(), "http://w1:8080"), Some(2));
    }

    #[test]
    fn a_publish_updates_and_clears_engine_series_across_replacements_and_withdrawal() {
        let (registry, state) = setup();
        let old = ready_worker("http://w1:8080", "m");
        let old_id = registry.register(Arc::clone(&old)).unwrap();
        let new = ready_worker("http://w1:8080", "m");
        let third = ready_worker("http://w1:8080", "m");
        let rendered = render_with_recorder(|| {
            state.publish(vec![(Arc::clone(&old), load(1))]);
            state.publish(vec![(Arc::clone(&old), load(2))]);

            registry.remove(&old_id);
            let new_id = registry.register(Arc::clone(&new)).unwrap();
            state.publish(vec![(Arc::clone(&new), load(3))]);

            registry.remove(&new_id);
            registry.register(Arc::clone(&third)).unwrap();
            state.publish(vec![(Arc::clone(&third), load(4))]);
            state.publish(vec![(Arc::clone(&third), Empty)]);
        });
        let snapshot = state.snapshot();
        assert!(snapshot.get(third.url()).is_none());
        assert!(matches!(
            snapshot.update_for(&third),
            Some(LoadUpdate::Withdrawn(_))
        ));
        assert!(rendered
            .lines()
            .any(|l| l.starts_with("smg_engine_running_requests{") && l.ends_with(" -1")));
    }

    #[test]
    fn a_mixed_batch_prunes_only_the_worker_that_answered_empty() {
        let (registry, state) = setup();
        let workers: Vec<Arc<dyn Worker>> = (0..4)
            .map(|i| {
                let worker = ready_worker(&format!("http://w{i}:8080"), "m");
                registry.register(Arc::clone(&worker)).unwrap();
                worker
            })
            .collect();
        let row = |i: usize| (Arc::clone(&workers[i]), load(1));
        let rendered = render_with_recorder(|| {
            state.publish(vec![row(0), row(1), row(2), row(3)]);
            state.publish(vec![row(2), row(0), row(3), row(1)]);

            let empty = (Arc::clone(&workers[2]), Empty);
            state.publish(vec![row(3), empty, row(0), row(1)]);
        });
        for (i, worker) in workers.iter().enumerate() {
            let url = worker.url();
            let waiting = waiting_of(&state.snapshot(), url);
            assert_eq!(waiting, (i != 2).then_some(1), "{url}");
            let expected = if i == 2 { " -1" } else { " 0" };
            assert!(
                rendered.lines().any(|l| {
                    l.starts_with("smg_engine_running_requests{")
                        && l.contains(url)
                        && l.ends_with(expected)
                }),
                "{url}:\n{rendered}"
            );
        }
    }

    #[test]
    fn a_large_removal_batch_causes_one_rebuild() {
        let (registry, state) = setup();
        let workers: Vec<Arc<dyn Worker>> = (0..50)
            .map(|i| {
                let worker = ready_worker(&format!("http://w{i}:8080"), "m");
                registry.register(Arc::clone(&worker)).unwrap();
                worker
            })
            .collect();
        let fresh = workers
            .iter()
            .map(|w| (Arc::clone(w), load(1)))
            .collect::<Vec<_>>();
        state.publish(fresh);
        assert_eq!(state.snapshot().len(), 50);

        for worker in &workers {
            worker.set_status(WorkerStatus::NotReady);
            state.enqueue_eviction(Arc::clone(worker));
        }
        let before = state.publish_count();
        state.apply_pending_evictions();

        assert!(state.snapshot().is_empty());
        assert_eq!(
            state.publish_count(),
            before + 1,
            "a 50-worker eviction batch must be one snapshot rebuild"
        );
    }

    #[test]
    fn clear_drops_entries_and_queued_evictions() {
        let (registry, state) = setup();
        let worker = ready_worker("http://w1:8080", "m");
        registry.register(Arc::clone(&worker)).unwrap();
        state.publish(vec![(Arc::clone(&worker), load(1))]);
        state.enqueue_eviction(Arc::clone(&worker));

        state.clear();

        let before = state.publish_count();
        state.apply_pending_evictions();
        assert!(state.snapshot().is_empty());
        assert_eq!(state.publish_count(), before);
    }

    #[test]
    fn the_batch_evicts_no_worker_that_is_ready_again() {
        let (registry, state) = setup();
        let worker = ready_worker("http://w1:8080", "m");
        registry.register(Arc::clone(&worker)).unwrap();
        let rendered = render_with_recorder(|| {
            state.publish(vec![(Arc::clone(&worker), load(1))]);
            worker.set_status(WorkerStatus::NotReady);
            state.enqueue_eviction(Arc::clone(&worker));
            worker.set_status(WorkerStatus::Ready);

            state.apply_pending_evictions();
        });

        assert_eq!(waiting_of(&state.snapshot(), "http://w1:8080"), Some(1));
        assert!(rendered
            .lines()
            .any(|l| l.starts_with("smg_engine_running_requests{") && l.ends_with(" 0")));
    }

    fn dp_report(
        sampled_at: Option<Instant>,
        ranks: &[(i32, i32, Option<Instant>)],
    ) -> Arc<WorkerLoadResponse> {
        Arc::new(WorkerLoadResponse {
            dp_rank_count: ranks.len() as i32,
            sampled_at,
            loads: ranks
                .iter()
                .map(
                    |&(dp_rank, num_running_reqs, row_at)| SchedulerLoadSnapshot {
                        dp_rank,
                        num_running_reqs,
                        sampled_at: row_at,
                        ..Default::default()
                    },
                )
                .collect(),
            ..Default::default()
        })
    }

    fn adjust_load(worker: &Arc<dyn Worker>, delta: isize) {
        for _ in 0..delta.unsigned_abs() {
            if delta > 0 {
                worker.increment_load();
            } else {
                worker.decrement_load();
            }
        }
    }

    fn publish_baseline(
        state: &LoadState,
        worker: &Arc<dyn Worker>,
        report: Arc<WorkerLoadResponse>,
    ) -> Option<Option<usize>> {
        state.publish(vec![(Arc::clone(worker), LoadOutcome::report(report))]);
        state.snapshot().report_for_worker(worker).map(|r| r.2)
    }

    fn setup_timeline_worker(url: &str) -> (Arc<WorkerRegistry>, LoadState, Arc<dyn Worker>) {
        let (registry, state) = setup();
        let worker = ready_worker(url, "m");
        worker.enable_load_timeline();
        registry.register(Arc::clone(&worker)).unwrap();
        (registry, state, worker)
    }

    fn tick() -> Instant {
        std::thread::sleep(std::time::Duration::from_millis(2));
        Instant::now()
    }

    #[test]
    fn idle_rank_heartbeat_preserves_local_at_sample_while_busy_update_refreshes_it() {
        let (_registry, state, worker) = setup_timeline_worker("http://w1:8080");
        let t0 = Instant::now();
        let ms = |n| t0 + std::time::Duration::from_millis(n);
        let pub_bl = |at, ranks: &[(i32, i32, Option<Instant>)]| {
            publish_baseline(&state, &worker, dp_report(at, ranks))
        };

        assert_eq!(
            pub_bl(Some(t0), &[(0, 10, Some(t0)), (1, 0, Some(t0))]),
            Some(Some(0))
        );

        adjust_load(&worker, 10);
        let swapped = dp_report(Some(ms(150)), &[(0, 10, Some(t0)), (2, 0, Some(ms(150)))]);
        assert_eq!(
            pub_bl(Some(ms(100)), &[(0, 10, Some(t0)), (1, 0, Some(ms(100)))]),
            Some(Some(0))
        );
        assert_eq!(
            publish_baseline(&state, &worker, swapped.clone()),
            Some(Some(0))
        );
        assert_eq!(
            publish_baseline(&state, &worker, Arc::new((*swapped).clone())),
            Some(Some(0))
        );

        let t2 = ms(200);
        assert_eq!(
            pub_bl(Some(t2), &[(0, 20, Some(t2)), (2, 0, Some(ms(150)))]),
            Some(Some(10))
        );

        adjust_load(&worker, -10);
        assert_eq!(
            pub_bl(Some(ms(220)), &[(0, 20, Some(t2)), (2, 0, Some(ms(220)))]),
            Some(Some(10))
        );
        assert_eq!(pub_bl(Some(t2), &[(0, 20, Some(t2))]), Some(Some(10)));

        adjust_load(&worker, 5);
        let t2b = ms(250);
        assert_eq!(
            pub_bl(Some(t2b), &[(0, 10, Some(t2b)), (1, 0, Some(t2b))]),
            Some(Some(5))
        );
        adjust_load(&worker, 3);
        assert_eq!(
            pub_bl(Some(ms(300)), &[(1, 0, Some(t2b)), (2, 0, Some(ms(300)))]),
            Some(Some(8))
        );
        adjust_load(&worker, -8);

        let _ = pub_bl(None, &[(0, 0, None)]);
        adjust_load(&worker, 5);
        assert_eq!(pub_bl(None, &[(0, 5, None), (1, 0, None)]), Some(Some(5)));
    }

    #[test]
    fn kept_entry_preserves_local_at_sample_across_failed_poll_and_timeline_wrap() {
        let (_registry, state, worker) = setup_timeline_worker("http://w1:8080");
        adjust_load(&worker, 5);
        let t0 = tick();
        let _ = tick();
        assert_eq!(
            publish_baseline(
                &state,
                &worker,
                dp_report(Some(t0), &[(0, 10, Some(t0)), (1, 0, Some(t0))])
            ),
            Some(Some(5))
        );

        state.publish(vec![(Arc::clone(&worker), Failed)]);
        assert!(state.snapshot().report_for_worker(&worker).is_none());

        // Wrap the 512-entry load timeline so `t0` is evicted (`fresh == None`).
        adjust_load(&worker, -5);
        let deadline = Instant::now() + std::time::Duration::from_secs(2);
        while worker.load_at_window(t0, t0).is_some() && Instant::now() < deadline {
            worker.increment_load();
            worker.decrement_load();
        }
        assert_eq!(worker.load_at_window(t0, t0), None);
        let t1 = tick();
        assert_eq!(
            publish_baseline(
                &state,
                &worker,
                dp_report(Some(t1), &[(0, 10, Some(t0)), (1, 0, Some(t1))])
            ),
            Some(Some(5)),
            "idle sibling push after failed poll must recover kept local_at_sample"
        );
    }

    #[test]
    fn report_for_worker_ignores_replaced_incarnation_at_same_url() {
        let (registry, state) = setup();
        let old_worker = ready_worker("http://w1:8080", "m");
        registry.register(Arc::clone(&old_worker)).unwrap();
        state.publish(vec![(Arc::clone(&old_worker), load(5))]);

        let new_worker = ready_worker("http://w1:8080", "m");
        let snap = state.snapshot();
        assert!(snap.report_for_worker(&old_worker).is_some());
        assert!(
            snap.report_for_worker(&new_worker).is_none(),
            "a replacement worker at the same URL must not inherit the old incarnation's report"
        );
    }

    #[test]
    fn delayed_publish_reconciles_local_at_sample_at_sample_instant() {
        let (_registry, state, worker) = setup_timeline_worker("http://w1:8080");

        adjust_load(&worker, 10);
        let sampled_at = tick();
        let _ = tick();
        adjust_load(&worker, -10);
        assert_eq!(
            publish_baseline(
                &state,
                &worker,
                dp_report(Some(sampled_at), &[(0, 10, Some(sampled_at))])
            ),
            Some(Some(10)),
            "completions after sampled_at must not lower local_at_sample"
        );

        let sampled_at2 = tick();
        let _ = tick();
        adjust_load(&worker, 8);
        assert_eq!(
            publish_baseline(
                &state,
                &worker,
                dp_report(Some(sampled_at2), &[(0, 10, Some(sampled_at2))])
            ),
            Some(Some(0)),
            "arrivals after sampled_at must not inflate local_at_sample"
        );
    }

    #[test]
    fn merged_push_and_poll_reconciles_against_busy_rank_sample() {
        let (_r1, s1, w1) = setup_timeline_worker("http://w1:8080");
        let t_push = tick();
        let _ = tick();
        adjust_load(&w1, 10);
        let t_poll = tick();
        assert_eq!(
            publish_baseline(
                &s1,
                &w1,
                dp_report(Some(t_push), &[(0, 0, Some(t_push)), (1, 10, Some(t_poll))])
            ),
            Some(Some(10)),
            "merged earlier idle push + newer busy poll reconciles at busy rank"
        );

        let (_r2, s2, w2) = setup_timeline_worker("http://w2:8080");
        let t2_a = tick();
        let _ = tick();
        adjust_load(&w2, 10);
        let t2_b = tick();
        assert_eq!(
            publish_baseline(
                &s2,
                &w2,
                dp_report(Some(t2_a), &[(0, 5, Some(t2_a)), (1, 10, Some(t2_b))])
            ),
            Some(Some(10)),
            "merged busy ranks spanning load change keep latest busy baseline"
        );

        let (_r3, s3, w3) = setup_timeline_worker("http://w3:8080");
        let t3_a = tick();
        let _ = tick();
        w3.increment_load();
        w3.decrement_load();
        let t3_b = tick();
        assert_eq!(
            publish_baseline(
                &s3,
                &w3,
                dp_report(Some(t3_a), &[(0, 5, Some(t3_a)), (1, 5, Some(t3_b))])
            ),
            Some(Some(0)),
            "zero local load at every busy rank preserves 0 across transient request"
        );
    }

    fn windowed_outcome(
        dp_rank_count: i32,
        ranks: &[(i32, bool)],
        sampled_at: Instant,
    ) -> LoadOutcome {
        let loads = ranks
            .iter()
            .enumerate()
            .map(
                |(dp_rank, &(max_running_requests, verdict_excluded))| SchedulerLoadSnapshot {
                    dp_rank: dp_rank as i32,
                    max_running_requests,
                    sampled_at: Some(sampled_at),
                    verdict_excluded,
                    ..Default::default()
                },
            )
            .collect();
        LoadOutcome::report(Arc::new(WorkerLoadResponse {
            dp_rank_count,
            loads,
            sampled_at: Some(sampled_at),
            ..Default::default()
        }))
    }

    #[test]
    fn snapshot_retains_complete_running_window_across_partial_and_mixed_reports() {
        let (registry, state) = setup();
        let worker = ready_worker("http://w1:8080", "m");
        registry.register(Arc::clone(&worker)).unwrap();

        let t0 = Instant::now();
        let t1 = t0 + time::Duration::from_secs(1);
        let t2 = t0 + time::Duration::from_secs(2);
        let t3 = t0 + time::Duration::from_secs(3);
        let t4 = t0 + time::Duration::from_secs(4);
        let t5 = t0 + time::Duration::from_secs(5);

        let _ = state.publish(vec![(
            Arc::clone(&worker),
            windowed_outcome(2, &[(128, false), (128, false)], t1),
        )]);
        assert_eq!(
            state.snapshot().sample_for(&worker).unwrap().running_window,
            Some(256),
            "complete report records summed window"
        );

        // Complete shrink followed by a partial report preserves the shrunk window.
        let _ = state.publish(vec![(
            Arc::clone(&worker),
            windowed_outcome(2, &[(64, false), (64, false)], t2),
        )]);
        let _ = state.publish(vec![(
            Arc::clone(&worker),
            windowed_outcome(2, &[(64, false)], t3),
        )]);
        assert_eq!(
            state.snapshot().sample_for(&worker).unwrap().running_window,
            Some(128)
        );

        // Mixed known/unknown rank windows and excluded ranks keep the previous window.
        let _ = state.publish(vec![(
            Arc::clone(&worker),
            windowed_outcome(2, &[(64, false), (0, false)], t3),
        )]);
        assert_eq!(
            state.snapshot().sample_for(&worker).unwrap().running_window,
            Some(128)
        );
        let _ = state.publish(vec![(
            Arc::clone(&worker),
            windowed_outcome(2, &[(64, true), (64, false)], t4),
        )]);
        assert_eq!(
            state.snapshot().sample_for(&worker).unwrap().running_window,
            Some(128)
        );

        // A failed poll preserves the retained window.
        let _ = state.publish(vec![(Arc::clone(&worker), Failed)]);
        assert_eq!(
            state.snapshot().sample_for(&worker).unwrap().running_window,
            Some(128)
        );

        // Complete all-zero report clears the retained window.
        let _ = state.publish(vec![(
            Arc::clone(&worker),
            windowed_outcome(2, &[(0, false), (0, false)], t5),
        )]);
        assert_eq!(
            state.snapshot().sample_for(&worker).unwrap().running_window,
            None
        );
    }

    #[test]
    fn start_eviction_withdrawal_and_replacement_clear_snapshot_running_window() {
        let (registry, state) = setup();
        let worker = ready_worker("http://w1:8080", "m");
        let id = registry.register(Arc::clone(&worker)).unwrap();
        let t0 = Instant::now();
        let t1 = t0 + time::Duration::from_secs(1);

        let _ = state.publish(vec![(
            Arc::clone(&worker),
            windowed_outcome(2, &[(64, false), (64, false)], t0),
        )]);
        assert_eq!(
            state.snapshot().sample_for(&worker).unwrap().running_window,
            Some(128)
        );

        // Withdrawal drops the sample and its retained window.
        let _ = state.publish(vec![(Arc::clone(&worker), Empty)]);
        assert!(state.snapshot().sample_for(&worker).is_none());

        // NotReady eviction + Ready start clears the retained window even across partial reports.
        let _ = state.publish(vec![(
            Arc::clone(&worker),
            windowed_outcome(2, &[(64, false), (64, false)], t0),
        )]);
        worker.set_status(WorkerStatus::NotReady);
        state.enqueue_eviction(Arc::clone(&worker));
        state.apply_pending_evictions();
        worker.set_status(WorkerStatus::Ready);
        let _ = state.publish(vec![(Arc::clone(&worker), Start)]);
        assert_eq!(
            state.snapshot().sample_for(&worker).unwrap().running_window,
            None
        );
        let _ = state.publish(vec![(
            Arc::clone(&worker),
            windowed_outcome(2, &[(64, false)], t1),
        )]);
        assert_eq!(
            state.snapshot().sample_for(&worker).unwrap().running_window,
            None
        );

        // Monitor stop (`clear`) + Start clears the retained window.
        let _ = state.publish(vec![(
            Arc::clone(&worker),
            windowed_outcome(2, &[(64, false), (64, false)], t0),
        )]);
        state.clear();
        let _ = state.publish(vec![(Arc::clone(&worker), Start)]);
        assert_eq!(
            state.snapshot().sample_for(&worker).unwrap().running_window,
            None
        );

        // Replacement at the same URL never inherits its predecessor's retained window.
        let _ = state.publish(vec![(
            Arc::clone(&worker),
            windowed_outcome(2, &[(64, false), (64, false)], t0),
        )]);
        let next = ready_worker("http://w1:8080", "m");
        assert!(registry.replace(&id, Arc::clone(&next)));
        let _ = state.publish(vec![(
            Arc::clone(&next),
            windowed_outcome(2, &[(64, false)], t1),
        )]);
        assert_eq!(
            state.snapshot().sample_for(&next).unwrap().running_window,
            None
        );
    }

    #[test]
    fn transient_window_pairs_with_current_rows_without_replacing_retained_window() {
        let (registry, state) = setup();
        let worker = ready_worker("http://w-transient:8080", "m");
        registry.register(Arc::clone(&worker)).unwrap();
        let t0 = Instant::now();
        let t1 = t0 + time::Duration::from_secs(1);
        let t2 = t0 + time::Duration::from_secs(2);
        let t3 = t0 + time::Duration::from_secs(3);

        let _ = state.publish(vec![(
            Arc::clone(&worker),
            windowed_outcome(4, &[(64, false); 4], t0).transient_window(),
        )]);
        assert_eq!(
            state.snapshot().sample_for(&worker).unwrap().running_window,
            Some(256)
        );
        let _ = state.publish(vec![(
            Arc::clone(&worker),
            windowed_outcome(4, &[(64, false); 2], t1),
        )]);
        assert_eq!(
            state.snapshot().sample_for(&worker).unwrap().running_window,
            None
        );

        let _ = state.publish(vec![(
            Arc::clone(&worker),
            windowed_outcome(2, &[(64, false); 2], t0),
        )]);
        let _ = state.publish(vec![(
            Arc::clone(&worker),
            windowed_outcome(4, &[(64, false); 4], t1).transient_window(),
        )]);
        assert_eq!(
            state.snapshot().sample_for(&worker).unwrap().running_window,
            Some(256)
        );
        let _ = state.publish(vec![(Arc::clone(&worker), Failed)]);
        assert_eq!(
            state.snapshot().sample_for(&worker).unwrap().running_window,
            Some(256)
        );
        let _ = state.publish(vec![(
            Arc::clone(&worker),
            windowed_outcome(4, &[(64, false); 3], t2).transient_window(),
        )]);
        assert_eq!(
            state.snapshot().sample_for(&worker).unwrap().running_window,
            Some(192)
        );
        let _ = state.publish(vec![(
            Arc::clone(&worker),
            windowed_outcome(4, &[(64, false), (64, false), (0, false)], t2).transient_window(),
        )]);
        assert_eq!(
            state.snapshot().sample_for(&worker).unwrap().running_window,
            Some(128)
        );
        let _ = state.publish(vec![(
            Arc::clone(&worker),
            windowed_outcome(4, &[(0, false); 4], t2).transient_window(),
        )]);
        assert_eq!(
            state.snapshot().sample_for(&worker).unwrap().running_window,
            None
        );
        let _ = state.publish(vec![(
            Arc::clone(&worker),
            windowed_outcome(4, &[(64, false); 2], t3),
        )]);
        assert_eq!(
            state.snapshot().sample_for(&worker).unwrap().running_window,
            Some(128)
        );
    }

    #[test]
    fn snapshots_name_changed_workers_across_publishes_evictions_and_resets() {
        let (registry, state) = setup();
        let workers: Vec<Arc<dyn Worker>> = (0..12)
            .map(|i| {
                let w = ready_worker(&format!("http://w{i}:8080"), "m");
                registry.register(Arc::clone(&w)).expect("registered");
                w
            })
            .collect();

        let empty = state.snapshot();
        assert!(empty.changed().is_none());
        let c0 = empty.cursor();

        state.publish(vec![(Arc::clone(&workers[0]), load(1))]);
        let s1 = state.snapshot();
        assert_eq!(
            s1.changed().map(|it| it.collect::<Vec<_>>()),
            Some(vec!["http://w0:8080"])
        );
        assert_eq!(
            s1.changed_since(c0).map(|it| it.collect::<Vec<_>>()),
            Some(vec!["http://w0:8080"])
        );
        assert_eq!(
            s1.changed_since(s1.cursor())
                .map(|it| it.collect::<Vec<_>>()),
            Some(Vec::<&str>::new())
        );
        let c1 = s1.cursor();
        drop(empty);
        drop(s1);

        state.publish(vec![
            (Arc::clone(&workers[2]), load(2)),
            (Arc::clone(&workers[1]), load(3)),
            (Arc::clone(&workers[2]), load(4)),
        ]);
        let s2 = state.snapshot();
        assert_eq!(
            s2.changed().map(|it| it.collect::<Vec<_>>()),
            Some(vec!["http://w1:8080", "http://w2:8080"])
        );
        let c2 = s2.cursor();

        state.publish(vec![(Arc::clone(&workers[3]), load(5))]);
        state.publish(vec![(Arc::clone(&workers[4]), load(6))]);
        workers[1].set_status(WorkerStatus::NotReady);
        state.enqueue_eviction(Arc::clone(&workers[1]));
        state.apply_pending_evictions();
        let s5 = state.snapshot();
        assert_eq!(
            s5.changed_since(c2).map(|it| it.collect::<Vec<_>>()),
            Some(vec!["http://w3:8080", "http://w4:8080", "http://w1:8080",])
        );
        let c5 = s5.cursor();

        for i in 0..=DELTA_HISTORY {
            state.publish(vec![(Arc::clone(&workers[5]), load(i as i32 + 10))]);
        }
        let s_far = state.snapshot();
        assert!(s_far.changed_since(c5).is_none());
        assert_eq!(
            s_far.changed().map(|it| it.collect::<Vec<_>>()),
            Some(vec!["http://w5:8080"])
        );

        let before_clear = s_far.cursor();
        state.clear();
        let cleared = state.snapshot();
        assert!(cleared.changed().is_none());
        assert!(cleared.changed_since(before_clear).is_none());
        assert_eq!(
            cleared
                .changed_since(cleared.cursor())
                .map(|it| it.collect::<Vec<_>>()),
            Some(Vec::<&str>::new())
        );
        let at_clear = cleared.cursor();
        state.publish(vec![(Arc::clone(&workers[6]), load(7))]);
        let after_clear = state.snapshot();
        assert!(after_clear.changed_since(before_clear).is_none());
        assert_eq!(
            after_clear
                .changed_since(at_clear)
                .map(|it| it.collect::<Vec<_>>()),
            Some(vec!["http://w6:8080"])
        );

        let (_, other_state) = setup();
        assert!(after_clear
            .changed_since(other_state.snapshot().cursor())
            .is_none());
        let synthetic = LoadSnapshot::from_loads_for_test(vec![]);
        assert!(synthetic.changed().is_none());
        assert!(synthetic.changed_since(c1).is_none());
    }

    #[test]
    fn decode_pool_membership_tag_rejects_same_count_mismatch_and_same_url_replacement() {
        use crate::{model_card::ModelCard, runtime::PoolRoutingSummary};

        let (registry, state) = setup();
        let make_decode = |url: &str| -> Arc<dyn Worker> {
            let w: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(url)
                    .models(vec![ModelCard::new("m")])
                    .worker_type(WorkerType::Decode)
                    .build(),
            );
            w.set_status(WorkerStatus::Ready);
            w
        };
        let d0 = make_decode("http://tag-d0:8000");
        let d1 = make_decode("http://tag-d1:8000");
        let d2 = make_decode("http://tag-d2:8000");
        for _ in 0..4 {
            d0.increment_load();
        }
        for _ in 0..2 {
            d1.increment_load();
        }
        registry.register(Arc::clone(&d0)).unwrap();
        registry.register(Arc::clone(&d1)).unwrap();

        let make_report = |running: i32, waiting: i32, active: f64| {
            Arc::new(WorkerLoadResponse {
                dp_rank_count: 1,
                loads: vec![SchedulerLoadSnapshot {
                    dp_rank: 0,
                    num_running_reqs: running,
                    num_waiting_reqs: waiting,
                    max_total_num_tokens: 1_000_000,
                    token_usage: active,
                    active_token_usage: Some(active),
                    ..Default::default()
                }],
                ..Default::default()
            })
        };
        state.publish(vec![
            (
                Arc::clone(&d0),
                LoadOutcome::report(make_report(4, 0, 0.60)),
            ),
            (
                Arc::clone(&d1),
                LoadOutcome::report(make_report(2, 0, 0.20)),
            ),
        ]);
        let snap = state.snapshot();

        // Exact pool [d0, d1] matches.
        let exact = PoolRoutingSummary::from_workers(&[Arc::clone(&d0), Arc::clone(&d1)]).unwrap();
        assert_eq!(
            snap.decode_active_kv_mean_for_pool("m", exact.decode_members()),
            (133_333, true)
        );
        assert_eq!(
            snap.decode_active_kv_mean_for_pool(
                "m",
                DecodeMembers::from_workers(&[Arc::clone(&d0), Arc::clone(&d1)]),
            ),
            (133_333, true)
        );

        // Same count (2) but different member [d0, d2] must NOT match.
        let different =
            PoolRoutingSummary::from_workers(&[Arc::clone(&d0), Arc::clone(&d2)]).unwrap();
        assert_eq!(
            snap.decode_active_kv_mean_for_pool("m", different.decode_members()),
            (133_333, false)
        );

        // Same-URL replacement creates a new Arc incarnation before snapshot eviction: must NOT match.
        let d1_replacement = make_decode("http://tag-d1:8000");
        let replaced =
            PoolRoutingSummary::from_workers(&[Arc::clone(&d0), Arc::clone(&d1_replacement)])
                .unwrap();
        assert_eq!(
            snap.decode_active_kv_mean_for_pool("m", replaced.decode_members()),
            (133_333, false)
        );

        // Denominator above 2^31 - 1: both exact bucket and slot fold preserve full 64-bit counts.
        let big = make_decode("http://tag-big:8000");
        let small = make_decode("http://tag-small:8000");
        registry.register(Arc::clone(&big)).unwrap();
        registry.register(Arc::clone(&small)).unwrap();
        let huge_report = Arc::new(WorkerLoadResponse {
            dp_rank_count: 1,
            loads: vec![SchedulerLoadSnapshot {
                dp_rank: 0,
                num_running_reqs: 2_000_000_000,
                num_waiting_reqs: 2_000_000_000,
                max_total_num_tokens: 2_000_000_000,
                token_usage: 1.0,
                active_token_usage: Some(1.0),
                ..Default::default()
            }],
            ..Default::default()
        });
        let unit_report = Arc::new(WorkerLoadResponse {
            dp_rank_count: 1,
            loads: vec![SchedulerLoadSnapshot {
                dp_rank: 0,
                num_running_reqs: 1,
                num_waiting_reqs: 0,
                max_total_num_tokens: 2_000_000_000,
                token_usage: 1.0,
                active_token_usage: Some(1.0),
                ..Default::default()
            }],
            ..Default::default()
        });
        let big_state = LoadState::new(Arc::clone(&registry));
        big_state.publish(vec![
            (Arc::clone(&big), LoadOutcome::report(huge_report)),
            (Arc::clone(&small), LoadOutcome::report(unit_report)),
        ]);
        let big_snap = big_state.snapshot();
        let slots = [
            big_snap.decode_report(big.as_ref()).unwrap().2.unwrap(),
            big_snap.decode_report(small.as_ref()).unwrap().2.unwrap(),
        ];
        assert_eq!(
            big_snap.decode_active_kv_mean("m"),
            1,
            "4B tokens across 4,000,000,001 requests rounds to 1"
        );
        assert_eq!(
            big_snap.decode_active_kv_mean_for_slots(slots),
            1,
            "slot fold must preserve full 64-bit denominators and match exact bucket total"
        );
    }

    #[test]
    fn empty_outcome_withdraws_temporarily_not_ready_current_handle() {
        let (registry, state) = setup();
        let worker = ready_worker("grpc://not-ready-state.invalid:50051", "m");
        registry.register(Arc::clone(&worker)).expect("register");
        state.publish(vec![(Arc::clone(&worker), load(5))]);
        assert_eq!(waiting_of(&state.snapshot(), worker.url()), Some(5));

        worker.set_status(WorkerStatus::NotReady);
        state.enqueue_eviction(Arc::clone(&worker));
        state.publish(vec![(Arc::clone(&worker), Empty)]);

        worker.set_status(WorkerStatus::Ready);
        state.apply_pending_evictions();
        assert_eq!(
            waiting_of(&state.snapshot(), worker.url()),
            None,
            "current handle must withdraw its own sample while NotReady"
        );
    }

    fn publish_scored_baseline(
        state: &LoadState,
        worker: &Arc<dyn Worker>,
        report: Arc<WorkerLoadResponse>,
    ) -> Option<LocalBaseline> {
        state.publish(vec![(Arc::clone(worker), LoadOutcome::report(report))]);
        let snap = state.snapshot();
        let scored = snap.scored_with_baseline_for(worker.as_ref())?;
        let slot = scored.baseline_slot?;
        let baseline = snap.local_baseline(slot)?;
        let idx = (slot.get() - 1) as usize;
        assert_eq!(
            snap.local_baseline_pages()[idx / LOCAL_BASELINE_PAGE][idx % LOCAL_BASELINE_PAGE],
            baseline.local_at_sample
        );
        Some(baseline)
    }

    #[test]
    fn falling_and_rising_dp_busy_windows_keep_latest_busy_local_baseline() {
        let (_r0, s0, w0) = setup_timeline_worker("http://w-single:8080");
        adjust_load(&w0, 4);
        let ts0 = tick();
        assert_eq!(
            publish_scored_baseline(&s0, &w0, dp_report(Some(ts0), &[(0, 0, Some(ts0))])),
            Some(LocalBaseline {
                local_at_sample: 4,
                sampled_at: ts0,
            })
        );
        adjust_load(&w0, 2);
        let ts1 = tick();
        assert_eq!(
            publish_scored_baseline(&s0, &w0, dp_report(Some(ts1), &[(0, 6, Some(ts1))])),
            Some(LocalBaseline {
                local_at_sample: 6,
                sampled_at: ts1,
            })
        );

        let (_r1, s1, w1) = setup_timeline_worker("http://w-rise:8080");
        let t0 = tick();
        let _ = tick();
        adjust_load(&w1, 1);
        let t1 = tick();
        let _ = tick();
        adjust_load(&w1, 8);
        let rising = LocalBaseline {
            local_at_sample: 1,
            sampled_at: t1,
        };
        assert_eq!(
            publish_scored_baseline(
                &s1,
                &w1,
                dp_report(Some(t0), &[(0, 5, Some(t0)), (1, 5, Some(t1))])
            ),
            Some(rising),
            "0->1 movement between busy ranks keeps latest busy baseline 1"
        );
        s1.clear();
        assert_eq!(
            publish_scored_baseline(
                &s1,
                &w1,
                dp_report(Some(t0), &[(1, 5, Some(t1)), (0, 5, Some(t0))])
            ),
            Some(rising)
        );
        assert_eq!(w1.load() - rising.local_at_sample as usize, 8);

        let (_r2, s2, w2) = setup_timeline_worker("http://w-fall:8080");
        adjust_load(&w2, 10);
        let td0 = tick();
        let _ = tick();
        adjust_load(&w2, -9);
        let td1 = tick();
        let _ = tick();
        adjust_load(&w2, 8);
        let falling = LocalBaseline {
            local_at_sample: 1,
            sampled_at: td1,
        };
        assert_eq!(
            publish_scored_baseline(
                &s2,
                &w2,
                dp_report(Some(td0), &[(0, 10, Some(td0)), (1, 1, Some(td1))])
            ),
            Some(falling),
            "10->1 falling window keeps latest busy baseline 1 so 8 arrivals stay visible"
        );
        s2.clear();
        assert_eq!(
            publish_scored_baseline(
                &s2,
                &w2,
                dp_report(Some(td0), &[(1, 1, Some(td1)), (0, 10, Some(td0))])
            ),
            Some(falling)
        );
        assert_eq!(w2.load() - falling.local_at_sample as usize, 8);
    }

    #[test]
    fn placeholder_and_idle_ranks_do_not_advance_baseline_sampled_at() {
        let (_r, state, worker) = setup_timeline_worker("http://w-ph:8080");
        adjust_load(&worker, 2);
        let t0 = tick();
        let _ = tick();
        adjust_load(&worker, 5);
        let t1 = tick();
        let expected_t0 = Some(LocalBaseline {
            local_at_sample: 2,
            sampled_at: t0,
        });

        assert_eq!(
            publish_scored_baseline(
                &state,
                &worker,
                dp_report(Some(t1), &[(0, 5, Some(t0)), (1, 0, Some(t1))])
            ),
            expected_t0
        );

        let placeholder = Arc::new(WorkerLoadResponse {
            sampled_at: Some(t1),
            dp_rank_count: 2,
            loads: vec![
                SchedulerLoadSnapshot {
                    dp_rank: 0,
                    num_running_reqs: 5,
                    sampled_at: Some(t0),
                    ..Default::default()
                },
                SchedulerLoadSnapshot {
                    dp_rank: 1,
                    num_running_reqs: 10,
                    is_placeholder: true,
                    sampled_at: Some(t1),
                    ..Default::default()
                },
            ],
            ..Default::default()
        });
        assert_eq!(
            publish_scored_baseline(&state, &worker, placeholder),
            expected_t0,
            "placeholder rank must not count as a busy sample"
        );

        let excluded = Arc::new(WorkerLoadResponse {
            sampled_at: Some(t1),
            dp_rank_count: 2,
            loads: vec![
                SchedulerLoadSnapshot {
                    dp_rank: 0,
                    num_running_reqs: 5,
                    sampled_at: Some(t0),
                    ..Default::default()
                },
                SchedulerLoadSnapshot {
                    dp_rank: 1,
                    num_running_reqs: 10,
                    verdict_excluded: true,
                    sampled_at: Some(t1),
                    ..Default::default()
                },
            ],
            ..Default::default()
        });
        assert_eq!(
            publish_scored_baseline(&state, &worker, excluded),
            expected_t0
        );

        let waiting_only = Arc::new(WorkerLoadResponse {
            sampled_at: Some(t0),
            dp_rank_count: 2,
            loads: vec![
                SchedulerLoadSnapshot {
                    dp_rank: 0,
                    num_running_reqs: 0,
                    sampled_at: Some(t0),
                    ..Default::default()
                },
                SchedulerLoadSnapshot {
                    dp_rank: 1,
                    num_running_reqs: 0,
                    num_waiting_reqs: 3,
                    sampled_at: Some(t1),
                    ..Default::default()
                },
            ],
            ..Default::default()
        });
        assert_eq!(
            publish_scored_baseline(&state, &worker, waiting_only),
            Some(LocalBaseline {
                local_at_sample: 7,
                sampled_at: t1,
            })
        );

        let rollup = Arc::new(WorkerLoadResponse {
            sampled_at: Some(t0),
            dp_rank_count: 1,
            loads: vec![SchedulerLoadSnapshot {
                worker: Some("http://downstream:8080".into()),
                dp_rank: 0,
                num_running_reqs: 5,
                sampled_at: Some(t1),
                ..Default::default()
            }],
            ..Default::default()
        });
        assert_eq!(
            publish_scored_baseline(&state, &worker, rollup),
            expected_t0
        );

        let (_r2, s2, w2) = setup_timeline_worker("http://w-keep-ts:8080");
        adjust_load(&w2, 3);
        let tk0 = tick();
        let _ = tick();
        assert_eq!(
            publish_scored_baseline(
                &s2,
                &w2,
                dp_report(Some(tk0), &[(0, 8, Some(tk0)), (1, 0, Some(tk0))])
            ),
            Some(LocalBaseline {
                local_at_sample: 3,
                sampled_at: tk0,
            })
        );
        adjust_load(&w2, 4);
        let tk1 = tick();
        assert_eq!(
            publish_scored_baseline(
                &s2,
                &w2,
                dp_report(Some(tk1), &[(0, 8, Some(tk0)), (1, 0, Some(tk1))])
            ),
            Some(LocalBaseline {
                local_at_sample: 3,
                sampled_at: tk0,
            })
        );
    }

    #[test]
    fn baseline_column_slots_and_scored_for_delegation_parity() {
        let (registry, state) = setup();
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://d-bl:8080")
                .worker_type(WorkerType::Decode)
                .model(ModelCard::new("m"))
                .health_config(no_health_check())
                .build(),
        );
        worker.set_status(WorkerStatus::Ready);
        worker.enable_load_timeline();
        adjust_load(&worker, 3);
        registry.register(Arc::clone(&worker)).unwrap();

        start_idle(&state, &worker);
        let starting = state.snapshot();
        assert!(starting.scored_for(worker.as_ref()).is_none());
        assert!(starting.scored_with_baseline_for(worker.as_ref()).is_none());
        assert!(starting
            .scored_row_and_window(None, worker.as_ref())
            .0
            .is_none());

        let t0 = tick();
        let mut load0 = one_rank_load_reqs_only(0, 0.5, 10.0);
        load0.sampled_at = Some(t0);
        load0.loads[0].active_token_usage = Some(0.5);
        load0.loads[0].max_total_num_tokens = 128_000;
        state.publish(vec![(
            Arc::clone(&worker),
            LoadOutcome::report(Arc::new(load0)),
        )]);
        let live = state.snapshot();
        let (sf_sample, sf_decode) = live.scored_for(worker.as_ref()).expect("scored");
        let sb = live
            .scored_with_baseline_for(worker.as_ref())
            .expect("scored with baseline");
        assert_eq!(sb.sample.publication, sf_sample.publication);
        assert_eq!(sb.sample.sampled_at, sf_sample.sampled_at);
        assert_eq!(sb.sample.starting, sf_sample.starting);
        assert_eq!(sb.decode_slot, sf_decode);
        let decode0 = sb.decode_slot.expect("decode slot");
        let slot0 = sb.baseline_slot.expect("baseline slot");
        assert_eq!(slot0.get(), 1);
        let row = live
            .scored_row_and_window(None, worker.as_ref())
            .0
            .expect("row");
        assert_eq!(row.publication.get(), sb.sample.publication);
        assert_eq!(row.decode_slot, Some(decode0));
        assert_eq!(
            live.local_baseline(slot0),
            Some(LocalBaseline {
                local_at_sample: 3,
                sampled_at: t0,
            })
        );
        assert_eq!(live.local_baseline_pages()[0][0], 3);
        assert_eq!(live.report_for_worker(&worker).map(|r| r.2), Some(Some(3)));

        let replacement = ready_worker(worker.url(), "m");
        assert!(live.scored_for(replacement.as_ref()).is_none());
        assert!(live
            .scored_with_baseline_for(replacement.as_ref())
            .is_none());
        assert!(live
            .scored_row_and_window(None, replacement.as_ref())
            .0
            .is_none());

        state.publish(vec![(Arc::clone(&worker), Failed)]);
        let kept = state.snapshot();
        let (kf_sample, kf_decode) = kept.scored_for(worker.as_ref()).expect("kept");
        let kb = kept
            .scored_with_baseline_for(worker.as_ref())
            .expect("kept baseline");
        assert_eq!(kb.sample.publication, kf_sample.publication);
        assert_eq!(kb.decode_slot, kf_decode);
        assert_eq!(kb.decode_slot, Some(decode0));
        assert_eq!(kb.baseline_slot, Some(slot0));
        let row = kept
            .scored_row_and_window(None, worker.as_ref())
            .0
            .expect("row");
        assert_eq!(row.publication.get(), kb.sample.publication);
        assert_eq!(row.decode_slot, Some(decode0));
        assert_eq!(
            kept.local_baseline(slot0),
            Some(LocalBaseline {
                local_at_sample: 3,
                sampled_at: t0,
            })
        );

        state.backdate_sample_for_test(worker.url(), KEPT_REPORT_LIFE);
        state.publish(vec![(Arc::clone(&worker), Failed)]);
        let aged = state.snapshot();
        assert!(aged.scored_for(worker.as_ref()).is_none());
        assert!(aged.scored_with_baseline_for(worker.as_ref()).is_none());
        assert!(aged
            .scored_row_and_window(None, worker.as_ref())
            .0
            .is_none());

        state.publish(vec![(Arc::clone(&worker), Empty)]);
        let withdrawn = state.snapshot();
        assert!(withdrawn
            .scored_with_baseline_for(worker.as_ref())
            .is_none());
        assert!(withdrawn
            .scored_row_and_window(None, worker.as_ref())
            .0
            .is_none());
        assert_eq!(withdrawn.local_baseline(slot0), None);
        assert_eq!(
            withdrawn.local_baseline(NonZeroU32::new(9_999).unwrap()),
            None
        );

        adjust_load(&worker, 4);
        let t1 = tick();
        let mut load1 = one_rank_load(0, 0.25, 10.0);
        load1.sampled_at = Some(t1);
        state.publish(vec![(
            Arc::clone(&worker),
            LoadOutcome::report(Arc::new(load1)),
        )]);
        let reused = state.snapshot();
        let slot1 = reused
            .scored_with_baseline_for(worker.as_ref())
            .and_then(|s| s.baseline_slot)
            .expect("reused slot");
        assert_eq!(slot1, slot0);
        assert_eq!(
            live.local_baseline(slot0),
            Some(LocalBaseline {
                local_at_sample: 3,
                sampled_at: t0,
            })
        );
        assert_eq!(
            reused.local_baseline(slot1),
            Some(LocalBaseline {
                local_at_sample: 7,
                sampled_at: t1,
            })
        );

        adjust_load(&worker, 2);
        let t2 = tick();
        let mut load2 = one_rank_load(0, 0.3, 10.0);
        load2.sampled_at = Some(t2);
        state.publish(vec![(
            Arc::clone(&worker),
            LoadOutcome::report(Arc::new(load2)),
        )]);
        let updated = state.snapshot();
        let slot2 = updated
            .scored_with_baseline_for(worker.as_ref())
            .and_then(|s| s.baseline_slot)
            .expect("in-place slot");
        assert_eq!(slot2, slot1);
        assert_eq!(
            reused.local_baseline(slot1),
            Some(LocalBaseline {
                local_at_sample: 7,
                sampled_at: t1,
            })
        );
        assert_eq!(
            updated.local_baseline(slot2),
            Some(LocalBaseline {
                local_at_sample: 9,
                sampled_at: t2,
            })
        );

        state.clear();
        assert!(state.snapshot().local_baseline_pages().is_empty());
        assert_eq!(state.snapshot().local_baseline(slot1), None);
        assert_eq!(
            reused.local_baseline(slot1),
            Some(LocalBaseline {
                local_at_sample: 7,
                sampled_at: t1,
            })
        );

        let mut page_outcomes = Vec::with_capacity(LOCAL_BASELINE_PAGE + 2);
        let mut page_workers = Vec::with_capacity(LOCAL_BASELINE_PAGE + 2);
        for i in 0..=LOCAL_BASELINE_PAGE {
            let w = ready_worker(&format!("http://page-{i}:8080"), "m");
            w.enable_load_timeline();
            adjust_load(&w, (i % 7) as isize);
            registry.register(Arc::clone(&w)).unwrap();
            let mut rep = one_rank_load(0, 0.1, 1.0);
            rep.sampled_at = Some(Instant::now());
            page_outcomes.push((Arc::clone(&w), LoadOutcome::report(Arc::new(rep))));
            page_workers.push(w);
        }
        state.publish(page_outcomes);
        let paged = state.snapshot();
        assert_eq!(paged.local_baseline_pages().len(), 2);
        let last_worker = page_workers.last().unwrap();
        let last_slot = paged
            .scored_with_baseline_for(last_worker.as_ref())
            .and_then(|s| s.baseline_slot)
            .expect("second page slot");
        assert_eq!(last_slot.get() as usize, LOCAL_BASELINE_PAGE + 1);
        assert_eq!(
            paged.local_baseline(last_slot).map(|b| b.local_at_sample),
            Some((LOCAL_BASELINE_PAGE % 7) as u32)
        );
        assert_eq!(
            paged.local_baseline_pages()[1][0],
            (LOCAL_BASELINE_PAGE % 7) as u32
        );

        let from_src = LoadSnapshot::from_loads_with_sources_for_test(
            vec![(
                last_worker.url().to_string(),
                (*dp_report(Some(Instant::now()), &[(0, 1, None)])).clone(),
            )],
            |_| Some(Arc::clone(last_worker)),
        );
        let src_slot = from_src
            .scored_with_baseline_for(last_worker.as_ref())
            .and_then(|s| s.baseline_slot)
            .expect("from_loads_with_sources baseline slot");
        assert_eq!(
            from_src.local_baseline(src_slot).map(|b| b.local_at_sample),
            Some((LOCAL_BASELINE_PAGE % 7) as u32)
        );

        let mut feed_rx = None;
        let feed = TestFeed::attached_to(|rx| feed_rx = rx);
        let mut feed_loads = HashMap::new();
        feed_loads.insert(
            last_worker.url().to_string(),
            (*dp_report(Some(Instant::now()), &[(0, 1, None)])).clone(),
        );
        feed.publish_with_workers(&[Arc::clone(last_worker)], &feed_loads);
        let feed_snap = feed_rx.unwrap().borrow().clone();
        let feed_slot = feed_snap
            .scored_with_baseline_for(last_worker.as_ref())
            .and_then(|s| s.baseline_slot)
            .expect("TestFeed baseline slot");
        assert_eq!(
            feed_snap
                .local_baseline(feed_slot)
                .map(|b| b.local_at_sample),
            Some((LOCAL_BASELINE_PAGE % 7) as u32)
        );
    }

    #[test]
    fn local_baselines_subpages_share_untouched_siblings_and_reuse_freed_slots() {
        let mut baselines = LocalBaselines::default();
        let t0 = tick();
        let mut slots = Vec::with_capacity(LOCAL_BASELINE_PAGE + 1);
        for i in 0..=LOCAL_BASELINE_PAGE {
            let slot = baselines
                .update(
                    None,
                    LocalBaseline {
                        local_at_sample: i as u32,
                        sampled_at: t0,
                    },
                )
                .expect("slot allocated");
            slots.push(slot);
        }
        let s_sub0 = slots[0];
        let s_sub1 = slots[SAMPLED_SUBPAGE];
        let s_page1 = slots[LOCAL_BASELINE_PAGE];

        let snap0 = baselines.clone();
        let t1 = tick();
        let updated = LocalBaseline {
            local_at_sample: 99,
            sampled_at: t1,
        };
        assert_eq!(baselines.update(Some(s_sub0), updated), Some(s_sub0));
        assert_eq!(baselines.get(s_sub0), Some(updated));
        assert_eq!(
            snap0.get(s_sub0),
            Some(LocalBaseline {
                local_at_sample: 0,
                sampled_at: t0,
            })
        );
        assert_eq!(baselines.get(s_sub1), snap0.get(s_sub1));
        assert_eq!(baselines.get(s_page1), snap0.get(s_page1));
        assert!(
            Arc::ptr_eq(
                snap0.sampled_pages[0][1].as_ref().expect("sibling subpage"),
                baselines.sampled_pages[0][1]
                    .as_ref()
                    .expect("sibling subpage"),
            ),
            "updating subpage 0 must keep sibling subpage 1 shared"
        );
        assert!(
            !Arc::ptr_eq(
                snap0.sampled_pages[0][0].as_ref().expect("touched subpage"),
                baselines.sampled_pages[0][0]
                    .as_ref()
                    .expect("touched subpage"),
            ),
            "updating subpage 0 must copy-on-write its own subpage"
        );
        assert!(Arc::ptr_eq(
            &snap0.local_pages[1],
            &baselines.local_pages[1]
        ));
        assert!(Arc::ptr_eq(
            &snap0.sampled_pages[1],
            &baselines.sampled_pages[1]
        ));

        let snap1 = baselines.clone();
        assert_eq!(baselines.update(Some(s_sub0), updated), Some(s_sub0));
        assert!(Arc::ptr_eq(&snap1.local_pages, &baselines.local_pages));
        assert!(Arc::ptr_eq(&snap1.sampled_pages, &baselines.sampled_pages));

        baselines.free_slot(s_sub1);
        baselines.free_slot(s_sub0);
        assert_eq!(baselines.get(s_sub0), None);
        assert_eq!(baselines.get(s_sub1), None);
        assert_eq!(snap1.get(s_sub0), Some(updated));
        let t2 = tick();
        let reused_first = baselines
            .update(
                None,
                LocalBaseline {
                    local_at_sample: 7,
                    sampled_at: t2,
                },
            )
            .expect("first LIFO reuse");
        let reused_second = baselines
            .update(
                None,
                LocalBaseline {
                    local_at_sample: 8,
                    sampled_at: t2,
                },
            )
            .expect("second LIFO reuse");
        assert_eq!(reused_first, s_sub0);
        assert_eq!(reused_second, s_sub1);
        assert_eq!(
            baselines.get(s_sub0),
            Some(LocalBaseline {
                local_at_sample: 7,
                sampled_at: t2,
            })
        );
        assert_eq!(
            baselines.get(s_sub1),
            Some(LocalBaseline {
                local_at_sample: 8,
                sampled_at: t2,
            })
        );
    }

    #[test]
    fn busy_rank_predating_retained_history_yields_none_baseline() {
        let (registry, state) = setup();
        let worker = ready_worker("http://w-evict:8080", "m");
        registry.register(Arc::clone(&worker)).unwrap();
        let before_enable = Instant::now();
        let _ = tick();
        worker.enable_load_timeline();
        let _ = tick();
        assert_eq!(
            publish_scored_baseline(
                &state,
                &worker,
                dp_report(Some(before_enable), &[(0, 5, Some(before_enable))])
            ),
            None
        );

        adjust_load(&worker, 2);
        let t_old = tick();
        let deadline = Instant::now() + std::time::Duration::from_secs(2);
        while worker.load_at_window(t_old, t_old).is_some() && Instant::now() < deadline {
            worker.increment_load();
            worker.decrement_load();
        }
        assert_eq!(worker.load_at_window(t_old, t_old), None);
        let t_new = tick();

        assert_eq!(
            publish_scored_baseline(
                &state,
                &worker,
                dp_report(Some(t_old), &[(0, 5, Some(t_old)), (1, 5, Some(t_new))])
            ),
            None,
            "any busy rank predating retained history must yield None"
        );
        state.clear();
        assert_eq!(
            publish_scored_baseline(
                &state,
                &worker,
                dp_report(Some(t_old), &[(1, 5, Some(t_new)), (0, 5, Some(t_old))])
            ),
            None
        );
        state.clear();
        let expected_retained = Some(LocalBaseline {
            local_at_sample: 2,
            sampled_at: t_new,
        });
        assert_eq!(
            publish_scored_baseline(
                &state,
                &worker,
                dp_report(Some(t_old), &[(0, 0, Some(t_old)), (1, 5, Some(t_new))])
            ),
            expected_retained,
            "an evicted idle rank must not hide a retained busy rank's baseline"
        );
        state.clear();
        assert_eq!(
            publish_scored_baseline(
                &state,
                &worker,
                dp_report(Some(t_old), &[(1, 5, Some(t_new)), (0, 0, Some(t_old))])
            ),
            expected_retained
        );
    }

    #[test]
    fn alternating_idle_dp_updates_advance_local_baseline() {
        let (_registry, state, worker) = setup_timeline_worker("http://w-idle-alt:8080");
        adjust_load(&worker, 2);
        let t0 = tick();
        let _ = tick();
        assert_eq!(
            publish_scored_baseline(
                &state,
                &worker,
                dp_report(Some(t0), &[(0, 0, Some(t0)), (1, 0, Some(t0))])
            ),
            Some(LocalBaseline {
                local_at_sample: 2,
                sampled_at: t0,
            })
        );

        adjust_load(&worker, 3);
        let t1 = tick();
        let _ = tick();
        assert_eq!(
            publish_scored_baseline(
                &state,
                &worker,
                dp_report(Some(t1), &[(0, 0, Some(t0)), (1, 0, Some(t1))])
            ),
            Some(LocalBaseline {
                local_at_sample: 5,
                sampled_at: t1,
            }),
            "unchanged idle sibling must not pin baseline when report instant advances"
        );

        adjust_load(&worker, 4);
        let t2 = tick();
        let _ = tick();
        assert_eq!(
            publish_scored_baseline(
                &state,
                &worker,
                dp_report(Some(t2), &[(0, 0, Some(t2)), (1, 0, Some(t1))])
            ),
            Some(LocalBaseline {
                local_at_sample: 9,
                sampled_at: t2,
            }),
            "alternating idle updates must track each advancing report instant"
        );

        let (reg2, state2) = setup();
        let w2 = ready_worker("http://w-idle-none:8080", "m");
        reg2.register(Arc::clone(&w2)).unwrap();
        let before_enable = Instant::now();
        let _ = tick();
        assert_eq!(
            publish_scored_baseline(
                &state2,
                &w2,
                dp_report(
                    Some(before_enable),
                    &[(0, 0, Some(before_enable)), (1, 0, Some(before_enable))],
                ),
            ),
            None
        );
        adjust_load(&w2, 4);
        let t_after = tick();
        assert_eq!(
            publish_scored_baseline(
                &state2,
                &w2,
                dp_report(
                    Some(t_after),
                    &[(0, 0, Some(before_enable)), (1, 0, Some(t_after))],
                ),
            ),
            Some(LocalBaseline {
                local_at_sample: 4,
                sampled_at: t_after,
            }),
            "idle sibling push after timeline enable must replace initial None baseline"
        );

        for (url, role) in [
            ("http://w-ph-flip-reg:8080", WorkerType::Regular),
            ("http://w-ph-flip-dec:8080", WorkerType::Decode),
        ] {
            let (reg3, state3) = setup();
            let w3: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(url)
                    .worker_type(role)
                    .model(ModelCard::new("m"))
                    .health_config(no_health_check())
                    .build(),
            );
            w3.set_status(WorkerStatus::Ready);
            w3.enable_load_timeline();
            reg3.register(Arc::clone(&w3)).unwrap();
            adjust_load(&w3, 2);
            let tp0 = tick();
            let _ = tick();
            assert_eq!(
                publish_scored_baseline(&state3, &w3, dp_report(Some(tp0), &[(0, 5, Some(tp0))])),
                Some(LocalBaseline {
                    local_at_sample: 2,
                    sampled_at: tp0,
                }),
                "{role:?}"
            );
            adjust_load(&w3, 5);
            let tp1 = tick();
            let became_placeholder = Arc::new(WorkerLoadResponse {
                sampled_at: Some(tp1),
                dp_rank_count: 1,
                loads: vec![SchedulerLoadSnapshot {
                    dp_rank: 0,
                    num_running_reqs: 5,
                    is_placeholder: true,
                    sampled_at: Some(tp0),
                    ..Default::default()
                }],
                ..Default::default()
            });
            assert_eq!(
                publish_scored_baseline(&state3, &w3, became_placeholder),
                Some(LocalBaseline {
                    local_at_sample: 7,
                    sampled_at: tp1,
                }),
                "{role:?}: busy rank turning into a placeholder at the same instant must refresh baseline"
            );
            let genuine_idle = Arc::new(WorkerLoadResponse {
                sampled_at: Some(tp1),
                dp_rank_count: 1,
                loads: vec![SchedulerLoadSnapshot {
                    dp_rank: 0,
                    num_running_reqs: 0,
                    is_placeholder: false,
                    sampled_at: Some(tp0),
                    ..Default::default()
                }],
                ..Default::default()
            });
            let expected_idle = if role == WorkerType::Decode {
                LocalBaseline {
                    local_at_sample: 2,
                    sampled_at: tp0,
                }
            } else {
                LocalBaseline {
                    local_at_sample: 7,
                    sampled_at: tp1,
                }
            };
            assert_eq!(
                publish_scored_baseline(&state3, &w3, genuine_idle),
                Some(expected_idle),
                "{role:?}: genuine idle single-rank report uses rank time only for decoders"
            );
        }
    }

    #[test]
    fn clear_frees_baseline_pages_after_eviction_of_last_worker() {
        let (registry, state) = setup();
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://d-evict-clear:8080")
                .worker_type(WorkerType::Decode)
                .model(ModelCard::new("m"))
                .health_config(no_health_check())
                .build(),
        );
        worker.set_status(WorkerStatus::Ready);
        worker.enable_load_timeline();
        adjust_load(&worker, 3);
        registry.register(Arc::clone(&worker)).unwrap();

        let t0 = tick();
        let mut rep = one_rank_load_reqs_only(0, 0.5, 10.0);
        rep.sampled_at = Some(t0);
        rep.loads[0].active_token_usage = Some(0.5);
        rep.loads[0].max_total_num_tokens = 128_000;
        state.publish(vec![(
            Arc::clone(&worker),
            LoadOutcome::report(Arc::new(rep)),
        )]);
        let slot = state
            .snapshot()
            .scored_with_baseline_for(worker.as_ref())
            .and_then(|s| s.baseline_slot)
            .expect("baseline slot");
        assert!(!state.snapshot().local_baseline_pages().is_empty());
        assert!(!state.snapshot().decode_pages().is_empty());

        worker.set_status(WorkerStatus::NotReady);
        state.enqueue_eviction(Arc::clone(&worker));
        state.apply_pending_evictions();
        let evicted = state.snapshot();
        assert!(evicted.is_empty());
        assert_eq!(evicted.local_baseline(slot), None);
        assert!(!evicted.local_baseline_pages().is_empty());

        state.clear();
        let cleared = state.snapshot();
        assert!(cleared.local_baseline_pages().is_empty());
        assert!(cleared.decode_pages().is_empty());

        let (reg_registry, reg_state) = setup();
        let regular = ready_worker("http://r-evict-clear:8080", "m");
        regular.enable_load_timeline();
        adjust_load(&regular, 2);
        reg_registry.register(Arc::clone(&regular)).unwrap();

        let tr = tick();
        let mut reg_rep = one_rank_load_reqs_only(0, 0.5, 10.0);
        reg_rep.sampled_at = Some(tr);
        reg_state.publish(vec![(
            Arc::clone(&regular),
            LoadOutcome::report(Arc::new(reg_rep)),
        )]);
        let reg_slot = reg_state
            .snapshot()
            .scored_with_baseline_for(regular.as_ref())
            .and_then(|s| s.baseline_slot)
            .expect("regular baseline slot");
        assert!(!reg_state.snapshot().local_baseline_pages().is_empty());
        assert!(reg_state.snapshot().decode_pages().is_empty());

        regular.set_status(WorkerStatus::NotReady);
        reg_state.enqueue_eviction(Arc::clone(&regular));
        reg_state.apply_pending_evictions();
        let reg_evicted = reg_state.snapshot();
        assert!(reg_evicted.is_empty());
        assert_eq!(reg_evicted.local_baseline(reg_slot), None);
        assert!(!reg_evicted.local_baseline_pages().is_empty());
        assert!(reg_evicted.decode_pages().is_empty());

        reg_state.clear();
        let reg_cleared = reg_state.snapshot();
        assert!(reg_cleared.local_baseline_pages().is_empty());
        assert!(reg_cleared.decode_pages().is_empty());
    }

    #[test]
    fn baseline_slots_are_freed_and_reused_across_eviction_recover_and_non_owning_failure() {
        let mk_worker = |registry: &Arc<WorkerRegistry>, url: &str, load_n: isize| {
            let worker = ready_worker(url, "m");
            worker.enable_load_timeline();
            adjust_load(&worker, load_n);
            let id = registry.register(Arc::clone(&worker)).unwrap();
            (id, worker)
        };
        let pub_slot = |state: &LoadState, worker: &Arc<dyn Worker>| {
            let at = tick();
            state.publish(vec![(
                Arc::clone(worker),
                LoadOutcome::report(dp_report(Some(at), &[(0, 1, Some(at))])),
            )]);
            state
                .snapshot()
                .scored_with_baseline_for(worker.as_ref())
                .and_then(|s| s.baseline_slot)
                .expect("baseline slot")
        };

        let (reg_ev, state_ev) = setup();
        let (_, w0) = mk_worker(&reg_ev, "http://ev-0:8080", 2);
        let (_, w1) = mk_worker(&reg_ev, "http://ev-1:8080", 5);
        let s0 = pub_slot(&state_ev, &w0);
        let s1 = pub_slot(&state_ev, &w1);
        let before_ev = state_ev.snapshot();
        w0.set_status(WorkerStatus::NotReady);
        w1.set_status(WorkerStatus::NotReady);
        state_ev.enqueue_eviction(Arc::clone(&w0));
        state_ev.enqueue_eviction(Arc::clone(&w1));
        state_ev.apply_pending_evictions();
        let after_ev = state_ev.snapshot();
        assert_eq!(after_ev.local_baseline(s0), None);
        assert_eq!(after_ev.local_baseline(s1), None);

        let (_, w2) = mk_worker(&reg_ev, "http://ev-2:8080", 7);
        let (_, w3) = mk_worker(&reg_ev, "http://ev-3:8080", 11);
        let (_, w4) = mk_worker(&reg_ev, "http://ev-4:8080", 13);
        let s2 = pub_slot(&state_ev, &w2);
        let s3 = pub_slot(&state_ev, &w3);
        let s4 = pub_slot(&state_ev, &w4);
        let mut ev_slots = [s2.get(), s3.get(), s4.get()];
        ev_slots.sort_unstable();
        assert_eq!(ev_slots, [1, 2, 3]);
        let live_ev = state_ev.snapshot();
        assert_eq!(
            live_ev.local_baseline(s2).map(|b| b.local_at_sample),
            Some(7)
        );
        assert_eq!(
            live_ev.local_baseline(s3).map(|b| b.local_at_sample),
            Some(11)
        );
        assert_eq!(
            live_ev.local_baseline(s4).map(|b| b.local_at_sample),
            Some(13)
        );
        assert_eq!(
            before_ev.local_baseline(s0).map(|b| b.local_at_sample),
            Some(2)
        );
        assert_eq!(
            before_ev.local_baseline(s1).map(|b| b.local_at_sample),
            Some(5)
        );

        let (reg_rc, state_rc) = setup();
        let (_, r0) = mk_worker(&reg_rc, "http://rc-0:8080", 3);
        let (_, r1) = mk_worker(&reg_rc, "http://rc-1:8080", 6);
        let rs0 = pub_slot(&state_rc, &r0);
        let rs1 = pub_slot(&state_rc, &r1);
        r0.set_status(WorkerStatus::NotReady);
        r1.set_status(WorkerStatus::NotReady);
        state_rc.recover(Vec::new());
        let after_rc = state_rc.snapshot();
        assert_eq!(after_rc.local_baseline(rs0), None);
        assert_eq!(after_rc.local_baseline(rs1), None);

        let (_, r2) = mk_worker(&reg_rc, "http://rc-2:8080", 9);
        let (_, r3) = mk_worker(&reg_rc, "http://rc-3:8080", 12);
        let (_, r4) = mk_worker(&reg_rc, "http://rc-4:8080", 15);
        let rs2 = pub_slot(&state_rc, &r2);
        let rs3 = pub_slot(&state_rc, &r3);
        let rs4 = pub_slot(&state_rc, &r4);
        let mut rc_slots = [rs2.get(), rs3.get(), rs4.get()];
        rc_slots.sort_unstable();
        assert_eq!(rc_slots, [1, 2, 3]);
        let live_rc = state_rc.snapshot();
        assert_eq!(
            live_rc.local_baseline(rs2).map(|b| b.local_at_sample),
            Some(9)
        );
        assert_eq!(
            live_rc.local_baseline(rs3).map(|b| b.local_at_sample),
            Some(12)
        );
        assert_eq!(
            live_rc.local_baseline(rs4).map(|b| b.local_at_sample),
            Some(15)
        );

        let (reg_fl, state_fl) = setup();
        let (old_id, old_w) = mk_worker(&reg_fl, "http://fl-0:8080", 4);
        let old_slot = pub_slot(&state_fl, &old_w);
        let new_w = ready_worker(old_w.url(), "m");
        assert!(reg_fl.replace(&old_id, Arc::clone(&new_w)));
        new_w.enable_load_timeline();
        adjust_load(&new_w, 5);
        state_fl.publish(vec![(Arc::clone(&new_w), Failed)]);
        assert_eq!(state_fl.snapshot().local_baseline(old_slot), None);
        let new_slot = pub_slot(&state_fl, &new_w);
        assert_eq!(new_slot, old_slot);
        assert_eq!(
            state_fl
                .snapshot()
                .local_baseline(new_slot)
                .map(|b| b.local_at_sample),
            Some(9)
        );
    }

    #[test]
    fn wrapper_exposing_runtime_state_with_default_timeline_hooks_keeps_baselines() {
        let (registry, state) = setup();
        let inner = ready_worker("http://wrap-poll:8080", "m");
        let wrapped = counting_url_reads(inner, Arc::new(AtomicUsize::new(0)));
        registry.register(Arc::clone(&wrapped)).unwrap();

        let t0 = tick();
        state.publish(vec![(
            Arc::clone(&wrapped),
            LoadOutcome::report(dp_report(Some(t0), &[(0, 1, Some(t0))])),
        )]);
        adjust_load(&wrapped, 4);
        let t1 = tick();
        let _ = tick();
        adjust_load(&wrapped, 3);
        assert_eq!(
            publish_scored_baseline(&state, &wrapped, dp_report(Some(t1), &[(0, 1, Some(t1))])),
            Some(LocalBaseline {
                local_at_sample: 4,
                sampled_at: t1,
            }),
            "poll path must enable the exposed runtime timeline through default Worker hooks"
        );

        let feed_inner = ready_worker("http://wrap-feed:8080", "m");
        let feed_wrapped = counting_url_reads(feed_inner, Arc::new(AtomicUsize::new(0)));
        let mut rx = None;
        let feed = TestFeed::attached_to(|r| rx = r);
        let rx = rx.expect("receiver");
        feed.publish_with_workers(&[Arc::clone(&feed_wrapped)], &HashMap::new());
        adjust_load(&feed_wrapped, 2);
        let tf = tick();
        let _ = tick();
        adjust_load(&feed_wrapped, 3);
        let loads = HashMap::from([(
            feed_wrapped.url().to_string(),
            Arc::unwrap_or_clone(dp_report(Some(tf), &[(0, 1, Some(tf))])),
        )]);
        feed.publish_with_workers(&[Arc::clone(&feed_wrapped)], &loads);
        let snap = rx.borrow().clone();
        let slot = snap
            .scored_with_baseline_for(feed_wrapped.as_ref())
            .and_then(|s| s.baseline_slot)
            .expect("TestFeed::publish_with_workers must populate a baseline slot");
        assert_eq!(
            snap.local_baseline(slot),
            Some(LocalBaseline {
                local_at_sample: 2,
                sampled_at: tf,
            })
        );
        assert_eq!(feed_wrapped.load_at_window(tf, tf), Some(2));
    }

    #[test]
    fn idle_single_rank_decoder_preserves_baseline_across_timeline_rollover_when_poll_time_advances(
    ) {
        let (registry, state) = setup();
        let make_decode = |url: &str| -> Arc<dyn Worker> {
            let w: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(url)
                    .worker_type(WorkerType::Decode)
                    .model(ModelCard::new("rollover-idle"))
                    .health_config(no_health_check())
                    .build(),
            );
            w.set_status(WorkerStatus::Ready);
            w.enable_load_timeline();
            registry.register(Arc::clone(&w)).unwrap();
            w
        };
        let idle_decoder = make_decode("grpc://idle-rollover:50051");
        let unclean_peer = make_decode("grpc://peer-rollover:50051");

        let t0 = tick();
        let _ = tick();
        let t_env_1 = tick();
        let idle_report = |env_at: Instant| {
            Arc::new(WorkerLoadResponse {
                dp_rank_count: 1,
                dp_rank_count_unverified: false,
                sampled_at: Some(env_at),
                loads: vec![SchedulerLoadSnapshot {
                    dp_rank: 0,
                    num_running_reqs: 0,
                    max_total_num_tokens: 1_000_000,
                    token_usage: 0.0,
                    active_token_usage: Some(0.0),
                    sampled_at: Some(t0),
                    ..Default::default()
                }],
                ..Default::default()
            })
        };
        assert_eq!(
            publish_scored_baseline(&state, &idle_decoder, idle_report(t_env_1)),
            Some(LocalBaseline {
                local_at_sample: 0,
                sampled_at: t0,
            })
        );

        let deadline = Instant::now() + std::time::Duration::from_secs(2);
        while idle_decoder.load_at_window(t0, t0).is_some() && Instant::now() < deadline {
            idle_decoder.increment_load();
            idle_decoder.decrement_load();
        }
        assert_eq!(idle_decoder.load_at_window(t0, t0), None);
        adjust_load(&idle_decoder, 4);
        adjust_load(&unclean_peer, 2);
        let t_env_2 = tick();
        let _ = tick();
        let peer_report = Arc::new(WorkerLoadResponse {
            dp_rank_count: 1,
            dp_rank_count_unverified: false,
            sampled_at: Some(t_env_2),
            loads: vec![SchedulerLoadSnapshot {
                dp_rank: 0,
                num_running_reqs: 1,
                max_total_num_tokens: 1_000_000,
                token_usage: 0.30,
                active_token_usage: Some(0.30),
                sampled_at: Some(t_env_2),
                ..Default::default()
            }],
            ..Default::default()
        });
        state.publish(vec![
            (
                Arc::clone(&idle_decoder),
                LoadOutcome::report(idle_report(t_env_2)),
            ),
            (Arc::clone(&unclean_peer), LoadOutcome::report(peer_report)),
        ]);
        let snap = state.snapshot();
        let slot = snap
            .scored_with_baseline_for(idle_decoder.as_ref())
            .and_then(|s| s.baseline_slot);
        assert_eq!(
            slot.and_then(|s| snap.local_baseline(s)),
            Some(LocalBaseline {
                local_at_sample: 0,
                sampled_at: t0,
            }),
            "idle single-rank decoder must keep saved baseline across timeline rollover when only poll time advances"
        );
        assert_eq!(
            snap.decode_active_kv_mean("rollover-idle"),
            150_000,
            "retained idle baseline must not substitute current load and dilute unclean peer fallback mean"
        );
    }

    #[test]
    fn from_loads_with_sources_preserves_none_for_unretained_timestamped_samples() {
        let make_decode = |url: &str| -> Arc<dyn Worker> {
            let w: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(url)
                    .worker_type(WorkerType::Decode)
                    .model(ModelCard::new("fixture-stale"))
                    .health_config(no_health_check())
                    .build(),
            );
            w.set_status(WorkerStatus::Ready);
            w
        };
        let report_at = |running: i32, active: f64, at: Instant| WorkerLoadResponse {
            dp_rank_count: 1,
            dp_rank_count_unverified: false,
            sampled_at: Some(at),
            loads: vec![SchedulerLoadSnapshot {
                dp_rank: 0,
                num_running_reqs: running,
                max_total_num_tokens: 1_000_000,
                token_usage: active,
                active_token_usage: Some(active),
                ..Default::default()
            }],
            ..Default::default()
        };

        let clean_peer = make_decode("grpc://fixture-clean:50051");
        let stale_transfer = make_decode("grpc://fixture-stale:50051");
        let disabled_stamped = make_decode("grpc://fixture-disabled:50051");
        adjust_load(&clean_peer, 4);
        adjust_load(&stale_transfer, 1);
        adjust_load(&disabled_stamped, 1);
        let predated = Instant::now() - std::time::Duration::from_secs(60);
        clean_peer.enable_load_timeline();
        stale_transfer.enable_load_timeline();
        let fresh = tick();

        let workers = [
            Arc::clone(&clean_peer),
            Arc::clone(&stale_transfer),
            Arc::clone(&disabled_stamped),
        ];
        let snap = LoadSnapshot::from_loads_with_sources_for_test(
            vec![
                (clean_peer.url().to_owned(), report_at(4, 0.60, fresh)),
                (
                    stale_transfer.url().to_owned(),
                    report_at(1, 0.60, predated),
                ),
                (disabled_stamped.url().to_owned(), report_at(1, 0.60, fresh)),
            ],
            |url| workers.iter().find(|w| w.url() == url).cloned(),
        );
        assert_eq!(
            snap.decode_active_kv_mean("fixture-stale"),
            150_000,
            "unretained timestamped samples must not enter the clean decode mean"
        );
        assert_eq!(
            snap.report_for_worker(&clean_peer).map(|(_, _, l)| l),
            Some(Some(4))
        );
        assert_eq!(
            snap.report_for_worker(&stale_transfer).map(|(_, _, l)| l),
            Some(None)
        );
        assert!(snap
            .scored_with_baseline_for(stale_transfer.as_ref())
            .and_then(|s| s.baseline_slot)
            .is_none());
        assert_eq!(
            snap.report_for_worker(&disabled_stamped).map(|(_, _, l)| l),
            Some(None)
        );
        assert!(snap
            .scored_with_baseline_for(disabled_stamped.as_ref())
            .and_then(|s| s.baseline_slot)
            .is_none());
    }

    #[test]
    fn from_loads_with_sources_exposes_fallback_baseline_for_unstamped_timeline_off_fixtures() {
        let make_decode = |url: &str| -> Arc<dyn Worker> {
            let w: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(url)
                    .worker_type(WorkerType::Decode)
                    .model(ModelCard::new("fixture-unstamped"))
                    .health_config(no_health_check())
                    .build(),
            );
            w.set_status(WorkerStatus::Ready);
            w
        };
        let unstamped = |running: i32, active: f64| WorkerLoadResponse {
            dp_rank_count: 1,
            dp_rank_count_unverified: false,
            loads: vec![SchedulerLoadSnapshot {
                dp_rank: 0,
                num_running_reqs: running,
                max_total_num_tokens: 1_000_000,
                token_usage: active,
                active_token_usage: Some(active),
                ..Default::default()
            }],
            ..Default::default()
        };

        let clean_worker = make_decode("grpc://fixture-synth-clean:50051");
        let unclean_peer = make_decode("grpc://fixture-synth-unclean:50051");
        adjust_load(&clean_worker, 3);
        adjust_load(&unclean_peer, 5);
        let workers = [Arc::clone(&clean_worker), Arc::clone(&unclean_peer)];
        let snap = LoadSnapshot::from_loads_with_sources_for_test(
            vec![
                (clean_worker.url().to_owned(), unstamped(4, 0.60)),
                (unclean_peer.url().to_owned(), unstamped(0, 0.0)),
            ],
            |url| workers.iter().find(|w| w.url() == url).cloned(),
        );
        assert_eq!(
            snap.report_for_worker(&clean_worker).map(|(_, _, l)| l),
            Some(Some(3)),
            "unstamped timeline-off fixture must expose its fallback baseline in report_for_worker"
        );
        let slot = snap
            .scored_with_baseline_for(clean_worker.as_ref())
            .and_then(|s| s.baseline_slot)
            .expect("unstamped timeline-off fixture must allocate a baseline slot");
        assert_eq!(
            snap.local_baseline(slot).map(|b| b.local_at_sample),
            Some(3)
        );
        assert_eq!(
            snap.decode_active_kv_mean("fixture-unstamped"),
            150_000,
            "decode slot and baseline column must agree on the synthetic fallback baseline"
        );
    }

    /// The scored row's own window and the kept one, which the worker's key gives as the URL does.
    fn row_and_kept(
        snapshot: &LoadSnapshot,
        worker: &Arc<dyn Worker>,
    ) -> (Option<u32>, Option<u32>) {
        let (row, window) = snapshot.scored_row_and_window(None, worker.as_ref());
        let entry = snapshot.entries.get(worker.url());
        let key = entry.map_or_else(
            || key_for_worker(worker.as_ref()),
            |entry| entry.key.clone(),
        );
        URL_LOOKUPS.set(0);
        let (by_key, kept) = snapshot.scored_row_and_window(Some(&key), worker.as_ref());
        let lookups = usize::from(key.slot().is_none());
        assert_eq!(URL_LOOKUPS.get(), lookups, "a slot needs no lookup by URL");
        assert_eq!(by_key.map(ptr::from_ref), row.map(ptr::from_ref));
        assert_eq!(kept, window);
        let scored = snapshot.scored_row_for(worker.as_ref());
        assert_eq!(row.map(ptr::from_ref), scored.map(ptr::from_ref));
        (
            row.map(|row| row.summary.max_running),
            window.map(NonZeroU32::get),
        )
    }

    #[test]
    fn a_kept_window_stands_beside_its_row_and_outlives_it() {
        for slotted in [true, false] {
            let (registry, state) = setup();
            let worker = ready_worker("http://w-win:8080", "m");
            registry.register(Arc::clone(&worker)).unwrap();
            let read = || row_and_kept(&state.snapshot(), &worker);
            let report = |windows: &[(i32, bool)]| {
                let outcome = windowed_outcome(2, windows, tick());
                state.publish(vec![(Arc::clone(&worker), outcome)]);
            };
            // An entry without a slot has no scored row.
            let row = |window: u32| slotted.then_some(window);
            assert_eq!(read(), (None, None));
            start_idle(&state, &worker);
            if !slotted {
                state.rebuild(|snapshot, changed| {
                    let entry = snapshot.entries.get_mut(worker.url()).expect("started");
                    entry.key = LoadKey::without_slot(worker.url());
                    changed.record(Arc::from(worker.url()));
                });
            }
            assert_eq!(read(), (None, None), "a start states no window");

            report(&[(3, false), (3, false)]);
            assert_eq!(read(), (row(6), Some(6)), "slotted: {slotted}");
            let replacement = ready_worker(worker.url(), "m");
            let replaced = || row_and_kept(&state.snapshot(), &replacement);
            assert_eq!(replaced(), (None, None));
            report(&[(3, false)]);
            assert_eq!(read(), (row(0), Some(6)), "a partial report keeps it");
            assert_eq!(replaced(), (None, None));
            report(&[(4, false), (4, false)]);
            assert_eq!(read(), (row(8), Some(8)), "a whole report takes its place");
            report(&[(0, false), (0, false)]);
            assert_eq!(read(), (row(0), None), "a whole report of none ends it");

            report(&[(3, false), (3, false)]);
            state.publish(vec![(Arc::clone(&worker), Failed)]);
            assert_eq!(read(), (None, Some(6)), "an idle worker's failed poll");
            assert_eq!(replaced(), (None, None));
            report(&[(3, false), (3, false)]);
            state.recover(Vec::new());
            assert_eq!(read(), (None, Some(6)), "a report set aside at a restart");

            state.publish(vec![(Arc::clone(&worker), Empty)]);
            assert_eq!(read(), (None, None), "a withdrawal");
            assert!(state.snapshot().scored_rows.is_empty());
        }
    }

    #[test]
    fn a_lookup_by_url_takes_the_kept_window_from_the_entry_it_found() {
        let (registry, state) = setup();
        let worker = ready_worker("http://w-win-url:8080", "m");
        registry.register(Arc::clone(&worker)).unwrap();
        for windows in [&[(3, false), (3, false)][..], &[(3, false)]] {
            let outcome = windowed_outcome(2, windows, tick());
            state.publish(vec![(Arc::clone(&worker), outcome)]);
        }
        let mut snapshot = LoadSnapshot::clone(&state.snapshot());
        let key = key_for_worker(worker.as_ref());
        let window = |snapshot: &LoadSnapshot, key| {
            let (_, window) = snapshot.scored_row_and_window(key, worker.as_ref());
            window.map(NonZeroU32::get)
        };
        assert_eq!(window(&snapshot, Some(&key)), Some(6));
        // With nothing left by slot, a second lookup there comes back without a window.
        snapshot.scored_rows.clear(key.slot());
        assert_eq!(window(&snapshot, Some(&key)), None);
        URL_LOOKUPS.set(0);
        assert_eq!(window(&snapshot, None), Some(6));
        assert_eq!(URL_LOOKUPS.get(), 1);
    }

    #[test]
    fn publication_at_tracks_registration_and_withdrawals_without_reading_url() {
        use std::sync::atomic::{AtomicU8, Ordering::SeqCst};

        use crate::test_support::{panicking_reads, PANIC_URL};

        let url = "http://pub-at-w0:8080";
        let (registry, state) = setup();
        let mask = Arc::new(AtomicU8::new(0));
        let first = panicking_reads(ready_worker(url, "m"), Arc::clone(&mask));
        let id = registry.register(Arc::clone(&first)).expect("registered");

        start_idle(&state, &first);
        let snap_start = state.snapshot();
        state.publish(vec![(Arc::clone(&first), load(7))]);
        let snap_report = state.snapshot();
        state.publish(vec![(Arc::clone(&first), Failed)]);
        let snap_failed = state.snapshot();
        state.publish(vec![(Arc::clone(&first), Empty)]);
        let snap_withdrawn = state.snapshot();

        mask.store(PANIC_URL, SeqCst);
        let p_start = snap_start
            .publication_at(url, first.as_ref())
            .expect("starting publication");
        let p_report = snap_report
            .publication_at(url, first.as_ref())
            .expect("report publication");
        let p_failed = snap_failed
            .publication_at(url, first.as_ref())
            .expect("retained publication");
        let p_withdrawn = snap_withdrawn
            .publication_at(url, first.as_ref())
            .expect("withdrawal publication");
        assert!(p_start < p_report);
        assert_eq!(p_failed, p_report);
        assert!(p_report < p_withdrawn);
        assert_eq!(
            snap_report.publication_at("http://other:8080", first.as_ref()),
            None
        );

        mask.store(0, SeqCst);
        let next = ready_worker(url, "m");
        assert!(registry.replace(&id, Arc::clone(&next)));
        state.enqueue_eviction(Arc::clone(&first));
        state.publish(vec![(Arc::clone(&next), load(2))]);
        let snap_next = state.snapshot();

        mask.store(PANIC_URL, SeqCst);
        assert_eq!(snap_next.publication_at(url, first.as_ref()), None);
        let p_next = snap_next
            .publication_at(url, next.as_ref())
            .expect("successor publication");
        assert!(p_withdrawn < p_next);
    }

    #[test]
    fn load_cursor_is_after_orders_same_nonzero_stream_only() {
        let a1 = LoadCursor {
            stream: 1,
            sequence: 1,
        };
        let a2 = LoadCursor {
            stream: 1,
            sequence: 2,
        };
        let b3 = LoadCursor {
            stream: 2,
            sequence: 3,
        };
        let zero1 = LoadCursor {
            stream: 0,
            sequence: 1,
        };
        let zero2 = LoadCursor {
            stream: 0,
            sequence: 2,
        };
        assert!(a2.is_after(a1));
        assert!(!a1.is_after(a2));
        assert!(!a1.is_after(a1));
        assert!(!b3.is_after(a2));
        assert!(!zero2.is_after(zero1));
    }

    #[test]
    fn retained_state_uses_receipt_freshness_when_burst_anchor_exceeds_kept_life() {
        let now = Instant::now();
        let old_anchor = now
            .checked_sub(KEPT_REPORT_LIFE + std::time::Duration::from_secs(5))
            .expect("monotonic clock past KEPT_REPORT_LIFE + 5s");
        let load = Arc::new(WorkerLoadResponse {
            dp_rank_count: 1,
            sampled_at: Some(old_anchor),
            loads: vec![SchedulerLoadSnapshot {
                dp_rank: 0,
                num_running_reqs: 2,
                sampled_at: Some(old_anchor),
                ..Default::default()
            }],
            ..Default::default()
        });
        let LoadOutcome::Report(buffered, _) = LoadOutcome::report(Arc::clone(&load))
            .with_push_report(1, Some(Arc::from([Some(now)])), Some(now))
        else {
            panic!("expected report outcome");
        };
        assert_eq!(
            buffered.retained_state(Some(now)),
            Some(SampleState::KeptForScoring),
            "freshly received busy burst report must stay KeptForScoring despite old burst anchor"
        );
        let LoadOutcome::Report(genuinely_old, _) = LoadOutcome::report(load) else {
            panic!("expected report outcome");
        };
        assert_eq!(
            genuinely_old.retained_state(Some(now)),
            Some(SampleState::AdmissionOnly),
            "genuinely stale report without newer receipt freshness must still demote"
        );
    }

    #[test]
    fn excluded_rank_freshness_does_not_retain_stale_busy_rank_past_kept_life() {
        let now = Instant::now();
        let stale = now
            .checked_sub(KEPT_REPORT_LIFE + std::time::Duration::from_secs(5))
            .expect("monotonic clock past KEPT_REPORT_LIFE + 5s");
        let load = Arc::new(WorkerLoadResponse {
            dp_rank_count: 2,
            sampled_at: Some(stale),
            loads: vec![
                SchedulerLoadSnapshot {
                    dp_rank: 0,
                    num_running_reqs: 1,
                    sampled_at: Some(now - std::time::Duration::from_secs(5)),
                    verdict_excluded: true,
                    ..Default::default()
                },
                SchedulerLoadSnapshot {
                    dp_rank: 1,
                    num_running_reqs: 2,
                    sampled_at: Some(stale),
                    verdict_excluded: false,
                    ..Default::default()
                },
            ],
            ..Default::default()
        });
        let LoadOutcome::Report(reading, _) = LoadOutcome::report(load).with_push_report(
            1,
            Some(Arc::from([Some(now), None])),
            Some(now),
        ) else {
            panic!("expected report outcome");
        };
        assert_eq!(
            reading.retained_state(Some(now)),
            Some(SampleState::AdmissionOnly),
            "excluded rank must not keep stale contributing work eligible for scoring"
        );
    }

    #[test]
    fn buffered_push_decode_active_kv_mean_treats_changed_local_load_window_as_unknown() {
        use crate::model_card::ModelCard;

        let (registry, state) = setup();
        let make_decode = |url: &str, model: &str| -> Arc<dyn Worker> {
            let w: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(url)
                    .models(vec![ModelCard::new(model)])
                    .worker_type(WorkerType::Decode)
                    .health_config(no_health_check())
                    .build(),
            );
            w.set_status(WorkerStatus::Ready);
            w.enable_load_timeline();
            registry.register(Arc::clone(&w)).expect("registered");
            w
        };
        let report_at = |running: i32, active: f64, at: Instant| {
            Arc::new(WorkerLoadResponse {
                dp_rank_count: 1,
                dp_rank_count_unverified: false,
                sampled_at: Some(at),
                loads: vec![SchedulerLoadSnapshot {
                    dp_rank: 0,
                    num_running_reqs: running,
                    max_total_num_tokens: 1_000_000,
                    token_usage: 0.9,
                    active_token_usage: Some(active),
                    sampled_at: Some(at),
                    ..Default::default()
                }],
                ..Default::default()
            })
        };

        let d0 = make_decode("grpc://buf-d0:50051", "long-model");
        let d1 = make_decode("grpc://buf-d1:50051", "long-model");
        d0.increment_load();
        for _ in 0..4 {
            d1.increment_load();
        }
        let t_anchor = tick();
        let _ = tick();
        // Local load grows 1 -> 4 during the stall before the buffered report arrives.
        for _ in 0..3 {
            d0.increment_load();
        }
        let t_fresh = tick();

        state.publish(vec![
            (
                Arc::clone(&d0),
                LoadOutcome::report(report_at(1, 0.60, t_anchor)).with_push_report(
                    1,
                    Some(Arc::from([Some(t_fresh)])),
                    Some(t_fresh),
                ),
            ),
            (
                Arc::clone(&d1),
                LoadOutcome::report(report_at(4, 0.60, t_anchor)).with_push_report(
                    2,
                    Some(Arc::from([Some(t_fresh)])),
                    Some(t_fresh),
                ),
            ),
        ]);
        let snap = state.snapshot();
        assert_eq!(
            snap.decode_active_kv_mean("long-model"),
            150_000,
            "buffered decoder whose local load grew 1 -> 4 before rank_fresh_at must not enter the clean pool"
        );
        let d0_slot = snap
            .decode_report(d0.as_ref())
            .and_then(|(_, _, slot)| slot)
            .expect("d0 decode slot");
        let d1_slot = snap
            .decode_report(d1.as_ref())
            .and_then(|(_, _, slot)| slot)
            .expect("d1 decode slot");
        assert_eq!(
            snap.decode_active_kv_mean_for_slots([d0_slot, d1_slot]),
            150_000,
            "slot-scoped mean must prefer clean buffered peer d1 over changed-window d0"
        );
        assert_eq!(
            snap.decode_active_kv_mean_for_slots([d0_slot]),
            150_000,
            "unclean fallback for d0 must divide 600k by effective 4, not reported 1"
        );
        let (_, sampled_at, local_at_sample, fresh) =
            snap.report_fresh_for_worker(&d0).expect("d0 live report");
        assert_eq!(sampled_at, t_anchor);
        assert_eq!(
            local_at_sample,
            Some(1),
            "conservative dispatch baseline must stay at anchor load 1"
        );
        assert_eq!(fresh, Some([Some(t_fresh)].as_slice()));

        // A 1 -> 4 -> 1 window returns to endpoint 1 on d0 while d1 stays clean at 4.
        adjust_load(&d0, -3);
        let t_roundtrip_anchor = tick();
        let _ = tick();
        adjust_load(&d0, 3);
        let _ = tick();
        adjust_load(&d0, -3);
        let t_roundtrip_fresh = tick();
        state.publish(vec![
            (
                Arc::clone(&d0),
                LoadOutcome::report(report_at(1, 0.60, t_roundtrip_anchor)).with_push_report(
                    3,
                    Some(Arc::from([Some(t_roundtrip_fresh)])),
                    Some(t_roundtrip_fresh),
                ),
            ),
            (
                Arc::clone(&d1),
                LoadOutcome::report(report_at(4, 0.60, t_roundtrip_anchor)).with_push_report(
                    4,
                    Some(Arc::from([Some(t_roundtrip_fresh)])),
                    Some(t_roundtrip_fresh),
                ),
            ),
        ]);
        let roundtrip_snap = state.snapshot();
        assert_eq!(
            roundtrip_snap.decode_active_kv_mean("long-model"),
            150_000,
            "1 -> 4 -> 1 window on d0 must keep clean buffered peer d1 at 150k instead of 240k"
        );
        let d0_roundtrip_slot = roundtrip_snap
            .decode_report(d0.as_ref())
            .and_then(|(_, _, slot)| slot)
            .expect("d0 roundtrip decode slot");
        let d1_roundtrip_slot = roundtrip_snap
            .decode_report(d1.as_ref())
            .and_then(|(_, _, slot)| slot)
            .expect("d1 roundtrip decode slot");
        assert_eq!(
            roundtrip_snap.decode_active_kv_mean_for_slots([d0_roundtrip_slot, d1_roundtrip_slot]),
            150_000,
            "slot-scoped mean must prefer clean buffered peer d1 over 1 -> 4 -> 1 d0"
        );
        assert_eq!(
            roundtrip_snap.decode_active_kv_mean_for_slots([d0_roundtrip_slot]),
            600_000,
            "unclean fallback for d0 after 1 -> 4 -> 1 uses current load 1"
        );

        // A second push in the same burst keeps the same sampled_at anchor as an earlier clean push.
        let d2 = make_decode("grpc://buf-d2:50051", "burst-model");
        let d3 = make_decode("grpc://buf-d3:50051", "burst-model");
        d2.increment_load();
        for _ in 0..4 {
            d3.increment_load();
        }
        let t_burst = tick();
        state.publish(vec![
            (
                Arc::clone(&d2),
                LoadOutcome::report(report_at(1, 0.30, t_burst)),
            ),
            (
                Arc::clone(&d3),
                LoadOutcome::report(report_at(4, 0.60, t_burst)),
            ),
        ]);
        assert_eq!(
            state.snapshot().decode_active_kv_mean("burst-model"),
            180_000,
            "initial clean burst must average d2 (300k/1) and d3 (600k/4) to 180k"
        );
        let _ = tick();
        for _ in 0..3 {
            d2.increment_load();
        }
        let t_burst_fresh = tick();
        state.publish(vec![(
            Arc::clone(&d2),
            LoadOutcome::report(report_at(1, 0.60, t_burst)).with_push_report(
                5,
                Some(Arc::from([Some(t_burst_fresh)])),
                Some(t_burst_fresh),
            ),
        )]);
        let burst_snap = state.snapshot();
        assert_eq!(
            burst_snap.decode_active_kv_mean("burst-model"),
            150_000,
            "same-burst follow-up must shift mean from 180k to 150k without inheriting clean baseline"
        );
        let (_, burst_sampled_at, burst_local_at_sample, burst_fresh) = burst_snap
            .report_fresh_for_worker(&d2)
            .expect("d2 live report");
        assert_eq!(burst_sampled_at, t_burst);
        assert_eq!(
            burst_local_at_sample,
            Some(1),
            "same-burst follow-up still preserves anchor dispatch baseline"
        );
        assert_eq!(
            burst_fresh,
            Some([Some(t_burst_fresh)].as_slice()),
            "same-burst follow-up must publish the second report's freshness"
        );
    }

    #[test]
    fn scored_row_column_tracks_publish_failure_withdrawal_replacement_eviction_and_clear() {
        let registry = Arc::new(WorkerRegistry::new());
        let state = LoadState::new(Arc::clone(&registry));
        let url = "http://scored-column-sync:8000";
        let first = ready_worker(url, "m");
        let id = registry.register(Arc::clone(&first)).expect("registered");
        let first_key = first
            .as_any()
            .downcast_ref::<BasicWorker>()
            .expect("basic worker")
            .load_key()
            .clone();

        state.publish(vec![(Arc::clone(&first), load(120))]);
        let snap1 = state.snapshot();
        let row1 = snap1
            .scored_row_by_key(&first_key, first.as_ref())
            .expect("live scored row");
        assert_eq!(row1.summary.waiting_uncached_tokens, 120);
        assert_eq!(
            snap1
                .scored_row_for(first.as_ref())
                .map(|r| (r.publication, r.summary)),
            Some((row1.publication, row1.summary))
        );

        // Fresh busy publish updates new snapshot while older held snapshot preserves its row.
        state.publish(vec![(
            Arc::clone(&first),
            LoadOutcome::report(Arc::new(one_rank_load(450, 0.25, 100.0))),
        )]);
        let snap2 = state.snapshot();
        assert_eq!(
            snap1
                .scored_row_by_key(&first_key, first.as_ref())
                .map(|r| r.summary.waiting_uncached_tokens),
            Some(120)
        );
        assert_eq!(
            snap2
                .scored_row_by_key(&first_key, first.as_ref())
                .map(|r| r.summary.waiting_uncached_tokens),
            Some(450)
        );

        // Recent failed poll retains scored row; aged-out failed poll clears it.
        state.publish(vec![(Arc::clone(&first), Failed)]);
        assert_eq!(
            state
                .snapshot()
                .scored_row_by_key(&first_key, first.as_ref())
                .map(|r| r.summary.waiting_uncached_tokens),
            Some(450)
        );
        state.backdate_sample_for_test(url, KEPT_REPORT_LIFE + time::Duration::from_secs(1));
        state.publish(vec![(Arc::clone(&first), Failed)]);
        assert!(state
            .snapshot()
            .scored_row_by_key(&first_key, first.as_ref())
            .is_none());
        assert!(state.snapshot().scored_row_for(first.as_ref()).is_none());

        // Republish then withdraw via Empty clears scored row.
        state.publish(vec![(Arc::clone(&first), load(300))]);
        assert!(state
            .snapshot()
            .scored_row_by_key(&first_key, first.as_ref())
            .is_some());
        state.publish(vec![(Arc::clone(&first), Empty)]);
        assert!(state
            .snapshot()
            .scored_row_by_key(&first_key, first.as_ref())
            .is_none());

        // Same-URL replacement: new incarnation matches, old handle is rejected by source_addr.
        let second = ready_worker(url, "m");
        assert!(registry.replace(&id, Arc::clone(&second)));
        let second_key = second
            .as_any()
            .downcast_ref::<BasicWorker>()
            .expect("basic worker")
            .load_key()
            .clone();
        assert_eq!(first_key.slot(), second_key.slot());
        state.publish(vec![(Arc::clone(&second), load(777))]);
        let replaced = state.snapshot();
        assert!(replaced
            .scored_row_by_key(&first_key, first.as_ref())
            .is_none());
        assert_eq!(
            replaced
                .scored_row_by_key(&second_key, second.as_ref())
                .map(|r| r.summary.waiting_uncached_tokens),
            Some(777)
        );

        // Eviction and clear both remove the scored row.
        second.set_status(WorkerStatus::NotReady);
        state.enqueue_eviction(Arc::clone(&second));
        state.apply_pending_evictions();
        assert!(state
            .snapshot()
            .scored_row_by_key(&second_key, second.as_ref())
            .is_none());

        second.set_status(WorkerStatus::Ready);
        state.publish(vec![(Arc::clone(&second), load(888))]);
        assert!(state
            .snapshot()
            .scored_row_by_key(&second_key, second.as_ref())
            .is_some());
        state.clear();
        assert!(state
            .snapshot()
            .scored_row_by_key(&second_key, second.as_ref())
            .is_none());
    }

    #[tokio::test(start_paused = true)]
    async fn kept_report_expires_under_paused_clock() {
        let (registry, state) = setup();
        let worker = ready_worker("http://w1:8080", "m");
        registry.register(Arc::clone(&worker)).expect("registered");
        time::advance(std::time::Duration::from_secs(10)).await;
        let expected_sampled = time::Instant::now().into_std();
        let mut busy = one_rank_load_reqs_only(1, 0.5, 10.0);
        busy.loads[0].num_running_reqs = 1;
        state.publish(vec![(
            Arc::clone(&worker),
            LoadOutcome::report(Arc::new(busy)),
        )]);
        assert_eq!(
            state.snapshot().report_for(&worker).expect("live").1,
            expected_sampled
        );
        time::advance(KEPT_REPORT_LIFE).await;
        state.publish(vec![(Arc::clone(&worker), Failed)]);
        assert!(state.snapshot().scored_for(worker.as_ref()).is_none());

        let mut retired = one_rank_load_reqs_only(1, 0.5, 10.0);
        retired.loads[0].num_running_reqs = 1;
        retired.sampled_at = Some(time::Instant::now().into_std());
        time::advance(KEPT_REPORT_LIFE).await;
        let outcome = LoadOutcome::report(Arc::new(retired)).retired();
        state.publish(vec![(Arc::clone(&worker), outcome)]);
        assert!(state.snapshot().scored_for(worker.as_ref()).is_none());
    }

    #[tokio::test(start_paused = true)]
    async fn test_feed_and_test_snapshots_follow_paused_tokio_clock() {
        let mut rx = None;
        let feed = TestFeed::attached_to(|attached| rx = attached);
        let rx = rx.expect("attached receiver");

        let w1 = ready_worker("http://w1:8080", "m");
        let w2 = ready_worker("http://w2:8080", "m");
        adjust_load(&w1, 3);
        time::advance(std::time::Duration::from_secs(10)).await;
        let t1 = time::Instant::now().into_std();

        let mut busy = one_rank_load_reqs_only(1, 0.5, 10.0);
        busy.loads[0].num_running_reqs = 3;
        let mut loads = HashMap::new();
        loads.insert(w1.url().to_string(), busy.clone());

        feed.publish_with_workers(&[Arc::clone(&w1)], &loads);
        let snap = rx.borrow().clone();
        let (_, sampled_at, local_at_sample) =
            snap.report_for_worker(&w1).expect("live report for w1");
        assert_eq!(local_at_sample, Some(3));
        assert_eq!(sampled_at, t1);

        time::advance(std::time::Duration::from_secs(5)).await;
        let t2 = time::Instant::now().into_std();
        feed.publish_with_starting(&loads, &[w1.url(), w2.url()]);
        let snap = rx.borrow().clone();
        let s1 = snap.sample_for(&w1).expect("reported w1");
        assert!(!s1.starting);
        assert_eq!(s1.sampled_at, t2);
        assert_eq!(s1.load.loads[0].num_running_reqs, 3);
        let s2 = snap.sample_for(&w2).expect("starting w2");
        assert!(s2.starting);
        assert_eq!(s2.sampled_at, t2);

        time::advance(std::time::Duration::from_secs(5)).await;
        let t3 = time::Instant::now().into_std();
        let with_sources = LoadSnapshot::from_loads_with_sources_for_test(
            vec![
                (w1.url().to_string(), busy.clone()),
                (w2.url().to_string(), busy.clone()),
                ("http://w3:8080".to_string(), busy),
            ],
            |url| (url == w1.url()).then(|| Arc::clone(&w1)),
        );
        assert_eq!(with_sources.report_for(&w1).expect("w1").1, t3);
        assert_eq!(with_sources.report(w2.url()).expect("w2").1, t3);
        assert_eq!(with_sources.counts.unmeasured, 2);

        time::advance(std::time::Duration::from_secs(5)).await;
        let t4 = time::Instant::now().into_std();
        feed.publish(&loads);
        let snap = rx.borrow().clone();
        assert_eq!(snap.report(w1.url()).expect("published w1").1, t4);
        assert_eq!(snap.counts.unmeasured, 1);
    }

    #[test]
    fn unread_presence_counts_slotless_workers_and_leaves_silent_entries_empty() {
        let (registry, state) = setup();
        let worker = ready_worker("grpc://unread-slotless:50051", "m");
        registry.register(Arc::clone(&worker)).expect("registered");

        state.publish(vec![(Arc::clone(&worker), load(10))]);
        let silent = state.snapshot();
        assert!(!silent.has_unread());
        assert!(silent
            .entries
            .get(worker.url())
            .expect("silent entry")
            .unread
            .is_none());

        state.rebuild(|snapshot, changed| {
            let entry = snapshot.entries.get_mut(worker.url()).expect("entry");
            entry.key = LoadKey::without_slot(worker.url());
            changed.record(Arc::from(worker.url()));
        });
        let pushed = Arc::new(WorkerLoadResponse {
            dp_rank_count: 1,
            source: LoadReportSource::Events,
            loads: vec![SchedulerLoadSnapshot {
                dp_rank: 0,
                prefill_pending_tokens: Some(9_000),
                ..Default::default()
            }],
            ..Default::default()
        });
        state.publish(vec![(Arc::clone(&worker), LoadOutcome::report(pushed))]);
        let snap = state.snapshot();
        let margin = PUSHED_ONE_WAY_MARGIN.as_millis() as u8;
        assert!(snap.has_unread());
        assert!(snap.has_unread_for_model("m"));
        assert!(snap.has_unread_for_model(UNKNOWN_MODEL_ID));
        assert!(snap.has_unread_for_model(""));
        assert!(!snap.has_unread_for_model("other"));
        assert_eq!(snap.unread_for(worker.as_ref()), Some((9_000, margin)));
        assert_eq!(
            snap.unread_table()
                .get(&LoadKey::without_slot(worker.url()), worker.as_ref()),
            None
        );

        state.publish(vec![(Arc::clone(&worker), Empty)]);
        let cleared = state.snapshot();
        assert!(!cleared.has_unread());
        assert!(!cleared.has_unread_for_model("m"));
        assert!(!cleared.has_unread_for_model(UNKNOWN_MODEL_ID));
    }

    #[test]
    fn test_feed_publish_advances_published_loads_before_waking_readers() {
        use std::{
            hint::spin_loop,
            sync::mpsc,
            thread,
            time::{Duration, Instant},
        };

        const STEPS: usize = 60;
        const STEP_TIMEOUT: Duration = Duration::from_secs(5);
        let (registry, state) = setup();
        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://rebuild-pub:8000")
                .health_config(no_health_check())
                .build(),
        );
        w.set_status(WorkerStatus::Ready);
        registry.register(Arc::clone(&w)).expect("registered");
        let before_rebuild = published_loads();
        state.publish(vec![(
            Arc::clone(&w),
            LoadOutcome::report(Arc::new(WorkerLoadResponse {
                dp_rank_count: 1,
                loads: vec![SchedulerLoadSnapshot {
                    dp_rank: 0,
                    num_running_reqs: 1,
                    ..Default::default()
                }],
                ..Default::default()
            })),
        )]);
        assert!(
            published_loads() > before_rebuild,
            "LoadState::publish must advance published_loads"
        );

        let mut rx = None;
        let feed = TestFeed::attached_to(|r| rx = r);
        let mut rx = rx.expect("receiver attached");
        let url = "http://test-feed-order:8000";
        let min_expected: Arc<Vec<AtomicU64>> =
            Arc::new((0..=STEPS).map(|_| AtomicU64::new(0)).collect());
        let reader_min = Arc::clone(&min_expected);
        let (ack_tx, ack_rx) = mpsc::sync_channel::<usize>(1);
        let reader = thread::spawn(move || {
            for step in 1..=STEPS {
                let deadline = Instant::now() + STEP_TIMEOUT;
                loop {
                    let snap = rx.borrow_and_update().clone();
                    let current = snap
                        .entries
                        .get(url)
                        .and_then(|e| e.sample.as_ref())
                        .and_then(|s| s.load.loads.first())
                        .and_then(|r| usize::try_from(r.num_running_reqs).ok())
                        .unwrap_or(0);
                    if current == step {
                        let expected = reader_min[step].load(Ordering::Acquire);
                        assert!(
                            published_loads() >= expected,
                            "snapshot {step} became visible before PUBLISHED_LOADS reached {expected}"
                        );
                        ack_tx.send(step).expect("writer awaiting ack");
                        break;
                    }
                    assert!(
                        current < step,
                        "snapshot jumped from {} to {current} before ack",
                        step - 1
                    );
                    assert!(
                        Instant::now() < deadline,
                        "timed out waiting for snapshot {step}"
                    );
                    spin_loop();
                }
            }
        });

        for step in 1..=STEPS {
            let mut loads = HashMap::new();
            loads.insert(
                url.to_owned(),
                WorkerLoadResponse {
                    dp_rank_count: 1,
                    loads: vec![SchedulerLoadSnapshot {
                        dp_rank: 0,
                        num_running_reqs: i32::try_from(step).expect("step fits in i32"),
                        ..Default::default()
                    }],
                    ..Default::default()
                },
            );
            min_expected[step].store(published_loads() + 1, Ordering::Release);
            match step % 3 {
                0 => feed.publish_with_workers(&[], &loads),
                1 => feed.publish(&loads),
                _ => feed.publish_with_starting(&loads, &[url]),
            }
            match ack_rx.recv_timeout(STEP_TIMEOUT) {
                Ok(ack) => assert_eq!(ack, step),
                Err(err) => {
                    drop(feed);
                    reader.join().expect("reader thread finished");
                    panic!("timed out waiting for reader ack at step {step}: {err}");
                }
            }
        }
        reader.join().expect("reader thread finished");
    }

    #[test]
    fn latest_complete_at_tracks_newest_scored_complete_sample() {
        let (registry, state) = setup();
        let w0: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://lca-0:8000")
                .health_config(no_health_check())
                .build(),
        );
        let w1: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://lca-1:8000")
                .health_config(no_health_check())
                .build(),
        );
        for w in [&w0, &w1] {
            w.set_status(WorkerStatus::Ready);
            registry.register(Arc::clone(w)).expect("registered");
        }
        assert_eq!(state.snapshot().latest_complete_at(), None);

        let t0 = tick();
        let incomplete = Arc::new(WorkerLoadResponse {
            dp_rank_count: 2,
            sampled_at: Some(t0),
            loads: vec![SchedulerLoadSnapshot {
                dp_rank: 0,
                sampled_at: Some(t0),
                ..Default::default()
            }],
            ..Default::default()
        });
        state.publish(vec![(Arc::clone(&w0), LoadOutcome::report(incomplete))]);
        assert_eq!(
            state.snapshot().latest_complete_at(),
            None,
            "incomplete rank report must not advance latest_complete_at"
        );

        let t1 = tick();
        let t2 = tick();
        let complete = |at| WorkerLoadResponse {
            dp_rank_count: 1,
            sampled_at: Some(at),
            loads: vec![SchedulerLoadSnapshot {
                dp_rank: 0,
                sampled_at: Some(at),
                ..Default::default()
            }],
            ..Default::default()
        };
        state.publish(vec![
            (Arc::clone(&w0), LoadOutcome::report(Arc::new(complete(t1)))),
            (Arc::clone(&w1), LoadOutcome::report(Arc::new(complete(t2)))),
        ]);
        assert_eq!(state.snapshot().latest_complete_at(), Some(t2));

        state.publish(vec![(Arc::clone(&w1), Empty)]);
        assert_eq!(
            state.snapshot().latest_complete_at(),
            Some(t2),
            "LoadState withdrawal must keep high-water mark until clear"
        );

        state.clear();
        assert_eq!(state.snapshot().latest_complete_at(), None);

        let before_src = published_loads();
        let t_src = tick();
        let from_src = LoadSnapshot::from_loads_with_sources_for_test(
            vec![("http://lca-src:8000".to_owned(), complete(t_src))],
            |_| None,
        );
        assert_eq!(from_src.latest_complete_at(), Some(t_src));
        assert!(published_loads() > before_src);

        let mut rx = None;
        let feed = TestFeed::attached_to(|r| rx = r);
        let rx = rx.expect("rx");
        feed.publish_with_starting(&HashMap::new(), &["http://lca-start:8000"]);
        assert_eq!(
            rx.borrow().latest_complete_at(),
            None,
            "starting-only records must not advance latest_complete_at"
        );

        let t3 = tick();
        feed.publish(&HashMap::from([(
            "http://lca-feed:8000".to_owned(),
            complete(t3),
        )]));
        assert_eq!(rx.borrow().latest_complete_at(), Some(t3));

        let t4 = tick();
        feed.publish_with_starting(
            &HashMap::from([("http://lca-feed:8000".to_owned(), complete(t4))]),
            &["http://lca-start:8000"],
        );
        assert_eq!(rx.borrow().latest_complete_at(), Some(t4));

        let t5 = tick();
        feed.publish_with_workers(
            &[],
            &HashMap::from([("http://lca-feed:8000".to_owned(), complete(t5))]),
        );
        assert_eq!(rx.borrow().latest_complete_at(), Some(t5));

        feed.publish(&HashMap::new());
        assert_eq!(
            rx.borrow().latest_complete_at(),
            Some(t5),
            "TestFeed empty publish must preserve high-water mark"
        );
        feed.publish(&HashMap::from([(
            "http://lca-feed:8000".to_owned(),
            complete(t3),
        )]));
        assert_eq!(
            rx.borrow().latest_complete_at(),
            Some(t5),
            "TestFeed older publish must not lower high-water mark"
        );
    }
}
