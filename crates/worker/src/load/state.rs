//! Shared, immutable worker-load snapshots: readers clone one `Arc` and look up a worker by URL and
//! identity, and a publish admits a report only while the registry holds that incarnation as Ready.

#[cfg(any(test, feature = "test-util"))]
use std::collections::HashMap;
use std::{
    num::NonZeroU32,
    ptr,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Weak,
    },
    time::Instant,
};

use parking_lot::Mutex;
use tokio::sync::{watch, Notify};

use super::{
    gauges::{EngineGauges, GaugeUpdate},
    map::PersistentMap,
    monitor::KEPT_REPORT_LIFE,
};
#[cfg(any(test, feature = "test-util"))]
use crate::identity::basic::BasicWorker;
use crate::{
    identity::{
        basic::Worker,
        running_window::{StatedWindow, WindowAccumulator},
    },
    registry::{Generation, WorkerRegistry},
    runtime::DecodeMembers,
    value_bounds::MAX_RANKS,
    worker::{
        LoadReportSource, SchedulerLoadSnapshot, WorkerLoadResponse, WorkerStatus, WorkerType,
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

#[cfg_attr(test, derive(Clone, Debug))]
pub(super) enum LoadOutcome {
    Start,
    Report(Reading),
    Empty,
    Failed,
}

impl LoadOutcome {
    pub(super) fn report(load: Arc<WorkerLoadResponse>) -> Self {
        let sampled_at = load.sampled_at.unwrap_or_else(Instant::now);
        Self::Report(Reading::new(load, sampled_at, SampleState::Live))
    }

    pub(super) fn with_push(
        mut self,
        revision: u64,
        rank_fresh_at: Option<Arc<[Option<Instant>]>>,
    ) -> Self {
        if let Self::Report(sample) = &mut self {
            sample.revision = revision;
            sample.rank_fresh_at = rank_fresh_at;
        }
        self
    }

    pub(super) fn replayed(mut self) -> Self {
        if let Self::Report(sample) = &mut self {
            sample.replayed = true;
        }
        self
    }

    /// A failure can reach the publisher ahead of a buffered report.
    pub(super) fn retired(mut self) -> Self {
        if let Self::Report(sample) = &mut self {
            sample.replayed = false;
            sample.retain(Some(Instant::now()));
        }
        self
    }

    /// Pair a remap union's row window with this sample while keeping the prior retained window.
    pub(super) fn transient_window(mut self) -> Self {
        if let Self::Report(sample) = &mut self {
            if sample.window_incomplete {
                let mut acc = WindowAccumulator::default();
                for rank in sample.load.current_ranks() {
                    acc.push(rank.max_running_requests);
                }
                if let StatedWindow::Known(window) = acc.finish() {
                    sample.running_window = Some(window);
                    sample.window_incomplete = false;
                }
            }
            sample.window_transient = true;
            sample.retained_window = None;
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
    reported_requests: u64,
    effective_requests: u64,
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
                denom: if c.clean {
                    c.reported_requests
                } else {
                    c.effective_requests
                },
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
            reported_requests: if slot.clean { slot.denom } else { 0 },
            effective_requests: slot.denom,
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
    /// `None` when unknown or built from synthetic test fixtures without live workers.
    local_at_sample: Option<usize>,
    /// Constant local load over `[sampled_at, rank_fresh_at]` for decode KV pricing.
    decode_local_at_sample: Option<usize>,
    running_window: Option<u32>,
    /// The window later reports inherit; a remap union keeps the one from before it.
    retained_window: Option<u32>,
    window_incomplete: bool,
    window_transient: bool,
    state: SampleState,
    busy: bool,
    replayed: bool,
    decode_slot: Option<NonZeroU32>,
    decode_mean: Option<DecodeMeanSample>,
    unmeasured_decode: bool,
    complete: Option<(usize, Instant)>,
}

impl Reading {
    fn new(load: Arc<WorkerLoadResponse>, sampled_at: Instant, state: SampleState) -> Self {
        // A gateway rollup can hold a whole fleet. Classify it once before publication.
        let mut window = WindowAccumulator::default();
        let (busy, n, lo) = load
            .current_ranks()
            .fold((false, 0, None), |(b, n, lo), r| {
                let at = r.sampled_at.unwrap_or(sampled_at);
                let b = b || r.num_running_reqs > 0 || r.num_waiting_reqs > 0;
                window.push(r.max_running_requests);
                (b, n + 1, Some(lo.map_or(at, |p: Instant| p.min(at))))
            });
        let complete = (load.lists_every_rank() && n == load.loads.len())
            .then(|| (n, lo.unwrap_or(sampled_at)));
        let (running_window, window_incomplete) = if state == SampleState::Starting {
            (None, false)
        } else if complete.is_some() {
            match window.finish() {
                StatedWindow::Known(w) => (Some(w), false),
                StatedWindow::None => (None, false),
                StatedWindow::Incomplete => (None, true),
            }
        } else {
            (None, true)
        };
        Self {
            load,
            sampled_at,
            rank_fresh_at: None,
            revision: 0,
            local_at_sample: None,
            decode_local_at_sample: None,
            running_window,
            retained_window: running_window,
            window_incomplete,
            window_transient: false,
            state,
            busy: state == SampleState::Live && busy,
            replayed: false,
            decode_slot: None,
            decode_mean: None,
            unmeasured_decode: false,
            complete,
        }
    }

    fn decode_sample_window(&self) -> (Instant, Instant) {
        let start = match self.load.loads.as_slice() {
            [rank] => rank.sampled_at.unwrap_or(self.sampled_at),
            _ => self.sampled_at,
        };
        let end = match (self.load.loads.as_slice(), self.rank_fresh_at.as_deref()) {
            ([_], Some([Some(fresh)])) => (*fresh).max(start),
            _ => start,
        };
        (start, end)
    }

    fn reconcile_baselines(&mut self, worker: &Arc<dyn Worker>) {
        if worker.worker_type() == &WorkerType::Decode {
            let (start, end) = self.decode_sample_window();
            let baseline = reconcile_local_at_sample(worker, &self.load, start);
            self.local_at_sample = baseline;
            self.decode_local_at_sample = if end > start {
                worker.load_at_window(start, end)
            } else {
                baseline
            };
        } else {
            self.local_at_sample = reconcile_local_at_sample(worker, &self.load, self.sampled_at);
        }
    }

    fn measure_decode_with_models(
        &mut self,
        worker: &dyn Worker,
        counts: &mut DecodeCounts,
        models: Arc<[Arc<str>]>,
    ) {
        if worker.worker_type() == &WorkerType::Decode {
            if let Some(tokens) = self.load.decode_active_kv_tokens(&worker.metadata().spec) {
                let contrib = if self.scored() {
                    let reported = u64::try_from(self.load.total_running_reqs().max(0))
                        .unwrap_or(0)
                        + u64::try_from(self.load.total_waiting_reqs().max(0)).unwrap_or(0);
                    let (local, known_baseline) = match self.decode_local_at_sample {
                        Some(local) => (local as u64, true),
                        None => (worker.load() as u64, false),
                    };
                    let effective = reported.max(local);
                    let clean = known_baseline && reported > 0 && local <= reported;
                    (effective > 0).then_some(DecodeContribution {
                        active_tokens: tokens,
                        reported_requests: reported,
                        effective_requests: effective,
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
    fn measure_decode(&mut self, worker: &dyn Worker, counts: &mut DecodeCounts) {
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
        self.measure_decode_with_models(worker, counts, Arc::from(models));
    }

    fn inherit_window(&mut self, earlier: Option<u32>) {
        if self.window_incomplete {
            self.running_window = earlier;
            self.retained_window = earlier;
        } else if self.window_transient {
            self.retained_window = earlier;
        }
    }

    fn scored(&self) -> bool {
        matches!(self.state, SampleState::Live | SampleState::KeptForScoring)
    }

    fn retained_state(&self, failed_at: Option<Instant>) -> Option<SampleState> {
        if !self.scored() {
            return None;
        }
        let fresh_at = self
            .rank_fresh_at
            .as_deref()
            .and_then(|fresh| {
                self.load
                    .loads
                    .iter()
                    .zip(fresh)
                    .filter(|(r, _)| !r.verdict_excluded)
                    .filter_map(|(_, &at)| at)
                    .max()
            })
            .map_or(self.sampled_at, |t| t.max(self.sampled_at));
        let recent =
            failed_at.is_some_and(|now| now.saturating_duration_since(fresh_at) < KEPT_REPORT_LIFE);
        let next = if recent && self.busy {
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

/// One publication per URL. A withdrawal keeps its owner and sequence
/// number so an older snapshot cannot restore the withdrawn sample.
#[derive(Clone)]
struct LoadEntry {
    source: Weak<dyn Worker>,
    publication: u64,
    published_at: Instant,
    sample: Option<Reading>,
}

impl LoadEntry {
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
            running_window: sample.running_window,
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
}

// A late rank can move the sample time back. Keep publication order across monitor changes.
fn next_publication() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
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
            self.clean_requests += c.reported_requests;
        }
        self.all_active_tokens += u128::from(c.active_tokens);
        self.all_requests += c.effective_requests;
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
            self.clean_requests = self.clean_requests.saturating_sub(c.reported_requests);
        }
        self.all_active_tokens = self
            .all_active_tokens
            .saturating_sub(u128::from(c.active_tokens));
        self.all_requests = self.all_requests.saturating_sub(c.effective_requests);
        self.workers = self.workers.saturating_sub(1);
        self.member_xor ^= member_tag;
        self.member_sum = self.member_sum.wrapping_sub(member_tag);
    }

    fn matches_members(&self, count: u32, xor: u64, sum: u64) -> bool {
        self.workers == count && self.member_xor == xor && self.member_sum == sum
    }

    /// Prefers clean workers (local load constant over the sample window and `<= reported`, see
    /// `Reading::decode_local_at_sample`); otherwise divides by `reported.max(local)`, where an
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
    counts: DecodeCounts,
    stream: u64,
    sequence: u64,
    delta_len: u8,
    deltas: [ChangedKeys; DELTA_HISTORY],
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
        Some((
            &s.load,
            s.sampled_at,
            s.local_at_sample,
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
        Some((
            sample.load.as_ref(),
            sample.sampled_at,
            sample.local_at_sample,
        ))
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

    /// After a failed poll, only a report with running or waiting work remains eligible, until an
    /// answer, departure, rebuild or a poll finding it 30 seconds old.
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

    /// A sufficient condition for any subset to have comparable decoder
    /// reports. Retired reports awaiting eviction can only make this conservative.
    pub fn all_decodes_measured(&self) -> bool {
        self.counts.unmeasured == 0 && !self.counts.pages.is_empty()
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

    /// The live or kept-for-scoring report, only if `worker` produced it, with its publication
    /// number and its decode position in [`Self::decode_pages`].
    #[inline]
    pub fn scored_for(&self, worker: &dyn Worker) -> Option<(LoadSample<'_>, Option<NonZeroU32>)> {
        let entry = self
            .entries
            .get(worker.url())
            .filter(|entry| entry.matches_worker(worker))?;
        let scored = entry.sample.as_ref().filter(|s| s.scored())?;
        Some((entry.update().sample()?, scored.decode_slot))
    }

    /// `worker`'s scored `(publication, published_at, complete_ranks)` for O(1) credit checks.
    #[inline]
    pub fn scored_coverage_for(&self, worker: &dyn Worker) -> Option<ScoredCoverage> {
        let e = self.entries.get(worker.url())?;
        let s = e.matches_worker(worker).then_some(e.sample.as_ref()?)?;
        s.scored()
            .then_some((e.publication, e.published_at, s.complete))
    }

    /// [`Self::report_for`] with the report's publication number and whether
    /// it is a starting record.
    pub fn sample_for(&self, worker: &Arc<dyn Worker>) -> Option<LoadSample<'_>> {
        self.update_for(worker)?.sample()
    }

    /// The latest publication for `worker`'s registration, a withdrawal by an answer that omitted
    /// its rank included; `None` when the snapshot holds nothing from that registration.
    pub fn update_for(&self, worker: &Arc<dyn Worker>) -> Option<LoadUpdate<'_>> {
        self.entries
            .get(worker.url())
            .filter(|entry| entry.matches_worker(worker.as_ref()))
            .map(LoadEntry::update)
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
    fn prior_window(&self, url: &str) -> Option<u32> {
        self.entries
            .get(url)
            .and_then(|entry| entry.sample.as_ref())
            .and_then(|sample| sample.retained_window)
    }

    /// A test snapshot of `loads` with no worker behind any report, so `sample_for` matches by URL.
    #[cfg(any(test, feature = "test-util"))]
    pub fn from_loads_for_test(loads: Vec<(String, WorkerLoadResponse)>) -> Arc<Self> {
        Self::from_loads_with_sources_for_test(loads, |_| None)
    }

    /// A test snapshot that records the worker behind each report at publication.
    #[cfg(any(test, feature = "test-util"))]
    pub fn from_loads_with_sources_for_test(
        loads: Vec<(String, WorkerLoadResponse)>,
        source: impl Fn(&str) -> Option<Arc<dyn Worker>>,
    ) -> Arc<Self> {
        let published_at = Instant::now();
        let publication = next_publication();
        let mut counts = DecodeCounts::default();
        let entries = loads
            .into_iter()
            .map(|(url, load)| {
                let source: Weak<dyn Worker> = match source(&url) {
                    Some(worker) => Arc::downgrade(&worker),
                    None => Self::no_source(),
                };
                let at = load.sampled_at.unwrap_or(published_at);
                let mut sample = Reading::new(Arc::new(load), at, SampleState::Live);
                if let Some(worker) = source.upgrade() {
                    let local = Some(worker.load());
                    sample.local_at_sample = local;
                    sample.decode_local_at_sample = local;
                    sample.measure_decode(worker.as_ref(), &mut counts);
                } else {
                    sample.unmeasured_decode = true;
                    counts.unmeasured += 1;
                }
                let entry = LoadEntry {
                    source,
                    publication,
                    published_at: at,
                    sample: Some(sample),
                };
                (Arc::<str>::from(url.as_str()), entry)
            })
            .collect();
        Arc::new(Self {
            entries,
            counts,
            ..Self::default()
        })
    }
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

    /// Publish `loads` as the current snapshot; a report without a sample instant is sampled now.
    pub fn publish(&self, loads: &HashMap<String, WorkerLoadResponse>) {
        let previous = self.0.borrow().clone();
        let published_at = Instant::now();
        let publication = next_publication();
        let mut counts = DecodeCounts::default();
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
                    publication,
                    published_at: at,
                    sample: Some(sample),
                };
                (Arc::<str>::from(url.as_str()), entry)
            })
            .collect();
        self.0.send_replace(Arc::new(LoadSnapshot {
            entries,
            counts,
            ..LoadSnapshot::default()
        }));
    }

    /// Publish `loads`, and a starting record for each of `joined`: the snapshot of a monitor whose
    /// workers in `joined` have not reported yet.
    pub fn publish_with_starting(
        &self,
        loads: &HashMap<String, WorkerLoadResponse>,
        joined: &[&str],
    ) {
        let previous = self.0.borrow().clone();
        let now = Instant::now();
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
        let entries = reported
            .chain(starting)
            .map(|(url, sample)| {
                let entry = LoadEntry {
                    source: LoadSnapshot::no_source(),
                    publication,
                    published_at: sample.sampled_at,
                    sample: Some(sample),
                };
                (Arc::<str>::from(url), entry)
            })
            .collect();
        self.0.send_replace(Arc::new(LoadSnapshot {
            entries,
            ..LoadSnapshot::default()
        }));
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
        let published_at = Instant::now();
        let publication = next_publication();
        let mut counts = DecodeCounts::default();
        let entries = loads
            .iter()
            .map(|(url, load)| {
                let sampled_at = load.sampled_at.unwrap_or(published_at);
                let mut sample =
                    Reading::new(Arc::new(load.clone()), sampled_at, SampleState::Live);
                sample.inherit_window(previous.prior_window(url));
                if let Some(worker) = by_url.get(url.as_str()) {
                    sample.reconcile_baselines(worker);
                    sample.measure_decode(worker.as_ref(), &mut counts);
                } else {
                    sample.unmeasured_decode = true;
                    counts.unmeasured += 1;
                }
                let entry = LoadEntry {
                    source: LoadSnapshot::no_source(),
                    publication,
                    published_at: sampled_at,
                    sample: Some(sample),
                };
                (Arc::<str>::from(url.as_str()), entry)
            })
            .collect();
        self.0.send_replace(Arc::new(LoadSnapshot {
            entries,
            counts,
            ..LoadSnapshot::default()
        }));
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

    /// Only the current Ready registration may change a URL's load, checked under the writer lock;
    /// mirror scored changes to the engine gauges once the watch lock is released. Returns the
    /// rank rows of exact push replays it left unpublished.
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
            if let LoadOutcome::Report(report) = outcome {
                worker.enable_load_timeline();
                report.reconcile_baselines(worker);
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
        let now = Instant::now();
        let publication = next_publication();
        let mut skipped = 0;
        for (worker, outcome) in outcomes {
            if !self.is_current_incarnation(&worker) {
                continue;
            }
            let url = worker.url();
            let sample = match outcome {
                LoadOutcome::Start => {
                    if snapshot.update_for(&worker).is_some() {
                        self.reconcile_decode_models(snapshot, &worker, changed);
                        continue;
                    }
                    let idle = Arc::new(idle_load(worker.as_ref()));
                    Some(Reading::new(idle, now, SampleState::Starting))
                }
                LoadOutcome::Report(mut report) => {
                    // Read after `is_current_incarnation`: a replace or removal in between forgets
                    // the set, and measuring without it would leave the named buckets short.
                    let registered_models = if worker.worker_type() == &WorkerType::Decode {
                        let Some(models) = self.registry.registered_models(&worker) else {
                            continue;
                        };
                        Some(models)
                    } else {
                        None
                    };
                    let earlier = snapshot
                        .entries
                        .get(url)
                        .filter(|old| old.came_from(&worker))
                        .and_then(|old| old.sample.as_ref());
                    if report.replayed
                        && earlier.is_some_and(|old| same_published_push(old, &report))
                    {
                        if let Some(models) = registered_models {
                            Self::reconcile_decode_models_with(snapshot, &worker, models, changed);
                        }
                        skipped += report.load.loads.len();
                        continue;
                    }
                    if !report.window_transient {
                        worker.record_running_window(&report.load);
                    }
                    if let Some(earlier) = earlier {
                        report.local_at_sample =
                            resolve_local_at_sample(earlier, &report.load, report.local_at_sample);
                        report.inherit_window(earlier.retained_window);
                    }
                    if let Some(models) = registered_models {
                        report.measure_decode_with_models(
                            worker.as_ref(),
                            &mut snapshot.counts,
                            models,
                        );
                    }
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
                            let key = snapshot.entries.key(url);
                            if let Some(slot) = snapshot.entries.get_mut(url) {
                                if slot.sample.as_mut().is_some_and(|s| s.retain(Some(now))) {
                                    if was_scored && !slot.is_scored() {
                                        if let Some(sample) = slot.sample.as_mut() {
                                            snapshot.counts.retire_mean(sample);
                                        }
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
                    } else {
                        let was_scored = old.is_scored();
                        if let Some(key) = snapshot.entries.key(url) {
                            snapshot.counts.remove(old);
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
            let entry = LoadEntry {
                source: Arc::downgrade(&worker),
                publication,
                published_at: sample.as_ref().map_or(now, |s| now.max(s.sampled_at)),
                sample,
            };
            let mut was_scored = false;
            snapshot.entries.upsert(url, entry, |old| {
                snapshot.counts.remove(old);
                was_scored = old.is_scored();
            });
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
        if worker.worker_type() != &WorkerType::Decode {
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
                && entry.sample.as_ref().is_some_and(|sample| {
                    sample.decode_mean.as_ref().is_some_and(|mean| {
                        !Arc::ptr_eq(&mean.models, &models)
                            && mean.models.as_ref() != models.as_ref()
                    })
                })
        });
        if !needs_update {
            return;
        }
        let key = snapshot.entries.key(url);
        if let Some(entry) = snapshot.entries.get_mut(url) {
            if let Some(sample) = entry.sample.as_mut() {
                if let Some(old_mean) = sample.decode_mean.take() {
                    let contrib = old_mean.contrib;
                    let member_tag = old_mean.member_tag;
                    snapshot.counts.subtract_mean(&old_mean);
                    sample.decode_mean =
                        Some(snapshot.counts.add_mean(contrib, models, member_tag));
                    if let Some(key) = key {
                        changed.record(key);
                    }
                }
            }
        }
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
                if let Some(key) = snapshot.entries.key(url) {
                    snapshot.counts.remove(entry);
                    if snapshot.entries.remove(url) {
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
                    if entry.sample.as_mut().is_some_and(|s| s.retain(None)) {
                        if was_scored && !entry.is_scored() {
                            if let Some(sample) = entry.sample.as_mut() {
                                snapshot.counts.retire_mean(sample);
                            }
                            touched.push(Arc::clone(key));
                        }
                        changed.record(Arc::clone(key));
                    }
                } else {
                    snapshot.counts.remove(entry);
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
            if !snapshot.entries.is_empty() {
                snapshot.entries = PersistentMap::default();
                snapshot.counts = DecodeCounts::default();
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
            let Some(sample) = snapshot
                .entries
                .get_mut(url)
                .and_then(|entry| entry.sample.as_mut())
            else {
                return;
            };
            sample.sampled_at -= by;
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

/// Whether a replayed push repeats the live report: rows pair one-to-one by
/// `dp_rank` in any order, so a rank listed twice on file never matches.
fn same_published_push(old: &Reading, new: &Reading) -> bool {
    let (ol, nl) = (&old.load, &new.load);
    old.state == SampleState::Live
        && new.state == SampleState::Live
        && old.window_transient == new.window_transient
        && old.sampled_at == new.sampled_at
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
                        && o.max_running_requests == n.max_running_requests
                })
        })
}

fn row_is_busy(row: &SchedulerLoadSnapshot) -> bool {
    !row.verdict_excluded
        && (row.num_running_reqs > 0
            || row.num_waiting_reqs > 0
            || row.num_waiting_uncached_tokens > 0)
}

fn reconcile_local_at_sample(
    worker: &Arc<dyn Worker>,
    load: &WorkerLoadResponse,
    sampled_at: Instant,
) -> Option<usize> {
    let mut busy_window: Option<(Instant, Instant)> = None;
    let mut all_busy_zero = true;
    if load.ranks_are_dp_ranks() {
        for row in load.loads.iter().filter(|r| row_is_busy(r)) {
            let at = row.sampled_at.unwrap_or(sampled_at);
            busy_window = Some(match busy_window {
                Some((lo, hi)) => (lo.min(at), hi.max(at)),
                None => (at, at),
            });
            if all_busy_zero && worker.load_at_window(at, at) != Some(0) {
                all_busy_zero = false;
            }
        }
    }
    let (start, end) = busy_window.unwrap_or((sampled_at, sampled_at));
    worker
        .load_at_window(start, end)
        .or_else(|| (busy_window.is_some() && all_busy_zero).then_some(0))
}

fn resolve_local_at_sample(
    old: &Reading,
    new: &WorkerLoadResponse,
    fresh: Option<usize>,
) -> Option<usize> {
    if old.load.loads.is_empty()
        || new.loads.is_empty()
        || !new.ranks_are_dp_ranks()
        || !old.load.ranks_are_dp_ranks()
    {
        return fresh;
    }
    if old
        .load
        .loads
        .iter()
        .any(|or| row_is_busy(or) && !new.loads.iter().any(|nr| nr.dp_rank == or.dp_rank))
    {
        return fresh;
    }
    let mut kept_older = false;
    for nr in &new.loads {
        match old.load.loads.iter().find(|r| r.dp_rank == nr.dp_rank) {
            Some(or)
                if nr.sampled_at.is_some()
                    && nr.sampled_at == or.sampled_at
                    && nr.verdict_excluded == or.verdict_excluded =>
            {
                kept_older = true;
            }
            Some(or) if row_is_busy(nr) || row_is_busy(or) => return fresh,
            None if row_is_busy(nr) => return fresh,
            _ => {}
        }
    }
    if kept_older {
        old.local_at_sample
    } else {
        fresh
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Barrier;

    use tokio::time;

    use super::{
        LoadOutcome::{Empty, Failed, Start},
        *,
    };
    use crate::test_support::{
        no_health_check, ready_worker, render_with_recorder, BasicWorkerBuilder, Members,
        WorkerRegistry,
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
                .model(crate::model_card::ModelCard::new("m"))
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
            Some(None),
            "merged busy ranks spanning load change yield unknown baseline"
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
        let LoadOutcome::Report(buffered) =
            LoadOutcome::report(Arc::clone(&load)).with_push(1, Some(Arc::from([Some(now)])))
        else {
            panic!("expected report outcome");
        };
        assert_eq!(
            buffered.retained_state(Some(now)),
            Some(SampleState::KeptForScoring),
            "freshly received busy burst report must stay KeptForScoring despite old burst anchor"
        );
        let LoadOutcome::Report(genuinely_old) = LoadOutcome::report(load) else {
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
                    num_running_reqs: 0,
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
        let LoadOutcome::Report(reading) =
            LoadOutcome::report(load).with_push(1, Some(Arc::from([Some(now), None])))
        else {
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
                LoadOutcome::report(report_at(1, 0.60, t_anchor))
                    .with_push(1, Some(Arc::from([Some(t_fresh)]))),
            ),
            (
                Arc::clone(&d1),
                LoadOutcome::report(report_at(4, 0.60, t_anchor))
                    .with_push(2, Some(Arc::from([Some(t_fresh)]))),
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
                LoadOutcome::report(report_at(1, 0.60, t_roundtrip_anchor))
                    .with_push(3, Some(Arc::from([Some(t_roundtrip_fresh)]))),
            ),
            (
                Arc::clone(&d1),
                LoadOutcome::report(report_at(4, 0.60, t_roundtrip_anchor))
                    .with_push(4, Some(Arc::from([Some(t_roundtrip_fresh)]))),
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
            LoadOutcome::report(report_at(1, 0.60, t_burst))
                .with_push(5, Some(Arc::from([Some(t_burst_fresh)]))),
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
}
