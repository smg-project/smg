//! Per-rank load a servicer infers from the requests it forwards, for `GetLoads` fields the
//! engine's stats lack (queued token-work, throughputs, hit rate).

use std::{
    collections::{BTreeMap, VecDeque},
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex, MutexGuard, PoisonError,
    },
    time::Duration,
};

use engine_zmq_client::LoadSignal;
use rustc_hash::FxHashMap;
#[cfg(test)]
use tokio::sync::oneshot;
use tokio::time::Instant;

use crate::servicer::WireState;

pub(crate) const THROUGHPUT_WINDOW: Duration = Duration::from_secs(2);
pub(crate) const HIT_RATE_SAMPLES: usize = 64;
const PREFILL_ENTRIES: usize = 64;
const PREFILL_ENTRY_SPAN: Duration = Duration::from_secs(1);
const PREFILL_SAMPLE_TTL: Duration = Duration::from_secs(60);
const PENDING_INDEX_THRESHOLD: usize = 16;
const PENDING_COMPACT_SLACK: usize = 64;
// The ring outlasts the window, so the window alone decides what the reading remembers of a
// rank that never idles.
const _: () =
    assert!(PREFILL_ENTRIES as u64 * PREFILL_ENTRY_SPAN.as_secs() >= PREFILL_SAMPLE_TTL.as_secs());

pub(crate) enum PrefillSample {
    /// Engine monotonic `(tokens, start, end)` seconds (vLLM).
    EngineInterval(u32, f64, f64),
    /// `(tokens, prefill_secs, decode_tail_secs, received_at)` anchored onto [`LoadTracker::epoch`].
    Anchored(u32, f64, f64, Instant),
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct LoadEstimate {
    pub queued_token_work: i32,
    pub gen_throughput: f64,
    pub prefill_throughput: Option<f64>,
    /// In `[0, 1]`.
    pub cache_hit_rate: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum QueuedTokens {
    Prompt(u32),
    /// Already local uncached work (e.g. a PD decode tail): not discounted by `hit_rate`.
    Uncached(u32),
}

impl QueuedTokens {
    fn expected_uncached(self, hit_rate: f64) -> f64 {
        match self {
            Self::Prompt(tokens) => f64::from(tokens) * (1.0 - hit_rate),
            Self::Uncached(tokens) => f64::from(tokens),
        }
    }
}

struct Pending {
    request_id: Arc<str>,
    tokens: QueuedTokens,
    rank: i32,
    active: bool,
}

#[derive(Default)]
struct Rank {
    hits: VecDeque<(u64, u64)>,
    prompt_sum: u64,
    cached_sum: u64,
    generated: VecDeque<(Instant, u64)>,
    generated_sum: u64,
    prefills: VecDeque<PrefillEntry>,
}

/// Samples merge for [`PREFILL_ENTRY_SPAN`] after the first, then the entry seals, so the estimate
/// remembers the window, not the busy period.
struct PrefillEntry {
    opened: Instant,
    observed: Instant,
    samples: u32,
    tokens: u64,
    start: f64,
    end: f64,
}

impl PrefillEntry {
    fn overlaps(&self, start: f64, end: f64) -> bool {
        start <= self.end && end >= self.start
    }
}

impl Rank {
    fn trim(&mut self, now: Instant) {
        while let Some(&(at, tokens)) = self.generated.front() {
            if now.duration_since(at) <= THROUGHPUT_WINDOW {
                break;
            }
            self.generated.pop_front();
            self.generated_sum -= tokens;
        }
    }

    fn prefill_throughput(&mut self, now: Instant) -> Option<f64> {
        self.prefills
            .retain(|entry| now.saturating_duration_since(entry.observed) <= PREFILL_SAMPLE_TTL);
        let mut intervals = [(0.0_f64, 0.0_f64); PREFILL_ENTRIES];
        let len = self.prefills.len().min(PREFILL_ENTRIES);
        let mut samples = 0_u64;
        let mut tokens = 0.0_f64;
        for (slot, entry) in intervals[..len].iter_mut().zip(&self.prefills) {
            samples += u64::from(entry.samples);
            tokens += entry.tokens as f64;
            *slot = (entry.start, entry.end);
        }
        if samples < 2 {
            return None;
        }
        let active = &mut intervals[..len];
        active.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let mut seconds = 0.0;
        let mut until = f64::NEG_INFINITY;
        for &(start, end) in active.iter() {
            // Union concurrent intervals: each engine second counts once.
            seconds += (end - start.max(until)).max(0.0);
            until = until.max(end);
        }
        let rate = tokens / seconds;
        (rate.is_finite() && rate > 0.0).then_some(rate)
    }

    fn hit_rate(&self) -> f64 {
        if self.prompt_sum == 0 {
            0.0
        } else {
            (self.cached_sum as f64 / self.prompt_sum as f64).clamp(0.0, 1.0)
        }
    }
}

#[derive(Default)]
struct Inner {
    pending: VecDeque<Pending>,
    pending_head: u64,
    live_pending: usize,
    pending_index: FxHashMap<Arc<str>, u64>,
    duplicate_pending: VecDeque<(Arc<str>, u64)>,
    ranks: BTreeMap<i32, Rank>,
}

pub(crate) struct LoadTracker {
    inner: Mutex<Inner>,
    pending_count: AtomicUsize,
    /// One axis per tracker, so a rank's servicer-clock intervals union on it.
    epoch: Instant,
    /// Bumped after every write here: a stream reads when figures may have moved.
    signal: LoadSignal,
    #[cfg(test)]
    before_submitted_lock: Mutex<Option<oneshot::Sender<()>>>,
}

#[cfg(test)]
impl Default for LoadTracker {
    fn default() -> Self {
        Self::new(LoadSignal::default())
    }
}

impl LoadTracker {
    pub(crate) fn new(signal: LoadSignal) -> Self {
        Self {
            inner: Mutex::default(),
            pending_count: AtomicUsize::new(0),
            epoch: Instant::now(),
            signal,
            #[cfg(test)]
            before_submitted_lock: Mutex::default(),
        }
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub(crate) fn submitted(&self, rank: i32, request_id: &Arc<str>, prompt_tokens: u32) {
        self.submitted_queued(rank, request_id, QueuedTokens::Prompt(prompt_tokens));
    }

    pub(crate) fn submitted_queued(&self, rank: i32, request_id: &Arc<str>, tokens: QueuedTokens) {
        #[cfg(test)]
        {
            let tx = self
                .before_submitted_lock
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .take();
            if let Some(tx) = tx {
                let _ = tx.send(());
            }
        }
        let mut guard = self.lock();
        let inner = &mut *guard;
        let seq = inner.pending_head + inner.pending.len() as u64;
        inner.pending.push_back(Pending {
            request_id: Arc::clone(request_id),
            tokens,
            rank,
            active: true,
        });
        inner.live_pending += 1;
        if !inner.pending_index.is_empty() {
            index_pending(
                &mut inner.pending_index,
                &mut inner.duplicate_pending,
                request_id,
                seq,
            );
        } else if inner.pending.len() > PENDING_INDEX_THRESHOLD {
            compact_pending(inner);
        }
        self.pending_count
            .store(inner.live_pending, Ordering::Release);
        drop(guard);
        self.signal.bump();
    }

    pub(crate) fn first_output(
        &self,
        rank: i32,
        request_id: &str,
        prompt_tokens: u32,
        cached_tokens: u32,
    ) {
        let mut inner = self.lock();
        if drop_pending(&mut inner, request_id) {
            self.pending_count
                .store(inner.live_pending, Ordering::Release);
        }
        if prompt_tokens == 0 {
            drop(inner);
            self.signal.bump();
            return;
        }
        let sample = (
            u64::from(prompt_tokens),
            u64::from(cached_tokens.min(prompt_tokens)),
        );
        let rank = inner.ranks.entry(rank).or_default();
        rank.hits.push_back(sample);
        rank.prompt_sum += sample.0;
        rank.cached_sum += sample.1;
        if rank.hits.len() > HIT_RATE_SAMPLES {
            if let Some((prompt, cached)) = rank.hits.pop_front() {
                rank.prompt_sum -= prompt;
                rank.cached_sum -= cached;
            }
        }
        drop(inner);
        self.signal.bump();
    }

    pub(crate) fn prefill_computed(&self, rank: i32, tokens: u32, start: f64, end: f64) {
        self.prefill_computed_at(rank, tokens, start, end, Instant::now());
    }

    pub(crate) fn prefill_anchored_at(
        &self,
        rank: i32,
        tokens: u32,
        prefill_secs: f64,
        decode_tail_secs: f64,
        received_at: Instant,
        now: Instant,
    ) -> bool {
        let Some(at) = (tokens > 0
            && (0.001..f64::INFINITY).contains(&prefill_secs)
            && (0.0..=PREFILL_SAMPLE_TTL.as_secs_f64()).contains(&decode_tail_secs))
        .then(|| received_at.checked_sub(Duration::from_secs_f64(decode_tail_secs)))
        .flatten()
        .filter(|&at| now.saturating_duration_since(at) <= PREFILL_SAMPLE_TTL) else {
            return false;
        };
        let end = at.checked_duration_since(self.epoch).map_or_else(
            || -self.epoch.duration_since(at).as_secs_f64(),
            |d| d.as_secs_f64(),
        );
        let start = end - prefill_secs;
        start.is_finite() && start < end && self.retain_prefill(rank, tokens, start, end, at)
    }

    pub(crate) fn prefill_observed(
        &self,
        rank: i32,
        tokens: u32,
        started: Instant,
        ended: Instant,
    ) -> bool {
        let seconds = |at: Instant| at.saturating_duration_since(self.epoch).as_secs_f64();
        let (start, end) = (seconds(started), seconds(ended));
        tokens > 0 && end - start >= 0.001 && self.retain_prefill(rank, tokens, start, end, ended)
    }

    /// A start clipped to the newest entry's end would drop idle seconds yet keep the tokens, and
    /// read high.
    fn prefill_computed_at(&self, rank: i32, tokens: u32, start: f64, end: f64, now: Instant) {
        if tokens == 0
            || !start.is_finite()
            || !end.is_finite()
            || start < 0.0
            || end - start < 0.001
        {
            return;
        }
        self.retain_prefill(rank, tokens, start, end, now);
    }

    fn retain_prefill(&self, rank: i32, tokens: u32, start: f64, end: f64, now: Instant) -> bool {
        let mut inner = self.lock();
        let figures = inner.ranks.entry(rank).or_default();
        let p = &mut figures.prefills;
        if let Some(e) = p.iter_mut().rev().find(|e| {
            let (lo, hi) = (e.opened.min(now), e.observed.max(now));
            hi.saturating_duration_since(lo) < PREFILL_ENTRY_SPAN && e.overlaps(start, end)
        }) {
            (e.opened, e.observed) = (e.opened.min(now), e.observed.max(now));
            (e.start, e.end) = (e.start.min(start), e.end.max(end));
            (e.samples, e.tokens) = (e.samples.saturating_add(1), e.tokens + u64::from(tokens));
            drop(inner);
            self.signal.bump();
            return true;
        }
        if p.len() >= PREFILL_ENTRIES {
            match p.iter().enumerate().min_by_key(|(_, e)| e.observed) {
                Some((idx, e)) if now >= e.observed => drop(p.remove(idx)),
                _ => return false,
            }
        }
        figures.prefills.push_back(PrefillEntry {
            opened: now,
            observed: now,
            samples: 1,
            tokens: u64::from(tokens),
            start,
            end,
        });
        drop(inner);
        self.signal.bump();
        true
    }

    pub(crate) fn generated_at(&self, rank: i32, tokens: u32, at: Instant) {
        if tokens == 0 {
            return;
        }
        let mut inner = self.lock();
        let rank = inner.ranks.entry(rank).or_default();
        rank.generated.push_back((at, u64::from(tokens)));
        rank.generated_sum += u64::from(tokens);
        rank.trim(at);
        drop(inner);
        self.signal.bump();
    }

    /// Bumps even if not queued: an engine that failed every request at once moved its own figures
    /// without a batch.
    pub(crate) fn finished(&self, request_id: &str) {
        if self.pending_count.load(Ordering::Acquire) != 0 {
            let mut inner = self.lock();
            if drop_pending(&mut inner, request_id) {
                self.pending_count
                    .store(inner.live_pending, Ordering::Release);
            }
        }
        self.signal.bump();
    }

    pub(crate) fn estimate(&self, rank: i32, num_waiting_reqs: i32) -> LoadEstimate {
        self.estimate_at(rank, num_waiting_reqs, Instant::now())
    }

    pub(crate) fn estimate_at(
        &self,
        rank: i32,
        num_waiting_reqs: i32,
        now: Instant,
    ) -> LoadEstimate {
        let mut inner = self.lock();
        let (hit_rate, gen_throughput, prefill_throughput) = match inner.ranks.get_mut(&rank) {
            Some(figures) => {
                figures.trim(now);
                (
                    figures.hit_rate(),
                    figures.generated_sum as f64 / THROUGHPUT_WINDOW.as_secs_f64(),
                    figures.prefill_throughput(now),
                )
            }
            None => (0.0, 0.0, None),
        };
        let waiting = usize::try_from(num_waiting_reqs).unwrap_or(0);
        // The youngest: the engine admits FCFS, so the older pending ones are in prefill.
        let queued: f64 = inner
            .pending
            .iter()
            .rev()
            .filter(|pending| pending.active && pending.rank == rank)
            .take(waiting)
            .map(|pending| pending.tokens.expected_uncached(hit_rate))
            .sum();
        LoadEstimate {
            queued_token_work: queued.round().clamp(0.0, f64::from(i32::MAX)) as i32,
            gen_throughput,
            prefill_throughput,
            cache_hit_rate: hit_rate,
        }
    }

    #[cfg(test)]
    pub(crate) fn pending(&self) -> usize {
        self.lock().live_pending
    }

    #[cfg(test)]
    pub(crate) fn pending_slots(&self) -> usize {
        self.lock().pending.len()
    }

    #[cfg(test)]
    pub(crate) fn pending_indexed(&self) -> bool {
        !self.lock().pending_index.is_empty()
    }

    #[cfg(test)]
    pub(crate) fn prefill_samples(&self, rank: i32) -> usize {
        self.lock().ranks.get(&rank).map_or(0, |figures| {
            figures
                .prefills
                .iter()
                .map(|entry| entry.samples as usize)
                .sum()
        })
    }

    #[cfg(test)]
    pub(crate) fn prefill_entries(&self, rank: i32) -> usize {
        self.lock()
            .ranks
            .get(&rank)
            .map_or(0, |figures| figures.prefills.len())
    }

    #[cfg(test)]
    pub(crate) fn lock_for_test(&self) -> impl Drop + '_ {
        self.lock()
    }

    #[cfg(test)]
    pub(crate) fn before_submitted_lock_for_test(&self) -> oneshot::Receiver<()> {
        let (tx, rx) = oneshot::channel();
        *self
            .before_submitted_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(tx);
        rx
    }

    #[cfg(test)]
    pub(crate) fn prefill_intervals(&self, rank: i32) -> Vec<(f64, f64)> {
        self.lock().ranks.get(&rank).map_or_default(|figures| {
            figures
                .prefills
                .iter()
                .map(|entry| (entry.start, entry.end))
                .collect()
        })
    }

    #[cfg(test)]
    pub(crate) fn now_secs(&self) -> f64 {
        Instant::now()
            .saturating_duration_since(self.epoch)
            .as_secs_f64()
    }
}

/// The interval holds more than the prefill (wire hops, queue, bootstrap, KV transfer), so the
/// reading is low, never high.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct PrefillProbe {
    /// `None`: not armed. `Some(None)`: armed; its start is the writer's admission of the request,
    /// set from the first output (`ChoiceLoad::admitted_at`). `Some(Some(at))`: armed from `at`.
    started: Option<Option<Instant>>,
    deferred: bool,
    provisional: Option<(u32, Instant, Instant)>,
    fired: bool,
}

impl PrefillProbe {
    pub(crate) fn armed(started: impl Into<Option<Instant>>) -> Self {
        Self {
            started: Some(started.into()),
            ..Self::default()
        }
    }

    pub(crate) fn defer(mut self) -> Self {
        self.deferred = self.started.is_some();
        self
    }

    pub(crate) fn disarm(&mut self) {
        self.started = None;
    }

    pub(crate) fn first_output(
        &mut self,
        loads: &LoadTracker,
        rank: i32,
        prompt_tokens: u32,
        cached_tokens: u32,
        now: Instant,
    ) {
        if let Some(Some(started)) = self.started.take() {
            let tokens = prompt_tokens.saturating_sub(cached_tokens);
            if self.deferred {
                self.provisional = Some((tokens, started, now));
            } else {
                self.fired = loads.prefill_observed(rank, tokens, started, now);
            }
        }
    }
}

pub(crate) struct Submission<'a> {
    pub(crate) request_id: &'a Arc<str>,
    pub(crate) rank: i32,
    pub(crate) prompt_tokens: u32,
    /// The servicer's instant after the engine accepted the request.
    pub(crate) at: Instant,
}

impl LoadTracker {
    pub(crate) fn submit(&self, submission: Submission<'_>) -> PrefillProbe {
        self.submitted(
            submission.rank,
            submission.request_id,
            submission.prompt_tokens,
        );
        PrefillProbe::armed(submission.at)
    }
}

#[derive(Debug)]
pub(crate) struct ChoiceLoad {
    rank: i32,
    /// Every choice of an `n > 1` fan-out reports the same prompt, so only the first counts it.
    first: bool,
    probe: PrefillProbe,
    prompt_counted: bool,
    counted: bool,
}

impl ChoiceLoad {
    pub(crate) fn new(rank: i32, index: u32, probe: PrefillProbe) -> Self {
        Self {
            rank,
            first: index == 0,
            probe,
            prompt_counted: false,
            counted: true,
        }
    }

    /// The servicer's own health probe: its one token on an idle rank is no measure of prefill
    /// capacity, hit rate or generation.
    pub(crate) fn uncounted() -> Self {
        Self {
            rank: 0,
            first: false,
            probe: PrefillProbe::default(),
            prompt_counted: true,
            counted: false,
        }
    }

    #[cfg(test)]
    pub(crate) fn rank(&self) -> i32 {
        self.rank
    }

    pub(crate) fn prefill_computed(&mut self, loads: &LoadTracker, sample: PrefillSample) {
        if !self.counted || self.probe.fired {
            return;
        }
        if let PrefillSample::Anchored(tokens, prefill, tail, at) = sample {
            if !loads.prefill_anchored_at(self.rank, tokens, prefill, tail, at, Instant::now()) {
                self.probe.started = self.probe.started.filter(|_| self.probe.deferred);
                return;
            }
        } else if let PrefillSample::EngineInterval(tokens, start, end) = sample {
            loads.prefill_computed(self.rank, tokens, start, end);
        }
        (self.probe.started, self.probe.provisional, self.probe.fired) = (None, None, true);
    }

    /// Fills an armed probe's start from the writer's admission instant, if none is set yet.
    pub(crate) fn admitted_at(&mut self, at: Instant) {
        if let Some(slot @ None) = &mut self.probe.started {
            *slot = Some(at);
        }
    }

    pub(crate) fn commit_provisional(&mut self, loads: &LoadTracker) {
        if let Some((tokens, start, end)) = self.probe.provisional.take().filter(|_| self.counted) {
            self.probe.fired = loads.prefill_observed(self.rank, tokens, start, end);
        }
    }

    pub(crate) fn disarm_prefill_probe(&mut self) {
        self.probe.disarm();
    }

    pub(crate) fn count_prompt(
        &mut self,
        loads: &LoadTracker,
        request_id: &str,
        prompt_tokens: u32,
        cached_tokens: u32,
        now: Instant,
    ) {
        if !self.counted || self.prompt_counted || prompt_tokens == 0 {
            return;
        }
        if self.first {
            loads.first_output(self.rank, request_id, prompt_tokens, cached_tokens);
        }
        self.probe
            .first_output(loads, self.rank, prompt_tokens, cached_tokens, now);
        self.prompt_counted = true;
    }

    pub(crate) fn generated(&self, loads: &LoadTracker, tokens: u32, at: Instant) {
        if self.counted {
            loads.generated_at(self.rank, tokens, at);
        }
    }
}

/// Takes a request out of the tracker's queue when its stream ends, in case the engine never
/// started it; the request's stream holds one.
pub(crate) struct PendingGuard<S: WireState> {
    state: Arc<S>,
    request_id: Arc<str>,
}

impl<S: WireState> PendingGuard<S> {
    pub(crate) fn new(state: Arc<S>, request_id: &Arc<str>) -> Self {
        Self {
            state,
            request_id: Arc::clone(request_id),
        }
    }
}

impl<S: WireState> Drop for PendingGuard<S> {
    fn drop(&mut self) {
        self.state.shared().loads.finished(&self.request_id);
    }
}

fn drop_pending(inner: &mut Inner, request_id: &str) -> bool {
    if inner.pending_index.is_empty() {
        let Some(index) = inner
            .pending
            .iter()
            .position(|pending| &*pending.request_id == request_id)
        else {
            return false;
        };
        inner.pending.remove(index);
        inner.live_pending -= 1;
        return true;
    }
    let Some(seq) = inner.pending_index.remove(request_id) else {
        return false;
    };
    let offset = (seq - inner.pending_head) as usize;
    inner.pending[offset].active = false;
    inner.live_pending -= 1;
    if let Some(pos) = inner
        .duplicate_pending
        .iter()
        .position(|(id, _)| &**id == request_id)
    {
        if let Some((id, next_seq)) = inner.duplicate_pending.remove(pos) {
            inner.pending_index.insert(id, next_seq);
        }
    }
    trim_or_compact_pending(inner);
    true
}

fn trim_or_compact_pending(inner: &mut Inner) {
    while inner.pending.front().is_some_and(|pending| !pending.active) {
        inner.pending.pop_front();
        inner.pending_head += 1;
    }
    while inner.pending.back().is_some_and(|pending| !pending.active) {
        inner.pending.pop_back();
    }
    let dead = inner.pending.len() - inner.live_pending;
    if dead >= PENDING_COMPACT_SLACK && dead > inner.live_pending {
        compact_pending(inner);
    }
}

fn index_pending(
    pending_index: &mut FxHashMap<Arc<str>, u64>,
    duplicate_pending: &mut VecDeque<(Arc<str>, u64)>,
    request_id: &Arc<str>,
    seq: u64,
) {
    pending_index
        .entry(Arc::clone(request_id))
        .and_modify(|_| duplicate_pending.push_back((Arc::clone(request_id), seq)))
        .or_insert(seq);
}

fn compact_pending(inner: &mut Inner) {
    inner.pending.retain(|pending| pending.active);
    inner.pending_head = 0;
    inner.pending_index.clear();
    inner.duplicate_pending.clear();
    for (index, pending) in inner.pending.iter().enumerate() {
        index_pending(
            &mut inner.pending_index,
            &mut inner.duplicate_pending,
            &pending.request_id,
            index as u64,
        );
    }
}

#[cfg(test)]
#[path = "../tests/unit/load_tracker/tests.rs"]
mod tests;
