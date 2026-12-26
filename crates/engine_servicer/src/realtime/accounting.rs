//! Atomic, lock-free accounting and RAII resource guards for bounded native Realtime sessions.
//!
//! Counters (`open_slots`, `pending_opens`, `processing_utterances`, `backlog_ms`,
//! `buffered_bytes`) use `AcqRel`/`Acquire` atomics with lock-free per-field reads (no cross-field
//! snapshot mutex). Count transitions and audio dead-band crossings bump the shared `LoadSignal`
//! for `load_stream` (coalesced by its 20 ms minimum gap, plus idle heartbeats); Prometheus gauges
//! are sampled at scrape time. Every reservation returns an RAII guard whose `Drop` subtracts the
//! exact amount on any exit.

use std::sync::{
    atomic::{AtomicU32, AtomicU64, Ordering},
    Arc,
};

use engine_zmq_client::LoadSignal;
use smg_grpc_client::common_proto as common;

/// `EngineLoad.values` entry name for currently admitted realtime sessions holding a slot.
pub const LOAD_VALUE_OPEN_SLOTS: &str = "realtime_open_slots";
/// `EngineLoad.values` entry name for streams waiting to complete initial `OpenSession` admission.
pub const LOAD_VALUE_PENDING_OPENS: &str = "realtime_pending_opens";
/// `EngineLoad.values` entry name for committed utterances currently executing in the backend.
pub const LOAD_VALUE_PROCESSING_UTTERANCES: &str = "realtime_processing_utterances";
/// `EngineLoad.values` entry name for queued and in-flight audio duration in milliseconds.
pub const LOAD_VALUE_BACKLOG_MS: &str = "realtime_backlog_ms";
/// `EngineLoad.values` entry name for aggregate reserved PCM audio bytes across open sessions.
pub const LOAD_VALUE_BUFFERED_BYTES: &str = "realtime_buffered_bytes";
/// `EngineLoad.values` entry name for the worker's configured realtime session slot cap.
pub const LOAD_VALUE_MAX_SESSIONS: &str = "realtime_max_sessions";

pub(crate) const LOAD_BUFFERED_BYTES_ABS_STEP: u64 = 32_768;
pub(crate) const LOAD_BUFFERED_BYTES_FLOOR: u64 = 8_192;
pub(crate) const LOAD_BACKLOG_MS_ABS_STEP: u64 = 1_000;
pub(crate) const LOAD_BACKLOG_MS_FLOOR: u64 = 250;
const LOAD_AUDIO_REL_STEP: f64 = 0.10;

/// Returns `true` on `0.0 <-> >0.0` or when moving by at least `min(abs_step, max(10%, floor))`.
///
/// `load_stream` coalesces updates within 20 ms; exact zero edges preserve backlog-empty signals.
pub(crate) fn metric_crossed_deadband(prev: f64, next: f64, abs_step: f64, floor: f64) -> bool {
    if prev.is_nan() || next.is_nan() {
        return prev.to_bits() != next.to_bits();
    }
    if prev == next {
        return false;
    }
    if prev == 0.0 || next == 0.0 {
        return true;
    }
    let delta = (next - prev).abs();
    let threshold = abs_step.min((LOAD_AUDIO_REL_STEP * prev.abs().max(next.abs())).max(floor));
    delta >= threshold
}

fn maybe_bump_axis(counter: &AtomicU64, last: &AtomicU64, abs_step: u64, floor: u64) -> bool {
    let mut prev = last.load(Ordering::Acquire);
    let mut bumped = false;
    loop {
        let cur = counter.load(Ordering::Acquire);
        if !metric_crossed_deadband(prev as f64, cur as f64, abs_step as f64, floor as f64) {
            return bumped;
        }
        match last.compare_exchange_weak(prev, cur, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => {
                bumped = true;
                if counter.load(Ordering::Acquire) == cur {
                    return true;
                }
                prev = cur;
            }
            Err(observed) => prev = observed,
        }
    }
}

/// Lock-free point-in-time reading of a servicer's realtime session accounting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RealtimeAccountingSnapshot {
    pub open_slots: u32,
    pub pending_opens: u32,
    pub processing_utterances: u32,
    pub backlog_ms: u64,
    pub buffered_bytes: u64,
    pub max_sessions: u32,
    pub max_aggregate_buffered_bytes: u64,
}

impl RealtimeAccountingSnapshot {
    /// Returns `true` when no slots, pending opens, active utterances, audio backlog, or buffered
    /// bytes remain.
    #[must_use]
    pub const fn is_zero(&self) -> bool {
        self.open_slots == 0
            && self.pending_opens == 0
            && self.processing_utterances == 0
            && self.backlog_ms == 0
            && self.buffered_bytes == 0
    }
}

struct Inner {
    max_sessions: u32,
    max_aggregate_buffered_bytes: u64,
    open_slots: AtomicU32,
    pending_opens: AtomicU32,
    processing_utterances: AtomicU32,
    backlog_ms: AtomicU64,
    buffered_bytes: AtomicU64,
    last_signaled_bytes: AtomicU64,
    last_signaled_ms: AtomicU64,
    load_signal: LoadSignal,
}

impl Inner {
    fn bump_count(&self) {
        self.last_signaled_bytes.store(
            self.buffered_bytes.load(Ordering::Acquire),
            Ordering::Release,
        );
        self.last_signaled_ms
            .store(self.backlog_ms.load(Ordering::Acquire), Ordering::Release);
        self.load_signal.bump();
    }

    fn maybe_bump_audio(&self) {
        let bytes_bumped = maybe_bump_axis(
            &self.buffered_bytes,
            &self.last_signaled_bytes,
            LOAD_BUFFERED_BYTES_ABS_STEP,
            LOAD_BUFFERED_BYTES_FLOOR,
        );
        let ms_bumped = maybe_bump_axis(
            &self.backlog_ms,
            &self.last_signaled_ms,
            LOAD_BACKLOG_MS_ABS_STEP,
            LOAD_BACKLOG_MS_FLOOR,
        );
        if bytes_bumped || ms_bumped {
            self.load_signal.bump();
        }
    }
}

/// Shared, lock-free accounting and admission caps for one realtime session driver.
#[derive(Clone)]
pub struct RealtimeAccounting {
    inner: Arc<Inner>,
}

impl std::fmt::Debug for RealtimeAccounting {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RealtimeAccounting")
            .field("snapshot", &self.snapshot())
            .finish()
    }
}

impl RealtimeAccounting {
    pub(crate) fn new(
        max_sessions: u32,
        max_aggregate_buffered_bytes: u64,
        load_signal: LoadSignal,
    ) -> Self {
        Self {
            inner: Arc::new(Inner {
                max_sessions,
                max_aggregate_buffered_bytes,
                open_slots: AtomicU32::new(0),
                pending_opens: AtomicU32::new(0),
                processing_utterances: AtomicU32::new(0),
                backlog_ms: AtomicU64::new(0),
                buffered_bytes: AtomicU64::new(0),
                last_signaled_bytes: AtomicU64::new(0),
                last_signaled_ms: AtomicU64::new(0),
                load_signal,
            }),
        }
    }

    /// Read all counters without locking.
    #[must_use]
    pub fn snapshot(&self) -> RealtimeAccountingSnapshot {
        RealtimeAccountingSnapshot {
            open_slots: self.inner.open_slots.load(Ordering::Acquire),
            pending_opens: self.inner.pending_opens.load(Ordering::Acquire),
            processing_utterances: self.inner.processing_utterances.load(Ordering::Acquire),
            backlog_ms: self.inner.backlog_ms.load(Ordering::Acquire),
            buffered_bytes: self.inner.buffered_bytes.load(Ordering::Acquire),
            max_sessions: self.inner.max_sessions,
            max_aggregate_buffered_bytes: self.inner.max_aggregate_buffered_bytes,
        }
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) fn load_signal(&self) -> &LoadSignal {
        &self.inner.load_signal
    }

    pub(crate) fn enter_pending_open(&self) -> PendingOpenGuard {
        self.inner.pending_opens.fetch_add(1, Ordering::AcqRel);
        self.inner.bump_count();
        PendingOpenGuard {
            inner: Arc::clone(&self.inner),
            active: true,
        }
    }

    /// Atomically claim one slot up to `max_sessions`.
    pub(crate) fn try_acquire_slot(&self) -> Option<SlotGuard> {
        let mut current = self.inner.open_slots.load(Ordering::Acquire);
        loop {
            if current >= self.inner.max_sessions {
                return None;
            }
            let next = current + 1;
            match self.inner.open_slots.compare_exchange_weak(
                current,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    self.inner.bump_count();
                    return Some(SlotGuard {
                        inner: Arc::clone(&self.inner),
                    });
                }
                Err(observed) => current = observed,
            }
        }
    }

    pub(crate) fn enter_processing(&self) -> ProcessingGuard {
        self.inner
            .processing_utterances
            .fetch_add(1, Ordering::AcqRel);
        self.inner.bump_count();
        ProcessingGuard {
            inner: Arc::clone(&self.inner),
        }
    }

    pub(crate) fn empty_audio_reservation(&self) -> AudioReservation {
        AudioReservation {
            inner: Arc::clone(&self.inner),
            bytes: 0,
            audio_ms: 0,
        }
    }
}

/// RAII guard for one pre-open session stream; decrements `pending_opens` exactly once on drop.
pub(crate) struct PendingOpenGuard {
    inner: Arc<Inner>,
    active: bool,
}

impl PendingOpenGuard {
    pub(crate) fn release(mut self) {
        if self.active {
            self.active = false;
            self.inner.pending_opens.fetch_sub(1, Ordering::AcqRel);
            self.inner.bump_count();
        }
    }
}

impl Drop for PendingOpenGuard {
    fn drop(&mut self) {
        if self.active {
            self.active = false;
            self.inner.pending_opens.fetch_sub(1, Ordering::AcqRel);
            self.inner.bump_count();
        }
    }
}

/// RAII guard for one admitted realtime session slot; decrements `open_slots` once on drop.
pub(crate) struct SlotGuard {
    inner: Arc<Inner>,
}

impl Drop for SlotGuard {
    fn drop(&mut self) {
        self.inner.open_slots.fetch_sub(1, Ordering::AcqRel);
        self.inner.bump_count();
    }
}

/// RAII guard for one committed utterance executing in the backend.
pub(crate) struct ProcessingGuard {
    inner: Arc<Inner>,
}

impl Drop for ProcessingGuard {
    fn drop(&mut self) {
        self.inner
            .processing_utterances
            .fetch_sub(1, Ordering::AcqRel);
        self.inner.bump_count();
    }
}

/// Exclusive per-generation reservation against the worker-wide aggregate PCM byte cap and audio
/// backlog counter. Releases any remaining reservation on drop.
pub(crate) struct AudioReservation {
    inner: Arc<Inner>,
    bytes: u64,
    audio_ms: u64,
}

impl AudioReservation {
    pub(crate) const fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Move all reserved bytes and audio duration from `other` into `self` without altering global
    /// counters.
    pub(crate) fn absorb(&mut self, mut other: Self) {
        debug_assert!(Arc::ptr_eq(&self.inner, &other.inner));
        self.bytes = self.bytes.saturating_add(other.bytes);
        self.audio_ms = self.audio_ms.saturating_add(other.audio_ms);
        other.bytes = 0;
        other.audio_ms = 0;
    }

    /// Atomically reserve `add_bytes` against `max_aggregate_buffered_bytes` and add `add_ms` to
    /// `backlog_ms`. Returns `false` without mutating either counter when the aggregate byte cap
    /// would be exceeded.
    pub(crate) fn try_reserve(&mut self, add_bytes: u64, add_ms: u32) -> bool {
        let mut current = self.inner.buffered_bytes.load(Ordering::Acquire);
        loop {
            let Some(next) = current.checked_add(add_bytes) else {
                return false;
            };
            if next > self.inner.max_aggregate_buffered_bytes {
                return false;
            }
            match self.inner.buffered_bytes.compare_exchange_weak(
                current,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(observed) => current = observed,
            }
        }
        let add_ms = u64::from(add_ms);
        if add_ms > 0 {
            self.inner.backlog_ms.fetch_add(add_ms, Ordering::AcqRel);
        }
        self.bytes += add_bytes;
        self.audio_ms += add_ms;
        if add_bytes > 0 || add_ms > 0 {
            self.inner.maybe_bump_audio();
        }
        true
    }

    /// Release up to `bytes` and `audio_ms` from this reservation, clamping to what it holds.
    pub(crate) fn release(&mut self, bytes: u64, audio_ms: u32) {
        let drop_bytes = bytes.min(self.bytes);
        let drop_ms = u64::from(audio_ms).min(self.audio_ms);
        if drop_bytes > 0 {
            self.bytes -= drop_bytes;
            self.inner
                .buffered_bytes
                .fetch_sub(drop_bytes, Ordering::AcqRel);
        }
        if drop_ms > 0 {
            self.audio_ms -= drop_ms;
            self.inner.backlog_ms.fetch_sub(drop_ms, Ordering::AcqRel);
        }
        if drop_bytes > 0 || drop_ms > 0 {
            self.inner.maybe_bump_audio();
        }
    }

    pub(crate) fn release_all(&mut self) {
        let drop_bytes = self.bytes;
        let drop_ms = self.audio_ms;
        if drop_bytes > 0 {
            self.bytes = 0;
            self.inner
                .buffered_bytes
                .fetch_sub(drop_bytes, Ordering::AcqRel);
        }
        if drop_ms > 0 {
            self.audio_ms = 0;
            self.inner.backlog_ms.fetch_sub(drop_ms, Ordering::AcqRel);
        }
        if drop_bytes > 0 || drop_ms > 0 {
            self.inner.maybe_bump_audio();
        }
    }
}

impl Drop for AudioReservation {
    fn drop(&mut self) {
        self.release_all();
    }
}

/// Append worker-wide realtime accounting entries onto an `EngineLoad` or `SchedulerLoad`
/// `values` list in deterministic order without duplicating existing names.
///
/// Leaving this uncalled on servicers without a realtime backend keeps unary-only wire records
/// unchanged.
pub(crate) fn append_load_values(
    values: &mut Vec<common::NamedValue>,
    snapshot: &RealtimeAccountingSnapshot,
) {
    let entries = [
        (
            LOAD_VALUE_OPEN_SLOTS,
            "sessions",
            f64::from(snapshot.open_slots),
        ),
        (
            LOAD_VALUE_PENDING_OPENS,
            "sessions",
            f64::from(snapshot.pending_opens),
        ),
        (
            LOAD_VALUE_PROCESSING_UTTERANCES,
            "utterances",
            f64::from(snapshot.processing_utterances),
        ),
        (LOAD_VALUE_BACKLOG_MS, "ms", snapshot.backlog_ms as f64),
        (
            LOAD_VALUE_BUFFERED_BYTES,
            "bytes",
            snapshot.buffered_bytes as f64,
        ),
        (
            LOAD_VALUE_MAX_SESSIONS,
            "sessions",
            f64::from(snapshot.max_sessions),
        ),
    ];
    values.reserve(entries.len());
    for (name, unit, value) in entries {
        if !values.iter().any(|existing| existing.name == name) {
            values.push(common::NamedValue {
                name: name.to_string(),
                unit: unit.to_string(),
                value,
                age_ms: None,
            });
        }
    }
}
