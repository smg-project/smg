use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

use super::port::ResyncReason;

/// Dispositions counted under `smg_kv_event_batches_total`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum KvBatchDisposition {
    Applied = 0,
    Snapshot = 1,
    Stale = 2,
    LoadOnly = 3,
    NotIndexed = 4,
}

impl KvBatchDisposition {
    pub const ALL: [Self; 5] = [
        Self::Applied,
        Self::Snapshot,
        Self::Stale,
        Self::LoadOnly,
        Self::NotIndexed,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Applied => "applied",
            Self::Snapshot => "snapshot",
            Self::Stale => "stale",
            Self::LoadOnly => "load_only",
            Self::NotIndexed => "not_indexed",
        }
    }
}

/// Gap outcomes counted under `smg_kv_event_gaps_total`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum KvGapOutcome {
    ReplayRequested = 0,
    UnrecoveredKept = 1,
    UnrecoveredCleared = 2,
}

impl KvGapOutcome {
    pub const ALL: [Self; 3] = [
        Self::ReplayRequested,
        Self::UnrecoveredKept,
        Self::UnrecoveredCleared,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ReplayRequested => "replay_requested",
            Self::UnrecoveredKept => "unrecovered_kept",
            Self::UnrecoveredCleared => "unrecovered_cleared",
        }
    }
}

const fn kv_stream_error_label(code: tonic::Code) -> &'static str {
    match code {
        tonic::Code::Ok => "ok",
        tonic::Code::Cancelled => "cancelled",
        tonic::Code::Unknown => "unknown",
        tonic::Code::InvalidArgument => "invalid_argument",
        tonic::Code::DeadlineExceeded => "deadline_exceeded",
        tonic::Code::NotFound => "not_found",
        tonic::Code::AlreadyExists => "already_exists",
        tonic::Code::PermissionDenied => "permission_denied",
        tonic::Code::ResourceExhausted => "resource_exhausted",
        tonic::Code::FailedPrecondition => "failed_precondition",
        tonic::Code::Aborted => "aborted",
        tonic::Code::OutOfRange => "out_of_range",
        tonic::Code::Unimplemented => "unimplemented",
        tonic::Code::Internal => "internal",
        tonic::Code::Unavailable => "unavailable",
        tonic::Code::DataLoss => "data_loss",
        tonic::Code::Unauthenticated => "unauthenticated",
    }
}

/// gRPC status code labels in [`KvEventTotals::stream_errors`] order.
pub const KV_STREAM_ERRORS: [&str; 17] = {
    let mut labels = [""; 17];
    let mut i = 0;
    while i < labels.len() {
        labels[i] = kv_stream_error_label(KV_STREAM_ERROR_CODES[i]);
        i += 1;
    }
    labels
};

pub const fn kv_stream_error_slot(code: tonic::Code) -> usize {
    match code {
        tonic::Code::Ok => 0,
        tonic::Code::Cancelled => 1,
        tonic::Code::Unknown => 2,
        tonic::Code::InvalidArgument => 3,
        tonic::Code::DeadlineExceeded => 4,
        tonic::Code::NotFound => 5,
        tonic::Code::AlreadyExists => 6,
        tonic::Code::PermissionDenied => 7,
        tonic::Code::ResourceExhausted => 8,
        tonic::Code::FailedPrecondition => 9,
        tonic::Code::Aborted => 10,
        tonic::Code::OutOfRange => 11,
        tonic::Code::Unimplemented => 12,
        tonic::Code::Internal => 13,
        tonic::Code::Unavailable => 14,
        tonic::Code::DataLoss => 15,
        tonic::Code::Unauthenticated => 16,
    }
}

const KV_STREAM_ERROR_CODES: [tonic::Code; 17] = [
    tonic::Code::Ok,
    tonic::Code::Cancelled,
    tonic::Code::Unknown,
    tonic::Code::InvalidArgument,
    tonic::Code::DeadlineExceeded,
    tonic::Code::NotFound,
    tonic::Code::AlreadyExists,
    tonic::Code::PermissionDenied,
    tonic::Code::ResourceExhausted,
    tonic::Code::FailedPrecondition,
    tonic::Code::Aborted,
    tonic::Code::OutOfRange,
    tonic::Code::Unimplemented,
    tonic::Code::Internal,
    tonic::Code::Unavailable,
    tonic::Code::DataLoss,
    tonic::Code::Unauthenticated,
];

/// Resync reasons in [`KvEventTotals::resyncs`] order; the first five are seeded at zero.
pub const KV_RESYNC_REASONS: [ResyncReason; 6] = [
    ResyncReason::OutOfRange,
    ResyncReason::DataLoss,
    ResyncReason::PublisherRestart,
    ResyncReason::GapCleared,
    ResyncReason::Snapshot,
    ResyncReason::SnapshotAbandoned,
];

const fn resync_slot(reason: ResyncReason) -> usize {
    match reason {
        ResyncReason::OutOfRange => 0,
        ResyncReason::DataLoss => 1,
        ResyncReason::PublisherRestart => 2,
        ResyncReason::GapCleared => 3,
        ResyncReason::Snapshot => 4,
        ResyncReason::SnapshotAbandoned => 5,
    }
}

const _: () = {
    let mut i = 0;
    while i < KvBatchDisposition::ALL.len() {
        assert!(KvBatchDisposition::ALL[i] as usize == i);
        i += 1;
    }
    let mut i = 0;
    while i < KvGapOutcome::ALL.len() {
        assert!(KvGapOutcome::ALL[i] as usize == i);
        i += 1;
    }
    let mut i = 0;
    while i < KV_RESYNC_REASONS.len() {
        assert!(resync_slot(KV_RESYNC_REASONS[i]) == i);
        i += 1;
    }
    let mut i = 0;
    while i < KV_STREAM_ERROR_CODES.len() {
        assert!(kv_stream_error_slot(KV_STREAM_ERROR_CODES[i]) == i);
        i += 1;
    }
};

/// Snapshot of a worker's KV event counters and availability state.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct KvEventTotals {
    pub events_subscribed: bool,
    pub unavailable: bool,
    pub batches: [u64; 5],
    pub resyncs: [u64; 6],
    pub member_joined_resyncs: u64,
    pub gaps: [u64; 3],
    pub missed_batches: u64,
    pub stream_errors: [u64; 17],
}

#[derive(Debug, Default)]
pub(crate) struct KvEventStats {
    events_subscribed: AtomicBool,
    unavailable: AtomicBool,
    batches: [AtomicU64; 5],
    resyncs: [AtomicU64; 6],
    member_joined_resyncs: AtomicU64,
    gaps: [AtomicU64; 3],
    missed_batches: AtomicU64,
    stream_errors: [AtomicU64; 17],
}

impl KvEventStats {
    pub(crate) fn init(&self, events: bool) {
        self.events_subscribed.store(events, Relaxed);
        self.unavailable.store(false, Relaxed);
    }

    pub(crate) fn clear_subscription(&self) {
        self.events_subscribed.store(false, Relaxed);
        self.unavailable.store(false, Relaxed);
    }

    pub(crate) fn set_unavailable(&self, unavailable: bool) {
        self.unavailable.store(unavailable, Relaxed);
    }

    pub(crate) fn record_batch(&self, disposition: KvBatchDisposition) {
        self.batches[disposition as usize].fetch_add(1, Relaxed);
    }

    pub(crate) fn record_resync(&self, reason: ResyncReason) {
        self.resyncs[resync_slot(reason)].fetch_add(1, Relaxed);
    }

    pub(crate) fn record_member_joined_resync(&self) {
        self.member_joined_resyncs.fetch_add(1, Relaxed);
    }

    pub(crate) fn record_gap(&self, outcome: KvGapOutcome, missed: u64) {
        self.gaps[outcome as usize].fetch_add(1, Relaxed);
        self.record_missed_batches(missed);
    }

    pub(crate) fn record_missed_batches(&self, missed: u64) {
        if missed > 0 {
            self.missed_batches.fetch_add(missed, Relaxed);
        }
    }

    pub(crate) fn record_stream_error(&self, code: tonic::Code) {
        self.stream_errors[kv_stream_error_slot(code)].fetch_add(1, Relaxed);
    }

    pub(crate) fn totals(&self) -> KvEventTotals {
        KvEventTotals {
            events_subscribed: self.events_subscribed.load(Relaxed),
            unavailable: self.unavailable.load(Relaxed),
            batches: self.batches.each_ref().map(|c| c.load(Relaxed)),
            resyncs: self.resyncs.each_ref().map(|c| c.load(Relaxed)),
            member_joined_resyncs: self.member_joined_resyncs.load(Relaxed),
            gaps: self.gaps.each_ref().map(|c| c.load(Relaxed)),
            missed_batches: self.missed_batches.load(Relaxed),
            stream_errors: self.stream_errors.each_ref().map(|c| c.load(Relaxed)),
        }
    }
}
