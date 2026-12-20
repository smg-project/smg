use std::{
    sync::Arc,
    time::{Duration, Instant},
};

use crate::{identity::basic::Worker, worker::WorkerLoadResponse};

/// Where a worker's load comes from at a tick. An engine that reports its
/// load on its KV-event stream is not asked for it again: in gRPC mode the
/// `GetLoads` poll is the fallback, for servicers that predate the pushed
/// record, for a stream that is down and for heartbeats that stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PollMode {
    Poll,
    Fallback,
    Suppressed,
}

impl PollMode {
    /// The `mode` label of `smg_engine_load_polls_total`.
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Poll => "poll",
            Self::Fallback => "fallback",
            Self::Suppressed => "skipped_fresh_push",
        }
    }
}

#[derive(Clone, Copy)]
pub struct PolledMember<'a> {
    pub worker: &'a Arc<dyn Worker>,
    pub answer: Option<&'a WorkerLoadResponse>,
    pub on_file: Option<&'a WorkerLoadResponse>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PolledRanks {
    pub newer: Vec<i32>,
    pub leaving: Vec<i32>,
}

#[derive(Clone, Copy)]
pub struct PolledReport<'a> {
    pub worker: &'a Arc<dyn Worker>,
    pub report: &'a WorkerLoadResponse,
    /// Does not read the answer's rank count: an answer short of its own count reads true.
    pub carries_rank_capacity: bool,
}

#[derive(Clone, Copy)]
pub struct GroupTick<'a> {
    pub workers: &'a [Arc<dyn Worker>],
    pub reports: &'a [PolledReport<'a>],
}

/// The collector calls record, report, report_empty and forget while holding its reports lock; a
/// sink called there neither calls the collector nor waits.
pub trait LoadSink: Send + Sync {
    fn record(
        &self,
        worker: &Arc<dyn Worker>,
        rank: i32,
        report: &WorkerLoadResponse,
        received_at: Instant,
        sampled_at: Instant,
    );

    fn poll_mode(&self, worker: &Arc<dyn Worker>, now: Instant, interval: Duration) -> PollMode;

    fn report(&self, answer: &[PolledMember<'_>], polled_at: Instant) -> PolledRanks;

    fn report_empty(&self, answer: &[PolledMember<'_>], polled_at: Instant) -> Vec<i32>;

    fn fetch_failed(&self, members: &[Arc<dyn Worker>], polled_at: Instant);

    /// Not said at the eviction of a worker whose URL holds another worker's report; a sink keying
    /// rows by worker, not URL, lets them go at the next worker's first record.
    fn forget(&self, worker: &Arc<dyn Worker>);

    /// The collector reset itself: it stopped its groups and dropped every
    /// load it published. It does so on three paths: at its start, after
    /// it lost registry events, and when its host stops it. What the sink
    /// derived from loads and cannot tie to a standing worker by itself is
    /// void: its verdicts and its rows. Just before this call the collector
    /// says [`Self::forget`] for every worker whose pushed report it held
    /// and that is no longer the registry's `Ready` worker at its URL. So a
    /// sink may keep what it knows of a stream, as the collector keeps the
    /// report of a pusher that stays. A stop says it for every worker whose
    /// pushed report the collector held, ahead of this call: no pusher's
    /// report outlives a stop. A polled worker that left while
    /// events were lost is never said: in a sink that keeps rows of its
    /// own, nothing of a polled worker outlives this call. A sink whose
    /// rows end with the write that removes their worker keeps them: no row
    /// of a worker that left stands there.
    ///
    /// A dropped collector says nothing: its drop stops its tasks and calls
    /// no sink. The host that drops a collector owns the sink too: it voids
    /// its store when it chooses, or it starts the next collector over the
    /// same sink, whose start says the reset.
    fn reset(&self);

    fn needs_loads(&self) -> bool {
        true
    }

    fn polls(&self, _worker: &dyn Worker) -> bool {
        true
    }

    fn tick(&self, _tick: &GroupTick<'_>) {}
}
