use std::{
    sync::Arc,
    time::{Duration, Instant},
};

use crate::{identity::basic::Worker, worker::WorkerLoadResponse};

/// Where a worker's load comes from at a tick. An engine that reports its
/// load on its KV-event stream is not asked again unless it needs recovery:
/// in gRPC mode the `GetLoads` poll is the fallback, for servicers that
/// predate the pushed record, a stream that is down, heartbeats that stopped,
/// and a gRPC worker whose own connection failed while its pushes stay fresh.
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

/// One polled member of an engine, as a poll's answer reaches the sink: the engine's one worker, or
/// one rank worker of a data-parallel engine.
#[derive(Clone, Copy)]
pub struct PolledMember<'a> {
    pub worker: &'a Arc<dyn Worker>,
    pub answer: Option<&'a WorkerLoadResponse>,
    pub on_file: Option<&'a WorkerLoadResponse>,
}

/// What a sink answers to one engine's poll, by rank number.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PolledRanks {
    pub newer: Vec<i32>,
    pub leaving: Vec<i32>,
}

/// One polled member's report in a batch of its group's answers.
#[derive(Clone, Copy)]
pub struct PolledReport<'a> {
    pub worker: &'a Arc<dyn Worker>,
    pub report: &'a WorkerLoadResponse,
    /// Does not read the answer's rank count: an answer short of its own count reads true.
    pub carries_rank_capacity: bool,
}

/// One batch of a group's answers at a tick: the group's workers the sink polls, and the reports of
/// the members that answered with rows, the stream's newer rows laid over them.
#[derive(Clone, Copy)]
pub struct GroupTick<'a> {
    pub workers: &'a [Arc<dyn Worker>],
    pub reports: &'a [PolledReport<'a>],
}

/// The collector calls record, report, report_empty and forget while holding its reports lock; a
/// sink called there neither calls the collector nor waits.
pub trait LoadSink: Send + Sync {
    /// A record pushed on the worker's stream for `rank`, received at `received_at`.
    fn record(
        &self,
        worker: &Arc<dyn Worker>,
        rank: i32,
        report: &WorkerLoadResponse,
        received_at: Instant,
        sampled_at: Instant,
    );

    /// The poll decision for the worker at `now` under the tick's `interval`.
    fn poll_mode(&self, worker: &Arc<dyn Worker>, now: Instant, interval: Duration) -> PollMode;

    /// One engine's answer to the poll asked at `polled_at`, whole: its polled members, at least
    /// one of which brought a row. A gRPC rank is polled as an engine of its own, here and below.
    fn report(&self, answer: &[PolledMember<'_>], polled_at: Instant) -> PolledRanks;

    /// One engine's answer with no row for any of its polled members, a member whose own fetch
    /// failed among them.
    fn report_empty(&self, answer: &[PolledMember<'_>], polled_at: Instant) -> Vec<i32>;

    /// The fetch of one engine failed: no answer for any polled member of the poll asked at
    /// `polled_at`.
    fn fetch_failed(&self, members: &[Arc<dyn Worker>], polled_at: Instant);

    /// Not said at the eviction of a worker whose URL holds another worker's report; a sink keying
    /// rows by worker, not URL, lets them go at the next worker's first record.
    fn forget(&self, worker: &Arc<dyn Worker>);

    /// At start, after lost registry events and at stop, the collector dropped every load it
    /// published; what the sink derived and cannot tie to a standing worker is void. Just before,
    /// [`Self::forget`] is said for each pusher no longer `Ready` at its URL (at a stop, for every
    /// pusher), never for a polled worker that left. A dropped collector calls no sink.
    fn reset(&self);

    /// Whether a reader wants worker loads, asked by a collector that is told to fetch them on
    /// demand alone.
    fn needs_loads(&self) -> bool {
        true
    }

    /// Whether the collector asks `worker` for its load.
    fn polls(&self, _worker: &dyn Worker) -> bool {
        true
    }

    /// Whether a reader wants load state for `worker` specifically when `needs_loads` is `false`.
    fn worker_needs_loads(&self, _worker: &dyn Worker) -> bool {
        false
    }

    /// A batch of a group's answers ([`GroupTick`]).
    fn tick(&self, _tick: &GroupTick<'_>) {}
}
