//! The monitor's own sink of the load port: the receipts of the pushed
//! records and the poll decision they give, the overload verdict written on
//! the registry's worker, the cache of rank loads, and the trim of what the
//! routing side booked. [`WorkerMonitor::new`](super::WorkerMonitor::new)
//! builds it over the registry and the routing side it is handed.

use std::{
    borrow::Cow,
    collections::BTreeMap,
    sync::Arc,
    time::{Duration, Instant},
};

use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use tracing::warn;

use super::{dp_rank_token_loads, LoadConsumer, MergedPoll, PushedFile, WorkerLoadManager};
use crate::{
    health::overload::{log_overload_edge, OverloadReading},
    identity::basic::Worker,
    load::port::{GroupTick, LoadSink, PollMode, PolledMember, PolledRanks},
    registry::{Generation, WorkerRegistry},
    worker::WorkerLoadResponse,
};

/// Per-worker stream receipt state: the last receipt instant per pushing rank
/// plus any live rank IDs confirmed by verified polls that must also push
/// freshly before polling can be suppressed.
#[derive(Default)]
struct WorkerReceipts {
    pushed_at: BTreeMap<i32, Instant>,
    confirmed: Vec<i32>,
}

pub(super) struct ClassicLoadSink<G> {
    worker_registry: Arc<WorkerRegistry<G>>,
    load_consumer: Arc<dyn LoadConsumer>,
    worker_load_manager: Arc<WorkerLoadManager>,
    /// Per-URL receipt and poll-confirmed rank state read by [`PollMode`].
    pushed_at: Mutex<FxHashMap<String, WorkerReceipts>>,
}

impl<G: Generation> ClassicLoadSink<G> {
    pub(super) fn new(
        worker_registry: Arc<WorkerRegistry<G>>,
        load_consumer: Arc<dyn LoadConsumer>,
        worker_load_manager: Arc<WorkerLoadManager>,
    ) -> Self {
        Self {
            worker_registry,
            load_consumer,
            worker_load_manager,
            pushed_at: Mutex::new(FxHashMap::default()),
        }
    }

    pub(super) fn has_overload_writer(&self) -> bool {
        self.load_consumer.overload_writer().is_some()
    }

    pub(super) fn version(&self) -> Option<(u64, u64)> {
        self.load_consumer.overload_writer()?.version()
    }

    /// Records the latest receipt instant for `(url, rank)` without re-evaluating
    /// overload verdicts; used directly when rejecting stale/out-of-order pushes
    /// so stream liveness stays fresh without double-counting healthy readings.
    pub(super) fn touch_receipt(&self, url: &str, rank: i32, received_at: Instant) {
        // The receipt proves the stream works regardless of the engine's clock.
        // Copy the key only for the first record.
        let mut receipts = self.pushed_at.lock();
        if let Some(entry) = receipts.get_mut(url) {
            entry.pushed_at.insert(rank, received_at);
        } else {
            receipts.insert(
                url.to_string(),
                WorkerReceipts {
                    pushed_at: BTreeMap::from([(rank, received_at)]),
                    confirmed: Vec::new(),
                },
            );
        }
    }

    /// Syncs the verified poll-confirmed rank IDs for `url` so sibling pushes
    /// cannot suppress fallback polling while a confirmed rank has no receipt.
    pub(super) fn sync_confirmed_ranks(&self, url: &str, ranks: &[i32]) {
        let mut receipts = self.pushed_at.lock();
        if ranks.is_empty() {
            if let Some(entry) = receipts.get_mut(url) {
                entry.confirmed.clear();
                if entry.pushed_at.is_empty() {
                    receipts.remove(url);
                }
            }
            return;
        }
        if let Some(entry) = receipts.get_mut(url) {
            entry.confirmed.clear();
            entry.confirmed.extend_from_slice(ranks);
        } else {
            receipts.insert(
                url.to_string(),
                WorkerReceipts {
                    pushed_at: BTreeMap::new(),
                    confirmed: ranks.to_vec(),
                },
            );
        }
    }

    pub(super) fn record_at(
        &self,
        worker: &Arc<dyn Worker>,
        rank: i32,
        report: &WorkerLoadResponse,
        received_at: Instant,
        version: Option<(u64, u64)>,
    ) {
        self.touch_receipt(worker.url(), rank, received_at);
        self.apply_overload_verdict(worker, Some(report), "pushed record", version);
    }

    // A poll reads the rows a push's verdict reads, under either sink. A
    // report made entirely of pushes has already voted in `record_at`. The
    // default sink judges it again if the poll took a row out of the rows
    // that vote read. A writer does not: it would count one push twice.
    pub(super) fn judge_poll(
        &self,
        worker: &Arc<dyn Worker>,
        report: &WorkerLoadResponse,
        file: Option<&PushedFile>,
        merged: &MergedPoll,
        version: Option<(u64, u64)>,
    ) {
        let rejudge = version.is_none() && merged.dropped_from_verdict;
        if merged.superseded {
            if rejudge {
                if let Some(file) = file {
                    let reading = file.for_verdict(&file.report, version);
                    self.apply_overload_verdict(worker, Some(&reading), "poll", version);
                }
            }
            return;
        }
        if merged.pushed == report.loads.len() && !rejudge {
            return;
        }
        let reading = match file {
            Some(file) if merged.pushed > 0 => file.for_verdict(report, version),
            _ => Cow::Borrowed(report),
        };
        self.apply_overload_verdict(worker, Some(&reading), "poll", version);
    }

    /// A missing report clears the default sink's veto. A host that writes
    /// its own verdicts needs a reading to change one.
    fn apply_overload_verdict(
        &self,
        worker: &Arc<dyn Worker>,
        load: Option<&WorkerLoadResponse>,
        source: &'static str,
        version: Option<(u64, u64)>,
    ) {
        let overload = worker.metadata().overload;
        if !overload.is_enabled() {
            return;
        }
        let verdict = load.is_some_and(|load| overload.is_overloaded(load));
        let changed = match self.load_consumer.overload_writer() {
            Some(writer) => version.is_some_and(|v| writer.write(worker, verdict, v)),
            None => self.worker_registry.set_worker_overloaded(worker, verdict),
        };
        if !changed {
            return;
        }
        let reading = OverloadReading {
            waiting_requests: load.map_or(0, WorkerLoadResponse::total_waiting_reqs),
            kv_pressure: load.map_or(0.0, WorkerLoadResponse::effective_kv_pressure),
            thresholds: overload,
        };
        log_overload_edge(worker.as_ref(), verdict, &reading, source);
    }

    /// The poll decision for `url` at `now` from the receipt times of its
    /// pushed records: none on file polls, a record within `interval` on
    /// every pushing rank suppresses the poll, an older one on any rank
    /// falls back to it.
    pub(super) fn poll_mode_of(&self, url: &str, now: Instant, interval: Duration) -> PollMode {
        let pushed = self.pushed_at.lock();
        match pushed.get(url) {
            Some(entry) if !entry.pushed_at.is_empty() => {
                let all_confirmed = entry
                    .confirmed
                    .iter()
                    .all(|rank| entry.pushed_at.contains_key(rank));
                let fresh = all_confirmed
                    && entry
                        .pushed_at
                        .values()
                        .all(|&at| now.saturating_duration_since(at) < interval);
                if fresh {
                    PollMode::Suppressed
                } else {
                    PollMode::Fallback
                }
            }
            _ => PollMode::Poll,
        }
    }

    /// Heartbeats can name only the last active rank. A quiet rank's old
    /// receipt keeps fallback polls running until that rank pushes again.
    /// Polls refresh only ranks already on file, since a rank that never
    /// pushed has no receipt to age. A rank worker holds only its own rank.
    ///
    /// Mark pushes since the poll started and omissions from a complete
    /// listing. The collector checks the version before dropping a row.
    pub(super) fn merge(
        &self,
        url: &str,
        load: &WorkerLoadResponse,
        on_file: Option<&WorkerLoadResponse>,
        polled_at: Instant,
        ranks: &mut PolledRanks,
    ) {
        // A rollup from a gateway registered as a worker is keyed by
        // downstream worker, not by rank: its entries all say rank 0 and
        // would collapse into one slot (the DP cache applies the same
        // guard).
        if !load.ranks_are_dp_ranks() {
            return;
        }
        let Some(report) = on_file else {
            return;
        };
        // A backend-wide gauge has no token capacity. A short answer may
        // feed the rank cache but cannot establish that a rank left.
        let lists_ranks = if load.loads.is_empty() {
            load.dp_rank_count <= 0
        } else {
            load.has_absolute_token_data() && load.lists_every_rank()
        };
        let pushed_at = self.pushed_at.lock();
        let receipts = pushed_at.get(url).map(|entry| &entry.pushed_at);
        for row in &report.loads {
            let pushed_since = receipts
                .and_then(|times| times.get(&row.dp_rank))
                .is_some_and(|&at| at >= polled_at);
            if pushed_since {
                ranks.newer.push(row.dp_rank);
            } else if lists_ranks && !load.loads.iter().any(|entry| entry.dp_rank == row.dp_rank) {
                ranks.leaving.push(row.dp_rank);
            }
        }
    }

    /// A poll from an older term or policy can omit a row that survives.
    /// Only the final file tells us which receipts can go.
    pub(super) fn retain_receipts(&self, url: &str, report: &WorkerLoadResponse) {
        let mut receipts = self.pushed_at.lock();
        if let Some(entry) = receipts.get_mut(url) {
            entry.pushed_at.retain(|rank, _| {
                report
                    .loads
                    .binary_search_by_key(rank, |row| row.dp_rank)
                    .is_ok()
            });
            if entry.pushed_at.is_empty() && entry.confirmed.is_empty() {
                receipts.remove(url);
            }
        }
    }

    /// Whether a receipt of `rank` stands for `url`, for the cases.
    #[cfg(test)]
    pub(super) fn has_receipt(&self, url: &str, rank: i32) -> bool {
        self.pushed_at
            .lock()
            .get(url)
            .is_some_and(|entry| entry.pushed_at.contains_key(&rank))
    }

    /// One polled member of an engine's answer: rows are merged, an answer
    /// without a row retracts unless it counts ranks, and either that or a
    /// failed fetch clears the default sink's overload veto.
    fn member(&self, member: &PolledMember<'_>, polled_at: Instant, ranks: &mut PolledRanks) {
        let worker = member.worker;
        let url = worker.url();
        match member.answer {
            Some(load) => {
                self.merge(url, load, member.on_file, polled_at, ranks);
                if !load.loads.is_empty() {
                    return;
                }
                self.apply_overload_verdict(worker, None, "poll", None);
                // A failed fetch keeps the last usable counts. An explicit
                // empty answer must not leave an idle rank selectable.
                if let Some(rank) = worker.dp_rank() {
                    self.worker_load_manager.remove_rank(url, rank);
                } else {
                    self.worker_load_manager.remove_worker(url);
                }
            }
            None => self.apply_overload_verdict(worker, None, "poll", None),
        }
    }
}

/// Whether two handles count their requests on one runtime: a same-URL
/// `replace()` hands the worker that comes the runtime of the handle that
/// leaves, and a worker registered anew counts on its own.
fn counts_on_one_runtime(a: &dyn Worker, b: &dyn Worker) -> bool {
    matches!(
        (a.runtime_state(), b.runtime_state()),
        (Some(one), Some(other)) if Arc::ptr_eq(&one, &other)
    )
}

impl<G: Generation> LoadSink for ClassicLoadSink<G> {
    fn record(
        &self,
        worker: &Arc<dyn Worker>,
        rank: i32,
        report: &WorkerLoadResponse,
        received_at: Instant,
        _sampled_at: Instant,
    ) {
        self.record_at(worker, rank, report, received_at, self.version());
    }

    fn poll_mode(&self, worker: &Arc<dyn Worker>, now: Instant, interval: Duration) -> PollMode {
        self.poll_mode_of(worker.url(), now, interval)
    }

    fn report(&self, answer: &[PolledMember<'_>], polled_at: Instant) -> PolledRanks {
        let mut ranks = PolledRanks::default();
        for member in answer {
            self.member(member, polled_at, &mut ranks);
        }
        ranks
    }

    fn report_empty(&self, answer: &[PolledMember<'_>], polled_at: Instant) -> Vec<i32> {
        self.report(answer, polled_at).leaving
    }

    fn fetch_failed(&self, members: &[Arc<dyn Worker>], _polled_at: Instant) {
        for worker in members {
            self.apply_overload_verdict(worker, None, "poll", None);
        }
    }

    fn forget(&self, worker: &Arc<dyn Worker>) {
        let url = worker.url();
        if self.load_consumer.overload_writer().is_none() {
            self.worker_registry.set_worker_overloaded(worker, false);
        }
        self.worker_load_manager.remove_worker(url);
        // The receipts go with the worker: a replacement is polled until
        // its own stream pushes.
        self.pushed_at.lock().remove(url);
    }

    fn reset(&self) {
        self.worker_load_manager.clear();
        if self.load_consumer.overload_writer().is_some() {
            return;
        }
        // The feed that would clear the vetoes is being torn down: fail open,
        // but say so — a wiped gauge is otherwise indistinguishable from a
        // genuine recovery. With no thresholds anywhere no flag was ever
        // written, so this clears nothing and stays silent. The line keeps
        // the monitor's log target. The receipts stay: the collector said
        // `forget` for every pusher an event it lost would have evicted,
        // and a worker that stays is polled again once its receipt is
        // older than a tick.
        let cleared = self.worker_registry.clear_all_overload_flags();
        if cleared > 0 {
            warn!(
                target: "smg_worker::load::monitor",
                vetoes_cleared = cleared,
                "Overload vetoes cleared with the load feed; every worker is routable again \
                 until its next poll"
            );
        }
    }

    fn needs_loads(&self) -> bool {
        self.load_consumer.needs_loads()
    }

    fn polls(&self, worker: &dyn Worker) -> bool {
        self.load_consumer.polls(worker)
    }

    fn tick(&self, tick: &GroupTick<'_>) {
        // The poll is also the reconciliation tick: each policy trims what it
        // booked on a worker to the requests the router still holds there,
        // the safety net behind the load guard's completion report. It runs
        // for every worker, polled or served by its stream, whether or not a
        // fetch succeeded; the live count is the router's. A handle that
        // left a URL where another worker counts on its own now is the one
        // it skips.
        for worker in tick.workers {
            // What is booked is kept by URL. Where the registry holds
            // another worker at this URL, the count of the handle that left
            // need not be that worker's. One registered anew counts on a
            // runtime of its own and is trimmed at its own tick: the handle
            // is skipped. A `replace()` hands the worker that comes the
            // runtime of the handle that leaves: the handle's count is the
            // live one, and it trims as before.
            if self
                .worker_registry
                .get_by_url(worker.url())
                .is_some_and(|held| {
                    !Arc::ptr_eq(&held, worker)
                        && !counts_on_one_runtime(held.as_ref(), worker.as_ref())
                })
            {
                continue;
            }
            self.load_consumer.reconcile_in_flight(worker.as_ref());
        }
        self.update_rank_cache(tick);
    }
}

impl<G: Generation> ClassicLoadSink<G> {
    fn update_rank_cache(&self, tick: &GroupTick<'_>) {
        // The DP cache deliberately keeps last-known-good entries so routing
        // decisions still have a hint to fall back to when the upstream is
        // briefly unreachable.
        if tick.reports.is_empty() {
            return;
        }
        let mut group_dp_loads = Vec::new();
        let mut dp_evict: Vec<String> = Vec::new();
        for polled in tick.reports {
            // The rank counts are laid by URL. A worker the registry no
            // longer holds at its URL lays none there: its eviction clears
            // them. A removal can land between this test and
            // `update_dp_loads` below, since this road holds no lock the
            // eviction takes: the counts name the worker that laid them, so
            // the next worker registered at the URL is given no rank by them.
            if !self.worker_registry.is_current_handle(polled.worker) {
                continue;
            }
            // Only feed the DP-rank cache from responses that carry real
            // absolute per-rank token counts. Ratio-only snapshots,
            // which would otherwise poison with a fake `{0: 0}`
            // entry and collapse DP routing onto rank 0.
            //
            // A fleet rollup from a gateway worker is keyed by downstream
            // worker, not by rank, so its repeated `dp_rank: 0` entries
            // would overwrite each other down to a single bogus rank.
            if polled.carries_rank_capacity {
                group_dp_loads.push((polled.worker, dp_rank_token_loads(polled.report)));
            } else {
                dp_evict.push(polled.worker.url().to_string());
            }
        }
        self.worker_load_manager.update_dp_loads(group_dp_loads);
        if !dp_evict.is_empty() {
            self.worker_load_manager.remove_workers(&dp_evict);
        }
    }
}
