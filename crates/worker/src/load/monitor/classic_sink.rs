use std::{
    borrow::Cow,
    collections::BTreeMap,
    sync::{Arc, Weak},
    time::{Duration, Instant},
};

use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use tracing::warn;

use super::{
    dp_rank_token_loads, LoadConsumer, MergedPoll, PollStamp, PushedFile, WorkerLoadManager,
};
use crate::{
    health::overload::{log_overload_edge, OverloadReading},
    identity::basic::Worker,
    load::port::{GroupTick, LoadSink, PollMode, PolledMember, PolledRanks},
    registry::{Generation, WorkerRegistry},
    worker::WorkerLoadResponse,
};

struct PushedReceipts {
    worker: Weak<dyn Worker>,
    ranks: BTreeMap<i32, PollStamp>,
}

impl PushedReceipts {
    fn new(worker: &Arc<dyn Worker>, rank: i32, stamp: PollStamp) -> Self {
        Self {
            worker: Arc::downgrade(worker),
            ranks: BTreeMap::from([(rank, stamp)]),
        }
    }

    fn is_of(&self, worker: &Arc<dyn Worker>) -> bool {
        std::ptr::addr_eq(self.worker.as_ptr(), Arc::as_ptr(worker))
    }

    fn owned_by_other_current<G: Generation>(
        &self,
        worker: &Arc<dyn Worker>,
        registry: &WorkerRegistry<G>,
    ) -> bool {
        !self.is_of(worker)
            && self
                .worker
                .upgrade()
                .is_some_and(|owner| registry.is_current_handle(&owner))
    }

    fn record(&mut self, worker: &Arc<dyn Worker>, rank: i32, stamp: PollStamp) {
        if !self.is_of(worker) {
            self.worker = Arc::downgrade(worker);
            self.ranks.clear();
        }
        self.ranks.insert(rank, stamp);
    }

    fn poll_mode(&self, now: Instant, interval: Duration) -> PollMode {
        if self.ranks.is_empty() {
            return PollMode::Poll;
        }
        let fresh = self
            .ranks
            .values()
            .all(|&(_, at)| now.saturating_duration_since(at) < interval);
        if fresh {
            PollMode::Suppressed
        } else {
            PollMode::Fallback
        }
    }

    fn get(&self, rank: i32) -> Option<&PollStamp> {
        self.ranks.get(&rank)
    }

    fn contains_key(&self, rank: i32) -> bool {
        self.ranks.contains_key(&rank)
    }

    fn retain(&mut self, f: impl FnMut(&i32, &mut PollStamp) -> bool) {
        self.ranks.retain(f);
    }

    fn receipts_since(&self, since: PollStamp) -> u64 {
        self.ranks
            .iter()
            .filter(|(_, &stamp)| stamp >= since)
            .fold(0, |mask, (&rank, _)| mask | super::rank_bit(rank))
    }
}

pub(super) struct ClassicLoadSink<G> {
    worker_registry: Arc<WorkerRegistry<G>>,
    load_consumer: Arc<dyn LoadConsumer>,
    worker_load_manager: Arc<WorkerLoadManager>,
    pushed_at: Mutex<FxHashMap<String, PushedReceipts>>,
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

    pub(super) fn version(&self) -> Option<(u64, u64)> {
        self.load_consumer.overload_writer()?.version()
    }

    pub(super) fn record_at(
        &self,
        worker: &Arc<dyn Worker>,
        rank: i32,
        report: &WorkerLoadResponse,
        received_at: Instant,
        (version, demoted_survivors): (Option<(u64, u64)>, bool),
    ) {
        let url = worker.url();
        // The receipt proves the stream works regardless of the engine's clock.
        // Copy the key only for the first record.
        let stamp = (version, received_at);
        {
            let mut receipts = self.pushed_at.lock();
            if let Some(entry) = receipts.get_mut(url) {
                if !entry.owned_by_other_current(worker, &self.worker_registry) {
                    entry.record(worker, rank, stamp);
                }
            } else {
                receipts.insert(url.to_string(), PushedReceipts::new(worker, rank, stamp));
            }
        }
        if !report.loads.iter().any(|row| row.dp_rank == rank)
            && (self.load_consumer.overload_writer().is_some()
                || (demoted_survivors && worker.metadata().overload.is_overloaded(report)))
        {
            return;
        }
        self.apply_overload_verdict(worker, Some(report), "pushed record", version);
    }

    // A writer counts each reading, so skip versioned polls unless a polled rank survives filtering.
    // The default sink is idempotent and rejudges live reports whenever rank membership changes.
    pub(super) fn judge_poll(
        &self,
        worker: &Arc<dyn Worker>,
        report: &WorkerLoadResponse,
        file: Option<&mut PushedFile>,
        merged: &MergedPoll,
        (version, remap_at, stays_demoted): (Option<(u64, u64)>, Option<Instant>, bool),
    ) {
        let versioned = self.load_consumer.overload_writer().is_some();
        let skip = versioned && (version.is_none() || merged.pushed == report.loads.len());
        if !worker.metadata().overload.is_enabled() || skip {
            return;
        }
        let remap_stamp = remap_at.map(|asked| (version, asked));
        let mut reading = match file.as_deref() {
            Some(file) if merged.pushed > 0 => file.for_verdict(report, version, remap_stamp),
            _ => Cow::Borrowed(report),
        };
        let pushed = &merged.pushed_ranks;
        if versioned && reading.loads.iter().all(|r| pushed.contains(&r.dp_rank)) {
            return;
        }
        let def = super::DEFER_VERDICT;
        let unjudged = matches!(&file, Some(f) if f.has_deferred(&reading.loads, def));
        let demoted = stays_demoted && merged.placeholder_preserved && !unjudged;
        if !reading.loads.is_sorted_by_key(|row| row.dp_rank) {
            reading.to_mut().loads.sort_by_key(|row| row.dp_rank);
        }
        if demoted && (versioned || worker.metadata().overload.is_overloaded(&reading)) {
            return;
        }
        self.apply_overload_verdict(worker, Some(&reading), "poll", version);
        if let Some(f) = file {
            f.clear_deferred_for(&reading.loads, def);
        }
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

    #[cfg(test)]
    pub(super) fn poll_mode_of(&self, url: &str, now: Instant, interval: Duration) -> PollMode {
        self.pushed_at
            .lock()
            .get(url)
            .map_or(PollMode::Poll, |entry| entry.poll_mode(now, interval))
    }

    pub(super) fn merge(
        &self,
        worker: &Arc<dyn Worker>,
        load: &WorkerLoadResponse,
        on_file: Option<&WorkerLoadResponse>,
        polled_at: PollStamp,
        ranks: &mut PolledRanks,
    ) {
        // A rollup from a gateway registered as a worker is keyed by downstream worker, not by
        // rank: its entries all say rank 0 and would collapse into one slot.
        if !load.ranks_are_dp_ranks() {
            return;
        }
        let Some(report) = on_file else {
            return;
        };
        let lists_ranks = super::confirms_complete_ranks(load);
        let pushed_at = self.pushed_at.lock();
        let receipts = pushed_at
            .get(worker.url())
            .filter(|entry| entry.is_of(worker));
        for row in &report.loads {
            let pushed_since = receipts
                .and_then(|times| times.get(row.dp_rank))
                .is_some_and(|&stamp| stamp >= polled_at);
            if pushed_since {
                ranks.newer.push(row.dp_rank);
            } else if lists_ranks && !load.loads.iter().any(|entry| entry.dp_rank == row.dp_rank) {
                ranks.leaving.push(row.dp_rank);
            }
        }
    }

    pub(super) fn retain_receipts(
        &self,
        worker: &Arc<dyn Worker>,
        report: &WorkerLoadResponse,
        keep: u64,
    ) {
        if let Some(times) = self
            .pushed_at
            .lock()
            .get_mut(worker.url())
            .filter(|entry| entry.is_of(worker))
        {
            times.retain(|rank, _| {
                if keep & super::rank_bit(*rank) != 0 {
                    return true;
                }
                report
                    .loads
                    .binary_search_by_key(rank, |row| row.dp_rank)
                    .is_ok()
            });
        }
    }

    pub(super) fn missing_receipt(
        &self,
        worker: &Arc<dyn Worker>,
        report: &WorkerLoadResponse,
        mut set: u64,
    ) -> bool {
        let pushed = self.pushed_at.lock();
        let times = pushed.get(worker.url()).filter(|entry| entry.is_of(worker));
        let missing = |r| times.is_none_or(|m| !m.contains_key(r));
        if report.loads.iter().any(|r| missing(r.dp_rank)) {
            return true;
        }
        while set != 0 {
            if missing(set.trailing_zeros() as i32) {
                return true;
            }
            set &= set - 1;
        }
        false
    }

    pub(super) fn receipts_since(&self, worker: &Arc<dyn Worker>, since: PollStamp) -> u64 {
        self.pushed_at
            .lock()
            .get(worker.url())
            .filter(|entry| entry.is_of(worker))
            .map_or(0, |times| times.receipts_since(since))
    }

    pub(super) fn newer_receipt(
        &self,
        worker: &Arc<dyn Worker>,
        rank: i32,
        stamp: PollStamp,
    ) -> bool {
        let pushed = self.pushed_at.lock();
        pushed
            .get(worker.url())
            .filter(|entry| entry.is_of(worker))
            .and_then(|m| m.get(rank))
            .is_some_and(|&kept| kept > stamp)
    }

    #[cfg(test)]
    pub(super) fn has_receipt(&self, url: &str, rank: i32) -> bool {
        self.pushed_at
            .lock()
            .get(url)
            .is_some_and(|ranks| ranks.contains_key(rank))
    }

    fn member(&self, member: &PolledMember<'_>, polled_at: Instant, ranks: &mut PolledRanks) {
        let worker = member.worker;
        match member.answer {
            Some(load) => {
                let at = (self.version(), polled_at);
                self.merge(worker, load, member.on_file, at, ranks);
                if !load.loads.is_empty() {
                    return;
                }
                self.apply_overload_verdict(worker, None, "poll", None);
                // A failed fetch keeps the last usable counts. An explicit
                // empty answer must not leave an idle rank selectable.
                if let Some(rank) = worker.dp_rank() {
                    self.worker_load_manager
                        .remove_rank_for(worker.as_ref(), rank, |owner| {
                            self.worker_registry.is_current_handle(owner)
                        });
                } else {
                    self.worker_load_manager
                        .remove_worker_for(worker.as_ref(), |owner| {
                            self.worker_registry.is_current_handle(owner)
                        });
                }
            }
            None => self.apply_overload_verdict(worker, None, "poll", None),
        }
    }
}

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
        self.record_at(worker, rank, report, received_at, (self.version(), false));
    }

    fn poll_mode(&self, worker: &Arc<dyn Worker>, now: Instant, interval: Duration) -> PollMode {
        self.pushed_at
            .lock()
            .get(worker.url())
            .filter(|entry| entry.is_of(worker))
            .map_or(PollMode::Poll, |entry| entry.poll_mode(now, interval))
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
        self.worker_load_manager
            .remove_worker_for(worker.as_ref(), |owner| {
                self.worker_registry.is_current_handle(owner)
            });
        // The receipts go with the worker: a replacement keeps its own.
        let mut receipts = self.pushed_at.lock();
        if receipts.get(url).is_some_and(|entry| entry.is_of(worker)) {
            receipts.remove(url);
        }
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

    fn worker_needs_loads(&self, worker: &dyn Worker) -> bool {
        self.load_consumer.worker_needs_loads(worker)
    }

    fn tick(&self, tick: &GroupTick<'_>) {
        for worker in tick.workers {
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
    pub(super) fn update_rank_cache(&self, tick: &GroupTick<'_>) {
        // The DP cache deliberately keeps last-known-good entries so routing still has a hint when
        // the upstream is briefly unreachable.
        if tick.reports.is_empty() {
            return;
        }
        let mut group_dp_loads = Vec::new();
        let mut dp_evict: Vec<&Arc<dyn Worker>> = Vec::new();
        for polled in tick.reports {
            if !self.worker_registry.is_current_handle(polled.worker) {
                continue;
            }
            // Ratio-only snapshots would poison the DP-rank cache with a fake `{0: 0}` entry and
            // collapse routing onto rank 0.
            if polled.carries_rank_capacity {
                group_dp_loads.push((polled.worker, dp_rank_token_loads(polled.report)));
            } else {
                dp_evict.push(polled.worker);
            }
        }
        self.worker_load_manager
            .update_dp_loads_if(group_dp_loads, |worker| {
                self.worker_registry.is_current_handle(worker)
            });
        if !dp_evict.is_empty() {
            self.worker_load_manager
                .remove_workers_for(&dp_evict, |owner| {
                    self.worker_registry.is_current_handle(owner)
                });
        }
    }
}
