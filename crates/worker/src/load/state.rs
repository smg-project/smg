//! Shared, immutable worker-load snapshots.
//!
//! `WorkerMonitor` publishes per-worker load reports here (a group's poll
//! tick, a window of pushed records) and the routing hot paths read them:
//! this is the one feed the load-aware policies score on, next to the
//! dispatch credit they book themselves. The publication contract:
//!
//! - **Readers** grab the current snapshot as one `Arc` clone and scan
//!   immutable data: no channel lock is held while scanning, and no map is
//!   copied per request.
//! - **Publishers** rebuild by copy-on-write. The copy is shallow — `Arc`
//!   pointer bumps for keys and values, never a deep `WorkerLoadResponse` or
//!   `String` clone — so a full-fleet rebuild is O(fleet) pointer work at
//!   polling cadence (seconds). That is why one global map is used instead of
//!   per-group shards: the per-publish cost that sharding would save is
//!   pointer-width, and a flat map keeps every reader trivial.
//! - **Provenance fences staleness.** Every entry records the exact worker
//!   incarnation that produced it, and a publish admits a report only while
//!   the registry still holds that incarnation as Ready. A poll that raced a
//!   removal, replacement, or readiness flip is dropped here instead of
//!   resurrecting a dead worker's load; an eviction removes only its own
//!   incarnation's entry, so a same-URL replacement never loses (or
//!   inherits) the predecessor's state.
//! - **Evictions batch.** They queue here and the monitor's debounced
//!   flusher applies the whole backlog in a single rebuild, so removing N
//!   workers costs one publish, not N.
//! - **Every report carries its sample instant.** An entry records when the
//!   engine's state behind it was sampled (the report's own instant, else
//!   the publish instant), so a policy that books dispatches locally can
//!   release the ones a report already reflects when it reads the report.
//! - **A failed fetch keeps a report beside the entries.** A tick prunes
//!   the entry of a worker whose load fetch failed, as of one that answered
//!   with no row. That entry is kept in a side table, with its own sample
//!   instant, until the worker answers again or leaves. Grand Central's
//!   admission reads it whatever it states and judges its age itself
//!   ([`LoadSnapshot::report_for`]). The scoring read
//!   ([`LoadSnapshot::report_or_kept`]) takes it only while it states a
//!   running or waiting request, and no further than the first tick of its
//!   group that finds the sample 30 seconds old.

use std::{
    collections::{hash_map::Entry, HashMap},
    ptr,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Weak,
    },
    time::Instant,
};

use parking_lot::Mutex;
use rustc_hash::{FxHashMap, FxHashSet};
use tokio::sync::{watch, Notify};

use super::monitor::KEPT_REPORT_LIFE;
#[cfg(any(test, feature = "test-util"))]
use crate::identity::basic::BasicWorker;
use crate::{
    identity::basic::Worker,
    registry::{Generation, WorkerRegistry},
    worker::{WorkerLoadResponse, WorkerStatus},
};

/// Subscription handle to the published load snapshots. `borrow().clone()`
/// yields an `Arc<LoadSnapshot>`; the watch guard must not be held across a
/// scan.
pub type LoadReceiver = watch::Receiver<Arc<LoadSnapshot>>;

/// A worker of an eviction batch's sentinel set, with the load of its own
/// entry where the batch removed it.
pub(crate) type Evicted = (Arc<dyn Worker>, Option<Arc<WorkerLoadResponse>>);

/// A row a publish took away where no fresh row of the same worker stands
/// at the URL behind it, with that worker.
pub(crate) type Replaced = (Arc<dyn Worker>, Arc<WorkerLoadResponse>);

/// One worker's published load and the incarnation that produced it.
#[derive(Clone)]
struct LoadEntry {
    load: Arc<WorkerLoadResponse>,
    publication: u64,
    /// When the engine's state behind the report was sampled, on this
    /// process's clock: the report's own instant, else the publish instant
    /// (the latest the sample can have been taken).
    sampled_at: Instant,
    /// This router's reconciled local in-flight baseline for the report:
    /// captured via [`Worker::load_at_window`] across the busy ranks' sample
    /// instants on fresh updates, preserved across idle-only DP heartbeats
    /// with unchanged rank membership, and cleared to `None` when an idle DP
    /// rank disappears while `prev > 0`, when retained timeline history does
    /// not cover the sample, or when busy ranks span distinct instants across a
    /// local load change (`None` also for synthetic snapshots without live
    /// workers; skips additive post-sample credit).
    local_at_sample: Option<usize>,
    /// The exact worker the report came from, so an eviction removes only
    /// its own incarnation's entry and never a same-URL replacement's fresh
    /// one.
    source: Weak<dyn Worker>,
}

impl LoadEntry {
    fn new(
        source: Weak<dyn Worker>,
        load: Arc<WorkerLoadResponse>,
        sampled_at: Instant,
        local_at_sample: Option<usize>,
        publication: u64,
    ) -> Self {
        Self {
            load,
            publication,
            sampled_at,
            local_at_sample,
            source,
        }
    }

    fn came_from(&self, worker: &Arc<dyn Worker>) -> bool {
        ptr::addr_eq(self.source.as_ptr(), Arc::as_ptr(worker))
    }
}

// A late rank can move the sample time back. Keep publication order across monitor changes.
fn next_publication() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

#[derive(Clone)]
struct Retained {
    entry: LoadEntry,
    for_scoring: bool,
}

/// An immutable point-in-time view of every published worker load.
#[derive(Default)]
pub struct LoadSnapshot {
    entries: HashMap<Arc<str>, LoadEntry>,
    /// The last report of each worker whose load fetch fails.
    kept: FxHashMap<Arc<str>, Retained>,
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
        self.entries.get(url).map(|entry| &*entry.load)
    }

    /// A worker's report with the instant its sample was taken.
    pub fn report(&self, url: &str) -> Option<(&WorkerLoadResponse, Instant)> {
        self.entries
            .get(url)
            .map(|entry| (&*entry.load, entry.sampled_at))
    }

    /// The live or retained report of `worker`, with its sample instant, only
    /// if `worker` produced it. A failed poll retains any report, idle or not.
    pub fn report_for(&self, worker: &Arc<dyn Worker>) -> Option<(&WorkerLoadResponse, Instant)> {
        self.sample_for(worker).map(|(load, at, _)| (load, at))
    }

    /// A worker's report with its sample instant and this router's reconciled
    /// local in-flight baseline for that sample (`None` for synthetic snapshots
    /// built without live workers). Matches `entry.source` against `worker`'s
    /// incarnation so a stale report from a replaced worker at the same URL is
    /// ignored until evicted; synthetic test fixtures (`no_source`) match by URL.
    #[inline]
    pub fn report_for_worker(
        &self,
        worker: &Arc<dyn Worker>,
    ) -> Option<(&WorkerLoadResponse, Instant, Option<usize>)> {
        let entry = self.entries.get(worker.url())?;
        let sample = (&*entry.load, entry.sampled_at, entry.local_at_sample);
        #[cfg(any(test, feature = "test-util"))]
        if Weak::ptr_eq(&entry.source, &Self::no_source()) {
            return Some(sample);
        }
        entry.came_from(worker).then_some(sample)
    }

    /// A worker's report as [`Self::report`] gives it, and where the
    /// snapshot holds none, the last report of a worker whose load fetch
    /// fails, with the instant of that report's own sample. The monitor
    /// keeps such a report while it states a running or waiting request,
    /// until the worker answers again or leaves, and no further than the
    /// first poll tick of its group that finds the sample 30 seconds old:
    /// the age is judged at the ticks, not at this read. Grand
    /// Central's read: its stages age a report by its sample.
    /// [`Self::report`] and [`Self::get`] give no kept report.
    pub fn report_or_kept(&self, url: &str) -> Option<(&WorkerLoadResponse, Instant)> {
        self.entry_or_kept(url)
            .map(|entry| (&*entry.load, entry.sampled_at))
    }

    /// The live or retained report only if `worker` produced it. The registry
    /// can replace a worker at the same URL before its report is evicted.
    pub fn report_or_kept_for(&self, worker: &Arc<dyn Worker>) -> Option<&WorkerLoadResponse> {
        self.entry_or_kept(worker.url())
            .filter(|entry| entry.came_from(worker))
            .map(|entry| entry.load.as_ref())
    }

    /// [`Self::report_for`] with the report's publication number. Unchanged
    /// and retained reports keep their number across snapshots.
    pub fn sample_for(
        &self,
        worker: &Arc<dyn Worker>,
    ) -> Option<(&WorkerLoadResponse, Instant, u64)> {
        let url = worker.url();
        let entry = self
            .entries
            .get(url)
            .or_else(|| self.kept.get(url).map(|kept| &kept.entry))?;
        let sample = (&*entry.load, entry.sampled_at, entry.publication);
        #[cfg(any(test, feature = "test-util"))]
        if Weak::ptr_eq(&entry.source, &Self::no_source()) {
            return Some(sample);
        }
        entry.came_from(worker).then_some(sample)
    }

    fn entry_or_kept(&self, url: &str) -> Option<&LoadEntry> {
        let kept = self.kept.get(url).filter(|kept| kept.for_scoring);
        self.entries
            .get(url)
            .or_else(|| kept.map(|kept| &kept.entry))
    }

    #[cfg(test)]
    pub(crate) fn contains(&self, url: &str) -> bool {
        self.entries.contains_key(url)
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the snapshot holds no live worker load entry.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[cfg(any(test, feature = "test-util"))]
    fn no_source() -> Weak<dyn Worker> {
        Weak::<BasicWorker>::new()
    }

    /// Test reports with no live source match by URL in `sample_for`.
    /// Each sample defaults to the time the snapshot was made.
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
        let entries = loads
            .into_iter()
            .map(|(url, load)| {
                let source: Weak<dyn Worker> = match source(&url) {
                    Some(worker) => Arc::downgrade(&worker),
                    None => Self::no_source(),
                };
                let sampled_at = load.sampled_at.unwrap_or(published_at);
                let entry = LoadEntry::new(source, Arc::new(load), sampled_at, None, publication);
                (Arc::<str>::from(url.as_str()), entry)
            })
            .collect();
        Arc::new(Self {
            entries,
            kept: FxHashMap::default(),
        })
    }
}

/// Publisher standing in for the monitor in tests and benchmarks: hands the
/// feed to a reader through `attach` and publishes each map of reports as the
/// whole snapshot.
#[cfg(any(test, feature = "test-util"))]
pub struct TestFeed(watch::Sender<Arc<LoadSnapshot>>);

#[cfg(any(test, feature = "test-util"))]
impl TestFeed {
    pub fn attached_to(attach: impl FnOnce(Option<LoadReceiver>)) -> Self {
        let (tx, rx) = watch::channel(Arc::new(LoadSnapshot::default()));
        attach(Some(rx));
        Self(tx)
    }

    /// Publish `loads` as the current snapshot; a report without a sample
    /// instant is sampled now.
    pub fn publish(&self, loads: &HashMap<String, WorkerLoadResponse>) {
        let loads = loads
            .iter()
            .map(|(url, load)| (url.clone(), load.clone()))
            .collect();
        self.0
            .send_replace(LoadSnapshot::from_loads_for_test(loads));
    }

    /// Publish `loads` while reconciling each live worker's `local_at_sample`
    /// against its load timeline, matching `LoadState::publish`.
    pub fn publish_with_workers(
        &self,
        workers: &[Arc<dyn Worker>],
        loads: &HashMap<String, WorkerLoadResponse>,
    ) {
        for worker in workers {
            worker.enable_load_timeline();
        }
        let published_at = Instant::now();
        let publication = next_publication();
        let workers_by_url: FxHashMap<&str, &Arc<dyn Worker>> =
            workers.iter().map(|w| (w.url(), w)).collect();
        let entries = loads
            .iter()
            .map(|(url, load)| {
                let sampled_at = load.sampled_at.unwrap_or(published_at);
                let local_at_sample = workers_by_url
                    .get(url.as_str())
                    .and_then(|w| reconcile_local_at_sample(w, load, sampled_at));
                let entry = LoadEntry::new(
                    LoadSnapshot::no_source(),
                    Arc::new(load.clone()),
                    sampled_at,
                    local_at_sample,
                    publication,
                );
                (Arc::<str>::from(url.as_str()), entry)
            })
            .collect();
        self.0.send_replace(Arc::new(LoadSnapshot {
            entries,
            kept: FxHashMap::default(),
        }));
    }
}

/// One DP rank with the given queued uncached tokens, KV utilization and
/// live throughput; one request is running, so a rate gauge counts.
#[cfg(any(test, feature = "test-util"))]
pub fn one_rank_load(
    num_waiting_uncached_tokens: i32,
    token_usage: f64,
    gen_throughput: f64,
) -> WorkerLoadResponse {
    WorkerLoadResponse {
        timestamp: String::new(),
        dp_rank_count: 1,
        loads: vec![crate::worker::SchedulerLoadSnapshot {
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

/// One DP rank reporting a queue depth with no token count for it: the shape
/// of a backend scored from Prometheus gauges, which have no waiting-token
/// equivalent.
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

/// Publication side of the shared load view. Owned by `WorkerMonitor`.
pub(crate) struct LoadState<G> {
    registry: Arc<WorkerRegistry<G>>,
    tx: watch::Sender<Arc<LoadSnapshot>>,
    pending_evictions: Mutex<Vec<Arc<dyn Worker>>>,
    /// Wakes the monitor's debounced eviction flusher.
    eviction_notify: Notify,
    /// Snapshot publications, so tests can assert eviction batching stays
    /// bounded.
    publishes: AtomicU64,
}

impl<G: Generation> LoadState<G> {
    pub(crate) fn new(registry: Arc<WorkerRegistry<G>>) -> Self {
        let (tx, _rx) = watch::channel(Arc::new(LoadSnapshot::default()));
        Self {
            registry,
            tx,
            pending_evictions: Mutex::new(Vec::new()),
            eviction_notify: Notify::new(),
            publishes: AtomicU64::new(0),
        }
    }

    pub(crate) fn subscribe(&self) -> LoadReceiver {
        self.tx.subscribe()
    }

    /// The current snapshot — one `Arc` clone, no lock held afterwards.
    pub(crate) fn snapshot(&self) -> Arc<LoadSnapshot> {
        self.tx.borrow().clone()
    }

    /// [`Self::publish`] where no fetch failed.
    #[cfg(test)]
    pub(crate) fn publish_group(
        &self,
        group_urls: &[String],
        fresh: Vec<(Arc<dyn Worker>, Arc<WorkerLoadResponse>)>,
    ) -> Vec<Replaced> {
        self.publish(group_urls, fresh, &[])
    }

    /// Publish one group's polling tick: prune every entry for the group's
    /// URLs, then insert the fresh reports that pass the incarnation fence.
    ///
    /// A failed poll retains the last sample while the worker stays current
    /// and ready. A successful poll, even one with no row, ends that retention.
    ///
    /// The fence admits a report only while the registry still holds the
    /// exact worker (`Arc` identity) that produced it, and holds it Ready. A
    /// report from a worker that was removed, replaced, or marked unready
    /// between poll start and publish is dropped; entries that were already
    /// published stay the eviction path's responsibility, which always runs
    /// after the registry mutation and therefore after this fence would have
    /// started failing.
    ///
    /// Returns each row the publish took away where no fresh row of the
    /// same worker stands at the URL behind it, with that worker while it
    /// lives: a row that went under its successor's, and a row pruned with
    /// no fresh one. Whether such a row's worker has left is the caller's
    /// to ask the registry: the read here is by pointer alone.
    #[must_use = "a returned row's series end only where the caller ends them"]
    pub(crate) fn publish(
        &self,
        group_urls: &[String],
        fresh: Vec<(Arc<dyn Worker>, Arc<WorkerLoadResponse>)>,
        failed: &[Arc<dyn Worker>],
    ) -> Vec<Replaced> {
        let published_at = Instant::now();
        let admitted: Vec<(Arc<str>, LoadEntry)> = fresh
            .into_iter()
            .filter(|(worker, _)| self.is_current_incarnation(worker))
            .map(|(worker, load)| {
                worker.enable_load_timeline();
                let sampled_at = load.sampled_at.unwrap_or_else(Instant::now);
                let local_at_sample = reconcile_local_at_sample(&worker, &load, sampled_at);
                let entry = LoadEntry::new(
                    Arc::downgrade(&worker),
                    load,
                    sampled_at,
                    local_at_sample,
                    0,
                );
                (Arc::<str>::from(worker.url()), entry)
            })
            .collect();

        let mut replaced = Vec::new();
        let ended = &mut replaced;
        self.rebuild(move |entries, kept| {
            let mut changed = false;
            {
                // Whether the entry a URL loses, or the one kept of it at
                // an earlier tick, is kept past this tick.
                let failed: FxHashMap<&str, &Arc<dyn Worker>> =
                    failed.iter().map(|worker| (worker.url(), worker)).collect();
                let keeps = |url: &str, entry: &LoadEntry| {
                    failed.get(url).is_some_and(|worker| {
                        Weak::ptr_eq(&entry.source, &Arc::downgrade(worker))
                            && self.is_current_incarnation(worker)
                    })
                };
                let recent = |entry: &LoadEntry| {
                    published_at.saturating_duration_since(entry.sampled_at) < KEPT_REPORT_LIFE
                };
                // A URL with a fresh row keeps its entry for the insert
                // below, which reads whose row it replaces. The fresh rows
                // come in the URLs' order, less the ones that failed, so
                // one cursor finds a URL's. Where the cursor misses, the
                // set of the fresh URLs says whether the rows are out of
                // that order (an engine's ranks are gathered) or the URL
                // has none.
                let mut next = 0;
                let mut out_of_order: Option<FxHashSet<&str>> = None;
                for url in group_urls {
                    if admitted
                        .get(next)
                        .is_some_and(|(fresh, ..)| **fresh == **url)
                    {
                        next += 1;
                        continue;
                    }
                    let fresh_urls = out_of_order.get_or_insert_with(|| {
                        admitted.iter().map(|(fresh, ..)| &**fresh).collect()
                    });
                    if fresh_urls.contains(url.as_str()) {
                        continue;
                    }
                    if let Some((url, old)) = entries.remove_entry(url.as_str()) {
                        changed = true;
                        ended.extend(
                            old.source
                                .upgrade()
                                .map(|worker| (worker, Arc::clone(&old.load))),
                        );
                        if keeps(&url, &old) {
                            let for_scoring = recent(&old)
                                && old.load.loads.iter().any(|rank| {
                                    rank.num_running_reqs > 0 || rank.num_waiting_reqs > 0
                                });
                            kept.insert(
                                url,
                                Retained {
                                    entry: old,
                                    for_scoring,
                                },
                            );
                        }
                    } else if let Some(old) = kept.get_mut(url.as_str()) {
                        if !keeps(url, &old.entry) {
                            kept.remove(url.as_str());
                            changed = true;
                        } else if old.for_scoring && !recent(&old.entry) {
                            old.for_scoring = false;
                            changed = true;
                        }
                    }
                }
            }
            let publication = next_publication();
            for (url, mut entry) in admitted {
                entry.publication = publication;
                // No look-up of a fresh row's URL while nothing is kept.
                if !kept.is_empty() {
                    kept.remove(&url);
                }
                match entries.entry(url) {
                    Entry::Occupied(mut slot) => {
                        if Weak::ptr_eq(&slot.get().source, &entry.source) {
                            match local_baseline_action(&slot.get().load, &entry.load) {
                                LocalBaselineAction::Refresh => {}
                                LocalBaselineAction::Preserve => {
                                    // Unchanged (or purely growing) rank set with only idle
                                    // updates: keep the prior baseline so completions and
                                    // replacements on a retained busy rank do not double-count.
                                    entry.local_at_sample = slot.get().local_at_sample;
                                }
                                LocalBaselineAction::ClearUnknown => {
                                    // A previously idle rank disappeared while busy ranks kept
                                    // their older stamps. When the prior baseline was already 0,
                                    // no local completions could have happened on either rank, so
                                    // preserving `Some(0)` retains post-sample growth credit;
                                    // otherwise an unpinned grouped worker cannot attribute local
                                    // completions between the dropped and surviving ranks, so
                                    // clear the baseline to `None` until a surviving rank refreshes.
                                    entry.local_at_sample = match slot.get().local_at_sample {
                                        Some(0) => Some(0),
                                        _ => None,
                                    };
                                }
                            }
                        }
                        let old = slot.insert(entry);
                        if !Weak::ptr_eq(&old.source, &slot.get().source) {
                            ended.extend(old.source.upgrade().map(|worker| (worker, old.load)));
                        }
                    }
                    Entry::Vacant(slot) => {
                        slot.insert(entry);
                    }
                }
                changed = true;
            }
            changed
        });
        replaced
    }

    /// Whether `worker` is the `Ready` worker the registry holds at its URL
    /// now, by pointer. One test for every place that asks it: the publish
    /// fence and a tick's series, the pushers a reset keeps, the eviction
    /// batch, the leave a status event tells, a held report's flush and
    /// the sentinel's guard.
    pub(crate) fn is_current_incarnation(&self, worker: &Arc<dyn Worker>) -> bool {
        self.registry
            .get_by_url(worker.url())
            .is_some_and(|current| {
                Arc::ptr_eq(&current, worker) && current.status() == WorkerStatus::Ready
            })
    }

    /// The row at `worker`'s URL, where it came from another worker that
    /// is the registry's `Ready` worker now: that worker and its row's
    /// load. Such a worker is a live writer of the engine series that load
    /// carries, under its own models: a poll writes them with the row it
    /// publishes, and a pushed record ahead of its row.
    pub(crate) fn another_live_workers_row(
        &self,
        worker: &Arc<dyn Worker>,
    ) -> Option<(Arc<dyn Worker>, Arc<WorkerLoadResponse>)> {
        let (source, load) = self
            .tx
            .borrow()
            .entries
            .get(worker.url())
            .and_then(|entry| {
                let source = entry.source.upgrade()?;
                Some((source, Arc::clone(&entry.load)))
            })?;
        (!Arc::ptr_eq(&source, worker) && self.is_current_incarnation(&source))
            .then_some((source, load))
    }

    /// Queue a worker's eviction and wake the flusher. The snapshot changes
    /// on the next [`Self::apply_pending_evictions`] batch.
    pub(crate) fn enqueue_eviction(&self, worker: Arc<dyn Worker>) {
        self.pending_evictions.lock().push(worker);
        self.eviction_notify.notify_one();
    }

    /// Resolves once at least one eviction has been queued since the last
    /// [`Self::apply_pending_evictions`].
    pub(crate) async fn eviction_wakeup(&self) {
        self.eviction_notify.notified().await;
    }

    /// Apply every queued eviction in one rebuild. Returns the metrics
    /// sentinel set: the workers whose own entry was removed, each with
    /// that entry's load, whose ranks the sentinel covers, and those whose
    /// URL holds another worker's entry, with none. A same-URL replacement
    /// that already republished keeps its fresh entry. The entry of the
    /// worker it replaced went under it, so that worker's series end here
    /// too, but for the ones the replacement writes (the collector's
    /// guard). A worker that is the registry's `Ready` worker again is not
    /// evicted: it left and came back ahead of the batch. Its row stands
    /// until what it publishes next replaces it, and it is not in the
    /// sentinel set.
    pub(crate) fn apply_pending_evictions(&self) -> Vec<Evicted> {
        let pending: Vec<Arc<dyn Worker>> = std::mem::take(&mut *self.pending_evictions.lock());
        if pending.is_empty() {
            return Vec::new();
        }

        let mut ended = Vec::new();
        self.rebuild(|entries, kept| {
            let mut changed = false;
            for worker in &pending {
                // Read under the publishers' lock. A worker that leaves
                // behind this read queues an eviction of its own.
                if self.is_current_incarnation(worker) {
                    continue;
                }
                // A kept report ends with its own worker's leave.
                if kept
                    .get(worker.url())
                    .is_some_and(|old| Weak::ptr_eq(&old.entry.source, &Arc::downgrade(worker)))
                {
                    kept.remove(worker.url());
                    changed = true;
                }
                let own = entries.get(worker.url()).map(|entry| {
                    match entry.source.upgrade() {
                        // The entry belongs to the evicted incarnation.
                        Some(source) => Arc::ptr_eq(&source, worker),
                        // The producer is gone entirely; nothing live owns
                        // this entry.
                        None => true,
                    }
                });
                match own {
                    Some(true) => {
                        let row = entries.remove(worker.url()).map(|entry| entry.load);
                        ended.push((Arc::clone(worker), row));
                        changed = true;
                    }
                    // Another worker's entry stands at the URL: this
                    // worker's own went under it. The entry stays, and
                    // the worker joins the sentinel set.
                    Some(false) => ended.push((Arc::clone(worker), None)),
                    None => {}
                }
            }
            changed
        });
        ended
    }

    /// Drop every published entry and any queued evictions (monitor
    /// shutdown and lag-recovery rebuilds).
    pub(crate) fn clear(&self) {
        self.pending_evictions.lock().clear();
        self.rebuild(|entries, kept| {
            let changed = !entries.is_empty() || !kept.is_empty();
            entries.clear();
            kept.clear();
            changed
        });
    }

    /// Snapshot publications so far. Test observability for the batching
    /// guarantees.
    #[cfg(test)]
    pub(crate) fn publish_count(&self) -> u64 {
        self.publishes.load(Ordering::Relaxed)
    }

    /// Let `mutate` edit the entry maps and publish only when something
    /// changed. A snapshot no reader holds is edited in place; one a reader
    /// holds is copied (pointer bumps) and a fresh `Arc` is published, so
    /// the reader's `Arc` reads as it did. Publishers serialize on the watch
    /// channel's internal lock.
    fn rebuild(
        &self,
        mutate: impl FnOnce(
            &mut HashMap<Arc<str>, LoadEntry>,
            &mut FxHashMap<Arc<str>, Retained>,
        ) -> bool,
    ) {
        self.tx.send_if_modified(|snapshot| {
            let changed = if let Some(alone) = Arc::get_mut(snapshot) {
                mutate(&mut alone.entries, &mut alone.kept)
            } else {
                let mut entries = snapshot.entries.clone();
                let mut kept = snapshot.kept.clone();
                let changed = mutate(&mut entries, &mut kept);
                if changed {
                    *snapshot = Arc::new(LoadSnapshot { entries, kept });
                }
                changed
            };
            if changed {
                self.publishes.fetch_add(1, Ordering::Relaxed);
            }
            changed
        });
    }
}

/// Reconcile this router's local in-flight baseline against `load`'s sample
/// window.
///
/// For DP-rank reports, uses the span `[min_at, max_at]` across ranks that
/// report load (running/waiting requests or queued tokens) — falling back to
/// `sampled_at` when all ranks are idle or omit per-rank timestamps. That way:
/// - a merged earlier idle push + newer busy poll reconciles at the busy
///   polled rank's instant rather than the earlier push's instant (preventing
///   double-counting dispatches that arrived between the two), and
/// - a merged report whose busy ranks span distinct instants returns `None`
///   whenever local load changed in between (skipping additive credit instead
///   of guessing rank attribution).
fn reconcile_local_at_sample(
    worker: &Arc<dyn Worker>,
    load: &WorkerLoadResponse,
    sampled_at: Instant,
) -> Option<usize> {
    let mut busy_window: Option<(Instant, Instant)> = None;
    let mut all_busy_zero = true;
    let mut any_busy = false;
    if load.ranks_are_dp_ranks() {
        for row in &load.loads {
            let is_busy = row.num_running_reqs > 0
                || row.num_waiting_reqs > 0
                || row.num_waiting_uncached_tokens > 0;
            if !is_busy {
                continue;
            }
            any_busy = true;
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
    if let Some(baseline) = worker.load_at_window(start, end) {
        return Some(baseline);
    }
    // If local load was 0 at every contributing busy rank's sample instant,
    // none of those ranks can include any currently active or subsequent local
    // dispatch even if a transient request started and finished between them.
    if any_busy && all_busy_zero {
        return Some(0);
    }
    None
}

/// How [`LoadState::publish`] updates `local_at_sample` when a same-incarnation
/// worker republishes a DP-rank load report.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LocalBaselineAction {
    /// A busy rank updated, appeared, or disappeared (or the report is empty,
    /// non-DP, or polled without per-rank timestamps): replace with the new
    /// sample's reconciled local count.
    Refresh,
    /// Every previously listed rank remains present, at least one rank keeps
    /// its prior `Some(sampled_at)`, and all updated/added ranks are idle:
    /// keep the prior baseline unchanged.
    Preserve,
    /// Every previously busy rank stayed present and unchanged and all
    /// updated/added ranks are idle, but at least one previously idle rank
    /// disappeared: clear the baseline to `None` so additive credit is skipped
    /// rather than guessing which rank absorbed local completions.
    ClearUnknown,
}

fn local_baseline_action(
    old: &WorkerLoadResponse,
    new: &WorkerLoadResponse,
) -> LocalBaselineAction {
    if old.loads.is_empty()
        || new.loads.is_empty()
        || !new.ranks_are_dp_ranks()
        || !old.ranks_are_dp_ranks()
    {
        return LocalBaselineAction::Refresh;
    }
    let is_busy = |r: &crate::worker::SchedulerLoadSnapshot| {
        r.num_running_reqs > 0 || r.num_waiting_reqs > 0 || r.num_waiting_uncached_tokens > 0
    };
    let mut dropped_idle = false;
    for or in &old.loads {
        if !new.loads.iter().any(|nr| nr.dp_rank == or.dp_rank) {
            if is_busy(or) {
                return LocalBaselineAction::Refresh;
            }
            dropped_idle = true;
        }
    }
    let mut kept_older = false;
    for nr in &new.loads {
        match old.loads.iter().find(|r| r.dp_rank == nr.dp_rank) {
            Some(or) if nr.sampled_at.is_some() && nr.sampled_at == or.sampled_at => {
                kept_older = true;
            }
            Some(or) => {
                if is_busy(nr) || is_busy(or) {
                    return LocalBaselineAction::Refresh;
                }
            }
            None => {
                if is_busy(nr) {
                    return LocalBaselineAction::Refresh;
                }
            }
        }
    }
    if !kept_older {
        LocalBaselineAction::Refresh
    } else if dropped_idle {
        LocalBaselineAction::ClearUnknown
    } else {
        LocalBaselineAction::Preserve
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Barrier;

    use super::*;
    use crate::{
        test_support::{ready_worker, Members, WorkerRegistry},
        worker::SchedulerLoadSnapshot,
    };

    /// The load state over the gateway's registry.
    type LoadState = super::LoadState<Members>;

    /// A load report distinguishable by its waiting-token count.
    fn load(waiting: i32) -> Arc<WorkerLoadResponse> {
        Arc::new(WorkerLoadResponse {
            loads: vec![SchedulerLoadSnapshot {
                num_waiting_uncached_tokens: waiting,
                ..Default::default()
            }],
            ..Default::default()
        })
    }

    fn waiting_of(snapshot: &LoadSnapshot, url: &str) -> Option<i64> {
        snapshot.get(url).map(|l| l.total_waiting_uncached_tokens())
    }

    fn setup() -> (Arc<WorkerRegistry>, LoadState) {
        let registry = Arc::new(WorkerRegistry::new());
        let state = LoadState::new(Arc::clone(&registry));
        (registry, state)
    }

    #[test]
    fn a_failed_poll_keeps_idle_and_kv_samples_for_their_worker() {
        let (registry, state) = setup();
        let worker = ready_worker("http://w1:8080", "m");
        registry.register(Arc::clone(&worker)).expect("registered");
        let urls = [worker.url().to_owned()];
        for usage in [0.0, 0.8] {
            let mut report = one_rank_load_reqs_only(0, usage, 0.0);
            report.loads[0].num_running_reqs = 0;
            let sample = Arc::new(report);
            let _ = state.publish_group(&[], vec![(Arc::clone(&worker), sample)]);
            let fresh = state.snapshot();
            let at = fresh.report_for(&worker).expect("published").1;
            let replacement = ready_worker(worker.url(), "m");
            assert!(fresh.report_for(&replacement).is_none());
            for _ in 0..2 {
                let _ = state.publish(&urls, vec![], std::slice::from_ref(&worker));
                let snapshot = state.snapshot();
                assert!(snapshot.report_or_kept(worker.url()).is_none());
                let (report, time) = snapshot.report_for(&worker).expect("same worker");
                assert_eq!((report.loads[0].token_usage, time), (usage, at));
                assert!(snapshot.report_for(&replacement).is_none());
            }
            let _ = state.publish(&urls, vec![], &[]);
            assert!(state.snapshot().report_for(&worker).is_none());
        }
    }

    #[test]
    fn readers_scan_an_old_snapshot_while_a_new_one_publishes() {
        let (registry, state) = setup();
        let worker = ready_worker("http://w1:8080", "m");
        registry.register(Arc::clone(&worker)).unwrap();

        let _ = state.publish_group(&[], vec![(Arc::clone(&worker), load(1))]);
        let held = state.snapshot();

        let _ = state.publish_group(&[], vec![(Arc::clone(&worker), load(2))]);

        // The held snapshot is immutable and stays scannable as-is...
        assert_eq!(waiting_of(&held, "http://w1:8080"), Some(1));
        // ...while a fresh grab observes the newer publication.
        assert_eq!(waiting_of(&state.snapshot(), "http://w1:8080"), Some(2));
    }

    #[test]
    fn a_publication_no_reader_holds_edits_the_snapshot_in_place() {
        let (registry, state) = setup();
        let worker = ready_worker("http://w1:8080", "m");
        registry.register(Arc::clone(&worker)).unwrap();
        let _ = state.publish_group(&[], vec![(Arc::clone(&worker), load(1))]);
        let mut rx = state.subscribe();
        rx.borrow_and_update();
        let published = Arc::as_ptr(&state.snapshot());

        let _ = state.publish_group(&[], vec![(Arc::clone(&worker), load(2))]);

        // No reader held the snapshot, so it was edited, not copied...
        assert_eq!(Arc::as_ptr(&state.snapshot()), published);
        assert_eq!(waiting_of(&state.snapshot(), "http://w1:8080"), Some(2));
        // ...and the readers are still told of the publication.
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
                    let group_urls = vec![worker.url().to_string()];
                    barrier.wait();
                    for round in 0..100 {
                        let _ = state
                            .publish_group(&group_urls, vec![(Arc::clone(&worker), load(round))]);
                    }
                })
            })
            .collect();
        for thread in threads {
            thread.join().unwrap();
        }

        // Neither group's stream of publications lost the other's entry.
        let snapshot = state.snapshot();
        assert_eq!(waiting_of(&snapshot, "http://w1:8080"), Some(99));
        assert_eq!(waiting_of(&snapshot, "http://w2:8080"), Some(99));
    }

    #[test]
    fn eviction_removes_the_workers_own_entry() {
        let (registry, state) = setup();
        let worker = ready_worker("http://w1:8080", "m");
        registry.register(Arc::clone(&worker)).unwrap();
        let _ = state.publish_group(&[], vec![(Arc::clone(&worker), load(1))]);

        worker.set_status(WorkerStatus::NotReady);
        state.enqueue_eviction(Arc::clone(&worker));
        let removed = state.apply_pending_evictions();

        assert_eq!(removed.len(), 1);
        assert!(Arc::ptr_eq(&removed[0].0, &worker));
        assert!(removed[0].1.is_some(), "with the row the batch removed");
        assert!(state.snapshot().is_empty());
    }

    #[test]
    fn stale_poll_cannot_resurrect_a_removed_worker() {
        let (registry, state) = setup();
        let worker = ready_worker("http://w1:8080", "m");
        let id = registry.register(Arc::clone(&worker)).unwrap();
        let _ = state.publish_group(&[], vec![(Arc::clone(&worker), load(1))]);

        registry.remove(&id);
        state.enqueue_eviction(Arc::clone(&worker));
        state.apply_pending_evictions();
        assert!(state.snapshot().is_empty());

        // An in-flight poll that started before the removal lands late: the
        // incarnation fence drops it instead of re-inserting the dead worker
        // (which the pre-snapshot code did, permanently — the group's next
        // tick no longer listed the URL to prune).
        let _ = state.publish_group(&[], vec![(Arc::clone(&worker), load(2))]);
        assert!(state.snapshot().is_empty());
    }

    #[test]
    fn unready_worker_reports_are_fenced() {
        let (registry, state) = setup();
        let worker = ready_worker("http://w1:8080", "m");
        registry.register(Arc::clone(&worker)).unwrap();

        worker.set_status(WorkerStatus::NotReady);
        let _ = state.publish_group(&[], vec![(Arc::clone(&worker), load(1))]);

        assert!(state.snapshot().is_empty());
    }

    #[test]
    fn same_url_replacement_does_not_inherit_the_old_incarnations_load() {
        let (registry, state) = setup();
        let old = ready_worker("http://w1:8080", "m");
        let old_id = registry.register(Arc::clone(&old)).unwrap();
        let _ = state.publish_group(&[], vec![(Arc::clone(&old), load(1))]);
        let before = state.snapshot();

        // Replace: same URL, new incarnation.
        registry.remove(&old_id);
        let new = ready_worker("http://w1:8080", "m");
        registry.register(Arc::clone(&new)).unwrap();

        // The old incarnation's eviction flushes and its entry vanishes —
        // the replacement starts with no inherited load...
        state.enqueue_eviction(Arc::clone(&old));
        state.apply_pending_evictions();
        assert!(state.snapshot().is_empty());

        // ...and once the replacement has republished, a LATE flush of the
        // old incarnation's eviction must not tear down the fresh entry.
        let _ = state.publish_group(&[], vec![(Arc::clone(&new), load(2))]);
        state.enqueue_eviction(Arc::clone(&old));
        let ended = state.apply_pending_evictions();
        assert!(
            ended.len() == 1 && Arc::ptr_eq(&ended[0].0, &old) && ended[0].1.is_none(),
            "the old worker's entry went under the replacement's: its series end"
        );
        let after = state.snapshot();
        assert_eq!(waiting_of(&after, "http://w1:8080"), Some(2));
        for (snapshot, source, other) in [(before, &old, &new), (after, &new, &old)] {
            assert!(snapshot.report_or_kept_for(source).is_some());
            assert!(snapshot.report_or_kept_for(other).is_none());
            assert_eq!(
                snapshot.sample_for(source).map(|(_, at, _)| at),
                snapshot.report_or_kept(source.url()).map(|(_, at)| at)
            );
            assert!(snapshot.sample_for(other).is_none());
        }
    }

    /// A group publish checks the incarnation by identity, not by URL: a
    /// late poll of a worker that was replaced under its own URL publishes
    /// nothing, and the replacement's poll publishes its own.
    #[test]
    fn a_late_poll_of_a_replaced_worker_is_fenced_by_its_identity() {
        let (registry, state) = setup();
        let old = ready_worker("http://w1:8080", "m");
        let old_id = registry.register(Arc::clone(&old)).unwrap();
        registry.remove(&old_id);
        let new = ready_worker("http://w1:8080", "m");
        registry.register(Arc::clone(&new)).unwrap();

        let _ = state.publish_group(&[], vec![(Arc::clone(&old), load(1))]);
        assert!(state.snapshot().is_empty(), "the old worker's poll is late");

        let _ = state.publish_group(&[], vec![(Arc::clone(&new), load(2))]);
        assert_eq!(waiting_of(&state.snapshot(), "http://w1:8080"), Some(2));
    }

    /// A publish hands back the row it took from a worker whose fresh row
    /// does not stand at the URL behind it: one a successor's row replaced,
    /// by a publish that prunes or by one that prunes nothing, and one
    /// pruned with no fresh row. A worker's own row, refreshed, is not
    /// handed back.
    #[test]
    fn a_publish_hands_back_the_rows_it_took_from_other_workers() {
        let (registry, state) = setup();
        let urls = ["http://w1:8080".to_string()];
        let old = ready_worker("http://w1:8080", "m");
        let old_id = registry.register(Arc::clone(&old)).unwrap();
        assert!(state
            .publish_group(&urls, vec![(Arc::clone(&old), load(1))])
            .is_empty());
        assert!(
            state
                .publish_group(&urls, vec![(Arc::clone(&old), load(2))])
                .is_empty(),
            "its own row, refreshed"
        );

        registry.remove(&old_id);
        let new = ready_worker("http://w1:8080", "m");
        let new_id = registry.register(Arc::clone(&new)).unwrap();
        let replaced = state.publish_group(&urls, vec![(Arc::clone(&new), load(3))]);
        assert!(replaced.len() == 1 && Arc::ptr_eq(&replaced[0].0, &old));
        assert_eq!(replaced[0].1.total_waiting_uncached_tokens(), 2);

        registry.remove(&new_id);
        let third = ready_worker("http://w1:8080", "m");
        registry.register(Arc::clone(&third)).unwrap();
        let replaced = state.publish_group(&[], vec![(Arc::clone(&third), load(4))]);
        assert!(
            replaced.len() == 1 && Arc::ptr_eq(&replaced[0].0, &new),
            "a publish that prunes nothing overwrote it"
        );

        let pruned = state.publish_group(&urls, Vec::new());
        assert!(
            pruned.len() == 1 && Arc::ptr_eq(&pruned[0].0, &third),
            "pruned with no fresh row"
        );
        assert!(state.snapshot().is_empty());
    }

    /// The fresh rows can come out of the order of the group's URLs: the
    /// ranks of one engine are gathered. Each worker's own row is still its
    /// own, and a URL with no fresh row is still pruned.
    #[test]
    fn fresh_rows_out_of_the_urls_order_hand_back_no_row_of_their_own() {
        let (registry, state) = setup();
        let workers: Vec<Arc<dyn Worker>> = (0..4)
            .map(|i| {
                let worker = ready_worker(&format!("http://w{i}:8080"), "m");
                registry.register(Arc::clone(&worker)).unwrap();
                worker
            })
            .collect();
        let urls: Vec<String> = workers.iter().map(|w| w.url().to_string()).collect();
        let rows = |order: &[usize]| -> Vec<(Arc<dyn Worker>, Arc<WorkerLoadResponse>)> {
            order
                .iter()
                .map(|&i| (Arc::clone(&workers[i]), load(1)))
                .collect()
        };
        assert!(state.publish_group(&urls, rows(&[0, 1, 2, 3])).is_empty());
        assert!(state.publish_group(&urls, rows(&[2, 0, 3, 1])).is_empty());

        let pruned = state.publish_group(&urls, rows(&[3, 0, 1]));
        assert!(
            pruned.len() == 1 && Arc::ptr_eq(&pruned[0].0, &workers[2]),
            "the one URL with no fresh row"
        );
        for (i, url) in urls.iter().enumerate() {
            let waiting = waiting_of(&state.snapshot(), url);
            assert_eq!(waiting, (i != 2).then_some(1), "{url}");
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
        let _ = state.publish_group(&[], fresh);
        assert_eq!(state.snapshot().len(), 50);

        for worker in &workers {
            worker.set_status(WorkerStatus::NotReady);
            state.enqueue_eviction(Arc::clone(worker));
        }
        let before = state.publish_count();
        let removed = state.apply_pending_evictions();

        assert_eq!(removed.len(), 50);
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
        let _ = state.publish_group(&[], vec![(Arc::clone(&worker), load(1))]);
        state.enqueue_eviction(Arc::clone(&worker));

        state.clear();

        assert!(state.snapshot().is_empty());
        assert!(state.apply_pending_evictions().is_empty());
    }

    /// The batch evicts no worker that is the registry's `Ready` worker
    /// again: one that left and came back ahead of the batch keeps its row,
    /// and is not in the sentinel set.
    #[test]
    fn the_batch_evicts_no_worker_that_is_ready_again() {
        let (registry, state) = setup();
        let worker = ready_worker("http://w1:8080", "m");
        registry.register(Arc::clone(&worker)).unwrap();
        let _ = state.publish_group(&[], vec![(Arc::clone(&worker), load(1))]);
        worker.set_status(WorkerStatus::NotReady);
        state.enqueue_eviction(Arc::clone(&worker));
        worker.set_status(WorkerStatus::Ready);

        let removed = state.apply_pending_evictions();

        assert!(removed.is_empty(), "the worker is current again");
        assert_eq!(waiting_of(&state.snapshot(), "http://w1:8080"), Some(1));
    }

    #[test]
    fn idle_rank_heartbeat_preserves_local_at_sample_while_busy_update_refreshes_it() {
        let (registry, state) = setup();
        let worker = ready_worker("http://w1:8080", "m");
        worker.enable_load_timeline();
        registry.register(Arc::clone(&worker)).unwrap();

        let t0 = Instant::now();
        let initial = Arc::new(WorkerLoadResponse {
            dp_rank_count: 2,
            sampled_at: Some(t0),
            loads: vec![
                SchedulerLoadSnapshot {
                    dp_rank: 0,
                    num_running_reqs: 10,
                    sampled_at: Some(t0),
                    ..Default::default()
                },
                SchedulerLoadSnapshot {
                    dp_rank: 1,
                    num_running_reqs: 0,
                    sampled_at: Some(t0),
                    ..Default::default()
                },
            ],
            ..Default::default()
        });
        let _ = state.publish_group(&[], vec![(Arc::clone(&worker), initial)]);
        assert_eq!(
            state.snapshot().report_for_worker(&worker).map(|r| r.2),
            Some(Some(0))
        );

        // 10 local dispatches arrive before rank 1 sends an idle-only heartbeat.
        for _ in 0..10 {
            worker.increment_load();
        }
        let t1 = t0 + std::time::Duration::from_millis(100);
        let idle_heartbeat = Arc::new(WorkerLoadResponse {
            dp_rank_count: 2,
            sampled_at: Some(t1),
            loads: vec![
                SchedulerLoadSnapshot {
                    dp_rank: 0,
                    num_running_reqs: 10,
                    sampled_at: Some(t0),
                    ..Default::default()
                },
                SchedulerLoadSnapshot {
                    dp_rank: 1,
                    num_running_reqs: 0,
                    sampled_at: Some(t1),
                    ..Default::default()
                },
            ],
            ..Default::default()
        });
        let _ = state.publish_group(&[], vec![(Arc::clone(&worker), idle_heartbeat)]);
        assert_eq!(
            state.snapshot().report_for_worker(&worker).map(|r| r.2),
            Some(Some(0)),
            "an idle-only sibling heartbeat must preserve the previous local_at_sample baseline"
        );

        // Replacing an idle sibling ([0 busy, 1 idle] -> [0 busy, 2 idle])
        // while busy rank 0 keeps its timestamp must also preserve the baseline.
        let t1b = t1 + std::time::Duration::from_millis(50);
        let replaced_idle_sibling = Arc::new(WorkerLoadResponse {
            dp_rank_count: 2,
            sampled_at: Some(t1b),
            loads: vec![
                SchedulerLoadSnapshot {
                    dp_rank: 0,
                    num_running_reqs: 10,
                    sampled_at: Some(t0),
                    ..Default::default()
                },
                SchedulerLoadSnapshot {
                    dp_rank: 2,
                    num_running_reqs: 0,
                    sampled_at: Some(t1b),
                    ..Default::default()
                },
            ],
            ..Default::default()
        });
        let _ = state.publish_group(
            &[],
            vec![(Arc::clone(&worker), replaced_idle_sibling.clone())],
        );
        assert_eq!(
            state.snapshot().report_for_worker(&worker).map(|r| r.2),
            Some(Some(0)),
            "replacing an idle sibling rank while a busy rank keeps its sample must preserve local_at_sample"
        );

        // Re-publishing a separately allocated report with the exact same
        // per-rank timestamps must also preserve the baseline instead of
        // resetting it.
        let replayed_sibling = Arc::new((*replaced_idle_sibling).clone());
        let _ = state.publish_group(&[], vec![(Arc::clone(&worker), replayed_sibling)]);
        assert_eq!(
            state.snapshot().report_for_worker(&worker).map(|r| r.2),
            Some(Some(0)),
            "re-publishing unchanged per-rank timestamps must preserve local_at_sample"
        );

        // Once rank 0 publishes a fresh sample while rank 2 keeps its prior
        // timestamp `t1b`, the busy-rank update forces local_at_sample to 10.
        let t2 = t1 + std::time::Duration::from_millis(100);
        let serving_refresh = Arc::new(WorkerLoadResponse {
            dp_rank_count: 2,
            sampled_at: Some(t2),
            loads: vec![
                SchedulerLoadSnapshot {
                    dp_rank: 0,
                    num_running_reqs: 20,
                    sampled_at: Some(t2),
                    ..Default::default()
                },
                SchedulerLoadSnapshot {
                    dp_rank: 2,
                    num_running_reqs: 0,
                    sampled_at: Some(t1b),
                    ..Default::default()
                },
            ],
            ..Default::default()
        });
        let _ = state.publish_group(&[], vec![(Arc::clone(&worker), serving_refresh)]);
        assert_eq!(
            state.snapshot().report_for_worker(&worker).map(|r| r.2),
            Some(Some(10)),
            "a fresh sample on a serving rank must refresh local_at_sample even when an idle sibling keeps its timestamp"
        );

        // If those 10 local requests finish (worker.load() -> 0) and idle
        // sibling rank 2 sends a heartbeat with unchanged rank membership,
        // the baseline must stay at 10 so 10 replacement sends do not
        // double-count against rank 0's retained row.
        for _ in 0..10 {
            worker.decrement_load();
        }
        let t2_idle_hb = t2 + std::time::Duration::from_millis(20);
        let idle_hb_after_finish = Arc::new(WorkerLoadResponse {
            dp_rank_count: 2,
            sampled_at: Some(t2_idle_hb),
            loads: vec![
                SchedulerLoadSnapshot {
                    dp_rank: 0,
                    num_running_reqs: 20,
                    sampled_at: Some(t2),
                    ..Default::default()
                },
                SchedulerLoadSnapshot {
                    dp_rank: 2,
                    num_running_reqs: 0,
                    sampled_at: Some(t2_idle_hb),
                    ..Default::default()
                },
            ],
            ..Default::default()
        });
        let _ = state.publish_group(&[], vec![(Arc::clone(&worker), idle_hb_after_finish)]);
        assert_eq!(
            state.snapshot().report_for_worker(&worker).map(|r| r.2),
            Some(Some(10)),
            "an idle sibling heartbeat with unchanged rank membership must preserve the prior baseline after completions"
        );

        // Once the idle sibling actually disappears while retaining rank 0's
        // exact row (20 running @ t2), an unpinned grouped worker cannot tell
        // whether local completions happened on rank 0 or the dropped rank, so
        // the baseline clears to None (skipping additive credit rather than
        // double-counting replacements on rank 0).
        let dropped_idle_sibling = Arc::new(WorkerLoadResponse {
            dp_rank_count: 1,
            sampled_at: Some(t2),
            loads: vec![SchedulerLoadSnapshot {
                dp_rank: 0,
                num_running_reqs: 20,
                sampled_at: Some(t2),
                ..Default::default()
            }],
            ..Default::default()
        });
        let _ = state.publish_group(&[], vec![(Arc::clone(&worker), dropped_idle_sibling)]);
        assert_eq!(
            state.snapshot().report_for_worker(&worker).map(|r| r.2),
            Some(None),
            "dropping an idle rank while retaining a busy row must clear local_at_sample to None"
        );

        // Retracting a busy rank ([0 busy, 1 idle] -> [1 idle, 2 idle]) must
        // refresh local_at_sample upward to current load (5 -> 8) even when
        // rank 1 keeps its timestamp and rank 2 arrives idle.
        for _ in 0..5 {
            worker.increment_load();
        }
        let t2b = t2 + std::time::Duration::from_millis(50);
        let two_ranks = Arc::new(WorkerLoadResponse {
            dp_rank_count: 2,
            sampled_at: Some(t2b),
            loads: vec![
                SchedulerLoadSnapshot {
                    dp_rank: 0,
                    num_running_reqs: 10,
                    sampled_at: Some(t2b),
                    ..Default::default()
                },
                SchedulerLoadSnapshot {
                    dp_rank: 1,
                    num_running_reqs: 0,
                    sampled_at: Some(t2b),
                    ..Default::default()
                },
            ],
            ..Default::default()
        });
        let _ = state.publish_group(&[], vec![(Arc::clone(&worker), two_ranks)]);
        assert_eq!(
            state.snapshot().report_for_worker(&worker).map(|r| r.2),
            Some(Some(5))
        );
        for _ in 0..3 {
            worker.increment_load();
        }
        let t3 = t2b + std::time::Duration::from_millis(50);
        let retracted_rank0 = Arc::new(WorkerLoadResponse {
            dp_rank_count: 2,
            sampled_at: Some(t3),
            loads: vec![
                SchedulerLoadSnapshot {
                    dp_rank: 1,
                    num_running_reqs: 0,
                    sampled_at: Some(t2b),
                    ..Default::default()
                },
                SchedulerLoadSnapshot {
                    dp_rank: 2,
                    num_running_reqs: 0,
                    sampled_at: Some(t3),
                    ..Default::default()
                },
            ],
            ..Default::default()
        });
        let _ = state.publish_group(&[], vec![(Arc::clone(&worker), retracted_rank0)]);
        assert_eq!(
            state.snapshot().report_for_worker(&worker).map(|r| r.2),
            Some(Some(8)),
            "retracting a busy rank must refresh local_at_sample to current load"
        );
        for _ in 0..8 {
            worker.decrement_load();
        }

        // Pure polled snapshots omit per-rank sampled_at (None); adding a newly
        // idle rank must NOT treat None == None as an unchanged rank.
        let poll1 = Arc::new(WorkerLoadResponse {
            dp_rank_count: 1,
            loads: vec![SchedulerLoadSnapshot {
                dp_rank: 0,
                num_running_reqs: 0,
                sampled_at: None,
                ..Default::default()
            }],
            ..Default::default()
        });
        let _ = state.publish_group(&[], vec![(Arc::clone(&worker), poll1)]);
        for _ in 0..5 {
            worker.increment_load();
        }
        let poll2 = Arc::new(WorkerLoadResponse {
            dp_rank_count: 2,
            loads: vec![
                SchedulerLoadSnapshot {
                    dp_rank: 0,
                    num_running_reqs: 5,
                    sampled_at: None,
                    ..Default::default()
                },
                SchedulerLoadSnapshot {
                    dp_rank: 1,
                    num_running_reqs: 0,
                    sampled_at: None,
                    ..Default::default()
                },
            ],
            ..Default::default()
        });
        let _ = state.publish_group(&[], vec![(Arc::clone(&worker), poll2)]);
        assert_eq!(
            state.snapshot().report_for_worker(&worker).map(|r| r.2),
            Some(Some(5)),
            "polled rows with sampled_at: None must always refresh local_at_sample"
        );
    }

    #[test]
    fn report_for_worker_ignores_replaced_incarnation_at_same_url() {
        let (registry, state) = setup();
        let old_worker = ready_worker("http://w1:8080", "m");
        registry.register(Arc::clone(&old_worker)).unwrap();
        let _ = state.publish_group(&[], vec![(Arc::clone(&old_worker), load(5))]);

        // Replace at the same URL before eviction flushes the old report.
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
        let (registry, state) = setup();
        let worker = ready_worker("http://w1:8080", "m");
        worker.enable_load_timeline();
        registry.register(Arc::clone(&worker)).unwrap();

        // 10 local requests are in flight at `sampled_at`, then finish before
        // `publish` runs. The baseline must stay 10 (not 0) so 10 replacements
        // do not double-count to 20.
        for _ in 0..10 {
            worker.increment_load();
        }
        std::thread::sleep(std::time::Duration::from_millis(2));
        let sampled_at = Instant::now();
        std::thread::sleep(std::time::Duration::from_millis(2));
        for _ in 0..10 {
            worker.decrement_load();
        }
        let delayed = Arc::new(WorkerLoadResponse {
            dp_rank_count: 1,
            sampled_at: Some(sampled_at),
            loads: vec![SchedulerLoadSnapshot {
                dp_rank: 0,
                num_running_reqs: 10,
                sampled_at: Some(sampled_at),
                ..Default::default()
            }],
            ..Default::default()
        });
        let _ = state.publish_group(&[], vec![(Arc::clone(&worker), delayed)]);
        assert_eq!(
            state.snapshot().report_for_worker(&worker).map(|r| r.2),
            Some(Some(10)),
            "completions between sampled_at and publish must not lower local_at_sample"
        );

        // Conversely, 8 local requests arriving after `sampled_at2` and before
        // `publish` must leave `local_at_sample` at 0 so they count as growth.
        std::thread::sleep(std::time::Duration::from_millis(2));
        let sampled_at2 = Instant::now();
        std::thread::sleep(std::time::Duration::from_millis(2));
        for _ in 0..8 {
            worker.increment_load();
        }
        let external = Arc::new(WorkerLoadResponse {
            dp_rank_count: 1,
            sampled_at: Some(sampled_at2),
            loads: vec![SchedulerLoadSnapshot {
                dp_rank: 0,
                num_running_reqs: 10,
                sampled_at: Some(sampled_at2),
                ..Default::default()
            }],
            ..Default::default()
        });
        let _ = state.publish_group(&[], vec![(Arc::clone(&worker), external)]);
        assert_eq!(
            state.snapshot().report_for_worker(&worker).map(|r| r.2),
            Some(Some(0)),
            "arrivals between sampled_at and publish must not be absorbed into local_at_sample"
        );
    }

    #[test]
    fn merged_push_and_poll_reconciles_against_busy_rank_sample() {
        let (registry, state) = setup();
        let worker = ready_worker("http://w1:8080", "m");
        worker.enable_load_timeline();
        registry.register(Arc::clone(&worker)).unwrap();

        // Rank 0 pushed idle at t_push while local load was 0. Then 10 local
        // requests arrive and are already counted on polled rank 1 at t_poll.
        // `monitor.rs` dates the merged response at the earlier push (`t_push`),
        // but reconciling against the busy rank's sample (`t_poll`) keeps the
        // baseline at 10 instead of 0 so those 10 dispatches are not counted twice.
        std::thread::sleep(std::time::Duration::from_millis(2));
        let t_push = Instant::now();
        std::thread::sleep(std::time::Duration::from_millis(2));
        for _ in 0..10 {
            worker.increment_load();
        }
        std::thread::sleep(std::time::Duration::from_millis(2));
        let t_poll = Instant::now();

        let merged_idle_push_busy_poll = Arc::new(WorkerLoadResponse {
            dp_rank_count: 2,
            sampled_at: Some(t_push),
            loads: vec![
                SchedulerLoadSnapshot {
                    dp_rank: 0,
                    num_running_reqs: 0,
                    sampled_at: Some(t_push),
                    ..Default::default()
                },
                SchedulerLoadSnapshot {
                    dp_rank: 1,
                    num_running_reqs: 10,
                    sampled_at: Some(t_poll),
                    ..Default::default()
                },
            ],
            ..Default::default()
        });
        let _ = state.publish_group(&[], vec![(Arc::clone(&worker), merged_idle_push_busy_poll)]);
        assert_eq!(
            state.snapshot().report_for_worker(&worker).map(|r| r.2),
            Some(Some(10)),
            "merged earlier idle push + newer busy poll must reconcile at the busy rank's sample"
        );

        // When both ranks are busy at distinct timestamps and local load
        // changed between them, the baseline must clear to None rather than
        // guessing rank attribution.
        let (registry2, state2) = setup();
        let worker2 = ready_worker("http://w2:8080", "m");
        worker2.enable_load_timeline();
        registry2.register(Arc::clone(&worker2)).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(2));
        let t2_push = Instant::now();
        std::thread::sleep(std::time::Duration::from_millis(2));
        for _ in 0..10 {
            worker2.increment_load();
        }
        std::thread::sleep(std::time::Duration::from_millis(2));
        let t2_poll = Instant::now();
        let merged_two_busy_ranks = Arc::new(WorkerLoadResponse {
            dp_rank_count: 2,
            sampled_at: Some(t2_push),
            loads: vec![
                SchedulerLoadSnapshot {
                    dp_rank: 0,
                    num_running_reqs: 5,
                    sampled_at: Some(t2_push),
                    ..Default::default()
                },
                SchedulerLoadSnapshot {
                    dp_rank: 1,
                    num_running_reqs: 10,
                    sampled_at: Some(t2_poll),
                    ..Default::default()
                },
            ],
            ..Default::default()
        });
        let _ = state2.publish_group(&[], vec![(Arc::clone(&worker2), merged_two_busy_ranks)]);
        assert_eq!(
            state2.snapshot().report_for_worker(&worker2).map(|r| r.2),
            Some(None),
            "merged busy ranks spanning a local load change must yield an unknown baseline"
        );

        // If local load was 0 at every contributing busy rank's sample instant,
        // a transient local request that started and finished between t0 and t1
        // must still preserve a 0 baseline so subsequent dispatches count as growth.
        let (registry3, state3) = setup();
        let worker3 = ready_worker("http://w3:8080", "m");
        worker3.enable_load_timeline();
        registry3.register(Arc::clone(&worker3)).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(2));
        let t3_a = Instant::now();
        std::thread::sleep(std::time::Duration::from_millis(2));
        worker3.increment_load();
        worker3.decrement_load();
        std::thread::sleep(std::time::Duration::from_millis(2));
        let t3_b = Instant::now();
        let external_both_zero = Arc::new(WorkerLoadResponse {
            dp_rank_count: 2,
            sampled_at: Some(t3_a),
            loads: vec![
                SchedulerLoadSnapshot {
                    dp_rank: 0,
                    num_running_reqs: 5,
                    sampled_at: Some(t3_a),
                    ..Default::default()
                },
                SchedulerLoadSnapshot {
                    dp_rank: 1,
                    num_running_reqs: 5,
                    sampled_at: Some(t3_b),
                    ..Default::default()
                },
            ],
            ..Default::default()
        });
        let _ = state3.publish_group(&[], vec![(Arc::clone(&worker3), external_both_zero)]);
        assert_eq!(
            state3.snapshot().report_for_worker(&worker3).map(|r| r.2),
            Some(Some(0)),
            "zero local load at every busy rank's sample instant must preserve a 0 baseline across a transient request"
        );
    }
}
