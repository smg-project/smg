use std::{
    sync::{
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
        Arc, LazyLock, OnceLock,
    },
    time::{Duration, Instant},
};

use dashmap::DashMap;
use rustc_hash::FxBuildHasher;
use serde::Serialize;
use tokio::sync::{futures::OwnedNotified, Notify};
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use super::{
    gauge_histogram::{BucketBounds, GaugeHistogramHandle, GaugeHistogramVec},
    metrics::Metrics,
};
use crate::policies::utils::PeriodicTask;

static INFLIGHT_AGE_BOUNDS: BucketBounds<11> =
    BucketBounds::new([30, 60, 180, 300, 600, 1200, 3600, 7200, 14400, 28800, 86400]);
static INFLIGHT_AGE_HISTOGRAM: GaugeHistogramVec<11> =
    GaugeHistogramVec::new("smg_http_inflight_request_age_count", &INFLIGHT_AGE_BOUNDS);
static INFLIGHT_AGE_HANDLE: LazyLock<GaugeHistogramHandle> =
    LazyLock::new(|| INFLIGHT_AGE_HISTOGRAM.register_no_labels());

pub struct InFlightRequestTracker {
    instance_id: Uuid,
    requests: DashMap<u64, Instant, FxBuildHasher>,
    /// `DashMap::len` and `is_empty` would lock every shard.
    count: AtomicUsize,
    next_id: AtomicU64,
    sampler: OnceLock<PeriodicTask>,
    draining: AtomicBool,
    drain_signal: CancellationToken,
    upgraded: AtomicUsize,
    drain_complete: Notify,
    /// Set when shutdown abandons the drain. Never reset.
    gave_up: AtomicBool,
    gave_up_notice: Arc<Notify>,
}

impl InFlightRequestTracker {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            instance_id: Uuid::now_v7(),
            requests: DashMap::with_hasher(FxBuildHasher),
            count: AtomicUsize::new(0),
            next_id: AtomicU64::new(0),
            sampler: OnceLock::new(),
            draining: AtomicBool::new(false),
            drain_signal: CancellationToken::new(),
            upgraded: AtomicUsize::new(0),
            drain_complete: Notify::new(),
            gave_up: AtomicBool::new(false),
            gave_up_notice: Arc::new(Notify::new()),
        })
    }

    pub fn start_sampler(self: &Arc<Self>, interval_secs: u64) {
        let tracker = self.clone();
        let task = PeriodicTask::spawn(interval_secs, "InFlightRequestSampler", move || {
            tracker.sample_and_record();
        });
        #[expect(
            clippy::expect_used,
            reason = "start_sampler is called once at startup; double-init is a fatal bug"
        )]
        self.sampler
            .set(task)
            .expect("start_sampler is called once at startup; double-init is a bug");
    }

    pub fn track(self: &Arc<Self>) -> InFlightGuard {
        self.track_from(Instant::now())
    }

    /// Track a request until the returned guard drops, its age counted from `started`, its arrival
    /// at the edge.
    pub fn track_from(self: &Arc<Self>, started: Instant) -> InFlightGuard {
        let request_id = self.next_id.fetch_add(1, Ordering::Relaxed);
        // Count first: a drain check must never see zero once admission began.
        self.count.fetch_add(1, Ordering::AcqRel);
        self.requests.insert(request_id, started);
        InFlightGuard {
            tracker: self.clone(),
            request_id,
        }
    }

    pub fn len(&self) -> usize {
        self.count.load(Ordering::Acquire)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub(crate) fn instance_id(&self) -> Uuid {
        self.instance_id
    }

    /// Upgraded connections outlive the response and need protocol-specific draining; discard the
    /// snapshot if the instance ID changes.
    pub fn snapshot(&self) -> InFlightSnapshot {
        InFlightSnapshot {
            instance_id: self.instance_id,
            request_ids: self.requests.iter().map(|entry| *entry.key()).collect(),
        }
    }

    /// Begin graceful shutdown: mark the tracker as draining and wake tasks waiting for that.
    pub fn begin_drain(&self) {
        // Pair with upgrade admission: either the upgrade sees drain, or
        // shutdown sees the upgrade registered before its drain check.
        self.draining.store(true, Ordering::SeqCst);
        self.drain_signal.cancel();
    }

    #[inline]
    pub fn is_draining(&self) -> bool {
        self.draining.load(Ordering::SeqCst)
    }

    pub(crate) async fn draining(&self) {
        self.drain_signal.cancelled().await;
    }

    pub(crate) fn track_upgrade(self: &Arc<Self>) -> UpgradeGuard {
        self.upgraded.fetch_add(1, Ordering::SeqCst);
        UpgradeGuard(self.clone())
    }

    pub(crate) fn upgraded_sessions(&self) -> usize {
        self.upgraded.load(Ordering::SeqCst)
    }

    pub(crate) fn shutdown_pending(&self) -> bool {
        !self.is_empty() || self.upgraded_sessions() != 0
    }

    pub(crate) async fn wait_for_shutdown(&self, timeout: Duration) -> bool {
        self.wait_until(timeout, || !self.shutdown_pending()).await
    }

    /// Returns `true` when all requests drain, `false` on timeout.
    pub async fn wait_for_drain(&self, max_timeout: Duration) -> bool {
        self.wait_until(max_timeout, || self.is_empty()).await
    }

    async fn wait_until(&self, max_timeout: Duration, done: impl Fn() -> bool) -> bool {
        if done() {
            return true;
        }
        tokio::time::timeout(max_timeout, async {
            loop {
                // Subscribe first so a guard dropping between the check and wait cannot be missed.
                let notified = self.drain_complete.notified();
                if done() {
                    return;
                }
                notified.await;
            }
        })
        .await
        .is_ok()
    }

    /// Mark the drain abandoned and wake requests still waiting on handlers, so
    /// `middleware::shutdown_notice` can respond before listeners close connections.
    pub fn give_up_drain(&self) {
        self.gave_up.store(true, Ordering::Release);
        self.gave_up_notice.notify_waiters();
    }

    #[inline]
    pub fn gave_up_drain(&self) -> bool {
        self.gave_up.load(Ordering::Acquire)
    }

    /// Poll once to register, then check [`Self::gave_up_drain`]. A future created after
    /// the drain gives up misses that wakeup and can wait forever.
    pub fn drain_given_up(&self) -> OwnedNotified {
        Arc::clone(&self.gave_up_notice).notified_owned()
    }

    pub fn compute_bucket_counts(&self) -> Vec<usize> {
        let ages = self.collect_ages();
        INFLIGHT_AGE_BOUNDS.compute_counts(&ages)
    }

    fn collect_ages(&self) -> Vec<u64> {
        let now = Instant::now();
        self.requests
            .iter()
            .map(|entry| now.duration_since(*entry.value()).as_secs())
            .collect()
    }

    /// Per-event gauge writes can interleave and leave the connection gauge one too high; this
    /// periodic write corrects it.
    fn sample_and_record(&self) {
        let counts = self.compute_bucket_counts();
        INFLIGHT_AGE_HANDLE.set_counts(&counts);
        Metrics::set_http_connections_active(self.len());
    }
}

/// The requests in flight, as process-local IDs unrelated to client request IDs, under the
/// tracker's instance ID.
#[derive(Serialize)]
pub struct InFlightSnapshot {
    pub instance_id: Uuid,
    pub request_ids: Vec<u64>,
}

pub(crate) struct UpgradeGuard(Arc<InFlightRequestTracker>);

impl Drop for UpgradeGuard {
    fn drop(&mut self) {
        if self.0.upgraded.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.0.drain_complete.notify_waiters();
        }
    }
}

pub struct InFlightGuard {
    tracker: Arc<InFlightRequestTracker>,
    request_id: u64,
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        self.tracker.requests.remove(&self.request_id);
        let was = self.tracker.count.fetch_sub(1, Ordering::AcqRel);
        // The last guard may drop before it sees `begin_drain`'s store. Notify even outside
        // drain since waiters recheck the condition.
        if was == 1 {
            self.tracker.drain_complete.notify_waiters();
        }
    }
}

#[cfg(test)]
#[path = "../../tests/unit/observability/inflight_tracker/tests.rs"]
mod tests;
