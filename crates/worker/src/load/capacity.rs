#[cfg(test)]
use std::sync::atomic::{AtomicBool, AtomicUsize};
use std::sync::{
    atomic::{AtomicU16, AtomicU8, Ordering},
    Arc, Weak,
};

use futures::FutureExt as _;
use tokio::sync::{broadcast, watch};

use crate::{
    identity::{basic::Worker, running_window::WINDOW_LABELS},
    labels::shadow_set,
    load::{monitor::pushed_expected_dp_ranks, state::LoadSnapshot},
    registry::{event::WorkerEvent, snapshot::any_model_shown, Generation, WorkerRegistry},
    worker::{LoadReportSource, LoadTelemetry, WorkerType},
};

/// One awaited event plus `MAX_COALESCED_EVENTS - 1` immediately ready events.
const MAX_COALESCED_EVENTS: usize = 1024;

/// Which precedence tier produced the most recently computed capacity value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum CapacitySource {
    LegacyFallback = 0,
    Override = 1,
    WorkerReported = 2,
    /// Also used when workers exist and none reports.
    Mixed = 3,
}

impl CapacitySource {
    pub fn from_u8(raw: u8) -> Self {
        match raw {
            1 => Self::Override,
            2 => Self::WorkerReported,
            3 => Self::Mixed,
            _ => Self::LegacyFallback,
        }
    }
}

/// Configuration of the `WorkerCapacity` tracker.
#[derive(Debug, Clone)]
pub struct CapacityTrackerSettings {
    /// `None` or `Some(0)` derives capacity from workers.
    pub override_capacity: Option<u16>,
    pub slots_per_worker: u16,
    pub legacy_max_concurrent_requests: u16,
}

impl CapacityTrackerSettings {
    /// Maps an `i32` override (0 = derive), the shape of the `--worker-capacity-override` flag, to
    /// the `Option<u16>` field.
    pub fn with_override(raw: i32) -> Self {
        let override_capacity = u16::try_from(raw).ok().filter(|n| *n > 0);
        if override_capacity.is_none() && raw != 0 {
            tracing::warn!(
                value = raw,
                max = u16::MAX,
                "worker-capacity-override out of u16 range; falling back to dynamic capacity"
            );
        }
        Self {
            override_capacity,
            ..Self::default()
        }
    }
}

impl Default for CapacityTrackerSettings {
    fn default() -> Self {
        Self {
            override_capacity: None,
            slots_per_worker: 64,
            legacy_max_concurrent_requests: 1024,
        }
    }
}

type WindowObserver = Arc<dyn Fn(Option<u64>) + Send + Sync>;

/// Tracks aggregate backend capacity derived from a `WorkerRegistry`.
///
/// One supervised tokio task subscribes to worker lifecycle events and
/// recomputes capacity by the 4-tier precedence (see `recompute`).
/// Consumers read `current()` or react to changes via `watch()`.
///
/// **Lifecycle.** The struct holds no `Arc` to the registry or to its own
/// settings; the event task holds `Weak` references, upgraded per iteration. When
/// the last `Arc<WorkerCapacity>` drops, the next event makes the task exit; so
/// does `RecvError::Closed` when the registry drops. No Arc cycle.
pub struct WorkerCapacity {
    capacity: AtomicU16,
    source: AtomicU8,
    watch_tx: watch::Sender<u16>,
    on_windows: Option<WindowObserver>,
    #[cfg(test)]
    recompute_count: AtomicUsize,
    #[cfg(test)]
    event_loop_ready: tokio::sync::Notify,
    #[cfg(test)]
    panic_before_recompute: AtomicBool,
}

impl WorkerCapacity {
    #[inline]
    pub fn current(&self) -> u16 {
        self.capacity.load(Ordering::Acquire)
    }

    /// Which tier produced the current capacity.
    pub fn source(&self) -> CapacitySource {
        CapacitySource::from_u8(self.source.load(Ordering::Acquire))
    }

    /// Receiver for reacting to capacity changes.
    pub fn watch(&self) -> watch::Receiver<u16> {
        self.watch_tx.subscribe()
    }

    #[cfg(test)]
    pub(crate) fn for_test_with_value(capacity: u16, source: CapacitySource) -> Arc<Self> {
        let (tx, _rx) = watch::channel(capacity);
        Arc::new(Self {
            capacity: AtomicU16::new(capacity),
            source: AtomicU8::new(source as u8),
            watch_tx: tx,
            on_windows: None,
            recompute_count: AtomicUsize::new(0),
            event_loop_ready: tokio::sync::Notify::new(),
            panic_before_recompute: AtomicBool::new(false),
        })
    }

    /// Construct a `WorkerCapacity`, compute the initial value synchronously (so `current()` is
    /// valid at once), and spawn the supervised event-loop task.
    pub fn spawn<G: Generation>(
        registry: Arc<WorkerRegistry<G>>,
        settings: CapacityTrackerSettings,
    ) -> Arc<Self> {
        Self::spawn_with(registry, settings, None)
    }

    /// Spawn a tracker that calls `on_windows` with the healthy `Regular`/`Decode` window sum.
    pub fn spawn_windows<G: Generation>(
        registry: Arc<WorkerRegistry<G>>,
        on_windows: impl Fn(Option<u64>) + Send + Sync + 'static,
    ) -> Arc<Self> {
        let observer = Some(Arc::new(on_windows) as WindowObserver);
        Self::spawn_with(registry, CapacityTrackerSettings::default(), observer)
    }

    fn spawn_with<G: Generation>(
        registry: Arc<WorkerRegistry<G>>,
        settings: CapacityTrackerSettings,
        on_windows: Option<WindowObserver>,
    ) -> Arc<Self> {
        // Subscribe before taking the initial snapshot so mutations during
        // construction remain buffered for the event loop.
        let mut events = registry.subscribe_events();
        let mut model_refreshes = registry.subscribe_model_refreshes();

        let live = live_workers(&registry);
        let workers: Vec<_> = live.iter().filter(|w| w.is_healthy()).cloned().collect();
        let mut moves = window_moves(&workers);
        if let Some(cb) = &on_windows {
            cb(reported_window_sum(&live));
        }
        let (initial_capacity, initial_source) = recompute(&settings, &workers);

        let (watch_tx, _initial_rx) = watch::channel(initial_capacity);

        let this = Arc::new(Self {
            capacity: AtomicU16::new(initial_capacity),
            source: AtomicU8::new(initial_source as u8),
            watch_tx,
            on_windows,
            #[cfg(test)]
            recompute_count: AtomicUsize::new(0),
            #[cfg(test)]
            event_loop_ready: tokio::sync::Notify::new(),
            #[cfg(test)]
            panic_before_recompute: AtomicBool::new(false),
        });

        let weak_tracker = Arc::downgrade(&this);
        let weak_registry = Arc::downgrade(&registry);
        let task_settings = settings;
        #[expect(
            clippy::disallowed_methods,
            reason = "supervised long-lived task: panics are caught and restarted; holds Weak refs so it cannot keep the tracker or registry alive"
        )]
        tokio::spawn(async move {
            let mut resync = false;
            loop {
                let result = std::panic::AssertUnwindSafe(run_event_loop(
                    weak_tracker.clone(),
                    weak_registry.clone(),
                    task_settings.clone(),
                    &mut events,
                    &mut model_refreshes,
                    &mut moves,
                    resync,
                ))
                .catch_unwind()
                .await;
                match result {
                    Ok(()) => break,
                    Err(payload) => {
                        let msg = payload
                            .downcast_ref::<&str>()
                            .copied()
                            .map(String::from)
                            .or_else(|| payload.downcast_ref::<String>().cloned())
                            .unwrap_or_else(|| "(non-string panic)".into());
                        tracing::error!(
                            panic.message = %msg,
                            "WorkerCapacity event task panicked; restarting in 1s"
                        );
                        resync = true;
                        tokio::time::sleep(std::time::Duration::from_secs(1)).await;
                    }
                }
            }
        });

        this
    }
}

/// Subscribed before the windows are read, so a move made after that read is still told.
fn window_moves(workers: &[Arc<dyn Worker>]) -> Vec<watch::Receiver<u16>> {
    workers
        .iter()
        .filter_map(|worker| worker.running_window_moves())
        .collect()
}

async fn window_moved(moves: &mut [watch::Receiver<u16>]) {
    if moves.is_empty() {
        return std::future::pending().await;
    }
    let told = moves.iter_mut().map(|moves| Box::pin(moves.changed()));
    let _ = futures::future::select_all(told).await;
}

fn worker_window(w: &dyn Worker) -> Option<u64> {
    let window = u64::from(w.max_running_requests().filter(|&n| n > 0)?);
    let meta = w.metadata();
    let labels = &meta.spec.labels;
    let parse = |k| labels.get(k).and_then(|v| v.parse::<usize>().ok());
    let discovered = WINDOW_LABELS
        .iter()
        .find(|&&k| parse(k).is_some_and(|n| n > 0))
        .is_some_and(|k| meta.discovered_labels.get(*k) == labels.get(*k));
    let attn_all = labels
        .get("enable_dp_attention")
        .is_some_and(|v| v == "true");
    if w.dp_rank().is_some() || !discovered || attn_all {
        return Some(window);
    }
    let replicas = if parse("attn_dp_size").is_some_and(|n| n > 1) {
        parse("dp_size")
    } else {
        w.dp_size().or_else(|| parse("dp_size"))
    };
    Some(window.saturating_mul(replicas.filter(|&n| n > 1).unwrap_or(1) as u64))
}

/// Mean active KV occupancy (permille) and running requests extrapolated across healthy servers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvPressure {
    pub active_kv_permille: u16,
    pub extrapolated_running: u64,
}

/// Healthy single-model `Regular`/`Decode` serving window and active KV pressure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ServingWindow {
    pub window_sum: u64,
    pub workers: u32,
    pub kv: Option<KvPressure>,
}

fn scale_u64(v: u64, num: u64, den: u64) -> u64 {
    u64::try_from(u128::from(v) * u128::from(num) / u128::from(den)).unwrap_or(u64::MAX)
}

fn worker_kv_sample(w: &Arc<dyn Worker>, loads: &LoadSnapshot) -> Option<(f64, u64)> {
    let (rep, _) = loads.report_or_kept_for_worker(w)?;
    if rep.source == LoadReportSource::None || !rep.ranks_are_dp_ranks() {
        return None;
    }
    let scraped = rep.source == LoadReportSource::Scrape;
    let valid = |v: f64| (v.is_finite() && v >= 0.0).then(|| v.min(1.0));
    let (mut kv_sum, mut run, mut n, mut rows) = (0.0, 0u64, 0u64, 0u64);
    for r in rep.current_ranks() {
        rows += 1;
        if r.is_placeholder || r.num_running_reqs < 0 {
            continue;
        }
        // Without `active_token_usage`, keep measured scrape zeros and native idle rows.
        if let Some(k) = match r.active_token_usage {
            Some(a) => valid(a),
            None => valid(r.token_usage).and_then(|u| match (scraped, r.num_running_reqs > 0) {
                (true, false) => (u == 0.0).then_some(0.0),
                (true, true) => Some(u),
                (false, true) => (u > 0.0).then_some(u),
                (false, false) => (r.max_total_num_tokens > 0
                    && (u > 0.0
                        || r.num_used_tokens == 0
                        || r.kept.contains(LoadTelemetry::USED_TOKENS)))
                .then_some(0.0),
            }),
        } {
            (kv_sum, run, n) = (kv_sum + k, run + r.num_running_reqs as u64, n + 1);
        }
    }
    let width = rep
        .verified_dp_rank_count()
        .or_else(|| loads.physical_dp_ranks(w.as_ref()));
    let ranks = if scraped || w.dp_rank().is_some() {
        n
    } else if let Some(v) = width {
        u64::from(v).max(n)
    } else {
        let ph = rep.loads.iter().any(|r| r.is_placeholder);
        let adv = if ph {
            0
        } else {
            rep.dp_rank_count.max(0) as u64
        };
        (pushed_expected_dp_ranks(w) as u64)
            .max(rows)
            .max(adv)
            .max(n)
    };
    (n > 0).then(|| (kv_sum / n as f64, scale_u64(run, ranks, n)))
}

/// Snapshot the healthy single-model `Regular`/`Decode` serving window and active KV pressure.
pub fn serving_window<G: Generation>(
    reg: &WorkerRegistry<G>,
    loads: Option<&LoadSnapshot>,
) -> Option<ServingWindow> {
    serving_window_and_kv(&live_workers(reg), loads)
}

pub(super) fn serving_window_and_kv(
    workers: &[Arc<dyn Worker>],
    loads: Option<&LoadSnapshot>,
) -> Option<ServingWindow> {
    let (mut sum, mut reported, mut unreported, mut model) = (0u64, 0u64, 0u64, None::<String>);
    let (mut kv_sum, mut run_sum, mut n) = (0.0f64, 0u64, 0u32);
    for w in workers {
        if !matches!(w.worker_type(), WorkerType::Regular | WorkerType::Decode) {
            continue;
        }
        if any_model_shown(w.as_ref(), &mut |id| {
            model.get_or_insert_with(|| id.to_owned()) != id
        }) {
            return None;
        }
        if w.is_healthy() {
            match worker_window(w.as_ref()) {
                Some(window) => (sum, reported) = (sum.saturating_add(window), reported + 1),
                None => unreported += 1,
            }
            if let Some((kv, run)) = loads.and_then(|s| worker_kv_sample(w, s)) {
                (kv_sum, run_sum, n) = (kv_sum + kv, run_sum.saturating_add(run), n + 1);
            }
        }
    }
    (reported > 0).then(|| {
        let window_sum = sum.saturating_add((sum / reported).max(1).saturating_mul(unreported));
        let workers = u32::try_from(reported + unreported).unwrap_or(u32::MAX);
        let kv = (n > 0).then(|| KvPressure {
            active_kv_permille: (kv_sum * 1000.0 / f64::from(n)).round().clamp(0.0, 1000.0) as u16,
            extrapolated_running: scale_u64(run_sum, u64::from(workers), u64::from(n)),
        });
        ServingWindow {
            window_sum,
            workers,
            kv,
        }
    })
}

pub(super) fn reported_window_sum(workers: &[Arc<dyn Worker>]) -> Option<u64> {
    serving_window_and_kv(workers, None).map(|w| w.window_sum)
}

/// Collected into a Vec so the registry's internal locks are not held while iterating.
fn live_workers<G: Generation>(registry: &WorkerRegistry<G>) -> Vec<Arc<dyn Worker>> {
    registry
        .get_all()
        .into_iter()
        .filter(|w| shadow_set(w.as_ref()).is_none())
        .collect()
}

async fn run_event_loop<G: Generation>(
    tracker: Weak<WorkerCapacity>,
    registry: Weak<WorkerRegistry<G>>,
    settings: CapacityTrackerSettings,
    events: &mut broadcast::Receiver<WorkerEvent>,
    model_refreshes: &mut watch::Receiver<u64>,
    moves: &mut Vec<watch::Receiver<u16>>,
    resync: bool,
) {
    use tokio::sync::broadcast::error::{RecvError, TryRecvError};

    #[cfg(test)]
    if let Some(t) = tracker.upgrade() {
        t.event_loop_ready.notify_one();
    }

    let mut wait_for_event = !resync;
    loop {
        if wait_for_event {
            let received = tokio::select! {
                received = events.recv() => received.map(|_event| ()),
                changed = model_refreshes.changed() => {
                    let _ = model_refreshes.borrow_and_update();
                    changed.map_err(|_| RecvError::Closed)
                }
                () = window_moved(moves) => Ok(()),
            };
            match received {
                Ok(()) => {}
                Err(RecvError::Lagged(n)) => {
                    tracing::warn!(
                        skipped = n,
                        "WorkerCapacity event task lagged; recomputing from snapshot"
                    );
                }
                Err(RecvError::Closed) => {
                    tracing::info!("WorkerCapacity event task exiting: registry dropped");
                    break;
                }
            }

            let mut events_closed = false;
            for _ in 1..MAX_COALESCED_EVENTS {
                match events.try_recv() {
                    Ok(_event) => {}
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Lagged(n)) => {
                        tracing::warn!(
                            skipped = n,
                            "WorkerCapacity event task lagged; recomputing from snapshot"
                        );
                    }
                    Err(TryRecvError::Closed) => {
                        events_closed = true;
                        break;
                    }
                }
            }
            if events_closed {
                tracing::info!("WorkerCapacity event task exiting: registry dropped");
                break;
            }
        }
        wait_for_event = true;

        let Some(t) = tracker.upgrade() else {
            tracing::info!("WorkerCapacity event task exiting: tracker dropped");
            break;
        };
        let Some(r) = registry.upgrade() else {
            tracing::info!("WorkerCapacity event task exiting: registry dropped");
            break;
        };

        #[cfg(test)]
        assert!(
            !t.panic_before_recompute.swap(false, Ordering::Relaxed),
            "test panic before capacity recompute"
        );

        let live = live_workers(&r);
        let workers: Vec<_> = live.iter().filter(|w| w.is_healthy()).cloned().collect();
        *moves = window_moves(&workers);
        #[cfg(test)]
        t.recompute_count.fetch_add(1, Ordering::Relaxed);
        if let Some(cb) = &t.on_windows {
            cb(reported_window_sum(&live));
        }
        let (new_capacity, new_source) = recompute(&settings, &workers);

        let old_capacity = t.capacity.swap(new_capacity, Ordering::AcqRel);
        let old_source_raw = t.source.swap(new_source as u8, Ordering::AcqRel);
        let new_source_raw = new_source as u8;

        let capacity_changed = new_capacity != old_capacity;
        let source_changed = new_source_raw != old_source_raw;

        if capacity_changed {
            let _ = t.watch_tx.send(new_capacity);
        }

        if t.on_windows.is_none() && (capacity_changed || source_changed) {
            tracing::info!(
                old = old_capacity,
                new = new_capacity,
                old_source = ?CapacitySource::from_u8(old_source_raw),
                new_source = ?new_source,
                "backend capacity updated"
            );
        }

        // Drop the strong refs before awaiting so the task does not keep
        // the tracker or registry alive while it sleeps.
        drop(t);
        drop(r);
    }
}

/// The caller must filter `workers` to healthy ones.
pub(super) fn recompute(
    settings: &CapacityTrackerSettings,
    workers: &[Arc<dyn Worker>],
) -> (u16, CapacitySource) {
    if let Some(n) = settings.override_capacity {
        if n > 0 {
            return (n, CapacitySource::Override);
        }
    }

    let total_workers = workers.len();
    if total_workers == 0 {
        return (
            settings.legacy_max_concurrent_requests,
            CapacitySource::LegacyFallback,
        );
    }

    let mut sum_reported: u32 = 0;
    let mut non_reporters: usize = 0;
    for w in workers {
        match w.max_running_requests() {
            Some(n) => sum_reported = sum_reported.saturating_add(u32::from(n)),
            None => non_reporters += 1,
        }
    }

    if non_reporters == 0 {
        let capped = sum_reported.min(u32::from(u16::MAX)) as u16;
        return (capped, CapacitySource::WorkerReported);
    }

    let from_non_reporters =
        (non_reporters as u32).saturating_mul(u32::from(settings.slots_per_worker));
    let total = sum_reported.saturating_add(from_non_reporters);
    let capped = total.min(u32::from(u16::MAX)) as u16;
    (capped, CapacitySource::Mixed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_capacity_source_round_trips_through_u8() {
        for src in [
            CapacitySource::LegacyFallback,
            CapacitySource::Override,
            CapacitySource::WorkerReported,
            CapacitySource::Mixed,
        ] {
            let raw = src as u8;
            assert_eq!(CapacitySource::from_u8(raw), src);
        }
    }

    #[test]
    fn test_capacity_source_unknown_u8_decodes_to_legacy() {
        assert_eq!(CapacitySource::from_u8(99), CapacitySource::LegacyFallback);
    }

    #[test]
    fn test_settings_default_has_sensible_values() {
        let s = CapacityTrackerSettings::default();
        assert_eq!(s.override_capacity, None);
        assert_eq!(s.slots_per_worker, 64);
        assert_eq!(s.legacy_max_concurrent_requests, 1024);
    }

    #[test]
    fn test_settings_override_zero_treated_as_none() {
        let s = CapacityTrackerSettings::with_override(0);
        assert!(
            s.override_capacity.is_none(),
            "0 is the sentinel for 'derive'"
        );
    }

    #[test]
    fn test_settings_override_nonzero_preserved() {
        let s = CapacityTrackerSettings::with_override(2048);
        assert_eq!(s.override_capacity, Some(2048));
    }

    use std::collections::HashMap;

    use crate::{
        test_support::BasicWorkerBuilder,
        worker::{SchedulerLoadSnapshot, WorkerLoadResponse},
    };

    fn worker_with_capacity(url: &str, reported: Option<u16>) -> Arc<dyn Worker> {
        let mut labels = HashMap::new();
        if let Some(n) = reported {
            labels.insert("max_running_requests".to_string(), n.to_string());
        }
        Arc::new(BasicWorkerBuilder::new(url).labels(labels).build())
    }

    #[test]
    fn test_recompute_tier1_override_wins_even_with_workers() {
        let settings = CapacityTrackerSettings {
            override_capacity: Some(512),
            ..Default::default()
        };
        let workers = vec![worker_with_capacity("http://w1", Some(256))];
        let (capacity, source) = recompute(&settings, &workers);
        assert_eq!(capacity, 512);
        assert_eq!(source, CapacitySource::Override);
    }

    #[test]
    fn test_recompute_tier4_no_workers_uses_legacy_fallback() {
        let settings = CapacityTrackerSettings {
            legacy_max_concurrent_requests: 256,
            ..Default::default()
        };
        let (capacity, source) = recompute(&settings, &[]);
        assert_eq!(capacity, 256);
        assert_eq!(source, CapacitySource::LegacyFallback);
    }

    #[test]
    fn test_recompute_tier2_all_workers_report() {
        let settings = CapacityTrackerSettings::default();
        let workers = vec![
            worker_with_capacity("http://w1", Some(256)),
            worker_with_capacity("http://w2", Some(128)),
        ];
        let (capacity, source) = recompute(&settings, &workers);
        assert_eq!(capacity, 384);
        assert_eq!(source, CapacitySource::WorkerReported);
    }

    #[test]
    fn test_recompute_tier3_mixed_reporters_and_non_reporters() {
        let settings = CapacityTrackerSettings {
            slots_per_worker: 64,
            ..Default::default()
        };
        let workers = vec![
            worker_with_capacity("http://w1", Some(256)),
            worker_with_capacity("http://w2", None),
        ];
        let (capacity, source) = recompute(&settings, &workers);
        assert_eq!(capacity, 256 + 64);
        assert_eq!(source, CapacitySource::Mixed);
    }

    #[test]
    fn test_recompute_tier3_zero_reporters_uses_worker_count() {
        let settings = CapacityTrackerSettings {
            slots_per_worker: 64,
            ..Default::default()
        };
        let workers = vec![
            worker_with_capacity("http://w1", None),
            worker_with_capacity("http://w2", None),
            worker_with_capacity("http://w3", None),
        ];
        let (capacity, source) = recompute(&settings, &workers);
        assert_eq!(capacity, 3 * 64);
        assert_eq!(source, CapacitySource::Mixed);
    }

    #[test]
    fn test_recompute_counts_a_worker_whose_record_states_a_window() {
        let settings = CapacityTrackerSettings {
            slots_per_worker: 64,
            ..Default::default()
        };
        let worker = worker_with_capacity("http://w1", None);
        let workers = [Arc::clone(&worker)];
        assert_eq!(recompute(&settings, &workers), (64, CapacitySource::Mixed));

        worker.record_running_window(&WorkerLoadResponse {
            dp_rank_count: 1,
            loads: vec![SchedulerLoadSnapshot {
                max_running_requests: 32,
                ..Default::default()
            }],
            ..Default::default()
        });
        assert_eq!(
            recompute(&settings, &workers),
            (32, CapacitySource::WorkerReported)
        );
    }

    #[test]
    fn reported_window_sum_counts_only_regular_and_decode_workers() {
        use std::any::Any;

        use crate::{
            connection::engine::EngineConnection,
            health::{circuit_breaker::CircuitState, resilience::ResolvedResilience},
            identity::{
                basic::{BasicWorker, WorkerMetadata},
                error::WorkerResult,
            },
            worker::ConnectionMode,
        };

        #[derive(Debug)]
        struct ZeroWindow(BasicWorker);

        #[async_trait::async_trait]
        impl Worker for ZeroWindow {
            fn metadata(&self) -> &WorkerMetadata {
                self.0.metadata()
            }
            fn as_any(&self) -> &dyn Any {
                self
            }
            fn url(&self) -> &str {
                self.0.url()
            }
            fn api_key(&self) -> Option<&String> {
                self.0.api_key()
            }
            fn worker_type(&self) -> &WorkerType {
                self.0.worker_type()
            }
            fn connection_mode(&self) -> &ConnectionMode {
                self.0.connection_mode()
            }
            fn status(&self) -> WorkerStatus {
                self.0.status()
            }
            fn set_status(&self, status: WorkerStatus) {
                self.0.set_status(status);
            }
            fn load(&self) -> usize {
                self.0.load()
            }
            fn increment_load(&self) {
                self.0.increment_load();
            }
            fn decrement_load(&self) {
                self.0.decrement_load();
            }
            fn routing_key_load(&self) -> usize {
                self.0.routing_key_load()
            }
            fn routing_key_inflight(&self, key: &str) -> usize {
                self.0.routing_key_inflight(key)
            }
            fn increment_routing_key_load(&self, key: &str) {
                self.0.increment_routing_key_load(key);
            }
            fn decrement_routing_key_load(&self, key: &str) {
                self.0.decrement_routing_key_load(key);
            }
            fn processed_requests(&self) -> usize {
                self.0.processed_requests()
            }
            fn increment_processed(&self) {
                self.0.increment_processed();
            }
            fn max_running_requests(&self) -> Option<u16> {
                Some(0)
            }
            fn circuit_breaker_state(&self) -> CircuitState {
                self.0.circuit_breaker_state()
            }
            fn circuit_breaker_can_execute(&self) -> bool {
                self.0.circuit_breaker_can_execute()
            }
            fn record_circuit_breaker_outcome(&self, success: bool) {
                self.0.record_circuit_breaker_outcome(success);
            }
            fn resilience(&self) -> &ResolvedResilience {
                self.0.resilience()
            }
            fn http_client(&self) -> Arc<reqwest::Client> {
                self.0.http_client()
            }
            fn http_client_handle_if_initialized(&self) -> Option<Arc<reqwest::Client>> {
                self.0.http_client_handle_if_initialized()
            }
            async fn check_health_async(&self) -> WorkerResult<()> {
                self.0.check_health_async().await
            }
            async fn engine_connection(&self) -> WorkerResult<Option<Arc<dyn EngineConnection>>> {
                self.0.engine_connection().await
            }
        }

        let typed = |url: &str, wt: WorkerType, cap: Option<u16>| -> Arc<dyn Worker> {
            let mut b = BasicWorkerBuilder::new(url)
                .status(WorkerStatus::Ready)
                .worker_type(wt);
            if let Some(n) = cap {
                b = b.label("max_running_requests", n.to_string());
            }
            Arc::new(b.build())
        };
        let prefill_reported = typed("http://p1", WorkerType::Prefill, Some(500));
        let prefill_unreported = typed("http://p2", WorkerType::Prefill, None);
        let encode = typed("http://e1", WorkerType::Encode, None);
        let decode = typed("http://d1", WorkerType::Decode, Some(128));
        let regular = typed("http://r1", WorkerType::Regular, Some(64));
        let zero: Arc<dyn Worker> = Arc::new(ZeroWindow(
            BasicWorkerBuilder::new("http://z1")
                .status(WorkerStatus::Ready)
                .worker_type(WorkerType::Regular)
                .build(),
        ));

        assert_eq!(reported_window_sum(&[]), None);
        assert_eq!(reported_window_sum(&[Arc::clone(&prefill_reported)]), None);
        assert_eq!(reported_window_sum(&[Arc::clone(&zero)]), None);
        assert_eq!(
            reported_window_sum(&[Arc::clone(&regular), zero]),
            Some(128)
        );
        assert_eq!(
            reported_window_sum(&[
                prefill_reported,
                prefill_unreported,
                encode,
                decode,
                regular
            ]),
            Some(192)
        );

        let with_models =
            |url: &str, status: WorkerStatus, models: &[&str], cap: u16| -> Arc<dyn Worker> {
                let cards: Vec<crate::model_card::ModelCard> = models
                    .iter()
                    .map(|m| crate::model_card::ModelCard::new(*m))
                    .collect();
                Arc::new(
                    BasicWorkerBuilder::new(url)
                        .status(status)
                        .worker_type(WorkerType::Regular)
                        .models(cards)
                        .label("max_running_requests", cap.to_string())
                        .build(),
                )
            };
        let ma1 = with_models("http://a1", WorkerStatus::Ready, &["model-a"], 100);
        let ma2 = with_models("http://a2", WorkerStatus::Ready, &["model-a"], 50);
        let ma_draining = with_models("http://a3", WorkerStatus::Draining, &["model-a"], 50);
        let mb = with_models("http://b1", WorkerStatus::Ready, &["model-b"], 100);
        let mb_draining = with_models("http://b2", WorkerStatus::Draining, &["model-b"], 100);
        let mb_pending = with_models("http://b3", WorkerStatus::Pending, &["model-b"], 100);
        let multi_card = with_models(
            "http://ab",
            WorkerStatus::Ready,
            &["model-a", "model-b"],
            100,
        );
        let unknown = typed("http://u1", WorkerType::Regular, Some(100));

        assert_eq!(
            reported_window_sum(&[Arc::clone(&ma1), Arc::clone(&ma2)]),
            Some(150)
        );
        assert_eq!(
            reported_window_sum(&[Arc::clone(&ma1), ma_draining]),
            Some(100)
        );
        assert_eq!(reported_window_sum(&[Arc::clone(&ma1), mb]), None);
        assert_eq!(reported_window_sum(&[Arc::clone(&ma1), mb_draining]), None);
        assert_eq!(reported_window_sum(&[Arc::clone(&ma1), mb_pending]), None);
        assert_eq!(reported_window_sum(&[multi_card]), None);
        assert_eq!(reported_window_sum(&[Arc::clone(&ma1), unknown]), None);

        let diverged: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://div")
                .status(WorkerStatus::Ready)
                .worker_type(WorkerType::Regular)
                .model(crate::model_card::ModelCard::new("model-b"))
                .build(),
        );
        diverged.set_models(vec![crate::model_card::ModelCard::new("model-a")]);
        assert_eq!(reported_window_sum(&[ma1, diverged]), None);
    }

    #[tokio::test]
    async fn spawn_windows_recomputes_when_refresh_models_adds_a_second_model() {
        use crate::model_card::ModelCard;

        let registry = Arc::new(WorkerRegistry::new());
        let reporting: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://a1:8000")
                .status(WorkerStatus::Ready)
                .model(ModelCard::new("model-a"))
                .label("max_running_requests", "100")
                .build(),
        );
        let unstated: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://ext:8000")
                .status(WorkerStatus::Ready)
                .model(ModelCard::new("model-a"))
                .build(),
        );
        registry.register(reporting).expect("register a1");
        registry
            .register(Arc::clone(&unstated))
            .expect("register ext");

        let (tx, mut rx) = watch::channel(None);
        let _cap = WorkerCapacity::spawn_windows(Arc::clone(&registry), move |sum| {
            let _ = tx.send(sum);
        });
        assert_eq!(*rx.borrow_and_update(), Some(200));

        assert!(registry.refresh_models(
            &unstated,
            vec![ModelCard::new("model-a"), ModelCard::new("model-b")],
        ));
        timeout(Duration::from_secs(2), rx.wait_for(|v| v.is_none()))
            .await
            .expect("refresh adding model-b must wake tracker")
            .expect("watch open");

        assert!(registry.refresh_models(&unstated, vec![ModelCard::new("model-a")]));
        timeout(Duration::from_secs(2), rx.wait_for(|v| *v == Some(200)))
            .await
            .expect("refresh back to model-a must restore estimate")
            .expect("watch open");

        assert!(registry.batch_membership_atomic(2, || {
            registry.refresh_models(
                &unstated,
                vec![ModelCard::new("model-a"), ModelCard::new("model-b")],
            )
        }));
        timeout(Duration::from_secs(2), rx.wait_for(|v| v.is_none()))
            .await
            .expect("atomic-batch refresh adding model-b must wake tracker")
            .expect("watch open");

        assert!(registry.batch_membership_atomic(2, || {
            registry.refresh_models(&unstated, vec![ModelCard::new("model-a")])
        }));
        timeout(Duration::from_secs(2), rx.wait_for(|v| *v == Some(200)))
            .await
            .expect("atomic-batch refresh removing model-b must restore estimate")
            .expect("watch open");
    }

    #[test]
    fn reported_window_sum_scales_grouped_discovered_dp_windows() {
        let grouped_vllm: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://v1")
                .status(WorkerStatus::Ready)
                .worker_type(WorkerType::Decode)
                .label("dp_size", "2")
                .label("max_num_seqs", "64")
                .discovered_labels(HashMap::from([
                    ("dp_size".to_string(), "2".to_string()),
                    ("max_num_seqs".to_string(), "64".to_string()),
                ]))
                .build(),
        );
        assert_eq!(reported_window_sum(&[grouped_vllm]), Some(128));

        let operator_override: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://v2")
                .status(WorkerStatus::Ready)
                .worker_type(WorkerType::Decode)
                .label("dp_size", "2")
                .label("max_num_seqs", "80")
                .discovered_labels(HashMap::from([("dp_size".to_string(), "2".to_string())]))
                .build(),
        );
        assert_eq!(reported_window_sum(&[operator_override]), Some(80));

        let attn_dp: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://s1")
                .status(WorkerStatus::Ready)
                .worker_type(WorkerType::Regular)
                .label("dp_size", "8")
                .label("enable_dp_attention", "true")
                .label("attn_dp_size", "8")
                .label("max_running_requests", "16384")
                .discovered_labels(HashMap::from([
                    ("dp_size".to_string(), "8".to_string()),
                    ("enable_dp_attention".to_string(), "true".to_string()),
                    ("attn_dp_size".to_string(), "8".to_string()),
                    ("max_running_requests".to_string(), "16384".to_string()),
                ]))
                .build(),
        );
        assert_eq!(reported_window_sum(&[attn_dp]), Some(16384));

        let replicas_of_attn_groups: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://s2")
                .status(WorkerStatus::Ready)
                .worker_type(WorkerType::Regular)
                .label("dp_size", "2")
                .label("attn_dp_size", "4")
                .label("max_running_requests", "4096")
                .discovered_labels(HashMap::from([
                    ("dp_size".to_string(), "2".to_string()),
                    ("attn_dp_size".to_string(), "4".to_string()),
                    ("max_running_requests".to_string(), "4096".to_string()),
                ]))
                .build(),
        );
        assert_eq!(reported_window_sum(&[replicas_of_attn_groups]), Some(8192));

        let mut zmq_spec = crate::worker::WorkerSpec::new("http://z2");
        zmq_spec.dp_size = Some(4);
        let zmq_group: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::from_spec(zmq_spec)
                .status(WorkerStatus::Ready)
                .worker_type(WorkerType::Regular)
                .label("attn_dp_size", "4")
                .label("max_num_seqs", "160")
                .discovered_labels(HashMap::from([
                    ("attn_dp_size".to_string(), "4".to_string()),
                    ("max_num_seqs".to_string(), "160".to_string()),
                ]))
                .build(),
        );
        assert_eq!(reported_window_sum(&[zmq_group]), Some(160));

        let rank0: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://v3@0")
                .status(WorkerStatus::Ready)
                .worker_type(WorkerType::Decode)
                .dp_config(0, 2)
                .label("dp_size", "2")
                .label("max_num_seqs", "64")
                .discovered_labels(HashMap::from([
                    ("dp_size".to_string(), "2".to_string()),
                    ("max_num_seqs".to_string(), "64".to_string()),
                ]))
                .build(),
        );
        let rank1: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://v3@1")
                .status(WorkerStatus::Ready)
                .worker_type(WorkerType::Decode)
                .dp_config(1, 2)
                .label("dp_size", "2")
                .label("max_num_seqs", "64")
                .discovered_labels(HashMap::from([
                    ("dp_size".to_string(), "2".to_string()),
                    ("max_num_seqs".to_string(), "64".to_string()),
                ]))
                .build(),
        );
        assert_eq!(reported_window_sum(&[rank0, rank1]), Some(128));
    }

    #[test]
    fn test_recompute_saturates_at_u16_max() {
        let settings = CapacityTrackerSettings::default();
        // 1000 workers × 100 slots = 100_000, exceeds u16::MAX (65_535).
        let workers: Vec<_> = (0..1000)
            .map(|i| worker_with_capacity(&format!("http://w{i}"), Some(100)))
            .collect();
        let (capacity, source) = recompute(&settings, &workers);
        assert_eq!(capacity, u16::MAX);
        assert_eq!(source, CapacitySource::WorkerReported);
    }

    #[test]
    fn test_worker_capacity_initial_value_visible_via_current() {
        let tracker = WorkerCapacity::for_test_with_value(777, CapacitySource::Override);
        assert_eq!(tracker.current(), 777);
        assert_eq!(tracker.source(), CapacitySource::Override);
    }

    #[test]
    fn test_worker_capacity_watch_returns_current_value() {
        let tracker = WorkerCapacity::for_test_with_value(123, CapacitySource::Mixed);
        let rx = tracker.watch();
        assert_eq!(*rx.borrow(), 123);
    }

    use std::time::Duration;

    use tokio::time::timeout;

    use crate::{
        load::state::{LoadOutcome, LoadState},
        test_support::{ready_worker, WorkerRegistry},
        worker::WorkerStatus,
    };

    #[tokio::test]
    async fn test_event_task_recomputes_when_a_record_moves_a_window() {
        let registry = Arc::new(WorkerRegistry::new());
        let worker = ready_worker("http://w1:8000", "m");
        registry.register(Arc::clone(&worker)).expect("registered");
        let settings = CapacityTrackerSettings {
            slots_per_worker: 64,
            ..Default::default()
        };
        let tracker = WorkerCapacity::spawn(Arc::clone(&registry), settings);
        assert_eq!(tracker.source(), CapacitySource::Mixed);
        let mut rx = tracker.watch();
        let state = LoadState::new(Arc::clone(&registry));

        for window in [32, 16] {
            let record = WorkerLoadResponse {
                dp_rank_count: 1,
                loads: vec![SchedulerLoadSnapshot {
                    max_running_requests: window,
                    ..Default::default()
                }],
                ..Default::default()
            };
            let report = LoadOutcome::report(Arc::new(record));
            state.publish(vec![(Arc::clone(&worker), report)]);
            let told = timeout(Duration::from_secs(2), rx.changed()).await;
            assert!(told.is_ok(), "no recompute after a record stated {window}");
            assert_eq!(i32::from(*rx.borrow_and_update()), window);
        }
        assert_eq!(tracker.source(), CapacitySource::WorkerReported);
    }

    #[tokio::test]
    async fn test_event_task_recomputes_on_registered() {
        let registry = Arc::new(WorkerRegistry::new());
        let settings = CapacityTrackerSettings {
            slots_per_worker: 64,
            legacy_max_concurrent_requests: 0,
            ..Default::default()
        };
        let tracker = WorkerCapacity::spawn(registry.clone(), settings);

        assert_eq!(tracker.current(), 0);

        let mut rx = tracker.watch();
        rx.borrow_and_update();

        let mut labels = HashMap::new();
        labels.insert("max_running_requests".to_string(), "256".to_string());
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://w1:8000")
                .labels(labels)
                .build(),
        );
        let worker_id = registry.register(worker).expect("registered");
        registry.transition_status(&worker_id, WorkerStatus::Ready);

        let changed = timeout(Duration::from_secs(2), rx.changed()).await;
        assert!(changed.is_ok(), "watch channel did not signal a change");
        assert_eq!(*rx.borrow(), 256);
        assert_eq!(tracker.source(), CapacitySource::WorkerReported);
    }

    #[tokio::test]
    async fn test_event_task_coalesces_ready_event_burst() {
        let registry = Arc::new(WorkerRegistry::new());
        let settings = CapacityTrackerSettings {
            legacy_max_concurrent_requests: 0,
            ..Default::default()
        };
        let worker = worker_with_capacity("http://w1", Some(7));
        let worker_id = registry.register(worker).expect("registered");
        let tracker = WorkerCapacity::spawn(registry.clone(), settings);
        let mut rx = tracker.watch();
        rx.borrow_and_update();

        tracker.event_loop_ready.notified().await;
        let startup_recomputes = tracker.recompute_count.load(Ordering::Relaxed);

        for i in 0..1000 {
            let status = if i % 2 == 0 {
                WorkerStatus::NotReady
            } else {
                WorkerStatus::Ready
            };
            registry.transition_status(&worker_id, status);
        }

        timeout(Duration::from_secs(2), rx.changed())
            .await
            .expect("capacity did not update after event burst")
            .expect("capacity watch closed");
        tokio::task::yield_now().await;

        assert_eq!(tracker.current(), 7);
        assert_eq!(
            (
                startup_recomputes,
                tracker.recompute_count.load(Ordering::Relaxed)
            ),
            (0, 1),
            "the initial snapshot must not be repeated, and a ready burst must be coalesced"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn test_event_task_resyncs_after_panic_consumes_event() {
        let registry = Arc::new(WorkerRegistry::new());
        let settings = CapacityTrackerSettings {
            legacy_max_concurrent_requests: 0,
            ..Default::default()
        };
        let worker = worker_with_capacity("http://w1", Some(7));
        worker.set_status(WorkerStatus::Ready);
        let worker_id = registry.register(worker).expect("registered");
        let tracker = WorkerCapacity::spawn(registry.clone(), settings);
        let mut rx = tracker.watch();
        rx.borrow_and_update();
        assert_eq!(tracker.current(), 7);

        tracker.event_loop_ready.notified().await;
        tracker
            .panic_before_recompute
            .store(true, Ordering::Relaxed);
        registry.transition_status(&worker_id, WorkerStatus::NotReady);

        timeout(Duration::from_secs(2), rx.changed())
            .await
            .expect("capacity stayed stale after the event task restarted")
            .expect("capacity watch closed");
        assert_eq!(tracker.current(), 0);
    }

    #[tokio::test]
    async fn test_event_task_shrinks_capacity_when_worker_goes_unhealthy() {
        let registry = Arc::new(WorkerRegistry::new());
        let settings = CapacityTrackerSettings {
            slots_per_worker: 64,
            legacy_max_concurrent_requests: 0,
            ..Default::default()
        };
        let tracker = WorkerCapacity::spawn(registry.clone(), settings);

        let mut rx = tracker.watch();
        rx.borrow_and_update();
        let mk = |url: &str, cap: u16| -> Arc<dyn Worker> {
            let mut labels = HashMap::new();
            labels.insert("max_running_requests".to_string(), cap.to_string());
            Arc::new(BasicWorkerBuilder::new(url).labels(labels).build())
        };
        let id1 = registry.register(mk("http://w1", 256)).expect("registered");
        registry.transition_status(&id1, WorkerStatus::Ready);
        let id2 = registry.register(mk("http://w2", 256)).expect("registered");
        registry.transition_status(&id2, WorkerStatus::Ready);

        // Drain updates until 512 (the registrations may coalesce).
        let deadline = Duration::from_secs(2);
        let combined_seen = timeout(deadline, async {
            loop {
                if *rx.borrow_and_update() == 512 {
                    break;
                }
                rx.changed().await.expect("watch not closed");
            }
        })
        .await;
        assert!(
            combined_seen.is_ok(),
            "never observed combined capacity 512"
        );
        assert_eq!(tracker.source(), CapacitySource::WorkerReported);

        registry.transition_status(&id1, WorkerStatus::NotReady);

        let shrunk = timeout(Duration::from_secs(2), async {
            loop {
                rx.changed().await.expect("watch not closed");
                if *rx.borrow() < 512 {
                    break;
                }
            }
        })
        .await;
        assert!(shrunk.is_ok(), "watch did not signal capacity shrink");
        assert_eq!(
            tracker.current(),
            256,
            "only the remaining healthy worker counts"
        );
    }

    #[tokio::test]
    async fn test_spawn_computes_initial_capacity_from_empty_registry() {
        let registry = Arc::new(WorkerRegistry::new());
        let settings = CapacityTrackerSettings {
            legacy_max_concurrent_requests: 999,
            ..Default::default()
        };
        let tracker = WorkerCapacity::spawn(registry, settings);

        assert_eq!(tracker.current(), 999);
        assert_eq!(tracker.source(), CapacitySource::LegacyFallback);
    }

    #[tokio::test]
    async fn test_spawn_watch_starts_at_initial_value() {
        let registry = Arc::new(WorkerRegistry::new());
        let settings = CapacityTrackerSettings {
            legacy_max_concurrent_requests: 42,
            ..Default::default()
        };
        let tracker = WorkerCapacity::spawn(registry, settings);

        let rx = tracker.watch();
        assert_eq!(*rx.borrow(), 42);
    }

    #[test]
    fn serving_window_and_kv_filters_roles_placeholders_and_idle_prefix_cache() {
        let mk = |url: &str, wt: WorkerType, status: WorkerStatus| -> Arc<dyn Worker> {
            Arc::new(
                BasicWorkerBuilder::new(url)
                    .worker_type(wt)
                    .status(status)
                    .label("max_running_requests", "100")
                    .build(),
            )
        };
        let d1 = mk("http://d1:8000", WorkerType::Decode, WorkerStatus::Ready);
        let d2 = mk("http://d2:8000", WorkerType::Decode, WorkerStatus::Ready);
        let r1 = mk("http://r1:8000", WorkerType::Regular, WorkerStatus::Ready);
        let p1 = mk("http://p1:8000", WorkerType::Prefill, WorkerStatus::Ready);
        let bad = mk(
            "http://bad:8000",
            WorkerType::Decode,
            WorkerStatus::NotReady,
        );
        let workers = vec![
            Arc::clone(&d1),
            Arc::clone(&d2),
            Arc::clone(&r1),
            Arc::clone(&p1),
            Arc::clone(&bad),
        ];

        let report = |running, token_usage, active, placeholder, max_total| WorkerLoadResponse {
            dp_rank_count: 1,
            loads: vec![SchedulerLoadSnapshot {
                is_placeholder: placeholder,
                num_running_reqs: running,
                max_total_num_tokens: max_total,
                token_usage,
                active_token_usage: active,
                ..Default::default()
            }],
            ..Default::default()
        };

        let snap = LoadSnapshot::from_loads_for_test(vec![
            (
                "http://d1:8000".into(),
                report(5, 0.99, Some(0.95), false, 100_000),
            ),
            (
                "http://d2:8000".into(),
                report(0, 0.92, Some(0.0), false, 100_000),
            ),
            ("http://r1:8000".into(), report(0, 0.0, None, true, 0)),
            (
                "http://p1:8000".into(),
                report(50, 1.0, Some(1.0), false, 100_000),
            ),
            (
                "http://bad:8000".into(),
                report(50, 1.0, Some(1.0), false, 100_000),
            ),
        ]);

        let sw = serving_window_and_kv(&workers, Some(&snap)).expect("serving window");
        assert_eq!(sw.window_sum, 300);
        assert_eq!(sw.workers, 3);
        assert_eq!(
            sw.kv,
            Some(KvPressure {
                active_kv_permille: 475,
                extrapolated_running: 7,
            })
        );

        let only_unmeasured = LoadSnapshot::from_loads_for_test(vec![
            ("http://d1:8000".into(), report(0, 0.0, None, false, 0)),
            (
                "http://d2:8000".into(),
                report(5, f64::NAN, Some(f64::NAN), false, 100_000),
            ),
            (
                "http://r1:8000".into(),
                report(5, 0.95, None, true, 100_000),
            ),
        ]);
        let sw_none = serving_window_and_kv(&workers, Some(&only_unmeasured)).expect("window");
        assert_eq!(sw_none.kv, None);
    }

    #[test]
    fn serving_window_and_kv_ignores_placeholder_dp_rank_inflation() {
        use crate::worker::{RuntimeType, WorkerSpec};

        let mut vllm_spec = WorkerSpec::new("grpc://d0:50051");
        vllm_spec.runtime_type = RuntimeType::Vllm;
        let mixed: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::from_spec(vllm_spec)
                .worker_type(WorkerType::Decode)
                .status(WorkerStatus::Ready)
                .label("max_running_requests", "100")
                .build(),
        );
        let mixed_rep = WorkerLoadResponse {
            dp_rank_count: 3,
            dp_rank_count_unverified: true,
            source: LoadReportSource::Events,
            loads: vec![
                SchedulerLoadSnapshot {
                    dp_rank: 0,
                    is_placeholder: true,
                    ..Default::default()
                },
                SchedulerLoadSnapshot {
                    dp_rank: 1,
                    num_running_reqs: 40,
                    max_total_num_tokens: 100_000,
                    token_usage: 0.98,
                    active_token_usage: Some(0.95),
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        let snap =
            LoadSnapshot::from_loads_for_test(vec![("grpc://d0:50051".into(), mixed_rep.clone())]);
        let sw = serving_window_and_kv(&[Arc::clone(&mixed)], Some(&snap)).expect("window");
        assert_eq!(
            sw.kv,
            Some(KvPressure {
                active_kv_permille: 950,
                extrapolated_running: 80,
            })
        );

        let mut wide_spec = WorkerSpec::new("grpc://d1:50051");
        wide_spec.dp_size = Some(4);
        let wide: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::from_spec(wide_spec)
                .worker_type(WorkerType::Decode)
                .status(WorkerStatus::Ready)
                .label("max_running_requests", "100")
                .build(),
        );
        let wide_snap = LoadSnapshot::from_loads_for_test(vec![(
            "grpc://d1:50051".into(),
            WorkerLoadResponse {
                dp_rank_count: 4,
                ..mixed_rep
            },
        )]);
        let sw_wide =
            serving_window_and_kv(&[Arc::clone(&wide)], Some(&wide_snap)).expect("wide window");
        assert_eq!(
            sw_wide.kv,
            Some(KvPressure {
                active_kv_permille: 950,
                extrapolated_running: 160,
            })
        );

        let scraped_rep = WorkerLoadResponse {
            dp_rank_count: 1,
            dp_rank_count_unverified: true,
            source: LoadReportSource::Scrape,
            loads: vec![SchedulerLoadSnapshot {
                num_running_reqs: 40,
                token_usage: 0.95,
                ..Default::default()
            }],
            ..Default::default()
        };
        let scraped_snap =
            LoadSnapshot::from_loads_for_test(vec![("grpc://d1:50051".into(), scraped_rep)]);
        let sw_scraped =
            serving_window_and_kv(&[Arc::clone(&wide)], Some(&scraped_snap)).expect("scraped");
        assert_eq!(
            sw_scraped.kv,
            Some(KvPressure {
                active_kv_permille: 950,
                extrapolated_running: 40,
            })
        );

        let pinned: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://d2:50051")
                .dp_config(0, 4)
                .worker_type(WorkerType::Decode)
                .status(WorkerStatus::Ready)
                .label("max_running_requests", "100")
                .build(),
        );
        let pinned_snap = LoadSnapshot::from_loads_for_test(vec![(
            pinned.url().to_owned(),
            WorkerLoadResponse {
                dp_rank_count: 1,
                dp_rank_count_unverified: true,
                source: LoadReportSource::Events,
                loads: vec![SchedulerLoadSnapshot {
                    dp_rank: 0,
                    num_running_reqs: 40,
                    max_total_num_tokens: 100_000,
                    token_usage: 0.98,
                    active_token_usage: Some(0.95),
                    ..Default::default()
                }],
                ..Default::default()
            },
        )]);
        let sw_pinned = serving_window_and_kv(&[pinned], Some(&pinned_snap)).expect("pinned");
        assert_eq!(
            sw_pinned.kv,
            Some(KvPressure {
                active_kv_permille: 950,
                extrapolated_running: 40,
            })
        );
    }

    #[test]
    fn serving_window_and_kv_excludes_ambiguous_legacy_samples_and_keeps_explicit_zeros() {
        let mk = |url: &str| -> Arc<dyn Worker> {
            Arc::new(
                BasicWorkerBuilder::new(url)
                    .worker_type(WorkerType::Decode)
                    .status(WorkerStatus::Ready)
                    .label("max_running_requests", "100")
                    .build(),
            )
        };
        let workers = vec![mk("http://d1:8000"), mk("http://d2:8000")];
        let busy_measured = WorkerLoadResponse {
            dp_rank_count: 1,
            loads: vec![SchedulerLoadSnapshot {
                num_running_reqs: 5,
                max_total_num_tokens: 100_000,
                token_usage: 0.98,
                active_token_usage: Some(0.95),
                ..Default::default()
            }],
            ..Default::default()
        };
        let ambiguous = [
            (
                "omitted_token_usage_busy",
                WorkerLoadResponse {
                    dp_rank_count: 1,
                    loads: vec![SchedulerLoadSnapshot {
                        num_running_reqs: 8,
                        num_used_tokens: 500,
                        max_total_num_tokens: 1000,
                        token_usage: 0.0,
                        active_token_usage: None,
                        ..Default::default()
                    }],
                    ..Default::default()
                },
            ),
            (
                "omitted_token_usage_idle_used",
                WorkerLoadResponse {
                    dp_rank_count: 1,
                    loads: vec![SchedulerLoadSnapshot {
                        num_running_reqs: 0,
                        num_used_tokens: 100,
                        max_total_num_tokens: 1000,
                        token_usage: 0.0,
                        active_token_usage: None,
                        ..Default::default()
                    }],
                    ..Default::default()
                },
            ),
            (
                "legacy_idle_no_capacity",
                WorkerLoadResponse {
                    dp_rank_count: 1,
                    loads: vec![SchedulerLoadSnapshot {
                        num_running_reqs: 0,
                        max_total_num_tokens: 0,
                        token_usage: 0.92,
                        active_token_usage: None,
                        ..Default::default()
                    }],
                    ..Default::default()
                },
            ),
            (
                "scrape_missing_running_gauge",
                WorkerLoadResponse {
                    dp_rank_count: 1,
                    dp_rank_count_unverified: true,
                    source: LoadReportSource::Scrape,
                    loads: vec![SchedulerLoadSnapshot {
                        num_running_reqs: 0,
                        token_usage: 0.95,
                        active_token_usage: None,
                        ..Default::default()
                    }],
                    ..Default::default()
                },
            ),
        ];
        for (label, d2) in ambiguous {
            let snap = LoadSnapshot::from_loads_for_test(vec![
                ("http://d1:8000".into(), busy_measured.clone()),
                ("http://d2:8000".into(), d2),
            ]);
            let sw = serving_window_and_kv(&workers, Some(&snap)).expect(label);
            assert_eq!(
                sw.kv,
                Some(KvPressure {
                    active_kv_permille: 950,
                    extrapolated_running: 10,
                }),
                "case `{label}` must be excluded"
            );
        }

        let explicit_zeros = [
            (
                "active_zero_with_prefix_cache",
                WorkerLoadResponse {
                    dp_rank_count: 1,
                    loads: vec![SchedulerLoadSnapshot {
                        num_running_reqs: 0,
                        num_used_tokens: 92_000,
                        max_total_num_tokens: 100_000,
                        token_usage: 0.92,
                        active_token_usage: Some(0.0),
                        ..Default::default()
                    }],
                    ..Default::default()
                },
            ),
            (
                "legacy_idle_retained_prefix_cache",
                WorkerLoadResponse {
                    dp_rank_count: 1,
                    loads: vec![SchedulerLoadSnapshot {
                        num_running_reqs: 0,
                        num_used_tokens: 92_000,
                        max_total_num_tokens: 100_000,
                        token_usage: 0.92,
                        active_token_usage: None,
                        ..Default::default()
                    }],
                    ..Default::default()
                },
            ),
            (
                "legacy_idle_zero",
                WorkerLoadResponse {
                    dp_rank_count: 1,
                    loads: vec![SchedulerLoadSnapshot {
                        num_running_reqs: 0,
                        num_used_tokens: 0,
                        max_total_num_tokens: 100_000,
                        token_usage: 0.0,
                        active_token_usage: None,
                        ..Default::default()
                    }],
                    ..Default::default()
                },
            ),
            (
                "core_only_pushed_idle_zero",
                WorkerLoadResponse {
                    dp_rank_count: 1,
                    source: LoadReportSource::Events,
                    loads: vec![SchedulerLoadSnapshot {
                        num_running_reqs: 0,
                        num_used_tokens: 500,
                        max_total_num_tokens: 100_000,
                        token_usage: 0.0,
                        active_token_usage: None,
                        kept: LoadTelemetry::USED_TOKENS,
                        ..Default::default()
                    }],
                    ..Default::default()
                },
            ),
            (
                "scrape_idle_zero",
                WorkerLoadResponse {
                    dp_rank_count: 1,
                    dp_rank_count_unverified: true,
                    source: LoadReportSource::Scrape,
                    loads: vec![SchedulerLoadSnapshot {
                        num_running_reqs: 0,
                        token_usage: 0.0,
                        active_token_usage: None,
                        ..Default::default()
                    }],
                    ..Default::default()
                },
            ),
        ];
        for (label, d2) in explicit_zeros {
            let snap = LoadSnapshot::from_loads_for_test(vec![
                ("http://d1:8000".into(), busy_measured.clone()),
                ("http://d2:8000".into(), d2),
            ]);
            let sw = serving_window_and_kv(&workers, Some(&snap)).expect(label);
            assert_eq!(
                sw.kv,
                Some(KvPressure {
                    active_kv_permille: 475,
                    extrapolated_running: 5,
                }),
                "case `{label}` must stay measured"
            );
        }

        let multi_rank_snap = LoadSnapshot::from_loads_for_test(vec![(
            "http://d1:8000".into(),
            WorkerLoadResponse {
                dp_rank_count: 4,
                loads: vec![
                    SchedulerLoadSnapshot {
                        dp_rank: 0,
                        num_running_reqs: 10,
                        num_used_tokens: 95_000,
                        max_total_num_tokens: 100_000,
                        token_usage: 0.95,
                        active_token_usage: None,
                        ..Default::default()
                    },
                    SchedulerLoadSnapshot {
                        dp_rank: 1,
                        num_running_reqs: 0,
                        num_used_tokens: 92_000,
                        max_total_num_tokens: 100_000,
                        token_usage: 0.92,
                        active_token_usage: None,
                        ..Default::default()
                    },
                    SchedulerLoadSnapshot {
                        dp_rank: 2,
                        num_running_reqs: 0,
                        num_used_tokens: 92_000,
                        max_total_num_tokens: 100_000,
                        token_usage: 0.92,
                        active_token_usage: None,
                        ..Default::default()
                    },
                    SchedulerLoadSnapshot {
                        dp_rank: 3,
                        num_running_reqs: 0,
                        num_used_tokens: 92_000,
                        max_total_num_tokens: 100_000,
                        token_usage: 0.92,
                        active_token_usage: None,
                        ..Default::default()
                    },
                ],
                ..Default::default()
            },
        )]);
        let sw_multi =
            serving_window_and_kv(&workers[..1], Some(&multi_rank_snap)).expect("multi rank");
        assert_eq!(
            sw_multi.kv,
            Some(KvPressure {
                active_kv_permille: 238,
                extrapolated_running: 10,
            }),
            "idle legacy DP ranks must count as zero instead of inheriting the hot rank"
        );
    }

    #[test]
    fn serving_window_and_kv_accepts_measured_scrape_zero_with_running_reqs() {
        let mk = |url: &str| -> Arc<dyn Worker> {
            Arc::new(
                BasicWorkerBuilder::new(url)
                    .worker_type(WorkerType::Decode)
                    .status(WorkerStatus::Ready)
                    .label("max_running_requests", "100")
                    .build(),
            )
        };
        let workers = vec![mk("http://d1:8000"), mk("http://d2:8000")];
        let hot_scrape = WorkerLoadResponse {
            dp_rank_count: 1,
            dp_rank_count_unverified: true,
            source: LoadReportSource::Scrape,
            loads: vec![SchedulerLoadSnapshot {
                num_running_reqs: 20,
                token_usage: 0.90,
                ..Default::default()
            }],
            ..Default::default()
        };
        let zero_busy_scrape = WorkerLoadResponse {
            dp_rank_count: 1,
            dp_rank_count_unverified: true,
            source: LoadReportSource::Scrape,
            loads: vec![SchedulerLoadSnapshot {
                num_running_reqs: 1,
                token_usage: 0.0,
                ..Default::default()
            }],
            ..Default::default()
        };
        let snap = LoadSnapshot::from_loads_for_test(vec![
            ("http://d1:8000".into(), zero_busy_scrape),
            ("http://d2:8000".into(), hot_scrape.clone()),
        ]);
        let sw = serving_window_and_kv(&workers, Some(&snap)).expect("scrape window");
        assert_eq!(
            sw.kv,
            Some(KvPressure {
                active_kv_permille: 450,
                extrapolated_running: 21,
            })
        );

        let omitted_poll = WorkerLoadResponse {
            dp_rank_count: 1,
            source: LoadReportSource::Poll,
            loads: vec![SchedulerLoadSnapshot {
                num_running_reqs: 1,
                num_used_tokens: 500,
                max_total_num_tokens: 1000,
                token_usage: 0.0,
                ..Default::default()
            }],
            ..Default::default()
        };
        let snap_poll = LoadSnapshot::from_loads_for_test(vec![
            ("http://d1:8000".into(), omitted_poll),
            ("http://d2:8000".into(), hot_scrape),
        ]);
        let sw_poll = serving_window_and_kv(&workers, Some(&snap_poll)).expect("poll window");
        assert_eq!(
            sw_poll.kv,
            Some(KvPressure {
                active_kv_permille: 900,
                extrapolated_running: 40,
            })
        );
    }

    #[tokio::test]
    async fn serving_window_and_kv_preserves_advertised_width_across_partial_push_and_placeholders()
    {
        use std::time::Instant;

        use crate::{
            common_proto::EngineLoad,
            load::monitor::{LoadConsumer, WorkerMonitor},
            worker::{RuntimeType, WorkerSpec},
        };

        struct NoopConsumer;
        impl LoadConsumer for NoopConsumer {
            fn needs_loads(&self) -> bool {
                false
            }
            fn reconcile_in_flight(&self, _: &dyn Worker) {}
        }

        let reg = Arc::new(WorkerRegistry::new());
        let mon = Arc::new(WorkerMonitor::new(
            Arc::clone(&reg),
            Arc::new(NoopConsumer),
            1,
            false,
            false,
        ));
        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://dp2-partial.invalid:50051")
                .worker_type(WorkerType::Decode)
                .status(WorkerStatus::Ready)
                .label("max_running_requests", "100")
                .build(),
        );
        reg.register(Arc::clone(&w)).expect("register");
        let now = Instant::now();
        let rank_load = EngineLoad {
            running_requests: 19,
            max_total_num_tokens: Some(100_000),
            token_usage: 0.98,
            active_token_usage: Some(0.95),
            dp_rank_count: Some(2),
            ..Default::default()
        };

        mon.apply_pushed_load(&w, 0, &rank_load, now);
        mon.flush_pushed_for_test();
        let snap1 = mon.load_snapshot();
        let rep1 = snap1.get(w.url()).expect("1/2 published");
        assert_eq!(
            (
                rep1.loads.len(),
                rep1.dp_rank_count,
                rep1.verified_dp_rank_count()
            ),
            (1, 2, None)
        );
        let sw1 = serving_window(&reg, Some(&snap1)).expect("1/2 window");
        assert_eq!(
            sw1.kv,
            Some(KvPressure {
                active_kv_permille: 950,
                extrapolated_running: 38,
            })
        );

        mon.apply_pushed_load(&w, 1, &rank_load, now);
        mon.flush_pushed_for_test();
        let snap2 = mon.load_snapshot();
        assert_eq!(
            snap2.get(w.url()).expect("2/2").verified_dp_rank_count(),
            Some(2)
        );
        let sw2 = serving_window(&reg, Some(&snap2)).expect("2/2 window");
        assert_eq!(
            sw2.kv,
            Some(KvPressure {
                active_kv_permille: 950,
                extrapolated_running: 38,
            })
        );

        let ph_reg = Arc::new(WorkerRegistry::new());
        let ph_mon = Arc::new(WorkerMonitor::new(
            Arc::clone(&ph_reg),
            Arc::new(NoopConsumer),
            1,
            false,
            false,
        ));
        let mut vllm_spec = WorkerSpec::new("grpc://ph-mixed.invalid:50051");
        vllm_spec.runtime_type = RuntimeType::Vllm;
        let ph_w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::from_spec(vllm_spec)
                .worker_type(WorkerType::Decode)
                .status(WorkerStatus::Ready)
                .label("max_running_requests", "100")
                .build(),
        );
        ph_reg.register(Arc::clone(&ph_w)).expect("register ph");
        ph_mon.apply_pushed_load(
            &ph_w,
            0,
            &EngineLoad {
                dp_rank_count: Some(0),
                ..Default::default()
            },
            now,
        );
        ph_mon.apply_pushed_load(
            &ph_w,
            1,
            &EngineLoad {
                running_requests: 40,
                max_total_num_tokens: Some(100_000),
                token_usage: 0.98,
                active_token_usage: Some(0.95),
                dp_rank_count: Some(2),
                ..Default::default()
            },
            now,
        );
        ph_mon.flush_pushed_for_test();
        let ph_snap = ph_mon.load_snapshot();
        assert_eq!(ph_snap.get(ph_w.url()).expect("2/3").dp_rank_count, 3);
        let sw_ph = serving_window(&ph_reg, Some(&ph_snap)).expect("ph window");
        assert_eq!(
            sw_ph.kv,
            Some(KvPressure {
                active_kv_permille: 950,
                extrapolated_running: 80,
            })
        );
    }
}
