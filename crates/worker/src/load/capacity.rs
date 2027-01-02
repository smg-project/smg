#[cfg(test)]
use std::sync::atomic::{AtomicBool, AtomicUsize};
use std::sync::{
    atomic::{AtomicU16, AtomicU8, Ordering},
    Arc, Weak,
};

use futures::FutureExt as _;
use rustc_hash::FxHashMap;
use tokio::sync::{broadcast, watch};

use crate::{
    identity::{basic::Worker, running_window::WINDOW_LABELS},
    labels::shadow_set,
    registry::{event::WorkerEvent, snapshot::any_model_shown, Generation, WorkerRegistry},
    worker::WorkerType,
    UNKNOWN_MODEL_ID,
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

type WindowObserver = Arc<dyn Fn((Option<u64>, Vec<(Arc<str>, u64)>)) + Send + Sync>;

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
        Self::spawn_model_windows(registry, move |sum, _| on_windows(sum))
    }

    /// Spawn a tracker calling `on_windows(single, per_model)` for healthy `Regular`/`Decode`
    /// windows: `single` is `Some` only for one model bucket (`unknown` counts as a bucket), and
    /// `per_model` is sorted by model and omits untagged, shared/diverged, and unreported models.
    pub fn spawn_model_windows<G: Generation>(
        registry: Arc<WorkerRegistry<G>>,
        on_windows: impl Fn(Option<u64>, Vec<(Arc<str>, u64)>) + Send + Sync + 'static,
    ) -> Arc<Self> {
        let observer =
            Some(Arc::new(move |(sum, models)| on_windows(sum, models)) as WindowObserver);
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
            cb(reported_fleet_windows(&live, |w| {
                registry.registered_models(w)
            }));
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

#[derive(Default)]
struct ModelWindow {
    sum: u64,
    reported: u64,
    unreported: u64,
    shared: bool,
}

pub(super) fn reported_fleet_windows(
    workers: &[Arc<dyn Worker>],
    registered: impl Fn(&Arc<dyn Worker>) -> Option<Arc<[Arc<str>]>>,
) -> (Option<u64>, Vec<(Arc<str>, u64)>) {
    let mut by_model: FxHashMap<String, ModelWindow> = FxHashMap::default();
    for w in workers {
        if !matches!(w.worker_type(), WorkerType::Regular | WorkerType::Decode) {
            continue;
        }
        let (mut first, mut shared) = (None::<String>, false);
        let mut record = |id: &str| {
            if first.get_or_insert_with(|| id.to_owned()) != id {
                shared = true;
                by_model.entry(id.to_owned()).or_default().shared = true;
            }
            false
        };
        any_model_shown(w.as_ref(), &mut record);
        if let Some(models) = registered(w) {
            for id in models.iter() {
                record(id.as_ref());
            }
        }
        let acc = by_model.entry(first.unwrap_or_default()).or_default();
        acc.shared |= shared;
        if w.is_healthy() {
            match worker_window(w.as_ref()) {
                Some(window) => {
                    (acc.sum, acc.reported) = (acc.sum.saturating_add(window), acc.reported + 1);
                }
                None => acc.unreported += 1,
            }
        }
    }
    let est = |a: ModelWindow| {
        (!a.shared && a.reported > 0).then(|| {
            a.sum
                .saturating_add((a.sum / a.reported).max(1).saturating_mul(a.unreported))
        })
    };
    let named =
        |(k, v): (String, u64)| (!k.is_empty() && k != UNKNOWN_MODEL_ID).then(|| (Arc::from(k), v));
    if by_model.len() <= 1 {
        let one = by_model
            .into_iter()
            .next()
            .and_then(|(k, a)| Some((k, est(a)?)));
        return (
            one.as_ref().map(|(_, v)| *v),
            one.and_then(named).into_iter().collect(),
        );
    }
    let mut models: Vec<(Arc<str>, u64)> = by_model
        .into_iter()
        .filter_map(|(k, a)| named((k, est(a)?)))
        .collect();
    models.sort_unstable_by(|(a, _), (b, _)| a.cmp(b));
    (None, models)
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
            cb(reported_fleet_windows(&live, |w| r.registered_models(w)));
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

    fn reported_window_sum(workers: &[Arc<dyn Worker>]) -> Option<u64> {
        reported_fleet_windows(workers, |_| None).0
    }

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
    fn reported_fleet_windows_splits_exclusive_models_and_taints_shared_workers() {
        use crate::model_card::ModelCard;

        let mk = |url: &str,
                  wt: WorkerType,
                  status: WorkerStatus,
                  models: &[&str],
                  cap: Option<u16>|
         -> Arc<dyn Worker> {
            let mut b = BasicWorkerBuilder::new(url).status(status).worker_type(wt);
            if !models.is_empty() {
                b = b.models(
                    models
                        .iter()
                        .map(|m| ModelCard::new(*m))
                        .collect::<Vec<_>>(),
                );
            }
            if let Some(n) = cap {
                b = b.label("max_running_requests", n.to_string());
            }
            Arc::new(b.build())
        };
        let as_vec = |workers: &[Arc<dyn Worker>]| -> (Option<u64>, Vec<(String, u64)>) {
            let (single, per) = reported_fleet_windows(workers, |_| None);
            (
                single,
                per.into_iter().map(|(k, v)| (k.to_string(), v)).collect(),
            )
        };

        let a1 = mk(
            "http://a1",
            WorkerType::Regular,
            WorkerStatus::Ready,
            &["model-a"],
            Some(100),
        );
        let a2 = mk(
            "http://a2",
            WorkerType::Decode,
            WorkerStatus::Ready,
            &["model-a"],
            None,
        );
        let a_drain = mk(
            "http://a3",
            WorkerType::Regular,
            WorkerStatus::Draining,
            &["model-a"],
            Some(50),
        );
        let a_pending = mk(
            "http://a4",
            WorkerType::Regular,
            WorkerStatus::Pending,
            &["model-a"],
            Some(50),
        );
        let a_prefill = mk(
            "http://ap",
            WorkerType::Prefill,
            WorkerStatus::Ready,
            &["model-a"],
            Some(500),
        );
        let b1 = mk(
            "http://b1",
            WorkerType::Regular,
            WorkerStatus::Ready,
            &["model-b"],
            Some(40),
        );
        let b_encode = mk(
            "http://be",
            WorkerType::Encode,
            WorkerStatus::Ready,
            &["model-b"],
            Some(300),
        );
        let c_unreported = mk(
            "http://c1",
            WorkerType::Regular,
            WorkerStatus::Ready,
            &["model-c"],
            None,
        );
        let d_only = mk(
            "http://d1",
            WorkerType::Regular,
            WorkerStatus::Ready,
            &["model-d"],
            Some(60),
        );
        let shared = mk(
            "http://ab",
            WorkerType::Regular,
            WorkerStatus::Ready,
            &["model-a", "model-b"],
            Some(100),
        );
        let untagged = mk(
            "http://u1",
            WorkerType::Regular,
            WorkerStatus::Ready,
            &[],
            Some(80),
        );
        let grouped_dp: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://dp-e")
                .status(WorkerStatus::Ready)
                .worker_type(WorkerType::Decode)
                .model(ModelCard::new("model-e"))
                .discovered_labels(HashMap::from([(
                    "max_running_requests".to_string(),
                    "40".to_string(),
                )]))
                .label("max_running_requests", "40")
                .label("dp_size", "2")
                .build(),
        );

        assert_eq!(
            as_vec(&[Arc::clone(&a1), Arc::clone(&a2)]),
            (Some(200), vec![("model-a".to_owned(), 200)])
        );
        assert_eq!(as_vec(&[Arc::clone(&untagged)]), (Some(80), Vec::new()));

        let (single, per) = as_vec(&[
            Arc::clone(&a1),
            Arc::clone(&a2),
            a_drain,
            a_pending,
            a_prefill,
            Arc::clone(&b1),
            b_encode,
            c_unreported,
            grouped_dp,
        ]);
        assert_eq!(single, None);
        assert_eq!(
            per,
            vec![
                ("model-a".to_owned(), 200),
                ("model-b".to_owned(), 40),
                ("model-e".to_owned(), 80),
            ]
        );

        let (single, per) = as_vec(&[
            Arc::clone(&a1),
            Arc::clone(&b1),
            shared,
            Arc::clone(&d_only),
        ]);
        assert_eq!(single, None);
        assert_eq!(per, vec![("model-d".to_owned(), 60)]);

        let (single, per) = as_vec(&[Arc::clone(&a1), untagged]);
        assert_eq!(single, None);
        assert_eq!(per, vec![("model-a".to_owned(), 100)]);

        let diverged: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://div")
                .status(WorkerStatus::Ready)
                .model(ModelCard::new("model-b"))
                .label("max_running_requests", "50")
                .build(),
        );
        diverged.set_models(vec![ModelCard::new("model-a")]);
        let (single, per) = as_vec(&[a1, diverged, d_only]);
        assert_eq!(single, None);
        assert_eq!(per, vec![("model-d".to_owned(), 60)]);
    }

    #[tokio::test]
    async fn spawn_model_windows_tracks_joins_leaves_refreshes_shadow_and_load_moves() {
        use std::collections::BTreeMap;

        use crate::{labels::SHADOW_LABEL, model_card::ModelCard};

        let registry = Arc::new(WorkerRegistry::new());
        let (tx, mut rx) = watch::channel((None::<u64>, BTreeMap::<String, u64>::new()));
        let _cap =
            WorkerCapacity::spawn_model_windows(Arc::clone(&registry), move |single, per| {
                let map = per.into_iter().map(|(k, v)| (k.to_string(), v)).collect();
                let _ = tx.send((single, map));
            });

        let a1: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://a1:8000")
                .status(WorkerStatus::Ready)
                .model(ModelCard::new("model-a"))
                .label("max_running_requests", "100")
                .build(),
        );
        let a_unhealthy: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://a2:8000")
                .status(WorkerStatus::NotReady)
                .model(ModelCard::new("model-a"))
                .label("max_running_requests", "50")
                .build(),
        );
        let shadow_s: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://shadow:8000")
                .status(WorkerStatus::Ready)
                .model(ModelCard::new("model-shadow"))
                .label("max_running_requests", "500")
                .label(SHADOW_LABEL, "canary")
                .build(),
        );
        let b1: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://b1:8000")
                .status(WorkerStatus::Ready)
                .model(ModelCard::new("model-b"))
                .build(),
        );

        let id_a = registry.register(Arc::clone(&a1)).expect("register a1");
        timeout(
            Duration::from_secs(2),
            rx.wait_for(|v| {
                v.0 == Some(100) && v.1 == BTreeMap::from([("model-a".to_owned(), 100)])
            }),
        )
        .await
        .expect("single-model sum")
        .expect("watch open");

        registry.register(shadow_s).expect("register shadow");
        let id_au = registry
            .register(Arc::clone(&a_unhealthy))
            .expect("register unhealthy a2");
        registry.transition_status(&id_au, WorkerStatus::Ready);
        timeout(
            Duration::from_secs(2),
            rx.wait_for(|v| {
                v.0 == Some(150) && v.1 == BTreeMap::from([("model-a".to_owned(), 150)])
            }),
        )
        .await
        .expect("ready a2 adds while shadow stays excluded")
        .expect("watch open");

        registry.transition_status(&id_au, WorkerStatus::NotReady);
        timeout(
            Duration::from_secs(2),
            rx.wait_for(|v| {
                v.0 == Some(100) && v.1 == BTreeMap::from([("model-a".to_owned(), 100)])
            }),
        )
        .await
        .expect("unhealthy a2 excluded")
        .expect("watch open");
        registry.remove(&id_au);

        let id_b = registry.register(Arc::clone(&b1)).expect("register b1");
        timeout(
            Duration::from_secs(2),
            rx.wait_for(|v| v.0.is_none() && v.1 == BTreeMap::from([("model-a".to_owned(), 100)])),
        )
        .await
        .expect("multi-model with unreported b1")
        .expect("watch open");

        b1.record_running_window(&WorkerLoadResponse {
            dp_rank_count: 1,
            loads: vec![SchedulerLoadSnapshot {
                max_running_requests: 30,
                ..Default::default()
            }],
            ..Default::default()
        });
        timeout(
            Duration::from_secs(2),
            rx.wait_for(|v| {
                v.0.is_none()
                    && v.1
                        == BTreeMap::from([("model-a".to_owned(), 100), ("model-b".to_owned(), 30)])
            }),
        )
        .await
        .expect("load move adds model-b")
        .expect("watch open");

        assert!(registry.refresh_models(
            &b1,
            vec![ModelCard::new("model-a"), ModelCard::new("model-b")],
        ));
        timeout(
            Duration::from_secs(2),
            rx.wait_for(|v| v.0.is_none() && v.1.is_empty()),
        )
        .await
        .expect("refresh making b1 shared taints both models")
        .expect("watch open");

        registry.remove(&id_b);
        timeout(
            Duration::from_secs(2),
            rx.wait_for(|v| {
                v.0 == Some(100) && v.1 == BTreeMap::from([("model-a".to_owned(), 100)])
            }),
        )
        .await
        .expect("removing b1 restores single-model sum")
        .expect("watch open");

        registry.remove(&id_a);
        timeout(
            Duration::from_secs(2),
            rx.wait_for(|v| v.0.is_none() && v.1.is_empty()),
        )
        .await
        .expect("empty live fleet with shadow remaining")
        .expect("watch open");
    }

    #[tokio::test]
    async fn spawn_model_windows_keeps_registered_models_shared_after_card_refresh() {
        use crate::model_card::ModelCard;

        let registry = Arc::new(WorkerRegistry::new());
        let ab: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://ab:8000")
                .status(WorkerStatus::Ready)
                .models(vec![ModelCard::new("model-a"), ModelCard::new("model-b")])
                .label("max_running_requests", "100")
                .build(),
        );
        let b1: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://b1:8000")
                .status(WorkerStatus::Ready)
                .model(ModelCard::new("model-b"))
                .label("max_running_requests", "40")
                .build(),
        );
        let d1: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://d1:8000")
                .status(WorkerStatus::Ready)
                .model(ModelCard::new("model-d"))
                .label("max_running_requests", "60")
                .build(),
        );
        let e1: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://e1:8000")
                .status(WorkerStatus::Ready)
                .model(ModelCard::new("model-e"))
                .label("max_running_requests", "20")
                .build(),
        );

        registry.register(Arc::clone(&ab)).expect("register ab");
        registry.register(b1).expect("register b1");
        registry.register(d1).expect("register d1");

        let (tx, mut rx) = watch::channel((None::<u64>, Vec::<(String, u64)>::new()));
        let _cap =
            WorkerCapacity::spawn_model_windows(Arc::clone(&registry), move |single, per| {
                let items = per.into_iter().map(|(k, v)| (k.to_string(), v)).collect();
                let _ = tx.send((single, items));
            });

        assert_eq!(*rx.borrow(), (None, vec![("model-d".to_owned(), 60)]));

        assert!(registry.refresh_models(&ab, vec![ModelCard::new("model-a")]));
        registry.register(e1).expect("register e1");

        timeout(
            Duration::from_secs(2),
            rx.wait_for(|v| v.1.iter().any(|(m, _)| m == "model-e")),
        )
        .await
        .expect("refresh and e1 join observed")
        .expect("watch open");

        assert_eq!(
            *rx.borrow(),
            (
                None,
                vec![("model-d".to_owned(), 60), ("model-e".to_owned(), 20)],
            )
        );
    }
}
