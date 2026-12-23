mod gauges;
mod joined;
mod placeholder;
mod prom_scrape;
mod worker_load_manager;

use std::{
    collections::HashMap,
    sync::{
        atomic::{AtomicBool, AtomicUsize},
        mpsc,
    },
};

use super::*;
use crate::{
    common_proto as common,
    connection::engine::{AdminAnswer, EngineConnection, HealthAnswer, LoadRecordStream},
    health::{manager::WorkerManager, overload::OverloadThresholds},
    identity::basic::{ConnectionMode, WorkerType},
    model_card::ModelCard,
    runtime::StallReason,
    test_support::{
        assert_metric, ready_worker, render_with_recorder, BasicWorkerBuilder, LoadReaders,
        ScriptedAnswers, WorkerMonitor, WorkerRegistry,
    },
    worker::{
        EngineMemoryMetricsSnapshot, EngineQueueMetricsSnapshot, HealthCheckConfig, NamedValue,
        ProfileOptions, WorkerStatus,
    },
};

fn build_monitor() -> (Arc<WorkerRegistry>, Arc<WorkerMonitor>) {
    let registry = Arc::new(WorkerRegistry::new());
    let monitor = Arc::new(WorkerMonitor::new(
        registry.clone(),
        Arc::new(LoadReaders::Blind),
        5,
        false,
        false,
    ));
    (registry, monitor)
}

struct Unread;

impl LoadRecord for Unread {
    fn age(&self) -> Duration {
        panic!("the age of an ignored record was read")
    }

    fn telemetry(&self) -> LoadTelemetry {
        panic!("the telemetry of an ignored record was read")
    }

    fn fields(&self) -> SchedulerLoadSnapshot {
        panic!("the fields of an ignored record were read")
    }

    fn values_sent(&self) -> usize {
        panic!("the named values of an ignored record were counted")
    }

    fn engine_silence(&self) -> Option<Duration> {
        panic!("the silence of an ignored record was read")
    }

    fn reports_every_step(&self) -> bool {
        panic!("the step word of an ignored record was read")
    }

    fn prefill_pending(&self) -> Option<u64> {
        panic!("the pending prefill of an ignored record was read")
    }
}

#[derive(Clone)]
pub(super) struct PushedRecord {
    pub(super) age: Duration,
    pub(super) telemetry: LoadTelemetry,
    pub(super) snapshot: SchedulerLoadSnapshot,
    pub(super) engine_silence: Option<Duration>,
    pub(super) reports_every_step: bool,
    pub(super) prefill_pending: Option<u64>,
}

impl Default for PushedRecord {
    fn default() -> Self {
        Self {
            age: Duration::ZERO,
            telemetry: LoadTelemetry::empty(),
            snapshot: SchedulerLoadSnapshot::default(),
            engine_silence: None,
            reports_every_step: false,
            prefill_pending: None,
        }
    }
}

impl PushedRecord {
    pub(super) fn requests(running: i32, waiting: i32) -> Self {
        Self::default().with_requests(running, waiting)
    }

    pub(super) fn with_requests(mut self, running: i32, waiting: i32) -> Self {
        self.snapshot.num_running_reqs = running;
        self.snapshot.num_waiting_reqs = waiting;
        self.snapshot.num_total_reqs = running + waiting;
        self
    }

    pub(super) fn token_usage(mut self, usage: f64) -> Self {
        self.snapshot.token_usage = usage;
        self.snapshot.utilization = usage;
        self
    }

    pub(super) fn cache_hit_rate(mut self, rate: f64) -> Self {
        self.snapshot.cache_hit_rate = rate;
        self.telemetry |= LoadTelemetry::CACHE_HIT_RATE;
        self
    }

    pub(super) fn used_tokens(mut self, used: i32) -> Self {
        self.snapshot.num_used_tokens = used;
        self.telemetry |= LoadTelemetry::USED_TOKENS;
        self
    }

    pub(super) fn total_tokens(mut self, total: i32) -> Self {
        self.snapshot.max_total_num_tokens = total;
        self.telemetry |= LoadTelemetry::TOTAL_TOKENS;
        self
    }

    pub(super) fn queues_waiting(mut self, waiting: i32) -> Self {
        self.snapshot.queues = Some(EngineQueueMetricsSnapshot {
            waiting,
            ..Default::default()
        });
        self.telemetry |= LoadTelemetry::QUEUES;
        self
    }

    pub(super) fn memory(mut self, memory: EngineMemoryMetricsSnapshot) -> Self {
        self.snapshot.memory = Some(memory);
        self.telemetry |= LoadTelemetry::MEMORY;
        self
    }

    pub(super) fn disaggregation(
        mut self,
        latency_ms: f64,
        speed_gb_s: f64,
        prefill_queue: i32,
        decode_queue: i32,
        mode: &str,
    ) -> Self {
        self.snapshot.kv_transfer_latency_ms = Some(latency_ms);
        self.snapshot.kv_transfer_speed_gb_s = Some(speed_gb_s);
        self.snapshot.prefill_queue_reqs = Some(prefill_queue);
        self.snapshot.decode_queue_reqs = Some(decode_queue);
        self.snapshot.disagg_mode = Some(mode.to_string());
        self.telemetry |= LoadTelemetry::DISAGGREGATION;
        self
    }
}

impl LoadRecord for PushedRecord {
    fn age(&self) -> Duration {
        self.age
    }

    fn telemetry(&self) -> LoadTelemetry {
        self.telemetry
    }

    fn fields(&self) -> SchedulerLoadSnapshot {
        self.snapshot.clone()
    }

    fn values_sent(&self) -> usize {
        self.snapshot.values.len()
    }

    fn engine_silence(&self) -> Option<Duration> {
        self.engine_silence
    }

    fn reports_every_step(&self) -> bool {
        self.reports_every_step
    }

    fn prefill_pending(&self) -> Option<u64> {
        self.prefill_pending
    }
}

#[tokio::test]
async fn an_ignored_record_is_never_read() {
    let (registry, monitor) = build_monitor();
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://decode:9000")
            .worker_type(WorkerType::Decode)
            .dp_config(1, 8)
            .build(),
    );
    worker.set_status(WorkerStatus::Ready);
    registry.register(Arc::clone(&worker)).unwrap();
    let now = Instant::now();
    monitor.apply_pushed_load(&worker, -1, &Unread, now);
    monitor.apply_pushed_load(&worker, 0, &Unread, now);
    assert_eq!(monitor.pending_pushed_len(), 0);
    assert!(!worker.runtime_state().unwrap().pushes_load_records());
}

#[tokio::test]
async fn dp8_pushes_cannot_redirect_virtual_workers_to_active_ranks() {
    let (registry, monitor) = build_monitor();
    let now = Instant::now();
    let interval = Duration::from_secs(10);
    let mut active = pushed(7).used_tokens(2048).total_tokens(8192);
    active.snapshot.max_running_requests = 64;
    for rank in 0..8 {
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://decode:9000")
                .worker_type(WorkerType::Decode)
                .dp_config(rank, 8)
                .build(),
        );
        worker.set_status(WorkerStatus::Ready);
        registry.register(Arc::clone(&worker)).unwrap();
        for pushing_rank in [0, 2] {
            monitor.apply_pushed_load(&worker, pushing_rank, &active, now);
        }
        let is_active = rank == 0 || rank == 2;
        assert_eq!(
            worker.runtime_state().unwrap().pushes_load_records(),
            is_active
        );
        assert_eq!(
            monitor.poll_mode(worker.url(), now, interval),
            if is_active {
                PollMode::Suppressed
            } else {
                PollMode::Poll
            }
        );
        monitor.flush_pushed();
        let snapshot = monitor.load_state.snapshot();
        if is_active {
            let report = snapshot.get(worker.url()).unwrap();
            assert_eq!(report.loads.len(), 1);
            assert_eq!(report.loads[0].dp_rank, rank as i32);
        } else {
            assert!(snapshot.get(worker.url()).is_none());
        }

        let loads = vec![(&worker, HashMap::from([(rank as isize, 0)]))];
        monitor.worker_load_manager.update_dp_loads(loads);
        for pushing_rank in [0, 2] {
            monitor.apply_pushed_load(&worker, pushing_rank, &active, now);
        }
        let manager = &monitor.worker_load_manager;
        assert_eq!(
            manager.select_and_increment_lowest_dp_load(worker.as_ref(), 1),
            Some(rank as isize)
        );
    }
}

#[test]
fn virtual_rank_selection_rejects_foreign_cached_ranks() {
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://decode:9000")
            .dp_config(7, 8)
            .build(),
    );
    let manager = Arc::new(WorkerLoadManager::new());
    let mut loads = HashMap::from([(0, 0), (2, 0)]);
    manager.update_dp_loads(vec![(&worker, loads.clone())]);
    assert!(manager
        .select_and_increment_lowest_dp_load(worker.as_ref(), 1)
        .is_none());
    loads.insert(7, 100);
    manager.update_dp_loads(vec![(&worker, loads)]);
    assert_eq!(
        manager.select_and_increment_lowest_dp_load(worker.as_ref(), 1),
        Some(7)
    );
}

#[tokio::test]
async fn a_pushed_load_record_becomes_the_workers_report_at_the_next_publish() {
    let (registry, monitor) = build_monitor();
    let worker = ready_worker("grpc://w1:9000", "llama-3");
    registry.register(Arc::clone(&worker)).unwrap();
    let received = Instant::now();
    let record = PushedRecord {
        age: Duration::from_millis(30),
        snapshot: SchedulerLoadSnapshot {
            num_waiting_uncached_tokens: 3_000,
            gen_throughput: 900.0,
            max_running_requests: 64,
            ..Default::default()
        },
        ..Default::default()
    }
    .with_requests(7, 2)
    .token_usage(0.4);
    monitor.apply_pushed_load(&worker, 0, &record, received);
    assert_eq!(monitor.pending_pushed_len(), 1);
    assert!(
        monitor
            .load_state
            .snapshot()
            .get("grpc://w1:9000")
            .is_none(),
        "not published until the window closes"
    );
    monitor.flush_pushed();
    let snapshot = monitor.load_state.snapshot();
    let report = snapshot.get("grpc://w1:9000").expect("published");
    assert_eq!(report.version, "pushed");
    assert_eq!(report.source, LoadReportSource::Events);
    assert_eq!(report.loads.len(), 1);
    let rank0 = &report.loads[0];
    assert_eq!(
        (
            rank0.dp_rank,
            rank0.num_running_reqs,
            rank0.num_waiting_reqs,
            rank0.num_waiting_uncached_tokens,
            rank0.num_total_reqs,
            rank0.max_running_requests
        ),
        (0, 7, 2, 3_000, 9, 64)
    );
    assert!((rank0.token_usage - 0.4).abs() < f64::EPSILON);
    assert!((rank0.gen_throughput - 900.0).abs() < f64::EPSILON);
    let sampled_at = report.sampled_at.expect("sampled_at");
    assert_eq!(
        received.duration_since(sampled_at),
        Duration::from_millis(30) + PUSHED_ONE_WAY_MARGIN
    );
    assert_eq!(monitor.pending_pushed_len(), 0);

    let mut second = record.clone().with_requests(1, 2);
    second.snapshot.num_waiting_uncached_tokens = 0;
    monitor.apply_pushed_load(&worker, 1, &second, Instant::now());
    monitor.apply_pushed_load(
        &worker,
        0,
        &record.clone().with_requests(8, 2),
        Instant::now(),
    );
    monitor.flush_pushed();
    let snapshot = monitor.load_state.snapshot();
    let report = snapshot.get("grpc://w1:9000").expect("published");
    let ranks: Vec<(i32, i32, i32)> = report
        .loads
        .iter()
        .map(|rank| {
            (
                rank.dp_rank,
                rank.num_running_reqs,
                rank.num_waiting_uncached_tokens,
            )
        })
        .collect();
    assert_eq!(ranks, vec![(0, 8, 3_000), (1, 1, 0)]);
    assert_eq!(report.dp_rank_count, 2);
}

#[tokio::test]
async fn a_pushed_record_from_a_replaced_worker_is_fenced_at_publish() {
    let (registry, monitor) = build_monitor();
    let worker = ready_worker("grpc://w1:9000", "llama-3");
    registry.register(Arc::clone(&worker)).unwrap();
    registry.remove_by_url("grpc://w1:9000");
    monitor.apply_pushed_load(&worker, 0, &PushedRecord::default(), Instant::now());
    monitor.flush_pushed();
    assert!(monitor
        .load_state
        .snapshot()
        .get("grpc://w1:9000")
        .is_none());
}

#[tokio::test]
async fn bootstrap_reconcile_starts_loops_for_existing_workers() {
    let (registry, monitor) = build_monitor();
    registry
        .register(ready_worker("http://w1:8080", "llama-3"))
        .unwrap();
    registry
        .register(ready_worker("http://w2:8080", "llama-3"))
        .unwrap();
    registry
        .register(ready_worker("http://w3:8080", "gpt-4"))
        .unwrap();

    monitor.start_event_loop();

    let handles = monitor.group_handles.lock();
    assert_eq!(handles.len(), 2);
    let keys: Vec<&WorkerGroupKey> = handles.keys().collect();
    assert!(keys.iter().any(|k| k.model_id == "llama-3"));
    assert!(keys.iter().any(|k| k.model_id == "gpt-4"));
}

#[tokio::test]
async fn registered_event_starts_a_new_group() {
    let (registry, monitor) = build_monitor();
    monitor.start_event_loop();

    assert!(monitor.group_handles.lock().is_empty());

    registry
        .register(ready_worker("http://w:8080", "llama-3"))
        .unwrap();

    tokio::task::yield_now().await;
    tokio::time::sleep(Duration::from_millis(50)).await;

    let handles = monitor.group_handles.lock();
    assert_eq!(handles.len(), 1);
    assert!(handles
        .keys()
        .any(|k| k.model_id == "llama-3" && k.worker_type == WorkerType::Regular));
}

#[tokio::test]
async fn removed_event_stops_empty_group() {
    let (registry, monitor) = build_monitor();
    let id = registry
        .register(ready_worker("http://w:8080", "llama-3"))
        .unwrap();
    monitor.start_event_loop();
    assert_eq!(monitor.group_handles.lock().len(), 1);

    registry.remove(&id);
    tokio::task::yield_now().await;
    tokio::time::sleep(Duration::from_millis(50)).await;

    assert!(monitor.group_handles.lock().is_empty());
}

#[tokio::test]
async fn removed_event_evicts_cached_loads() {
    let (registry, monitor) = build_monitor();
    let worker = ready_worker("http://w:8080", "llama-3");
    let url = worker.url().to_string();
    let id = registry.register(Arc::clone(&worker)).unwrap();
    monitor.start_event_loop();

    let report = LoadOutcome::report(Arc::new(WorkerLoadResponse::default()));
    monitor
        .load_state
        .publish(vec![(Arc::clone(&worker), report)]);
    assert!(monitor.load_state.snapshot().contains(&url));
    let file = NativeLoadsFile {
        memo: NativeLoadsMemo::default(),
        prober: Arc::downgrade(&worker),
        number: 0,
    };
    monitor.native_loads_memo.insert(url.clone(), file);
    let mut inner = HashMap::new();
    inner.insert(0, 5);
    monitor
        .worker_load_manager
        .update_dp_loads(vec![(&worker, inner)]);

    registry.remove(&id);
    tokio::task::yield_now().await;
    tokio::time::sleep(Duration::from_millis(50)).await;
    monitor.flush_pending_evictions();

    let snapshot = monitor.load_state.snapshot();
    assert!(
        !snapshot.contains(&url),
        "the load snapshot must not retain entries for removed workers"
    );
    let cached = monitor.worker_load_manager.dp_cached_loads.read();
    assert!(
        !cached.contains_key(&url),
        "DP cache must not retain entries for removed workers"
    );
    assert!(
        !monitor.native_loads_memo.contains_key(&url),
        "probe memo must not retain entries for removed workers"
    );
}

#[tokio::test]
async fn stop_all_groups_clears_native_probe_memo() {
    let (_registry, monitor) = build_monitor();
    let worker = ready_worker("http://w1:8080", "llama-3");
    let file = NativeLoadsFile {
        memo: NativeLoadsMemo::default(),
        prober: Arc::downgrade(&worker),
        number: 0,
    };
    monitor
        .native_loads_memo
        .insert(worker.url().to_string(), file);

    monitor.stop_all_groups();

    assert!(monitor.native_loads_memo.is_empty());
}

#[tokio::test]
async fn stop_all_groups_clears_dp_cache() {
    let (registry, monitor) = build_monitor();
    registry
        .register(ready_worker("http://w1:8080", "llama-3"))
        .unwrap();

    let worker = registry.get_by_url("http://w1:8080").unwrap();
    let mut inner = HashMap::new();
    inner.insert(0, 7);
    monitor
        .worker_load_manager
        .update_dp_loads(vec![(&worker, inner)]);

    monitor.stop_all_groups();

    assert!(monitor.load_state.snapshot().is_empty());
    assert!(monitor
        .worker_load_manager
        .dp_cached_loads
        .read()
        .is_empty());
}

#[tokio::test]
async fn status_changed_away_from_ready_evicts_worker() {
    let (registry, monitor) = build_monitor();
    let worker = ready_worker("http://w:8080", "llama-3");
    let url = worker.url().to_string();
    let id = registry.register(Arc::clone(&worker)).unwrap();
    monitor.start_event_loop();

    let report = LoadOutcome::report(Arc::new(WorkerLoadResponse::default()));
    monitor
        .load_state
        .publish(vec![(Arc::clone(&worker), report)]);
    assert!(monitor.load_state.snapshot().contains(&url));
    let mut inner = HashMap::new();
    inner.insert(0, 5);
    monitor
        .worker_load_manager
        .update_dp_loads(vec![(&worker, inner)]);

    registry.transition_status(&id, WorkerStatus::NotReady);
    tokio::task::yield_now().await;
    tokio::time::sleep(Duration::from_millis(50)).await;
    monitor.flush_pending_evictions();

    let snapshot = monitor.load_state.snapshot();
    assert!(!snapshot.contains(&url));

    let cached = monitor.worker_load_manager.dp_cached_loads.read();
    assert!(!cached.contains_key(&url));
}

#[tokio::test]
async fn spawned_tasks_use_weak_references() {
    let (registry, monitor) = build_monitor();
    registry
        .register(ready_worker("http://w:8080", "llama-3"))
        .unwrap();
    monitor.start_event_loop();

    assert_eq!(monitor.group_handles.lock().len(), 1);

    assert_eq!(
        Arc::strong_count(&monitor),
        1,
        "spawned tasks must not hold strong references to the monitor"
    );
    assert!(
        Arc::weak_count(&monitor) >= 2,
        "expected at least one Weak from the event task and one from the group loop"
    );
}

#[tokio::test]
async fn a_stopped_monitor_ends_its_tasks_and_starts_again_over_the_registry() {
    let (registry, monitor) = build_monitor();
    let worker = ready_worker("http://w1:8080", "llama-3");
    registry.register(Arc::clone(&worker)).unwrap();
    let reports = monitor.subscribe();
    monitor.start_event_loop();
    assert_eq!(monitor.group_handles.lock().len(), 1);

    monitor.apply_pushed_load(&worker, 0, &pushed(1), Instant::now());
    assert!(monitor.pushed_flush_task.lock().is_some());

    let report = LoadOutcome::report(Arc::new(WorkerLoadResponse::default()));
    monitor
        .load_state
        .publish(vec![(Arc::clone(&worker), report)]);
    assert!(reports.borrow().contains(worker.url()));
    assert!(registry.set_worker_overloaded(&worker, true));

    monitor.stop().await;

    assert!(monitor.group_handles.lock().is_empty());
    for task in [
        &monitor.event_task,
        &monitor.eviction_flush_task,
        &monitor.liveness_sweep_task,
        &monitor.pushed_flush_task,
    ] {
        assert!(task.lock().is_none(), "a task of the monitor stands");
    }
    assert_eq!(
        Arc::weak_count(&monitor),
        0,
        "a task of the stopped monitor still holds it"
    );
    assert!(
        reports.borrow().is_empty(),
        "a receiver subscribed before the stop reads the empty snapshot"
    );
    assert!(!worker.is_overloaded(), "the reset takes the veto off");

    monitor.stop().await;

    registry
        .register(ready_worker("http://w2:8080", "gpt-4"))
        .unwrap();
    tokio::task::yield_now().await;
    assert!(monitor.group_handles.lock().is_empty());

    monitor.start_event_loop();
    assert_eq!(monitor.group_handles.lock().len(), 2);
    assert!(monitor.event_task.lock().is_some());
}

fn serving(models: &[&str]) -> Arc<dyn Worker> {
    let cards: Vec<ModelCard> = models.iter().copied().map(ModelCard::new).collect();
    let worker = BasicWorkerBuilder::new("http://w:1")
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Http)
        .models(cards)
        .health_config(crate::test_support::no_health_check())
        .build();
    worker.set_status(WorkerStatus::Ready);
    Arc::new(worker)
}

async fn polled_once(stop: std::pin::Pin<&mut impl std::future::Future<Output = ()>>) -> bool {
    tokio::select! {
        biased;
        () = stop => true,
        () = std::future::ready(()) => false,
    }
}

#[tokio::test]
async fn a_start_keeps_the_eviction_flusher_that_stands() {
    let (registry, monitor) = build_monitor();
    registry
        .register(ready_worker("http://w1:8080", "llama-3"))
        .unwrap();
    let flusher = || {
        let slot = monitor.eviction_flush_task.lock();
        slot.as_ref().map(JoinHandle::id)
    };
    monitor.start_event_loop();
    let stood = flusher().expect("the first start's flusher");
    {
        let stop = monitor.stop();
        tokio::pin!(stop);
        assert!(!polled_once(stop.as_mut()).await, "the stop ended");
    }

    monitor.start_event_loop();
    assert_eq!(
        flusher(),
        Some(stood),
        "the start replaced a flusher that stood"
    );
    monitor.stop().await;
}

#[tokio::test]
async fn a_group_loop_another_is_spawned_over_is_told_to_end() {
    let (_registry, monitor) = build_monitor();
    let key = WorkerGroupKey {
        model_id: "llama-3".to_string(),
        worker_type: WorkerType::Regular,
        connection_mode: ConnectionMode::Http,
    };
    monitor.spawn_group_loop(key.clone(), Duration::from_secs(10));
    monitor.spawn_group_loop(key, Duration::from_secs(10));

    monitor.stop().await;
    assert_eq!(
        Arc::weak_count(&monitor),
        0,
        "the loop written over outlived the stop"
    );
}

#[tokio::test]
async fn a_start_behind_a_dropped_stop_ends_the_tasks_it_replaces() {
    let (registry, monitor) = build_monitor();
    registry
        .register(ready_worker("http://w1:8080", "llama-3"))
        .unwrap();
    monitor.start_event_loop();
    {
        let stop = monitor.stop();
        tokio::pin!(stop);
        assert!(!polled_once(stop.as_mut()).await, "the stop ended");
    }

    monitor.start_event_loop();
    monitor.stop().await;
    assert_eq!(
        Arc::weak_count(&monitor),
        0,
        "a task of the first start outlived the stop"
    );
}

#[tokio::test]
async fn a_stop_dropped_behind_a_start_leaves_the_starts_event_task_its_slot() {
    let (registry, monitor) = build_monitor();
    registry
        .register(ready_worker("http://w1:8080", "llama-3"))
        .unwrap();
    monitor.start_event_loop();

    let started = {
        let stop = monitor.stop();
        tokio::pin!(stop);
        assert!(!polled_once(stop.as_mut()).await, "the stop ended");
        monitor.start_event_loop();
        let slot = monitor.event_task.lock();
        slot.as_ref().map(JoinHandle::abort_handle)
    };
    let started = started.expect("the start's event task");

    monitor.stop().await;
    assert!(
        started.is_finished(),
        "the event task a start made beside a dropped stop outlived the next stop"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_stop_behind_one_dropped_at_its_first_wait_waits_for_the_event_task() {
    let (entered, in_forget) = mpsc::channel();
    let (resume, at_resume) = mpsc::channel();
    let registry = Arc::new(WorkerRegistry::new());
    let sink = Arc::new(StoppedAtForget {
        classic: ClassicLoadSink::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            Arc::new(WorkerLoadManager::new()),
        ),
        entered,
        resume: Mutex::new(at_resume),
    });
    let monitor = Arc::new(WorkerMonitor::with_sink(
        Arc::clone(&registry),
        sink,
        5,
        false,
        false,
    ));
    let id = registry.register(serving(&["a"])).unwrap();
    monitor.start_event_loop();
    let groups = || monitor.group_handles.lock().len();
    assert_eq!(groups(), 1);

    assert!(registry.replace(&id, serving(&["a", "b"])));
    in_forget.recv_timeout(Duration::from_secs(5)).unwrap();

    {
        let stop = monitor.stop();
        tokio::pin!(stop);
        assert!(!polled_once(stop.as_mut()).await, "the stop ended");
    }
    assert_eq!(groups(), 1, "a stop at its first wait took a group's loop");

    let stop = monitor.stop();
    tokio::pin!(stop);
    assert!(!polled_once(stop.as_mut()).await, "the stop ended");
    assert_eq!(
        groups(),
        1,
        "the stop took a group's loop ahead of the event task's end"
    );

    resume.send(()).unwrap();
    assert!(within_two_seconds(|| groups() == 2).await);

    stop.await;
    assert_eq!(groups(), 0, "a group's loop outlived the stop");
    assert_eq!(
        Arc::weak_count(&monitor),
        0,
        "a task of the stopped monitor still holds it"
    );
}

fn pushed(running: i32) -> PushedRecord {
    PushedRecord {
        snapshot: SchedulerLoadSnapshot {
            gen_throughput: 10.0,
            max_running_requests: 32,
            ..Default::default()
        },
        ..Default::default()
    }
    .with_requests(running, 1)
    .token_usage(0.2)
}

#[tokio::test]
async fn a_pushed_record_with_the_engines_silence_vetoes_the_worker() {
    let (registry, monitor) = build_monitor();
    let worker = ready_worker("grpc://w1:9000", "llama-3");
    registry.register(Arc::clone(&worker)).unwrap();
    let mut record = pushed(1);
    monitor.apply_pushed_load(&worker, 0, &record, Instant::now());
    assert!(worker.stall_reason().is_none(), "no silence reported");
    record.engine_silence = Some(Duration::from_millis(5_000));
    record.reports_every_step = true;
    monitor.apply_pushed_load(&worker, 0, &record, Instant::now());
    assert_eq!(worker.stall_reason(), Some(StallReason::Wedged));
    assert!(!worker.is_healthy_and_eligible());
    record.engine_silence = None;
    monitor.apply_pushed_load(&worker, 0, &record, Instant::now());
    assert!(worker.stall_reason().is_none(), "the engine produces again");
}

#[tokio::test]
async fn a_pushed_record_with_a_long_pending_prefill_behind_the_engines_silence_is_no_veto() {
    let (registry, monitor) = build_monitor();
    let worker = ready_worker("grpc://w1:9000", "llama-3");
    registry.register(Arc::clone(&worker)).unwrap();
    let mut record = pushed(1);
    record.reports_every_step = true;
    record.prefill_pending = Some(156_752);
    for silence in [3_000, 10_000, 31_000] {
        record.engine_silence = Some(Duration::from_millis(silence));
        monitor.apply_pushed_load(&worker, 0, &record, Instant::now());
        assert!(
            worker.stall_reason().is_none(),
            "{silence} ms of silence inside the prefill's allowance"
        );
    }
    record.engine_silence = Some(Duration::from_millis(32_000));
    monitor.apply_pushed_load(&worker, 0, &record, Instant::now());
    assert_eq!(
        worker.stall_reason(),
        Some(StallReason::Wedged),
        "silent past twice the prefill at the cold prior"
    );
    record.engine_silence = None;
    record.prefill_pending = Some(0);
    monitor.apply_pushed_load(&worker, 0, &record, Instant::now());
    assert!(worker.stall_reason().is_none(), "the engine produces again");
    record.engine_silence = Some(Duration::from_millis(3_000));
    monitor.apply_pushed_load(&worker, 0, &record, Instant::now());
    assert_eq!(
        worker.stall_reason(),
        Some(StallReason::Wedged),
        "a frozen engine with nothing to prefill"
    );
}

#[tokio::test]
#[tracing_test::traced_test]
async fn the_overload_vetos_edges_are_logged_with_their_figures() {
    let (registry, monitor) = build_monitor();
    let worker: Arc<dyn Worker> = {
        let worker = BasicWorkerBuilder::new("grpc://w1:9000")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .model(ModelCard::new("llama-3"))
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .overload_defaults(OverloadThresholds {
                waiting_requests: Some(8),
                token_usage: Some(0.8),
            })
            .build();
        worker.set_status(WorkerStatus::Ready);
        Arc::new(worker)
    };
    registry.register(Arc::clone(&worker)).unwrap();
    let mut record = pushed(1).with_requests(1, 8);
    monitor.apply_pushed_load(&worker, 0, &record, Instant::now());
    assert!(worker.is_overloaded(), "eight waiting is the threshold");
    assert!(logs_contain("Worker overload veto set"));
    assert!(logs_contain("waiting_requests=8"));
    assert!(logs_contain("pushed record"));
    assert!(logs_contain(
        "smg_worker::load::monitor: Worker overload veto set"
    ));
    assert!(!logs_contain("Worker overload veto cleared"));
    monitor.apply_pushed_load(&worker, 0, &record, Instant::now());
    logs_assert(|lines: &[&str]| {
        let edges = lines
            .iter()
            .filter(|line| line.contains("Worker overload veto"))
            .count();
        if edges == 1 {
            Ok(())
        } else {
            Err(format!("{edges} edge lines for one edge"))
        }
    });
    record = record.with_requests(1, 0);
    monitor.apply_pushed_load(&worker, 0, &record, Instant::now());
    assert!(!worker.is_overloaded(), "the queue drained");
    assert!(logs_contain("Worker overload veto cleared"));
}

#[tokio::test]
async fn the_first_record_a_worker_pushes_is_judged_before_any_event_batch() {
    let (registry, monitor) = build_monitor();
    let worker = ready_worker("grpc://w1:9000", "llama-3");
    registry.register(Arc::clone(&worker)).unwrap();
    let record = PushedRecord {
        engine_silence: Some(Duration::from_millis(5_000)),
        reports_every_step: true,
        prefill_pending: Some(47),
        ..Default::default()
    };
    monitor.apply_pushed_load(&worker, 0, &record, Instant::now());
    assert_eq!(worker.stall_reason(), Some(StallReason::Wedged));
    assert!(!worker.is_healthy_and_eligible());
}

#[tokio::test]
async fn a_pushed_records_telemetry_feeds_the_gauges_and_outlives_core_only_records() {
    let (registry, monitor) = build_monitor();
    let worker = ready_worker("grpc://w1:9000", "llama-3");
    registry.register(Arc::clone(&worker)).unwrap();
    let full = pushed(7)
        .cache_hit_rate(0.75)
        .used_tokens(2_048)
        .total_tokens(8_192)
        .memory(EngineMemoryMetricsSnapshot {
            weight_gb: 15.0,
            kv_cache_gb: 40.0,
            graph_gb: 1.5,
            token_capacity: 8_192,
        })
        .disaggregation(3.5, 0.0, 9, 0, "prefill");
    let rendered = render_with_recorder(|| {
        monitor.apply_pushed_load(&worker, 0, &full, Instant::now());
        monitor.flush_pushed();
    });
    let gauge = |name: &str| {
        rendered
            .lines()
            .find(|l| {
                l.starts_with(&format!("{name}{{")) && l.contains("worker=\"grpc://w1:9000\"")
            })
            .map(|l| l.rsplit(' ').next().unwrap_or("").to_string())
            .unwrap_or_else(|| panic!("{name} missing:\n{rendered}"))
    };
    assert_eq!(gauge("smg_engine_cache_hit_rate"), "0.75");
    assert_eq!(gauge("smg_engine_pd_kv_transfer_latency_ms"), "3.5");
    assert_eq!(gauge("smg_engine_pd_prefill_queue_reqs"), "9");

    monitor.apply_pushed_load(&worker, 0, &pushed(8), Instant::now());
    monitor.flush_pushed();
    let snapshot = monitor.load_state.snapshot();
    let rank0 = &snapshot.get("grpc://w1:9000").expect("published").loads[0];
    assert_eq!(rank0.num_running_reqs, 8);
    assert!((rank0.cache_hit_rate - 0.75).abs() < f64::EPSILON);
    assert_eq!(rank0.max_total_num_tokens, 8_192);
    assert_eq!(rank0.memory.as_ref().map(|m| m.token_capacity), Some(8_192));
    assert_eq!(rank0.disagg_mode.as_deref(), Some("prefill"));
    assert_eq!(rank0.prefill_queue_reqs, Some(9));
}

fn memory_of(token_capacity: i32) -> EngineMemoryMetricsSnapshot {
    EngineMemoryMetricsSnapshot {
        token_capacity,
        ..Default::default()
    }
}

fn published_rank0(monitor: &WorkerMonitor, url: &str) -> SchedulerLoadSnapshot {
    monitor.flush_pushed();
    let snapshot = monitor.load_state.snapshot();
    snapshot.get(url).expect("published").loads[0].clone()
}

#[tokio::test]
async fn a_record_keeps_the_memory_and_queues_sections_it_does_not_carry() {
    let (registry, monitor) = build_monitor();
    let worker = ready_worker("grpc://w1:9000", "llama-3");
    registry.register(Arc::clone(&worker)).unwrap();
    let first = pushed(7).memory(memory_of(8_192)).queues_waiting(4);
    monitor.apply_pushed_load(&worker, 0, &first, Instant::now());
    let other = pushed(8).cache_hit_rate(0.5);
    monitor.apply_pushed_load(&worker, 0, &other, Instant::now());

    let rank0 = published_rank0(&monitor, "grpc://w1:9000");
    assert_eq!(rank0.num_running_reqs, 8);
    assert!((rank0.cache_hit_rate - 0.5).abs() < f64::EPSILON);
    assert_eq!(rank0.memory.map(|m| m.token_capacity), Some(8_192));
    assert_eq!(rank0.queues.map(|q| q.waiting), Some(4));
}

#[tokio::test]
async fn a_record_replaces_the_memory_or_queues_section_it_carries() {
    let (registry, monitor) = build_monitor();
    let worker = ready_worker("grpc://w1:9000", "llama-3");
    registry.register(Arc::clone(&worker)).unwrap();
    let first = pushed(7).memory(memory_of(8_192)).queues_waiting(4);
    monitor.apply_pushed_load(&worker, 0, &first, Instant::now());

    let memory_only = pushed(8).memory(memory_of(4_096));
    monitor.apply_pushed_load(&worker, 0, &memory_only, Instant::now());
    let rank0 = published_rank0(&monitor, "grpc://w1:9000");
    assert_eq!(rank0.memory.map(|m| m.token_capacity), Some(4_096));
    assert_eq!(rank0.queues.map(|q| q.waiting), Some(4));

    let queues_only = pushed(9).queues_waiting(6);
    monitor.apply_pushed_load(&worker, 0, &queues_only, Instant::now());
    let rank0 = published_rank0(&monitor, "grpc://w1:9000");
    assert_eq!(rank0.memory.map(|m| m.token_capacity), Some(4_096));
    assert_eq!(rank0.queues.map(|q| q.waiting), Some(6));
}

#[tokio::test]
async fn a_records_named_values_take_the_place_of_the_ranks_last() {
    let (registry, monitor) = build_monitor();
    let worker = ready_worker("grpc://w1:9000", "llama-3");
    registry.register(Arc::clone(&worker)).unwrap();
    let named = |name: &'static str, value: f64| NamedValue {
        name: name.into(),
        unit: "items".into(),
        value,
        age_ms: None,
    };
    let mut heartbeat = pushed(7).used_tokens(2_048);
    heartbeat.snapshot.values = vec![named("queue_depth", 4.0), named("ready", 1.0)];
    monitor.apply_pushed_load(&worker, 0, &heartbeat, Instant::now());
    let rank0 = published_rank0(&monitor, "grpc://w1:9000");
    assert_eq!(rank0.values, heartbeat.snapshot.values);

    let mut other = pushed(8);
    other.snapshot.values = vec![named("ready", 0.0)];
    monitor.apply_pushed_load(&worker, 0, &other, Instant::now());
    let rank0 = published_rank0(&monitor, "grpc://w1:9000");
    assert_eq!(rank0.values, other.snapshot.values);
    assert_eq!(rank0.num_used_tokens, 2_048);

    monitor.apply_pushed_load(&worker, 0, &pushed(9), Instant::now());
    let rank0 = published_rank0(&monitor, "grpc://w1:9000");
    assert!(rank0.values.is_empty());
    assert_eq!(rank0.num_used_tokens, 2_048);
    assert_eq!(rank0.num_running_reqs, 9);
}

#[tokio::test]
async fn a_pushed_record_counts_the_named_values_its_snapshot_drops() {
    let (registry, monitor) = build_monitor();
    let worker = ready_worker("grpc://w1:9000", "llama-3");
    registry.register(Arc::clone(&worker)).unwrap();
    let value = |name: &str, value: f64| common::NamedValue {
        name: name.to_string(),
        unit: "items".to_string(),
        value,
        age_ms: None,
    };
    let whole = common::EngineLoad {
        running_requests: 7,
        values: vec![value("queue_depth", 4.0)],
        ..Default::default()
    };
    let rendered = render_with_recorder(|| {
        monitor.apply_pushed_load(&worker, 0, &whole, Instant::now());
    });
    assert!(
        !rendered.contains("smg_engine_load_values_dropped_total{"),
        "{rendered}"
    );

    let dropping = common::EngineLoad {
        running_requests: 8,
        values: vec![
            value("queue_depth", 5.0),
            value("", 1.0),
            value("ready", f64::NAN),
            value("queue_depth", 6.0),
        ],
        ..Default::default()
    };
    let rendered = render_with_recorder(|| {
        monitor.apply_pushed_load(&worker, 0, &dropping, Instant::now());
        monitor.apply_pushed_load(&worker, 0, &dropping, Instant::now());
    });
    assert_metric(
        &rendered,
        "smg_engine_load_values_dropped_total",
        &["worker=\"grpc://w1:9000\""],
        "6",
    );
    let rank0 = published_rank0(&monitor, "grpc://w1:9000");
    assert_eq!(rank0.values.len(), 1);
    assert_eq!(
        (rank0.values[0].name.as_ref(), rank0.values[0].value),
        ("queue_depth", 5.0)
    );
}

#[tokio::test]
async fn a_kept_token_count_is_offered_by_name_as_old_as_the_record_that_stated_it() {
    let (registry, monitor) = build_monitor();
    let worker = ready_worker("grpc://w1:9000", "llama-3");
    registry.register(Arc::clone(&worker)).unwrap();
    let start = Instant::now();
    let push = |record: &PushedRecord, ms: u64| {
        monitor.apply_pushed_load(&worker, 0, record, start + Duration::from_millis(ms));
        let rank0 = published_rank0(&monitor, "grpc://w1:9000");
        let offered: Vec<_> = rank0
            .named_values()
            .map(|value| (value.name.to_string(), value.value, value.age_ms))
            .collect();
        (offered, (rank0.num_used_tokens, rank0.max_total_num_tokens))
    };
    let used = |count: f64, age| ("kv_tokens_used".to_owned(), count, age);
    let capacity = |age| ("kv_tokens_capacity".to_owned(), 8_192.0, age);
    let heartbeat = |count| pushed(7).used_tokens(count).total_tokens(8_192);

    let stated = (vec![used(2_048.0, None), capacity(None)], (2_048, 8_192));
    assert_eq!(push(&heartbeat(2_048), 0), stated);
    let kept = (
        vec![used(2_048.0, Some(40)), capacity(Some(40))],
        (2_048, 8_192),
    );
    assert_eq!(push(&pushed(8), 40), kept);
    let again = (
        vec![used(2_048.0, Some(100)), capacity(Some(100))],
        (2_048, 8_192),
    );
    assert_eq!(push(&pushed(8), 100), again);
    let mixed = (vec![used(300.0, None), capacity(Some(150))], (300, 8_192));
    assert_eq!(push(&pushed(9).used_tokens(300), 150), mixed);
    let each = (
        vec![used(300.0, Some(30)), capacity(Some(180))],
        (300, 8_192),
    );
    assert_eq!(push(&pushed(9), 180), each);
    let stated = (vec![used(500.0, None), capacity(None)], (500, 8_192));
    assert_eq!(push(&heartbeat(500), 200), stated);
}

#[tokio::test]
async fn a_kept_token_count_of_no_known_age_is_not_offered_by_name() {
    let start = Instant::now();
    let at = |ms: u64| start + Duration::from_millis(ms);
    let offered = |monitor: &WorkerMonitor| {
        let rank0 = published_rank0(monitor, "grpc://w1:9000");
        let offered: Vec<_> = rank0
            .named_values()
            .map(|value| (value.name.to_string(), value.value, value.age_ms))
            .collect();
        (offered, (rank0.num_used_tokens, rank0.max_total_num_tokens))
    };
    let capacity = |age| ("kv_tokens_capacity".to_owned(), 8_192.0, age);

    let (registry, monitor) = build_monitor();
    let worker = ready_worker("grpc://w1:9000", "llama-3");
    registry.register(Arc::clone(&worker)).unwrap();
    monitor.apply_pushed_load(&worker, 0, &pushed(7).total_tokens(8_192), at(0));
    assert_eq!(offered(&monitor), (vec![capacity(None)], (0, 8_192)));
    for (ms, age) in [(40, 40), (100, 100)] {
        monitor.apply_pushed_load(&worker, 0, &pushed(8), at(ms));
        let kept = (vec![capacity(Some(age))], (0, 8_192));
        assert_eq!(offered(&monitor), kept, "{ms} ms");
    }
}

#[tokio::test]
async fn each_rank_of_a_report_of_several_states_its_own_sample_and_its_counts_ages() {
    let (registry, monitor) = build_monitor();
    let worker = ready_worker("grpc://w1:9000", "llama-3");
    registry.register(Arc::clone(&worker)).unwrap();
    let start = Instant::now();
    let at = |ms: u64| start + Duration::from_millis(ms);
    // A record is sampled a one-way margin ahead of its receipt.
    let sampled = |ms: u64| Some(at(ms) - PUSHED_ONE_WAY_MARGIN);
    let on_file = |monitor: &WorkerMonitor| {
        let reports = monitor.pushed_reports.lock();
        let report = &reports["grpc://w1:9000"].report;
        let rows: Vec<_> = report
            .loads
            .iter()
            .map(|row| {
                let ages = (row.kept_used_tokens_age_ms, row.kept_total_tokens_age_ms);
                let offered: Vec<_> = row.named_values().map(|value| value.age_ms).collect();
                (row.dp_rank, row.sampled_at, ages, offered)
            })
            .collect();
        (report.sampled_at, rows)
    };
    let heartbeat = pushed(7).used_tokens(2_048).total_tokens(8_192);

    monitor.apply_pushed_load(&worker, 0, &heartbeat, at(0));
    monitor.apply_pushed_load(&worker, 1, &heartbeat, at(10));
    monitor.apply_pushed_load(&worker, 0, &pushed(8), at(40));
    let stated = (None, None);
    let (report, rows) = on_file(&monitor);
    assert_eq!(
        report,
        sampled(40),
        "the report's instant is its newest reported rank's"
    );
    let kept = (Some(40), Some(40));
    assert_eq!(
        rows,
        [
            (0, sampled(40), kept, vec![Some(40), Some(40)]),
            (1, sampled(10), stated, vec![None, None]),
        ]
    );
    monitor.apply_pushed_load(&worker, 1, &pushed(8), at(100));
    let (report, rows) = on_file(&monitor);
    assert_eq!(report, sampled(100));
    let later = (Some(90), Some(90));
    assert_eq!(
        rows,
        [
            (0, sampled(40), kept, vec![Some(40), Some(40)]),
            (1, sampled(100), later, vec![Some(90), Some(90)]),
        ]
    );
}

#[tokio::test]
async fn the_ticks_own_poll_dates_the_row_it_lays_at_its_read() {
    let (registry, monitor, _sink) =
        build_recording(PollMode::Poll, PolledRanks::default(), true, false);
    let worker = ready_worker("http://w:1", "m");
    registry.register(Arc::clone(&worker)).unwrap();
    let heartbeat = pushed(7).used_tokens(2_048).total_tokens(8_192);
    monitor.apply_pushed_load(&worker, 0, &heartbeat, Instant::now());
    let answer = WorkerLoadResponse {
        dp_rank_count: 1,
        loads: vec![SchedulerLoadSnapshot {
            dp_rank: 0,
            num_running_reqs: 3,
            num_used_tokens: 4_096,
            max_total_num_tokens: 8_192,
            ..Default::default()
        }],
        ..Default::default()
    };
    let mut engine = vec![(Arc::clone(&worker), Some(answer))];
    let before = Instant::now();
    monitor.reconcile_engine(&mut engine, before + Duration::from_secs(10));
    let after = Instant::now();
    let row = |monitor: &WorkerMonitor| {
        let reports = monitor.pushed_reports.lock();
        reports["http://w:1"].report.loads[0].clone()
    };
    let laid = row(&monitor);
    assert_eq!(
        (laid.num_used_tokens, laid.max_total_num_tokens),
        (4_096, 8_192)
    );
    let read = laid.sampled_at.expect("the row states its poll's instant");
    assert!(
        (before..=after).contains(&read),
        "the row is dated at the read"
    );

    let received = after + PUSHED_ONE_WAY_MARGIN + Duration::from_millis(500);
    monitor.apply_pushed_load(&worker, 0, &pushed(8), received);
    let kept = row(&monitor);
    assert_eq!(
        (kept.num_used_tokens, kept.max_total_num_tokens),
        (4_096, 8_192)
    );
    let slack = u32::try_from((after - before).as_millis()).unwrap() + 1;
    let wanted = 500..=500 + slack;
    let used = kept.kept_used_tokens_age_ms.expect("the poll stated it");
    let total = kept.kept_total_tokens_age_ms.expect("the poll stated it");
    assert!(wanted.contains(&used), "{used} ms, wanted {wanted:?}");
    assert!(wanted.contains(&total), "{total} ms, wanted {wanted:?}");
}

#[tokio::test]
async fn a_kept_token_counts_age_is_not_shortened_by_gaps_of_no_whole_millisecond() {
    let (registry, monitor) = build_monitor();
    let worker = ready_worker("grpc://w1:9000", "llama-3");
    registry.register(Arc::clone(&worker)).unwrap();
    let start = Instant::now();
    let ages = |record: &PushedRecord, micros: u64| {
        monitor.apply_pushed_load(&worker, 0, record, start + Duration::from_micros(micros));
        let rank0 = published_rank0(&monitor, "grpc://w1:9000");
        (
            rank0.kept_used_tokens_age_ms,
            rank0.kept_total_tokens_age_ms,
        )
    };
    let heartbeat = pushed(7).used_tokens(2_048).total_tokens(8_192);

    assert_eq!(ages(&heartbeat, 0), (None, None));
    let mut last = (None, None);
    for nth in 1..=400 {
        last = ages(&pushed(8), nth * 1_500);
    }
    assert_eq!(last, (Some(600), Some(600)));

    assert_eq!(ages(&heartbeat, 700_000), (None, None));
    assert_eq!(ages(&pushed(8), 700_300), (Some(1), Some(1)));
    assert_eq!(ages(&pushed(8), 700_600), (Some(1), Some(1)));
    assert_eq!(ages(&pushed(8), 701_200), (Some(2), Some(2)));
}

#[tokio::test]
async fn a_token_count_a_polls_answer_stated_is_as_old_as_that_poll() {
    let (registry, monitor) = build_monitor();
    let worker = ready_worker("grpc://w1:9000", "llama-3");
    registry.register(Arc::clone(&worker)).unwrap();
    let start = Instant::now();
    let at = |ms: u64| start + Duration::from_millis(ms);
    let offered = |monitor: &WorkerMonitor| {
        let rank0 = published_rank0(monitor, "grpc://w1:9000");
        let offered: Vec<_> = rank0
            .named_values()
            .map(|value| (value.name.to_string(), value.value, value.age_ms))
            .collect();
        (offered, (rank0.num_used_tokens, rank0.max_total_num_tokens))
    };
    let polled = |age| {
        let used = ("kv_tokens_used".to_owned(), 4_096.0, age);
        let capacity = ("kv_tokens_capacity".to_owned(), 8_192.0, age);
        (vec![used, capacity], (4_096, 8_192))
    };

    let heartbeat = pushed(7).used_tokens(2_048).total_tokens(8_192);
    monitor.apply_pushed_load(&worker, 0, &heartbeat, at(0));
    let answer = WorkerLoadResponse {
        dp_rank_count: 1,
        loads: vec![SchedulerLoadSnapshot {
            dp_rank: 0,
            num_running_reqs: 3,
            num_used_tokens: 4_096,
            max_total_num_tokens: 8_192,
            ..Default::default()
        }],
        ..Default::default()
    };
    monitor.apply_polled_load("grpc://w1:9000", &answer, at(1_000));
    let margin = u32::try_from(PUSHED_ONE_WAY_MARGIN.as_millis()).unwrap();
    monitor.apply_pushed_load(&worker, 0, &pushed(8), at(1_100));
    assert_eq!(offered(&monitor), polled(Some(100 - margin)));
    monitor.apply_pushed_load(&worker, 0, &pushed(8), at(1_300));
    assert_eq!(offered(&monitor), polled(Some(300 - margin)));
}

#[tokio::test]
async fn a_token_counts_statement_is_its_own_ranks_and_leaves_with_its_row() {
    let start = Instant::now();
    let at = |ms: u64| start + Duration::from_millis(ms);
    let on_file = |monitor: &WorkerMonitor| {
        let reports = monitor.pushed_reports.lock();
        let row = reports["http://w:1"].report.loads[0].clone();
        let ages = (row.kept_used_tokens_age_ms, row.kept_total_tokens_age_ms);
        let offered: Vec<_> = row
            .named_values()
            .map(|value| (value.name.to_string(), value.age_ms))
            .collect();
        (row.dp_rank, ages, offered)
    };
    let heartbeat = pushed(7).used_tokens(2_048).total_tokens(8_192);

    let ranks = PolledRanks {
        newer: vec![0],
        leaving: vec![1],
    };
    let (registry, monitor, _sink) = build_recording(PollMode::Fallback, ranks, true, false);
    let worker = ready_worker("http://w:1", "m");
    registry.register(Arc::clone(&worker)).unwrap();
    monitor.apply_pushed_load(&worker, 0, &heartbeat, at(0));
    monitor.apply_pushed_load(&worker, 1, &heartbeat, at(10));
    monitor.apply_pushed_load(&worker, 0, &heartbeat, at(50));
    let mut both = answer_of(0, 3);
    both.loads.push(SchedulerLoadSnapshot {
        dp_rank: 1,
        num_used_tokens: 4_096,
        max_total_num_tokens: 8_192,
        ..Default::default()
    });
    both.dp_rank_count = 2;
    let mut engine = vec![(Arc::clone(&worker), Some(both))];
    monitor.reconcile_engine(&mut engine, at(60));
    let laid = monitor.pushed_reports.lock()["http://w:1"].report.loads[1].clone();
    assert_eq!((laid.dp_rank, laid.num_used_tokens), (1, 4_096));
    let mut engine = vec![(Arc::clone(&worker), Some(answer_of(0, 3)))];
    monitor.reconcile_engine(&mut engine, at(70));
    monitor.apply_pushed_load(&worker, 0, &pushed(8), at(100));
    let own = vec![
        ("kv_tokens_used".to_owned(), Some(50)),
        ("kv_tokens_capacity".to_owned(), Some(50)),
    ];
    assert_eq!(on_file(&monitor), (0, (Some(50), Some(50)), own));
    monitor.apply_pushed_load(&worker, 0, &heartbeat, at(150));
    monitor.apply_pushed_load(&worker, 0, &pushed(8), at(190));
    let kept = vec![
        ("kv_tokens_used".to_owned(), Some(40)),
        ("kv_tokens_capacity".to_owned(), Some(40)),
    ];
    assert_eq!(on_file(&monitor), (0, (Some(40), Some(40)), kept));

    let ranks = PolledRanks {
        newer: Vec::new(),
        leaving: vec![0],
    };
    let (registry, monitor, _sink) = build_recording(PollMode::Poll, ranks, true, false);
    let worker = ready_worker("http://w:1", "m");
    registry.register(Arc::clone(&worker)).unwrap();
    monitor.apply_pushed_load(&worker, 0, &heartbeat, at(0));
    let mut empty = vec![(Arc::clone(&worker), Some(WorkerLoadResponse::default()))];
    monitor.reconcile_engine(&mut empty, at(10));
    monitor.apply_pushed_load(&worker, 1, &pushed(3).total_tokens(8_192), at(100));
    let stated = vec![("kv_tokens_capacity".to_owned(), None)];
    assert_eq!(on_file(&monitor), (1, (None, None), stated));
    monitor.apply_pushed_load(&worker, 0, &pushed(8), at(200));
    assert_eq!(on_file(&monitor), (0, (None, None), Vec::new()));

    let ranks = PolledRanks {
        newer: Vec::new(),
        leaving: vec![0],
    };
    let (registry, monitor, _sink) = build_recording(PollMode::Poll, ranks, true, false);
    let worker = ready_worker("http://w:1", "m");
    registry.register(Arc::clone(&worker)).unwrap();
    monitor.apply_pushed_load(&worker, 0, &heartbeat, at(0));
    monitor.apply_pushed_load(&worker, 1, &heartbeat, at(30));
    let mut empty = vec![(Arc::clone(&worker), Some(WorkerLoadResponse::default()))];
    monitor.reconcile_engine(&mut empty, at(40));
    monitor.apply_pushed_load(&worker, 1, &pushed(8), at(100));
    let own = vec![
        ("kv_tokens_used".to_owned(), Some(70)),
        ("kv_tokens_capacity".to_owned(), Some(70)),
    ];
    assert_eq!(on_file(&monitor), (1, (Some(70), Some(70)), own));
}

#[tokio::test]
async fn a_polls_answer_laid_on_one_rank_of_two_states_that_ranks_counts() {
    let (registry, monitor) = build_monitor();
    let worker = ready_worker("grpc://w1:9000", "llama-3");
    registry.register(Arc::clone(&worker)).unwrap();
    let start = Instant::now();
    let at = |ms: u64| start + Duration::from_millis(ms);
    let rows = |monitor: &WorkerMonitor| {
        let reports = monitor.pushed_reports.lock();
        let rows = reports["grpc://w1:9000"].report.loads.iter();
        rows.map(|row| {
            let ages = (row.kept_used_tokens_age_ms, row.kept_total_tokens_age_ms);
            (row.dp_rank, row.sampled_at, row.num_used_tokens, ages)
        })
        .collect::<Vec<_>>()
    };
    let heartbeat = pushed(7).used_tokens(2_048).total_tokens(8_192);
    monitor.apply_pushed_load(&worker, 0, &heartbeat, at(0));
    monitor.apply_pushed_load(&worker, 1, &heartbeat, at(10));
    let answer = WorkerLoadResponse {
        dp_rank_count: 2,
        loads: vec![SchedulerLoadSnapshot {
            dp_rank: 1,
            num_running_reqs: 3,
            num_used_tokens: 4_096,
            max_total_num_tokens: 8_192,
            ..Default::default()
        }],
        ..Default::default()
    };
    monitor.apply_polled_load("grpc://w1:9000", &answer, at(1_000));
    let margin = PUSHED_ONE_WAY_MARGIN;
    let stated = (None, None);
    assert_eq!(
        rows(&monitor),
        [
            (0, Some(at(0) - margin), 2_048, stated),
            (1, Some(at(1_000)), 4_096, stated),
        ]
    );
    let since = |ms: u64| u32::try_from((Duration::from_millis(ms) - margin).as_millis()).ok();
    monitor.apply_pushed_load(&worker, 1, &pushed(8), at(1_100));
    monitor.apply_pushed_load(&worker, 0, &pushed(8), at(1_200));
    assert_eq!(
        rows(&monitor),
        [
            (
                0,
                Some(at(1_200) - margin),
                2_048,
                (Some(1_200), Some(1_200))
            ),
            (1, Some(at(1_100) - margin), 4_096, (since(100), since(100))),
        ]
    );
}

#[tokio::test]
async fn a_stated_zero_is_offered_and_a_first_record_that_states_no_count_offers_none() {
    let (registry, monitor) = build_monitor();
    let worker = ready_worker("grpc://w1:9000", "llama-3");
    registry.register(Arc::clone(&worker)).unwrap();
    let offered = |monitor: &WorkerMonitor| -> Vec<(String, f64)> {
        published_rank0(monitor, "grpc://w1:9000")
            .named_values()
            .map(|value| (value.name.to_string(), value.value))
            .collect()
    };
    let counts = |used: f64| {
        [
            ("kv_tokens_used".to_owned(), used),
            ("kv_tokens_capacity".to_owned(), 8_192.0),
        ]
    };
    monitor.apply_pushed_load(&worker, 0, &pushed(6), Instant::now());
    assert!(offered(&monitor).is_empty());

    let busy = pushed(7).used_tokens(2_048).total_tokens(8_192);
    monitor.apply_pushed_load(&worker, 0, &busy, Instant::now());
    assert_eq!(offered(&monitor), counts(2_048.0));

    let idle = pushed(8).used_tokens(0).total_tokens(8_192);
    monitor.apply_pushed_load(&worker, 0, &idle, Instant::now());
    assert_eq!(offered(&monitor), counts(0.0));

    monitor.apply_pushed_load(&worker, 0, &pushed(9), Instant::now());
    assert_eq!(offered(&monitor), counts(0.0));
    let rank0 = published_rank0(&monitor, "grpc://w1:9000");
    assert_eq!(
        (rank0.num_used_tokens, rank0.max_total_num_tokens),
        (0, 8_192)
    );
}

#[tokio::test]
async fn a_pushed_heartbeat_with_no_capacity_offers_neither_fixed_count() {
    let (registry, monitor) = build_monitor();
    let worker = ready_worker("grpc://w1:9000", "llama-3");
    registry.register(Arc::clone(&worker)).unwrap();
    let offered = |monitor: &WorkerMonitor| -> Vec<(String, f64)> {
        published_rank0(monitor, "grpc://w1:9000")
            .named_values()
            .map(|value| (value.name.to_string(), value.value))
            .collect()
    };
    let figures = |monitor: &WorkerMonitor| {
        let rank0 = published_rank0(monitor, "grpc://w1:9000");
        (rank0.num_used_tokens, rank0.max_total_num_tokens)
    };
    for running in [6, 7] {
        let loaded = pushed(running).used_tokens(0).total_tokens(0);
        monitor.apply_pushed_load(&worker, 0, &loaded, Instant::now());
        assert!(offered(&monitor).is_empty(), "{running} running");
    }
    let held = pushed(8).used_tokens(211).total_tokens(0);
    monitor.apply_pushed_load(&worker, 0, &held, Instant::now());
    assert!(offered(&monitor).is_empty());
    assert_eq!(figures(&monitor), (211, 0));

    let idle = pushed(9).used_tokens(0).total_tokens(8_192);
    monitor.apply_pushed_load(&worker, 0, &idle, Instant::now());
    assert_eq!(
        offered(&monitor),
        [
            ("kv_tokens_used".to_owned(), 0.0),
            ("kv_tokens_capacity".to_owned(), 8_192.0)
        ]
    );

    monitor.apply_pushed_load(&worker, 0, &pushed(10).used_tokens(211), Instant::now());
    assert_eq!(
        offered(&monitor),
        [
            ("kv_tokens_used".to_owned(), 211.0),
            ("kv_tokens_capacity".to_owned(), 8_192.0)
        ]
    );
    assert_eq!(figures(&monitor), (211, 8_192));
}

#[tokio::test]
async fn the_poll_decision_follows_the_receipt_of_pushed_records() {
    let (registry, monitor) = build_monitor();
    let worker = ready_worker("grpc://w1:9000", "llama-3");
    registry.register(Arc::clone(&worker)).unwrap();
    let url = "grpc://w1:9000";
    let interval = Duration::from_secs(10);
    let t0 = Instant::now();
    assert_eq!(monitor.poll_mode(url, t0, interval), PollMode::Poll);
    monitor.apply_pushed_load(&worker, 0, &pushed(3), t0);
    assert_eq!(
        monitor.poll_mode(url, t0 + interval / 2, interval),
        PollMode::Suppressed
    );
    assert_eq!(
        monitor.poll_mode(url, t0 + interval, interval),
        PollMode::Fallback
    );
    monitor.apply_pushed_load(&worker, 1, &pushed(4), t0 + interval);
    assert_eq!(
        monitor.poll_mode(url, t0 + interval + interval / 2, interval),
        PollMode::Fallback
    );
    monitor.apply_pushed_load(&worker, 0, &pushed(5), t0 + interval + interval / 2);
    assert_eq!(
        monitor.poll_mode(url, t0 + interval + interval / 2, interval),
        PollMode::Suppressed
    );
    let late = t0 + 2 * interval;
    monitor.apply_pushed_load(
        &worker,
        0,
        &PushedRecord {
            age: Duration::from_millis(60_000),
            ..pushed(6)
        },
        late,
    );
    monitor.apply_pushed_load(&worker, 1, &pushed(6), late);
    assert_eq!(
        monitor.poll_mode(url, late + Duration::from_millis(1), interval),
        PollMode::Suppressed
    );
    monitor.evict_worker_loads(&worker);
    assert_eq!(monitor.poll_mode(url, late, interval), PollMode::Poll);
}

#[tokio::test]
async fn a_workers_first_record_files_its_receipt_under_its_own_rank() {
    let (registry, monitor) = build_monitor();
    let worker = ready_worker("grpc://w1:9000", "llama-3");
    registry.register(Arc::clone(&worker)).unwrap();
    let url = "grpc://w1:9000";
    let interval = Duration::from_secs(10);
    let t0 = Instant::now();
    monitor.apply_pushed_load(&worker, 1, &pushed(3), t0);
    assert!(monitor.has_receipt(url, 1));
    assert!(!monitor.has_receipt(url, 0), "rank 0 pushed nothing");
    monitor.apply_pushed_load(&worker, 1, &pushed(4), t0 + interval);
    assert_eq!(
        monitor.poll_mode(url, t0 + interval, interval),
        PollMode::Suppressed
    );
}

#[tokio::test]
async fn a_quiet_ranks_figures_follow_the_poll_rather_than_its_last_pushed_record() {
    let (registry, monitor) = build_monitor();
    let worker = ready_worker("grpc://w1:9000", "llama-3");
    registry.register(Arc::clone(&worker)).unwrap();
    let url = "grpc://w1:9000";
    let interval = Duration::from_secs(10);
    let t0 = Instant::now();
    let record = |running: i32, hit_rate: f64| pushed(running).cache_hit_rate(hit_rate);
    let poll = |rank1_hit_rate: f64| WorkerLoadResponse {
        dp_rank_count: 2,
        loads: vec![
            SchedulerLoadSnapshot {
                dp_rank: 0,
                num_running_reqs: 2,
                cache_hit_rate: 0.9,
                ..Default::default()
            },
            SchedulerLoadSnapshot {
                dp_rank: 1,
                num_running_reqs: 8,
                cache_hit_rate: rank1_hit_rate,
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    let ranks_of = |report: &WorkerLoadResponse| -> Vec<(i32, i32, f64)> {
        report
            .loads
            .iter()
            .map(|rank| (rank.dp_rank, rank.num_running_reqs, rank.cache_hit_rate))
            .collect()
    };

    monitor.apply_pushed_load(&worker, 0, &record(3, 0.5), t0);
    monitor.apply_pushed_load(&worker, 1, &record(8, 0.65), t0);
    let polled_at = t0 + interval;
    assert_eq!(
        monitor.poll_mode(url, polled_at, interval),
        PollMode::Fallback
    );
    monitor.apply_pushed_load(
        &worker,
        0,
        &record(4, 0.5),
        polled_at + Duration::from_millis(1),
    );
    monitor.apply_polled_load(url, &poll(0.91), polled_at);
    let rendered = render_with_recorder(|| {
        monitor.apply_pushed_load(
            &worker,
            0,
            &record(5, 0.5),
            polled_at + Duration::from_millis(2),
        );
        monitor.flush_pushed();
    });
    let snapshot = monitor.load_state.snapshot();
    let report = snapshot.get(url).expect("published");
    assert_eq!(report.version, "pushed");
    assert_eq!(ranks_of(report), vec![(0, 5, 0.5), (1, 8, 0.91)]);
    let hit_rate_of = |rank: &str| {
        rendered
            .lines()
            .find(|l| {
                l.starts_with("smg_engine_cache_hit_rate{")
                    && l.contains("worker=\"grpc://w1:9000\"")
                    && l.contains(&format!("dp_rank=\"{rank}\""))
            })
            .map(|l| l.rsplit(' ').next().unwrap_or("").to_string())
    };
    assert_eq!(hit_rate_of("0").as_deref(), Some("0.5"), "{rendered}");
    assert_eq!(hit_rate_of("1").as_deref(), Some("0.91"), "{rendered}");

    let next = polled_at + interval;
    assert_eq!(monitor.poll_mode(url, next, interval), PollMode::Fallback);
    let mut with_a_third_rank = poll(0.93);
    with_a_third_rank.loads.push(SchedulerLoadSnapshot {
        dp_rank: 2,
        num_running_reqs: 1,
        cache_hit_rate: 0.2,
        ..Default::default()
    });
    with_a_third_rank.dp_rank_count = 3;
    monitor.apply_polled_load(url, &with_a_third_rank, next);
    monitor.apply_pushed_load(&worker, 0, &record(6, 0.5), next + Duration::from_millis(1));
    monitor.flush_pushed();
    let snapshot = monitor.load_state.snapshot();
    assert_eq!(
        ranks_of(snapshot.get(url).expect("published")),
        vec![(0, 6, 0.5), (1, 8, 0.93)]
    );
    let rollup = WorkerLoadResponse {
        dp_rank_count: 2,
        loads: vec![
            SchedulerLoadSnapshot {
                dp_rank: 0,
                num_running_reqs: 40,
                worker: Some("http://downstream-a:8000".to_string()),
                ..Default::default()
            },
            SchedulerLoadSnapshot {
                dp_rank: 0,
                num_running_reqs: 41,
                worker: Some("http://downstream-b:8000".to_string()),
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    monitor.apply_polled_load(url, &rollup, next + Duration::from_millis(2));
    let rank0 = monitor
        .pushed_reports
        .lock()
        .get(url)
        .and_then(|file| {
            file.report
                .loads
                .iter()
                .find(|load| load.dp_rank == 0)
                .cloned()
        })
        .expect("rank 0 on file");
    assert_eq!(
        (rank0.num_running_reqs, rank0.cache_hit_rate, rank0.worker),
        (6, 0.5, None)
    );
    monitor.apply_pushed_load(&worker, 1, &record(7, 0.7), next + Duration::from_millis(3));
    monitor.flush_pushed();
    let snapshot = monitor.load_state.snapshot();
    assert_eq!(
        ranks_of(snapshot.get(url).expect("published")),
        vec![(0, 6, 0.5), (1, 7, 0.7)]
    );
    assert_eq!(
        monitor.poll_mode(url, next + Duration::from_millis(4), interval),
        PollMode::Suppressed
    );

    let other = ready_worker("grpc://w2:9000", "llama-3");
    registry.register(Arc::clone(&other)).unwrap();
    monitor.apply_polled_load("grpc://w2:9000", &poll(0.1), t0);
    assert!(monitor
        .pushed_reports
        .lock()
        .get("grpc://w2:9000")
        .is_none());
    assert_eq!(
        monitor.poll_mode("grpc://w2:9000", t0, interval),
        PollMode::Poll
    );
}

#[test]
fn a_tick_skips_a_worker_whose_stream_pushed_within_the_interval() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let (registry, monitor) = build_monitor();
    let worker = ready_worker("grpc://w1:9000", "llama-3");
    registry.register(Arc::clone(&worker)).unwrap();
    let key = WorkerGroupKey {
        model_id: "llama-3".to_string(),
        worker_type: WorkerType::Regular,
        connection_mode: ConnectionMode::Http,
    };
    let interval = Duration::from_secs(10);
    let t0 = Instant::now();
    let rendered = render_with_recorder(|| {
        runtime.block_on(async {
            monitor.apply_pushed_load(&worker, 0, &pushed(7), t0);
            monitor.flush_pushed();
            poll_group_once(&monitor, &key, interval, t0 + interval / 2).await;
        });
    });
    let snapshot = monitor.load_state.snapshot();
    let report = snapshot
        .get("grpc://w1:9000")
        .expect("kept across the tick");
    assert_eq!(report.version, "pushed");
    assert_eq!(report.loads[0].num_running_reqs, 7);
    let line = |name: &str, label: &str| {
        rendered
            .lines()
            .find(|l| l.starts_with(&format!("{name}{{")) && l.contains(label))
            .map(str::to_string)
            .unwrap_or_else(|| panic!("{name} with {label} missing:\n{rendered}"))
    };
    assert!(
        line("smg_engine_running_requests", "worker=\"grpc://w1:9000\"").ends_with(" 7"),
        "{rendered}"
    );
    assert!(
        line("smg_engine_load_polls_total", "mode=\"skipped_fresh_push\"").ends_with(" 1"),
        "{rendered}"
    );

    let rendered = render_with_recorder(|| {
        runtime.block_on(poll_group_once(&monitor, &key, interval, t0 + 2 * interval));
    });
    assert!(
        monitor
            .load_state
            .snapshot()
            .get("grpc://w1:9000")
            .is_none(),
        "the fallback poll of an unreachable worker prunes its entry"
    );
    assert!(
        rendered
            .lines()
            .any(|l| l.starts_with("smg_engine_load_polls_total{")
                && l.contains("mode=\"fallback\"")
                && l.ends_with(" 1")),
        "{rendered}"
    );
}

#[tokio::test(start_paused = true)]
async fn the_liveness_sweep_follows_the_registrys_membership_tick_by_tick() {
    let (registry, monitor) = build_monitor();
    // The sleeps end just after a tick's deadline, so the paused clock fires
    // the tick before the assertion runs.
    let past_a_tick = liveness::SWEEP_INTERVAL + Duration::from_millis(1);

    let first = ready_worker("http://w1:8000", "m");
    first.runtime_state().unwrap().note_tracked_started();
    registry.register(Arc::clone(&first)).unwrap();
    #[expect(
        clippy::disallowed_methods,
        reason = "the test aborts the loop before it returns"
    )]
    let sweep = tokio::spawn(liveness_sweep_loop(Arc::downgrade(&monitor)));
    tokio::time::sleep(past_a_tick).await;
    assert_eq!(
        first.runtime_state().unwrap().swap_load_sample(0),
        1,
        "a worker registered before the loop started is swept"
    );

    let late = ready_worker("http://w2:8000", "m");
    late.runtime_state().unwrap().note_tracked_started();
    late.runtime_state().unwrap().note_tracked_started();
    let late_id = registry.register(Arc::clone(&late)).unwrap();
    tokio::time::sleep(past_a_tick).await;
    assert_eq!(
        late.runtime_state().unwrap().swap_load_sample(0),
        2,
        "a worker registered after the loop started is swept on the next tick"
    );
    assert_eq!(
        first.runtime_state().unwrap().swap_load_sample(0),
        1,
        "the first worker is swept on the same tick"
    );

    registry.remove(&late_id).unwrap();
    tokio::time::sleep(past_a_tick).await;
    assert_eq!(
        late.runtime_state().unwrap().swap_load_sample(0),
        0,
        "a removed worker is not swept"
    );
    assert_eq!(
        first.runtime_state().unwrap().swap_load_sample(0),
        1,
        "the worker that stays is swept on the tick after the removal"
    );
    sweep.abort();
}

#[derive(Clone, Debug, PartialEq)]
enum Said {
    Record {
        url: String,
        rank: i32,
        rows: usize,
        received_at: Instant,
        sampled_at: Instant,
        locked: bool,
    },
    PollMode(String),
    Report(Vec<(String, Option<usize>, Option<usize>)>, bool),
    ReportEmpty(Vec<(String, Option<usize>, Option<usize>)>, bool),
    FetchFailed(Vec<String>, bool),
    Forget(String, bool),
    Reset,
    Tick(usize, Vec<(String, usize, bool)>),
}

struct RecordingLoadSink {
    said: Mutex<Vec<Said>>,
    forgotten: Mutex<Vec<Arc<dyn Worker>>>,
    polled_values: Mutex<Vec<NamedValue>>,
    failed_at: Mutex<Option<Instant>>,
    on_tick: Mutex<Option<Box<dyn FnOnce() + Send>>>,
    on_failure: Mutex<Option<Box<dyn FnOnce() + Send>>>,
    on_decision: Mutex<Option<Box<dyn FnOnce() + Send>>>,
    mode: PollMode,
    ranks: PolledRanks,
    needs: bool,
    monitor: std::sync::OnceLock<Weak<WorkerMonitor>>,
}

impl RecordingLoadSink {
    fn locked(&self) -> bool {
        self.monitor
            .get()
            .and_then(Weak::upgrade)
            .is_some_and(|monitor| monitor.pushed_reports.is_locked())
    }

    fn members(answer: &[PolledMember<'_>]) -> Vec<(String, Option<usize>, Option<usize>)> {
        answer
            .iter()
            .map(|member| {
                (
                    member.worker.url().to_string(),
                    member.answer.map(|load| load.loads.len()),
                    member.on_file.map(|load| load.loads.len()),
                )
            })
            .collect()
    }
}

impl LoadSink for RecordingLoadSink {
    fn record(
        &self,
        worker: &Arc<dyn Worker>,
        rank: i32,
        report: &WorkerLoadResponse,
        received_at: Instant,
        sampled_at: Instant,
    ) {
        let locked = self.locked();
        self.said.lock().push(Said::Record {
            url: worker.url().to_string(),
            rank,
            rows: report.loads.len(),
            received_at,
            sampled_at,
            locked,
        });
    }

    fn poll_mode(&self, worker: &Arc<dyn Worker>, _now: Instant, _interval: Duration) -> PollMode {
        let decision = self.on_decision.lock().take();
        if let Some(run) = decision {
            run();
        }
        self.said
            .lock()
            .push(Said::PollMode(worker.url().to_string()));
        self.mode
    }

    fn report(&self, answer: &[PolledMember<'_>], _polled_at: Instant) -> PolledRanks {
        let locked = self.locked();
        self.polled_values.lock().extend(
            answer
                .iter()
                .filter_map(|member| member.answer)
                .flat_map(|report| &report.loads)
                .flat_map(|rank| &rank.values)
                .cloned(),
        );
        self.said
            .lock()
            .push(Said::Report(Self::members(answer), locked));
        self.ranks.clone()
    }

    fn report_empty(&self, answer: &[PolledMember<'_>], _polled_at: Instant) -> Vec<i32> {
        let locked = self.locked();
        self.said
            .lock()
            .push(Said::ReportEmpty(Self::members(answer), locked));
        self.ranks.leaving.clone()
    }

    fn fetch_failed(&self, members: &[Arc<dyn Worker>], polled_at: Instant) {
        if let Some(run) = self.on_failure.lock().take() {
            assert!(!self.locked());
            run();
        }
        *self.failed_at.lock() = Some(polled_at);
        let locked = self.locked();
        let urls = members
            .iter()
            .map(|worker| worker.url().to_string())
            .collect();
        self.said.lock().push(Said::FetchFailed(urls, locked));
    }

    fn forget(&self, worker: &Arc<dyn Worker>) {
        self.said
            .lock()
            .push(Said::Forget(worker.url().to_string(), self.locked()));
        self.forgotten.lock().push(Arc::clone(worker));
    }

    fn reset(&self) {
        self.said.lock().push(Said::Reset);
    }

    fn needs_loads(&self) -> bool {
        self.needs
    }

    fn tick(&self, tick: &GroupTick<'_>) {
        if let Some(run) = self.on_tick.lock().take() {
            assert!(!self.locked(), "the sink can publish a push here");
            run();
        }
        let reports = tick
            .reports
            .iter()
            .map(|polled| {
                (
                    polled.worker.url().to_string(),
                    polled.report.loads.len(),
                    polled.carries_rank_capacity,
                )
            })
            .collect();
        self.said
            .lock()
            .push(Said::Tick(tick.workers.len(), reports));
    }
}

fn build_recording(
    mode: PollMode,
    ranks: PolledRanks,
    needs: bool,
    conditional_polling: bool,
) -> (
    Arc<WorkerRegistry>,
    Arc<WorkerMonitor>,
    Arc<RecordingLoadSink>,
) {
    let registry = Arc::new(WorkerRegistry::new());
    let sink = Arc::new(RecordingLoadSink {
        said: Mutex::new(Vec::new()),
        forgotten: Mutex::new(Vec::new()),
        polled_values: Mutex::new(Vec::new()),
        failed_at: Mutex::new(None),
        on_tick: Mutex::new(None),
        on_failure: Mutex::new(None),
        on_decision: Mutex::new(None),
        mode,
        ranks,
        needs,
        monitor: std::sync::OnceLock::new(),
    });
    let monitor = Arc::new(WorkerMonitor::with_sink(
        registry.clone(),
        sink.clone(),
        5,
        false,
        conditional_polling,
    ));
    assert!(sink.monitor.set(Arc::downgrade(&monitor)).is_ok());
    (registry, monitor, sink)
}

fn rows(load: &WorkerLoadResponse) -> Vec<(i32, i32)> {
    load.loads
        .iter()
        .map(|row| (row.dp_rank, row.num_running_reqs))
        .collect()
}

fn answer_of(rank: i32, running: i32) -> WorkerLoadResponse {
    WorkerLoadResponse {
        dp_rank_count: 1,
        loads: vec![SchedulerLoadSnapshot {
            dp_rank: rank,
            num_running_reqs: running,
            ..Default::default()
        }],
        ..Default::default()
    }
}

#[tokio::test]
async fn a_connections_named_values_reach_the_load_sink_and_fleet_response() {
    let (registry, monitor, sink) =
        build_recording(PollMode::Poll, PolledRanks::default(), true, false);
    let expected = vec![
        NamedValue {
            name: "blocked_cycles".into(),
            unit: "cycles".into(),
            value: 17.0,
            age_ms: Some(29),
        },
        NamedValue {
            name: "wait_time".into(),
            unit: "ms".into(),
            value: 2.75,
            age_ms: None,
        },
    ];
    let mut answer = answer_of(2, 3);
    answer.loads[0].values.clone_from(&expected);
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://worker:9132")
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("m"))
            .engine_connection(ScriptedAnswers::answering_loads(answer))
            .build(),
    );
    worker.set_status(WorkerStatus::Ready);
    registry.register(worker).unwrap();
    let group = WorkerGroupKey {
        model_id: "m".into(),
        worker_type: WorkerType::Regular,
        connection_mode: ConnectionMode::Grpc,
    };
    poll_group_once(&monitor, &group, Duration::from_secs(5), Instant::now()).await;
    assert_eq!(*sink.polled_values.lock(), expected);

    let snapshot = monitor.load_snapshot();
    let report = snapshot
        .get("grpc://worker:9132")
        .expect("polled worker load report");
    let sampled_at = report.loads[0]
        .sampled_at
        .or(report.sampled_at)
        .expect("polled sample timestamp");
    let fleet = WorkerManager::fleet_loads(&registry, &snapshot, None, "test");
    let fleet_now = fleet.sampled_at.expect("fleet response timestamp");
    let elapsed_ms = u32::try_from(
        fleet_now
            .saturating_duration_since(sampled_at)
            .as_nanos()
            .div_ceil(1_000_000),
    )
    .unwrap_or(u32::MAX);
    let expected_age = 29u32.saturating_add(elapsed_ms);
    let mut republished = expected.clone();
    republished[0].age_ms = Some(expected_age);
    assert_eq!(fleet.loads[0].values, republished);
    let json = serde_json::to_value(fleet).unwrap();
    assert_eq!(
        json["loads"][0]["values"],
        serde_json::json!([
            {"name": "blocked_cycles", "unit": "cycles", "value": 17.0, "age_ms": expected_age},
            {"name": "wait_time", "unit": "ms", "value": 2.75},
        ])
    );
    let decoded: WorkerLoadResponse = serde_json::from_value(json).unwrap();
    assert_eq!(decoded.loads[0].values, republished);
}

#[tokio::test]
async fn a_pushed_record_crosses_the_port_under_the_lock_of_the_reports() {
    let (registry, monitor, sink) =
        build_recording(PollMode::Poll, PolledRanks::default(), true, false);
    let worker = ready_worker("http://w:1", "m");
    registry.register(Arc::clone(&worker)).unwrap();
    let received_at = Instant::now();
    let mut aged = PushedRecord::requests(3, 2);
    aged.age = Duration::from_millis(30);

    monitor.apply_pushed_load(&worker, 1, &aged, received_at);
    monitor.apply_pushed_load(&worker, 0, &PushedRecord::requests(1, 0), received_at);

    assert_eq!(
        *sink.said.lock(),
        vec![
            Said::Record {
                url: "http://w:1".to_string(),
                rank: 1,
                rows: 1,
                received_at,
                sampled_at: received_at - Duration::from_millis(30) - PUSHED_ONE_WAY_MARGIN,
                locked: true,
            },
            Said::Record {
                url: "http://w:1".to_string(),
                rank: 0,
                rows: 2,
                received_at,
                sampled_at: received_at - PUSHED_ONE_WAY_MARGIN,
                locked: true,
            },
        ]
    );
}

#[tokio::test]
async fn an_engines_answer_crosses_whole_and_the_file_is_laid_by_the_sinks_ranks() {
    let ranks = PolledRanks {
        newer: vec![1],
        leaving: vec![2],
    };
    let (registry, monitor, sink) = build_recording(PollMode::Fallback, ranks, true, false);
    let worker = ready_worker("http://w:1", "m");
    registry.register(Arc::clone(&worker)).unwrap();
    for rank in 0..3 {
        let record = PushedRecord::requests(10 + rank, 0);
        monitor.apply_pushed_load(&worker, rank, &record, Instant::now());
    }
    sink.said.lock().clear();

    let mut engine = vec![(Arc::clone(&worker), Some(answer_of(0, 7)))];
    let carries_rank_capacity = monitor.reconcile_engine(&mut engine, Instant::now());

    assert_eq!(
        *sink.said.lock(),
        vec![Said::Report(
            vec![("http://w:1".to_string(), Some(1), Some(3))],
            true
        )]
    );
    {
        let reports = monitor.pushed_reports.lock();
        let file = &reports["http://w:1"].report;
        assert_eq!(rows(file), vec![(0, 7), (1, 11)]);
        assert_eq!(file.dp_rank_count, 2);
    }
    let answer = engine[0].1.as_ref().expect("the answer stays");
    assert_eq!(rows(answer), vec![(0, 7), (1, 11)]);
    assert_eq!(
        carries_rank_capacity,
        vec![false],
        "an answer with no token capacity lists no ranks for a cache"
    );
}

#[tokio::test]
async fn a_late_answer_is_not_said_and_a_late_failed_fetch_is_said_as_one() {
    for late in [StatusCode::OK, StatusCode::SERVICE_UNAVAILABLE] {
        let (asked, let_go) = (Arc::new(Notify::new()), Arc::new(Notify::new()));
        let app = axum::Router::new().route(
            "/v1/loads",
            axum::routing::get({
                let (asked, let_go) = (Arc::clone(&asked), Arc::clone(&let_go));
                move || {
                    let (asked, let_go) = (Arc::clone(&asked), Arc::clone(&let_go));
                    async move {
                        asked.notify_one();
                        let_go.notified().await;
                        (late, r#"{"loads":[{"dp_rank":0,"num_running_reqs":3}]}"#)
                    }
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        #[expect(
            clippy::disallowed_methods,
            reason = "test stub server lives for the duration of the test process"
        )]
        tokio::spawn(async move {
            axum::serve(listener, app).await.expect("stub serve");
        });

        let (registry, monitor, sink) =
            build_recording(PollMode::Poll, PolledRanks::default(), true, false);
        let engine_worker = |model: &str| -> Arc<dyn Worker> {
            let worker: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(&url)
                    .worker_type(WorkerType::Regular)
                    .connection_mode(ConnectionMode::Http)
                    .runtime_type(RuntimeType::Vllm)
                    .model(ModelCard::new(model))
                    .health_config(HealthCheckConfig {
                        disable_health_check: true,
                        ..Default::default()
                    })
                    .build(),
            );
            worker.set_status(WorkerStatus::Ready);
            worker
        };
        let left = registry.register(engine_worker("a")).unwrap();
        let group = WorkerGroupKey {
            model_id: "a".to_string(),
            worker_type: WorkerType::Regular,
            connection_mode: ConnectionMode::Http,
        };
        let tick = poll_group_once(&monitor, &group, Duration::from_secs(10), Instant::now());
        tokio::pin!(tick);
        tokio::select! {
            () = &mut tick => panic!("the tick ended ahead of its engine's answer"),
            () = asked.notified() => {}
        }
        assert!(registry.remove(&left).is_some());
        registry.register(engine_worker("b")).unwrap();
        sink.said.lock().clear();

        let_go.notify_one();
        tick.await;
        let said = sink.said.lock();
        let (batches, told): (Vec<&Said>, Vec<&Said>) =
            said.iter().partition(|said| matches!(said, Said::Tick(..)));
        assert!(
            batches
                .iter()
                .all(|batch| matches!(batch, Said::Tick(_, reports) if reports.is_empty())),
            "{late}: the batch holds no report: {batches:?}"
        );
        if late == StatusCode::OK {
            assert!(told.is_empty(), "an answer that came is not told: {told:?}");
        } else {
            assert_eq!(
                told,
                [&Said::FetchFailed(vec![url.clone()], false)],
                "a fetch that failed is said as one, for the worker it was asked for"
            );
        }
    }
}

#[tokio::test]
async fn an_answer_with_no_row_and_a_failed_fetch_are_said_apart() {
    let ranks = PolledRanks {
        newer: Vec::new(),
        leaving: vec![0],
    };
    let (registry, monitor, sink) = build_recording(PollMode::Poll, ranks, true, false);
    let worker = ready_worker("http://w:1", "m");
    registry.register(Arc::clone(&worker)).unwrap();
    monitor.apply_pushed_load(&worker, 0, &PushedRecord::requests(1, 0), Instant::now());
    monitor.apply_pushed_load(&worker, 1, &PushedRecord::requests(2, 0), Instant::now());
    sink.said.lock().clear();

    let mut failed = vec![(Arc::clone(&worker), None)];
    let asked = Instant::now();
    monitor.reconcile_engine(&mut failed, asked);
    assert_eq!(
        *sink.failed_at.lock(),
        Some(asked),
        "a failed fetch is said with the instant its poll was asked"
    );
    assert_eq!(
        rows(&monitor.pushed_reports.lock()["http://w:1"].report),
        vec![(0, 1), (1, 2)],
        "a failed fetch lays nothing"
    );
    let mut empty = vec![(Arc::clone(&worker), Some(WorkerLoadResponse::default()))];
    monitor.reconcile_engine(&mut empty, Instant::now());

    assert_eq!(
        *sink.said.lock(),
        vec![
            Said::FetchFailed(vec!["http://w:1".to_string()], false),
            Said::ReportEmpty(vec![("http://w:1".to_string(), Some(0), Some(2))], true),
        ]
    );
    assert_eq!(
        rows(&monitor.pushed_reports.lock()["http://w:1"].report),
        vec![(1, 2)],
        "the rank the sink named left the file"
    );
}

#[tokio::test]
async fn a_tick_that_polled_nobody_ends_at_the_sink_with_every_ready_worker() {
    let (registry, monitor, sink) =
        build_recording(PollMode::Suppressed, PolledRanks::default(), true, false);
    let worker = ready_worker("http://w:1", "m");
    registry.register(Arc::clone(&worker)).unwrap();
    let key = WorkerGroupKey {
        model_id: "m".to_string(),
        worker_type: WorkerType::Regular,
        connection_mode: ConnectionMode::Http,
    };

    poll_group_once(&monitor, &key, Duration::from_secs(5), Instant::now()).await;

    assert_eq!(
        *sink.said.lock(),
        vec![
            Said::PollMode("http://w:1".to_string()),
            Said::Tick(1, Vec::new()),
        ]
    );
    assert!(monitor.load_state.snapshot().is_empty());
}

#[tokio::test]
async fn the_conditional_gate_asks_the_sink_whether_loads_are_wanted() {
    let worker = ready_worker("http://w:1", "m");
    for needs in [false, true] {
        let (_registry, monitor, _sink) =
            build_recording(PollMode::Poll, PolledRanks::default(), needs, true);
        assert_eq!(
            monitor.loads_wanted(std::slice::from_ref(&worker)),
            needs,
            "the sink says {needs}"
        );
    }
}

struct BareSink;

impl LoadSink for BareSink {
    fn record(&self, _: &Arc<dyn Worker>, _: i32, _: &WorkerLoadResponse, _: Instant, _: Instant) {}

    fn poll_mode(&self, _: &Arc<dyn Worker>, _: Instant, _: Duration) -> PollMode {
        PollMode::Poll
    }

    fn report(&self, _: &[PolledMember<'_>], _: Instant) -> PolledRanks {
        PolledRanks::default()
    }

    fn report_empty(&self, _: &[PolledMember<'_>], _: Instant) -> Vec<i32> {
        Vec::new()
    }

    fn fetch_failed(&self, _: &[Arc<dyn Worker>], _: Instant) {}

    fn forget(&self, _: &Arc<dyn Worker>) {}

    fn reset(&self) {}
}

#[test]
fn a_sink_that_keeps_the_ports_answer_is_fed_under_the_conditional_gate() {
    let monitor = WorkerMonitor::with_sink(
        Arc::new(WorkerRegistry::new()),
        Arc::new(BareSink),
        5,
        false,
        true,
    );
    let worker = ready_worker("http://w:1", "m");
    assert!(monitor.loads_wanted(std::slice::from_ref(&worker)));
}

fn recording_with_a_worker() -> (
    Arc<WorkerRegistry>,
    Arc<WorkerMonitor>,
    Arc<RecordingLoadSink>,
    crate::registry::WorkerId,
) {
    let (registry, monitor, sink) =
        build_recording(PollMode::Suppressed, PolledRanks::default(), true, false);
    let id = registry.register(ready_worker("http://w:1", "m")).unwrap();
    monitor.start_event_loop();
    (registry, monitor, sink, id)
}

fn told_to_forget(sink: &RecordingLoadSink, url: &str) -> bool {
    sink.said
        .lock()
        .iter()
        .any(|said| matches!(said, Said::Forget(told, _) if told == url))
}

async fn settle() {
    tokio::task::yield_now().await;
    tokio::time::sleep(Duration::from_millis(50)).await;
}

async fn within_two_seconds(mut done: impl FnMut() -> bool) -> bool {
    for _ in 0..200 {
        if done() {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    done()
}

#[tokio::test]
async fn a_removal_forgets_the_workers_loads_at_the_sink() {
    let (registry, _monitor, sink, id) = recording_with_a_worker();
    settle().await;
    assert!(!told_to_forget(&sink, "http://w:1"));
    registry.remove(&id);
    assert!(within_two_seconds(|| told_to_forget(&sink, "http://w:1")).await);
}

#[tokio::test]
async fn a_replacement_forgets_the_old_workers_loads_at_the_sink() {
    let (registry, _monitor, sink, id) = recording_with_a_worker();
    settle().await;
    assert!(!told_to_forget(&sink, "http://w:1"));
    assert!(registry.replace(&id, ready_worker("http://w:1", "m")));
    assert!(within_two_seconds(|| told_to_forget(&sink, "http://w:1")).await);
}

#[tokio::test]
async fn a_status_that_leaves_ready_forgets_the_workers_loads_at_the_sink() {
    let (registry, _monitor, sink, id) = recording_with_a_worker();
    settle().await;
    assert!(!told_to_forget(&sink, "http://w:1"));
    registry.transition_status(&id, WorkerStatus::NotReady);
    assert!(within_two_seconds(|| told_to_forget(&sink, "http://w:1")).await);
}

fn overload_worker(url: &str) -> Arc<dyn Worker> {
    overload_member(url, None)
}

fn overload_member(url: &str, rank: Option<usize>) -> Arc<dyn Worker> {
    let mut builder = BasicWorkerBuilder::new(url)
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Http)
        .model(ModelCard::new("m"))
        .health_config(HealthCheckConfig {
            disable_health_check: true,
            ..Default::default()
        })
        .overload_defaults(OverloadThresholds {
            waiting_requests: Some(8),
            token_usage: Some(0.8),
        });
    if let Some(rank) = rank {
        builder = builder.dp_config(rank, 2);
    }
    let worker = builder.build();
    worker.set_status(WorkerStatus::Ready);
    Arc::new(worker)
}

#[tokio::test]
async fn a_status_that_leaves_ready_clears_the_overload_flag_at_the_monitors_own_sink() {
    let (registry, monitor) = build_monitor();
    let worker = overload_worker("http://w:1");
    let id = registry.register(Arc::clone(&worker)).unwrap();
    let record = pushed(1).with_requests(1, 8);
    // Pushed before the start: the first tick polls nobody, so no failed fetch clears the flag.
    monitor.apply_pushed_load(&worker, 0, &record, Instant::now());
    monitor.start_event_loop();
    settle().await;
    monitor.apply_pushed_load(&worker, 0, &record, Instant::now());
    assert!(worker.is_overloaded(), "eight waiting is the threshold");
    registry.transition_status(&id, WorkerStatus::NotReady);
    assert!(
        within_two_seconds(|| !worker.is_overloaded()).await,
        "no load feed, no verdict"
    );
}

#[test]
fn a_reset_is_said_to_the_sink_and_the_collector_clears_no_flag_itself() {
    let (registry, monitor, sink) =
        build_recording(PollMode::Suppressed, PolledRanks::default(), true, false);
    let worker = overload_worker("http://w:1");
    registry.register(Arc::clone(&worker)).unwrap();
    registry.set_worker_overloaded(&worker, true);

    monitor.stop_all_groups();

    assert_eq!(*sink.said.lock(), vec![Said::Reset]);
    assert!(worker.is_overloaded(), "the flag is the sink's to clear");
}

#[test]
#[tracing_test::traced_test]
fn the_monitors_own_sink_fails_the_vetoes_open_at_a_reset_and_says_so() {
    let (registry, monitor) = build_monitor();
    let worker = overload_worker("http://w:1");
    registry.register(Arc::clone(&worker)).unwrap();
    registry.set_worker_overloaded(&worker, true);

    monitor.stop_all_groups();

    assert!(!worker.is_overloaded());
    assert!(logs_contain(
        "smg_worker::load::monitor: Overload vetoes cleared with the load feed"
    ));
}

#[tokio::test]
async fn a_reset_keeps_the_receipts_at_the_monitors_own_sink() {
    let (registry, monitor) = build_monitor();
    let worker = ready_worker("http://w:1", "m");
    registry.register(Arc::clone(&worker)).unwrap();
    let now = Instant::now();
    monitor.apply_pushed_load(&worker, 0, &pushed(1), now);

    monitor.stop_all_groups();

    assert!(monitor.pushed_reports.lock().contains_key("http://w:1"));
    assert_eq!(
        monitor.poll_mode("http://w:1", now, Duration::from_secs(5)),
        PollMode::Suppressed
    );
}

#[tokio::test]
async fn a_dropped_collector_says_nothing_to_its_sink() {
    let (_registry, monitor, sink, _id) = recording_with_a_worker();
    settle().await;
    let said_before = sink.said.lock().clone();
    assert_eq!(
        said_before.first(),
        Some(&Said::Reset),
        "the start says the reset"
    );

    drop(monitor);
    settle().await;

    assert!(
        sink.monitor.get().and_then(Weak::upgrade).is_none(),
        "the collector is gone"
    );
    assert_eq!(*sink.said.lock(), said_before, "the drop says nothing");
}

#[tokio::test(start_paused = true)]
async fn dropping_a_monitor_stops_its_parked_pushed_flusher() {
    let (registry, monitor) = build_monitor();
    let worker = ready_worker("http://w:1", "m");
    registry.register(Arc::clone(&worker)).unwrap();
    monitor.apply_pushed_load(&worker, 0, &pushed(1), Instant::now());
    tokio::time::sleep(PUSHED_PUBLISH_WINDOW + PUSHED_PUBLISH_WINDOW).await;
    assert_eq!(monitor.pending_pushed_len(), 0, "the record was published");

    let flusher = monitor
        .pushed_flush_task
        .lock()
        .as_ref()
        .expect("the pushed record started its flusher")
        .abort_handle();
    assert!(!flusher.is_finished(), "the flusher is parked");

    drop(monitor);
    tokio::task::yield_now().await;

    assert!(flusher.is_finished(), "drop stopped the pushed flusher");
}

fn veto(registry: &WorkerRegistry, worker: &Arc<dyn Worker>) {
    registry.register(Arc::clone(worker)).unwrap();
    assert!(registry.set_worker_overloaded(worker, true));
}

#[test]
fn a_fetch_that_failed_whole_clears_the_veto_at_the_monitors_own_sink() {
    let (registry, monitor) = build_monitor();
    let worker = overload_worker("http://w:1");
    veto(&registry, &worker);

    monitor.reconcile_engine(&mut [(Arc::clone(&worker), None)], Instant::now());

    assert!(!worker.is_overloaded());
}

#[test]
fn an_answer_with_no_row_clears_the_veto_at_the_monitors_own_sink() {
    let (registry, monitor) = build_monitor();
    let worker = overload_worker("http://w:1");
    veto(&registry, &worker);
    let no_row = Some(WorkerLoadResponse::default());

    monitor.reconcile_engine(&mut [(Arc::clone(&worker), no_row)], Instant::now());

    assert!(!worker.is_overloaded());
}

#[test]
fn a_members_failed_fetch_beside_an_answer_clears_its_veto_at_the_monitors_own_sink() {
    let (registry, monitor) = build_monitor();
    let failed = overload_member("http://w:1", Some(0));
    let answered = overload_member("http://w:1", Some(1));
    veto(&registry, &failed);
    registry.register(Arc::clone(&answered)).unwrap();
    let mut engine = [
        (Arc::clone(&failed), None),
        (answered, Some(answer_of(1, 1))),
    ];

    monitor.reconcile_engine(&mut engine, Instant::now());

    assert!(!failed.is_overloaded());
}

fn a_pusher_no_event_reaches() -> (
    Arc<WorkerRegistry>,
    Arc<WorkerMonitor>,
    crate::registry::WorkerId,
) {
    let (registry, monitor) = build_monitor();
    let worker = ready_worker("http://w:1", "m");
    let id = registry.register(Arc::clone(&worker)).unwrap();
    for rank in [0, 1] {
        monitor.apply_pushed_load(&worker, rank, &pushed(1), Instant::now());
    }
    (registry, monitor, id)
}

fn on_file(monitor: &WorkerMonitor) -> (bool, bool) {
    (
        monitor.pushed_reports.lock().contains_key("http://w:1"),
        monitor.has_receipt("http://w:1", 1),
    )
}

#[tokio::test]
async fn a_reset_evicts_a_pusher_that_left_while_events_were_lost() {
    let (registry, monitor, id) = a_pusher_no_event_reaches();
    registry.remove(&id);
    assert_eq!(on_file(&monitor), (true, true), "no event evicted it");

    monitor.stop_all_groups();

    assert_eq!(on_file(&monitor), (false, false));
}

#[tokio::test]
async fn a_reset_evicts_a_pusher_that_left_ready_while_events_were_lost() {
    let (registry, monitor, id) = a_pusher_no_event_reaches();
    registry.transition_status(&id, WorkerStatus::NotReady);

    monitor.stop_all_groups();

    assert_eq!(on_file(&monitor), (false, false));
}

#[tokio::test]
async fn a_reset_evicts_a_pusher_that_was_replaced_while_events_were_lost() {
    let (registry, monitor, id) = a_pusher_no_event_reaches();
    assert!(registry.replace(&id, ready_worker("http://w:1", "m")));

    monitor.stop_all_groups();

    assert_eq!(on_file(&monitor), (false, false));
    assert_eq!(
        monitor.poll_mode("http://w:1", Instant::now(), Duration::from_secs(5)),
        PollMode::Poll
    );
}

#[tokio::test]
async fn a_worker_at_a_lost_pushers_address_starts_a_report_of_its_own() {
    let (registry, monitor, id) = a_pusher_no_event_reaches();
    registry.remove(&id);
    let next = ready_worker("http://w:1", "m");
    registry.register(Arc::clone(&next)).unwrap();

    monitor.stop_all_groups();
    monitor.apply_pushed_load(&next, 0, &pushed(3), Instant::now());

    assert_eq!(
        rows(&monitor.pushed_reports.lock()["http://w:1"].report),
        vec![(0, 3)],
        "the predecessor's rank 1 is gone"
    );
    assert!(!monitor.has_receipt("http://w:1", 1));
}

#[tokio::test]
async fn a_record_ahead_of_the_reset_starts_the_successors_own_report() {
    let (registry, monitor, id) = a_pusher_no_event_reaches();
    registry.remove(&id);
    let next = ready_worker("http://w:1", "m");
    registry.register(Arc::clone(&next)).unwrap();

    monitor.apply_pushed_load(&next, 0, &pushed(3), Instant::now());

    assert_eq!(on_file(&monitor), (true, false), "no receipt of rank 1");
    assert_eq!(published_rows(&monitor), vec![(0, 3)]);
    monitor.stop_all_groups();
    assert_eq!(
        rows(&monitor.pushed_reports.lock()["http://w:1"].report),
        vec![(0, 3)],
        "the reset keeps the report of the registry's worker"
    );
}

fn a_replaced_pusher_ahead_of_its_event() -> (Arc<WorkerMonitor>, Arc<dyn Worker>, Arc<dyn Worker>)
{
    let (registry, monitor, id) = a_pusher_no_event_reaches();
    let replaced = registry.get(&id).unwrap();
    let next = ready_worker("http://w:1", "m");
    assert!(registry.replace(&id, Arc::clone(&next)));
    (monitor, replaced, next)
}

#[tokio::test]
async fn a_successors_record_ahead_of_its_predecessors_event_starts_its_own_report() {
    let (monitor, _replaced, next) = a_replaced_pusher_ahead_of_its_event();

    monitor.apply_pushed_load(&next, 0, &pushed(9), Instant::now());

    assert_eq!(on_file(&monitor), (true, false), "no receipt of rank 1");
    assert_eq!(published_rows(&monitor), vec![(0, 9)]);
}

#[tokio::test]
async fn a_replaced_workers_record_behind_its_successors_report_is_dropped() {
    let (monitor, replaced, next) = a_replaced_pusher_ahead_of_its_event();
    monitor.apply_pushed_load(&next, 0, &pushed(9), Instant::now());

    monitor.apply_pushed_load(&replaced, 1, &pushed(4), Instant::now());

    assert_eq!(
        rows(&monitor.pushed_reports.lock()["http://w:1"].report),
        vec![(0, 9)]
    );
    assert!(!monitor.has_receipt("http://w:1", 1));
}

#[tokio::test]
async fn the_sink_forgets_a_replaced_pusher_ahead_of_its_successors_record() {
    let (registry, monitor, sink) =
        build_recording(PollMode::Suppressed, PolledRanks::default(), true, false);
    let first = ready_worker("http://w:1", "m");
    let id = registry.register(Arc::clone(&first)).unwrap();
    monitor.apply_pushed_load(&first, 1, &pushed(1), Instant::now());
    let next = ready_worker("http://w:1", "m");
    assert!(registry.replace(&id, Arc::clone(&next)));
    sink.said.lock().clear();

    monitor.apply_pushed_load(&next, 0, &pushed(9), Instant::now());

    let said = sink.said.lock();
    assert_eq!(said.len(), 2, "{said:?}");
    assert_eq!(said[0], Said::Forget("http://w:1".to_string(), true));
    assert!(
        Arc::ptr_eq(&sink.forgotten.lock()[0], &first),
        "the replaced pusher, not its successor"
    );
    assert!(
        matches!(
            said[1],
            Said::Record {
                rank: 0,
                rows: 1,
                ..
            }
        ),
        "{said:?}"
    );
    drop(said);

    monitor.evict_worker_loads(&first);

    assert_eq!(sink.said.lock().len(), 2, "nothing at the late eviction");
}

#[tokio::test]
async fn a_replaced_workers_late_eviction_leaves_its_successors_report() {
    let (monitor, replaced, next) = a_replaced_pusher_ahead_of_its_event();
    monitor.apply_pushed_load(&next, 0, &pushed(9), Instant::now());

    monitor.evict_worker_loads(&replaced);

    assert!(monitor.pushed_reports.lock().contains_key("http://w:1"));
    assert!(monitor.has_receipt("http://w:1", 0), "its receipt");
    assert_eq!(published_rows(&monitor), vec![(0, 9)]);
}

struct StoppedAtForget {
    classic: ClassicLoadSink<crate::test_support::Members>,
    entered: mpsc::Sender<()>,
    resume: Mutex<mpsc::Receiver<()>>,
}

impl LoadSink for StoppedAtForget {
    fn record(
        &self,
        worker: &Arc<dyn Worker>,
        rank: i32,
        report: &WorkerLoadResponse,
        received_at: Instant,
        sampled_at: Instant,
    ) {
        self.classic
            .record(worker, rank, report, received_at, sampled_at);
    }

    fn poll_mode(&self, worker: &Arc<dyn Worker>, now: Instant, interval: Duration) -> PollMode {
        self.classic.poll_mode(worker, now, interval)
    }

    fn report(&self, answer: &[PolledMember<'_>], polled_at: Instant) -> PolledRanks {
        self.classic.report(answer, polled_at)
    }

    fn report_empty(&self, answer: &[PolledMember<'_>], polled_at: Instant) -> Vec<i32> {
        self.classic.report_empty(answer, polled_at)
    }

    fn fetch_failed(&self, members: &[Arc<dyn Worker>], polled_at: Instant) {
        self.classic.fetch_failed(members, polled_at);
    }

    fn forget(&self, worker: &Arc<dyn Worker>) {
        self.entered.send(()).unwrap();
        self.resume
            .lock()
            .recv_timeout(Duration::from_secs(10))
            .unwrap();
        self.classic.forget(worker);
    }

    fn reset(&self) {
        self.classic.reset();
    }

    fn polls(&self, _worker: &dyn Worker) -> bool {
        false
    }
}

#[tokio::test]
async fn a_record_that_crosses_a_resets_eviction_keeps_its_receipt() {
    let (entered, in_forget) = mpsc::channel();
    let (resume, at_resume) = mpsc::channel();
    let (recorded, record_done) = mpsc::channel();
    let registry = Arc::new(WorkerRegistry::new());
    let sink = Arc::new(StoppedAtForget {
        classic: ClassicLoadSink::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            Arc::new(WorkerLoadManager::new()),
        ),
        entered,
        resume: Mutex::new(at_resume),
    });
    let monitor = Arc::new(WorkerMonitor::with_sink(
        Arc::clone(&registry),
        sink.clone(),
        5,
        false,
        false,
    ));
    let lost = ready_worker("http://w:1", "m");
    let id = registry.register(Arc::clone(&lost)).unwrap();
    monitor.apply_pushed_load(&lost, 1, &pushed(4), Instant::now());
    registry.remove(&id);
    let next = ready_worker("http://w:1", "m");
    registry.register(Arc::clone(&next)).unwrap();
    let now = Instant::now();
    let runtime = tokio::runtime::Handle::current();

    let waited = std::thread::scope(|scope| {
        scope.spawn(|| monitor.stop_all_groups());
        in_forget.recv_timeout(Duration::from_secs(5)).unwrap();
        scope.spawn(|| {
            let _context = runtime.enter();
            monitor.apply_pushed_load(&next, 0, &pushed(9), now);
            recorded.send(()).unwrap();
        });
        // A record that does not wait for the sink is done by now.
        let waited = record_done
            .recv_timeout(Duration::from_millis(100))
            .is_err();
        resume.send(()).unwrap();
        waited
    });

    assert!(waited, "the record waits for the sink to forget");
    assert_eq!(
        sink.poll_mode(&next, now, Duration::from_secs(5)),
        PollMode::Suppressed,
        "the next worker's receipt"
    );
}

#[tokio::test]
async fn a_removed_workers_late_record_behind_the_next_workers_report_is_dropped() {
    let (registry, monitor, gone) = a_pusher_its_event_evicted();
    let next = ready_worker("http://w:1", "m");
    registry.register(Arc::clone(&next)).unwrap();
    monitor.apply_pushed_load(&next, 0, &pushed(9), Instant::now());

    monitor.apply_pushed_load(&gone, 1, &pushed(4), Instant::now());

    assert_eq!(published_rows(&monitor), vec![(0, 9)], "its own rank");
    monitor.apply_pushed_load(&next, 0, &pushed(9), Instant::now());
    assert_eq!(published_rows(&monitor), vec![(0, 9)]);
}

fn a_pusher_its_event_evicted() -> (Arc<WorkerRegistry>, Arc<WorkerMonitor>, Arc<dyn Worker>) {
    let (registry, monitor, id) = a_pusher_no_event_reaches();
    monitor.flush_pushed();
    let gone = registry.remove(&id).unwrap();
    monitor.evict_worker_loads(&gone);
    monitor.flush_pending_evictions();
    (registry, monitor, gone)
}

fn held(worker: Arc<dyn Worker>) -> bool {
    let weak = Arc::downgrade(&worker);
    drop(worker);
    weak.upgrade().is_some()
}

fn published_rows(monitor: &Arc<WorkerMonitor>) -> Vec<(i32, i32)> {
    monitor.flush_pushed();
    rows(monitor.load_state.snapshot().get("http://w:1").unwrap())
}

#[tokio::test]
async fn a_record_behind_its_workers_eviction_starts_no_report() {
    let (registry, monitor, gone) = a_pusher_its_event_evicted();

    monitor.apply_pushed_load(&gone, 1, &pushed(4), Instant::now());

    assert_eq!(on_file(&monitor), (false, false));
    assert!(!held(gone), "nothing holds the worker");
    let next = ready_worker("http://w:1", "m");
    registry.register(Arc::clone(&next)).unwrap();
    monitor.apply_pushed_load(&next, 0, &pushed(9), Instant::now());
    assert_eq!(published_rows(&monitor), vec![(0, 9)]);
}

#[tokio::test]
async fn a_removed_workers_record_behind_the_next_registration_starts_no_report() {
    let (registry, monitor, gone) = a_pusher_its_event_evicted();
    let next = ready_worker("http://w:1", "m");
    registry.register(Arc::clone(&next)).unwrap();

    monitor.apply_pushed_load(&gone, 1, &pushed(4), Instant::now());

    assert_eq!(on_file(&monitor), (false, false));
    assert!(!held(gone), "nothing holds the removed worker");
    monitor.apply_pushed_load(&next, 0, &pushed(9), Instant::now());
    assert_eq!(published_rows(&monitor), vec![(0, 9)]);
}

#[tokio::test]
async fn a_dropped_record_still_marks_its_worker_as_one_whose_stream_pushes() {
    let (_registry, monitor, sink) =
        build_recording(PollMode::Poll, PolledRanks::default(), true, false);
    let worker = ready_worker("http://w:1", "m");

    monitor.apply_pushed_load(&worker, 0, &pushed(1), Instant::now());

    assert!(monitor.pushed_reports.lock().is_empty());
    assert!(sink.said.lock().is_empty(), "nothing reaches the sink");
    assert!(
        worker
            .runtime_state()
            .is_some_and(|runtime| runtime.pushes_load_records()),
        "its worker is marked as one whose stream pushes"
    );
}

#[tokio::test]
async fn a_record_of_a_worker_that_is_not_ready_is_filed_and_not_published() {
    let (registry, monitor, sink) =
        build_recording(PollMode::Poll, PolledRanks::default(), true, false);
    let worker = ready_worker("http://w:1", "m");
    let id = registry.register(Arc::clone(&worker)).unwrap();
    registry.transition_status(&id, WorkerStatus::NotReady);

    monitor.apply_pushed_load(&worker, 0, &pushed(1), Instant::now());

    assert!(
        matches!(sink.said.lock().as_slice(), [Said::Record { rank: 0, .. }]),
        "the record reaches the sink"
    );
    assert_eq!(
        rows(&monitor.pushed_reports.lock()["http://w:1"].report),
        vec![(0, 1)]
    );
    monitor.flush_pushed();
    assert!(
        monitor.load_state.snapshot().get("http://w:1").is_none(),
        "nothing is published"
    );

    registry.transition_status(&id, WorkerStatus::Ready);
    monitor.apply_pushed_load(&worker, 0, &pushed(1), Instant::now());

    assert_eq!(published_rows(&monitor), vec![(0, 1)]);
}

#[tokio::test]
async fn a_record_of_a_worker_that_is_not_ready_lifts_its_wedge_veto() {
    let (registry, monitor) = build_monitor();
    let worker = ready_worker("grpc://w1:9000", "llama-3");
    let id = registry.register(Arc::clone(&worker)).unwrap();
    let mut record = pushed(1);
    record.engine_silence = Some(Duration::from_millis(5_000));
    record.reports_every_step = true;
    monitor.apply_pushed_load(&worker, 0, &record, Instant::now());
    assert_eq!(worker.stall_reason(), Some(StallReason::Wedged));
    registry.transition_status(&id, WorkerStatus::NotReady);
    monitor.evict_worker_loads(&worker);

    record.engine_silence = None;
    monitor.apply_pushed_load(&worker, 0, &record, Instant::now());
    registry.transition_status(&id, WorkerStatus::Ready);

    assert!(worker.stall_reason().is_none(), "the engine produces again");
}

fn a_pusher_back_ahead_of_its_queued_eviction() -> Arc<WorkerMonitor> {
    let (registry, monitor) = build_monitor();
    let worker = ready_worker("http://w:1", "m");
    let id = registry.register(Arc::clone(&worker)).unwrap();
    monitor.apply_pushed_load(&worker, 0, &pushed(7), Instant::now());
    monitor.flush_pushed();
    registry.transition_status(&id, WorkerStatus::NotReady);
    monitor.evict_worker_loads(&worker);
    registry.transition_status(&id, WorkerStatus::Ready);
    monitor.apply_pushed_load(&worker, 0, &pushed(9), Instant::now());
    monitor.flush_pushed();
    monitor
}

fn running_series(rendered: &str) -> &str {
    running_series_of(rendered, 0)
}

fn running_series_of(rendered: &str, rank: i32) -> &str {
    let rank = format!("dp_rank=\"{rank}\"");
    rendered
        .lines()
        .find(|l| {
            l.starts_with("smg_engine_running_requests{")
                && l.contains("http://w:1")
                && l.contains(&rank)
        })
        .unwrap_or_else(|| panic!("no running series with {rank}:\n{rendered}"))
}

#[tokio::test]
async fn a_queued_eviction_leaves_the_row_its_worker_published_since() {
    let rendered = render_with_recorder(|| {
        let monitor = a_pusher_back_ahead_of_its_queued_eviction();

        monitor.flush_pending_evictions();

        assert_eq!(published_rows(&monitor), vec![(0, 9)]);
    });
    assert!(running_series(&rendered).ends_with(" 9"), "{rendered}");
}

#[tokio::test]
async fn a_reset_clears_series_and_keeps_receipt_of_a_returned_worker() {
    let rendered = render_with_recorder(|| {
        let monitor = a_pusher_back_ahead_of_its_queued_eviction();

        monitor.stop_all_groups();

        assert!(monitor.has_receipt("http://w:1", 0));
    });
    assert!(running_series(&rendered).ends_with(" -1"), "{rendered}");
}

#[tokio::test]
async fn a_record_of_a_worker_that_is_not_ready_leaves_the_sentinel_on_its_series() {
    let rendered = render_with_recorder(|| {
        let (registry, monitor) = build_monitor();
        let worker = ready_worker("http://w:1", "m");
        let id = registry.register(Arc::clone(&worker)).unwrap();
        monitor.apply_pushed_load(&worker, 0, &pushed(7), Instant::now());
        monitor.flush_pushed();
        registry.transition_status(&id, WorkerStatus::NotReady);
        monitor.evict_worker_loads(&worker);
        monitor.flush_pending_evictions();

        monitor.apply_pushed_load(&worker, 0, &pushed(9), Instant::now());
        monitor.flush_pushed();
    });
    assert!(running_series(&rendered).ends_with(" -1"), "{rendered}");
}

#[tokio::test]
async fn a_refused_publish_leaves_the_old_row_to_the_eviction() {
    let rendered = render_with_recorder(|| {
        let (registry, monitor) = build_monitor();
        let worker = ready_worker("http://w:1", "m");
        let id = registry.register(Arc::clone(&worker)).unwrap();
        monitor.apply_pushed_load(&worker, 0, &pushed(7), Instant::now());
        monitor.flush_pushed();
        registry.transition_status(&id, WorkerStatus::NotReady);
        monitor.evict_worker_loads(&worker);
        monitor.apply_pushed_load(&worker, 0, &pushed(9), Instant::now());

        assert_eq!(published_rows(&monitor), vec![(0, 7)], "the old row");
        monitor.flush_pending_evictions();

        assert!(monitor.load_state.snapshot().get("http://w:1").is_none());
    });
    assert!(running_series(&rendered).ends_with(" -1"), "{rendered}");
}

#[tokio::test]
async fn a_batch_ahead_of_a_returned_workers_publish_writes_no_sentinel() {
    let rendered = render_with_recorder(|| {
        let (registry, monitor) = build_monitor();
        let worker = ready_worker("http://w:1", "m");
        let id = registry.register(Arc::clone(&worker)).unwrap();
        monitor.apply_pushed_load(&worker, 0, &pushed(7), Instant::now());
        monitor.flush_pushed();
        registry.transition_status(&id, WorkerStatus::NotReady);
        monitor.evict_worker_loads(&worker);
        registry.transition_status(&id, WorkerStatus::Ready);
        monitor.apply_pushed_load(&worker, 0, &pushed(9), Instant::now());

        monitor.flush_pending_evictions();

        assert_eq!(published_rows(&monitor), vec![(0, 9)]);
    });
    assert!(running_series(&rendered).ends_with(" 9"), "{rendered}");
}

#[tokio::test]
async fn a_leave_handled_behind_the_workers_return_forgets_nothing() {
    let (registry, _monitor, sink, id) = recording_with_a_worker();
    settle().await;
    registry.transition_status(&id, WorkerStatus::NotReady);
    registry.transition_status(&id, WorkerStatus::Ready);

    settle().await;

    assert!(!told_to_forget(&sink, "http://w:1"));
}

#[tokio::test]
async fn a_second_leave_ahead_of_any_report_still_writes_the_sentinel() {
    let rendered = render_with_recorder(|| {
        let (registry, monitor) = build_monitor();
        let worker = ready_worker("http://w:1", "m");
        let id = registry.register(Arc::clone(&worker)).unwrap();
        monitor.apply_pushed_load(&worker, 0, &pushed(7), Instant::now());
        monitor.flush_pushed();
        registry.transition_status(&id, WorkerStatus::NotReady);
        monitor.evict_worker_loads(&worker);
        registry.transition_status(&id, WorkerStatus::Ready);
        monitor.flush_pending_evictions();
        assert_eq!(published_rows(&monitor), vec![(0, 7)], "not evicted");

        registry.transition_status(&id, WorkerStatus::NotReady);
        monitor.evict_worker_loads(&worker);
        monitor.flush_pending_evictions();

        assert!(monitor.load_state.snapshot().get("http://w:1").is_none());
    });
    assert!(running_series(&rendered).ends_with(" -1"), "{rendered}");
}

#[tokio::test]
async fn a_held_reports_series_is_written_with_its_row() {
    let rendered = render_with_recorder(|| {
        let (registry, monitor) = build_monitor();
        let worker = ready_worker("http://w:1", "m");
        let id = registry.register(Arc::clone(&worker)).unwrap();
        monitor.apply_pushed_load(&worker, 0, &pushed(7), Instant::now());
        monitor.flush_pushed();
        registry.transition_status(&id, WorkerStatus::NotReady);
        monitor.evict_worker_loads(&worker);
        monitor.flush_pending_evictions();
        for rank in [0, 1] {
            monitor.apply_pushed_load(&worker, rank, &pushed(4), Instant::now());
        }
        monitor.flush_pushed();
        registry.transition_status(&id, WorkerStatus::Ready);
        monitor.apply_pushed_load(&worker, 0, &pushed(9), Instant::now());

        assert_eq!(published_rows(&monitor), vec![(0, 9), (1, 4)]);
    });
    assert!(running_series(&rendered).ends_with(" 9"), "{rendered}");
    assert!(
        running_series_of(&rendered, 1).ends_with(" 4"),
        "{rendered}"
    );
}

#[tokio::test]
async fn a_held_series_is_written_for_a_worker_back_ahead_of_the_batch() {
    let rendered = render_with_recorder(|| {
        let (registry, monitor) = build_monitor();
        let worker = ready_worker("http://w:1", "m");
        let id = registry.register(Arc::clone(&worker)).unwrap();
        monitor.apply_pushed_load(&worker, 0, &pushed(7), Instant::now());
        monitor.flush_pushed();
        registry.transition_status(&id, WorkerStatus::NotReady);
        monitor.evict_worker_loads(&worker);
        monitor.apply_pushed_load(&worker, 0, &pushed(9), Instant::now());
        registry.transition_status(&id, WorkerStatus::Ready);
        monitor.flush_pending_evictions();

        assert_eq!(published_rows(&monitor), vec![(0, 9)]);
    });
    assert!(running_series(&rendered).ends_with(" 9"), "{rendered}");
}

#[tokio::test]
async fn an_eviction_ahead_of_the_first_publish_leaves_no_stale_series() {
    let rendered = render_with_recorder(|| {
        let (registry, monitor) = build_monitor();
        let worker = ready_worker("http://w:1", "m");
        let id = registry.register(Arc::clone(&worker)).unwrap();
        monitor.apply_pushed_load(&worker, 0, &pushed(7), Instant::now());
        registry.transition_status(&id, WorkerStatus::NotReady);

        monitor.evict_worker_loads(&worker);
        monitor.flush_pending_evictions();
    });
    assert!(
        !rendered.contains("smg_engine_running_requests{"),
        "{rendered}"
    );
}

#[tokio::test]
async fn a_replaced_workers_eviction_ahead_of_its_first_publish_leaves_no_stale_series() {
    let rendered = render_with_recorder(|| {
        let (registry, monitor) = build_monitor();
        let first = ready_worker("http://w:1", "m");
        let id = registry.register(Arc::clone(&first)).unwrap();
        monitor.apply_pushed_load(&first, 0, &pushed(7), Instant::now());
        assert!(registry.replace(&id, ready_worker("http://w:1", "m")));

        monitor.evict_worker_loads(&first);
        monitor.flush_pending_evictions();
    });
    assert!(
        !rendered.contains("smg_engine_running_requests{"),
        "{rendered}"
    );
}

#[tokio::test]
async fn a_replaced_workers_sentinel_leaves_its_successors_series() {
    let rendered = render_with_recorder(|| {
        let (registry, monitor) = build_monitor();
        let first = ready_worker("http://w:1", "m");
        let id = registry.register(Arc::clone(&first)).unwrap();
        monitor.apply_pushed_load(&first, 0, &pushed(7), Instant::now());
        monitor.flush_pushed();
        let next = ready_worker("http://w:1", "m");
        assert!(registry.replace(&id, Arc::clone(&next)));
        monitor.apply_pushed_load(&next, 0, &pushed(9), Instant::now());
        monitor.flush_pushed();

        monitor.evict_worker_loads(&first);
        monitor.flush_pending_evictions();

        assert_eq!(published_rows(&monitor), vec![(0, 9)]);
    });
    assert!(running_series(&rendered).ends_with(" 9"), "{rendered}");
}

#[tokio::test]
async fn a_successor_registered_in_another_role_keeps_no_sentinel_from_its_predecessors_load_series(
) {
    let of_type = |worker_type: WorkerType| -> Arc<dyn Worker> {
        let worker = BasicWorkerBuilder::new("http://w:1")
            .worker_type(worker_type)
            .connection_mode(ConnectionMode::Http)
            .model(ModelCard::new("m"))
            .build();
        worker.set_status(WorkerStatus::Ready);
        Arc::new(worker)
    };
    let rendered = render_with_recorder(|| {
        let (registry, monitor) = build_monitor();
        let first = of_type(WorkerType::Prefill);
        let id = registry.register(Arc::clone(&first)).unwrap();
        monitor.apply_pushed_load(&first, 0, &pushed(7), Instant::now());
        monitor.flush_pushed();
        let next = of_type(WorkerType::Decode);
        assert!(registry.replace(&id, Arc::clone(&next)));
        monitor.apply_pushed_load(&next, 0, &pushed(9), Instant::now());
        monitor.flush_pushed();

        monitor.evict_worker_loads(&first);
        monitor.flush_pending_evictions();
    });
    let running_under = |role: &str| {
        let role = format!("role=\"{role}\"");
        rendered
            .lines()
            .find(|l| l.starts_with("smg_engine_running_requests{") && l.contains(&role))
            .unwrap_or_else(|| panic!("no running series with {role}:\n{rendered}"))
    };
    assert!(running_under("prefill").ends_with(" -1"), "{rendered}");
    assert!(running_under("decode").ends_with(" 9"), "{rendered}");
}

#[tokio::test]
async fn the_evictions_sentinel_covers_every_rank_of_the_report() {
    let rendered = render_with_recorder(|| {
        let (registry, monitor) = build_monitor();
        let worker = ready_worker("http://w:1", "m");
        let id = registry.register(Arc::clone(&worker)).unwrap();
        for rank in [0, 1] {
            monitor.apply_pushed_load(&worker, rank, &pushed(7), Instant::now());
        }
        monitor.flush_pushed();
        registry.transition_status(&id, WorkerStatus::NotReady);

        monitor.evict_worker_loads(&worker);
        monitor.flush_pending_evictions();
    });
    assert!(
        running_series_of(&rendered, 1).ends_with(" -1"),
        "{rendered}"
    );
}

#[tokio::test]
async fn an_eviction_behind_the_workers_return_writes_no_sentinel() {
    let rendered = render_with_recorder(|| {
        let (registry, monitor) = build_monitor();
        let worker = ready_worker("http://w:1", "m");
        registry.register(Arc::clone(&worker)).unwrap();
        monitor.apply_pushed_load(&worker, 0, &pushed(7), Instant::now());
        monitor.flush_pushed();

        monitor.evict_worker_loads(&worker);
        monitor.flush_pending_evictions();
    });
    assert!(running_series(&rendered).ends_with(" 7"), "{rendered}");
}

#[tokio::test]
async fn a_held_successor_does_not_keep_its_predecessors_sentinel_away() {
    let rendered = render_with_recorder(|| {
        let (registry, monitor) = build_monitor();
        let first = ready_worker("http://w:1", "m");
        let id = registry.register(Arc::clone(&first)).unwrap();
        monitor.apply_pushed_load(&first, 0, &pushed(7), Instant::now());
        monitor.flush_pushed();
        registry.transition_status(&id, WorkerStatus::NotReady);
        let next = ready_worker("http://w:1", "m");
        assert!(registry.replace(&id, Arc::clone(&next)));
        assert!(next.status() != WorkerStatus::Ready, "inherited");
        monitor.apply_pushed_load(&next, 0, &pushed(9), Instant::now());

        monitor.evict_worker_loads(&first);
        monitor.flush_pending_evictions();
    });
    assert!(running_series(&rendered).ends_with(" -1"), "{rendered}");
}

fn a_flushed_replaced_pusher() -> (Arc<WorkerMonitor>, Arc<dyn Worker>, Arc<dyn Worker>) {
    let (registry, monitor, id) = a_pusher_no_event_reaches();
    monitor.flush_pushed();
    let replaced = registry.get(&id).unwrap();
    let next = ready_worker("http://w:1", "m");
    assert!(registry.replace(&id, Arc::clone(&next)));
    (monitor, replaced, next)
}

#[tokio::test]
async fn a_successors_first_record_clears_the_ranks_its_predecessor_reported() {
    let rendered = render_with_recorder(|| {
        let (monitor, _replaced, next) = a_flushed_replaced_pusher();

        monitor.apply_pushed_load(&next, 0, &pushed(9), Instant::now());
        monitor.flush_pushed();
    });
    assert!(running_series(&rendered).ends_with(" 9"), "{rendered}");
    assert!(
        running_series_of(&rendered, 1).ends_with(" -1"),
        "{rendered}"
    );
}

#[tokio::test]
async fn the_batchs_sentinel_covers_every_rank_of_the_row() {
    let rendered = render_with_recorder(|| {
        let (registry, monitor) = build_monitor();
        let worker = ready_worker("http://w:1", "m");
        let id = registry.register(Arc::clone(&worker)).unwrap();
        let mut answer = answer_of(0, 7);
        answer.loads.push(SchedulerLoadSnapshot {
            dp_rank: 1,
            num_running_reqs: 8,
            ..Default::default()
        });
        polled(&monitor, &worker, answer);
        registry.transition_status(&id, WorkerStatus::NotReady);

        monitor.evict_worker_loads(&worker);
        monitor.flush_pending_evictions();
    });
    assert!(running_series(&rendered).ends_with(" -1"), "{rendered}");
    assert!(
        running_series_of(&rendered, 1).ends_with(" -1"),
        "{rendered}"
    );
}

fn polled(monitor: &WorkerMonitor, worker: &Arc<dyn Worker>, answer: WorkerLoadResponse) {
    let engine = vec![(Arc::clone(worker), Some(answer))];
    let run = monitor.polls.lock().run;
    let members = std::slice::from_ref(worker);
    assert!(monitor.publish_polled(
        run,
        worker.model_id(),
        members,
        vec![PollAnswer::new(Instant::now(), 0, None, engine)]
    ));
}

#[tokio::test]
async fn a_row_that_went_under_its_successors_ends_with_its_far_ranks() {
    let rendered = render_with_recorder(|| {
        let (registry, monitor) = build_monitor();
        let first = ready_worker("http://w:1", "m");
        let id = registry.register(Arc::clone(&first)).unwrap();
        let mut answer = answer_of(0, 7);
        answer.loads.push(SchedulerLoadSnapshot {
            dp_rank: 5,
            num_running_reqs: 8,
            ..Default::default()
        });
        polled(&monitor, &first, answer);
        let next = ready_worker("http://w:1", "m");
        assert!(registry.replace(&id, Arc::clone(&next)));
        polled(&monitor, &next, answer_of(0, 9));

        monitor.evict_worker_loads(&first);
        monitor.flush_pending_evictions();

        assert_eq!(published_rows(&monitor), vec![(0, 9)], "its row");
    });
    assert!(running_series(&rendered).ends_with(" 9"), "{rendered}");
    assert!(
        running_series_of(&rendered, 5).ends_with(" -1"),
        "{rendered}"
    );
}

#[tokio::test]
async fn a_late_empty_answer_leaves_the_row_and_its_series_to_eviction() {
    let rendered = render_with_recorder(|| {
        let (registry, monitor) = build_monitor();
        let worker = ready_worker("http://w:1", "m");
        let id = registry.register(Arc::clone(&worker)).unwrap();
        polled(&monitor, &worker, answer_of(0, 7));
        registry.transition_status(&id, WorkerStatus::NotReady);
        monitor.evict_worker_loads(&worker);
        polled(&monitor, &worker, WorkerLoadResponse::default());
        assert!(monitor.load_snapshot().contains("http://w:1"));

        monitor.flush_pending_evictions();

        assert!(monitor.load_state.snapshot().get("http://w:1").is_none());
    });
    assert!(running_series(&rendered).ends_with(" -1"), "{rendered}");
}

#[tokio::test]
async fn a_row_a_pushed_successor_takes_ends_with_its_far_ranks() {
    let rendered = render_with_recorder(|| {
        let (registry, monitor) = build_monitor();
        let first = ready_worker("http://w:1", "m");
        let id = registry.register(Arc::clone(&first)).unwrap();
        let mut answer = answer_of(0, 7);
        answer.loads.push(SchedulerLoadSnapshot {
            dp_rank: 5,
            num_running_reqs: 8,
            ..Default::default()
        });
        polled(&monitor, &first, answer);
        let next = ready_worker("http://w:1", "m");
        assert!(registry.replace(&id, Arc::clone(&next)));
        monitor.apply_pushed_load(&next, 0, &pushed(9), Instant::now());
        monitor.flush_pushed();

        monitor.evict_worker_loads(&first);
        monitor.flush_pending_evictions();

        assert_eq!(published_rows(&monitor), vec![(0, 9)], "its row");
    });
    assert!(running_series(&rendered).ends_with(" 9"), "{rendered}");
    assert!(
        running_series_of(&rendered, 5).ends_with(" -1"),
        "{rendered}"
    );
}

#[tokio::test]
async fn an_eviction_leaves_the_series_a_polled_successor_wrote() {
    let rendered = render_with_recorder(|| {
        let (registry, monitor) = build_monitor();
        let first = ready_worker("http://w:1", "m");
        let id = registry.register(Arc::clone(&first)).unwrap();
        monitor.apply_pushed_load(&first, 0, &pushed(7), Instant::now());
        monitor.flush_pushed();
        let next = ready_worker("http://w:1", "m");
        assert!(registry.replace(&id, Arc::clone(&next)));
        polled(&monitor, &next, answer_of(0, 9));

        monitor.evict_worker_loads(&first);
        monitor.flush_pending_evictions();

        assert_eq!(published_rows(&monitor), vec![(0, 9)], "its row");
    });
    assert!(running_series(&rendered).ends_with(" 9"), "{rendered}");
}

#[tokio::test]
async fn a_polled_successors_first_record_leaves_the_series_its_poll_wrote() {
    let rendered = render_with_recorder(|| {
        let (monitor, _replaced, next) = a_flushed_replaced_pusher();
        let mut answer = answer_of(0, 9);
        answer.loads.push(SchedulerLoadSnapshot {
            dp_rank: 1,
            num_running_reqs: 8,
            ..Default::default()
        });
        polled(&monitor, &next, answer);

        monitor.apply_pushed_load(&next, 0, &pushed(5), Instant::now());
    });
    assert!(running_series(&rendered).ends_with(" 9"), "{rendered}");
    assert!(
        running_series_of(&rendered, 1).ends_with(" 8"),
        "{rendered}"
    );
}

#[tokio::test]
async fn a_held_successor_does_not_keep_a_polled_predecessors_sentinel_away() {
    let rendered = render_with_recorder(|| {
        let (registry, monitor) = build_monitor();
        let first = ready_worker("http://w:1", "m");
        let id = registry.register(Arc::clone(&first)).unwrap();
        polled(&monitor, &first, answer_of(0, 7));
        registry.transition_status(&id, WorkerStatus::NotReady);
        let next = ready_worker("http://w:1", "m");
        assert!(registry.replace(&id, Arc::clone(&next)));
        monitor.apply_pushed_load(&next, 0, &pushed(9), Instant::now());

        monitor.evict_worker_loads(&first);
        monitor.flush_pending_evictions();
    });
    assert!(running_series(&rendered).ends_with(" -1"), "{rendered}");
}

#[tokio::test]
async fn an_eviction_clears_the_ranks_a_polled_successor_does_not_hold() {
    let rendered = render_with_recorder(|| {
        let (monitor, replaced, next) = a_flushed_replaced_pusher();
        polled(&monitor, &next, answer_of(0, 9));

        monitor.evict_worker_loads(&replaced);
        monitor.flush_pending_evictions();
    });
    assert!(running_series(&rendered).ends_with(" 9"), "{rendered}");
    assert!(
        running_series_of(&rendered, 1).ends_with(" -1"),
        "{rendered}"
    );
}

#[tokio::test]
async fn a_first_record_clears_the_ranks_its_workers_row_does_not_hold() {
    let rendered = render_with_recorder(|| {
        let (monitor, _replaced, next) = a_flushed_replaced_pusher();
        polled(&monitor, &next, answer_of(0, 9));

        monitor.apply_pushed_load(&next, 0, &pushed(5), Instant::now());
        monitor.flush_pushed();
    });
    assert!(running_series(&rendered).ends_with(" 5"), "{rendered}");
    assert!(
        running_series_of(&rendered, 1).ends_with(" -1"),
        "{rendered}"
    );
}

fn a_pair_answer(running: i32, queued: i32) -> WorkerLoadResponse {
    let mut answer = answer_of(0, running);
    answer.loads[0].disagg_mode = Some("prefill".to_string());
    answer.loads[0].prefill_queue_reqs = Some(queued);
    answer
}

fn prefill_queue_series(rendered: &str) -> &str {
    rendered
        .lines()
        .find(|l| {
            l.starts_with("smg_engine_pd_prefill_queue_reqs{")
                && l.contains("http://w:1")
                && l.contains("role=\"prefill\"")
        })
        .unwrap_or_else(|| panic!("no prefill-queue series:\n{rendered}"))
}

fn running_series_under<'a>(rendered: &'a str, model: &str) -> &'a str {
    let model = format!("model=\"{model}\"");
    rendered
        .lines()
        .find(|l| {
            l.starts_with("smg_engine_running_requests{")
                && l.contains("http://w:1")
                && l.contains(&model)
                && l.contains("dp_rank=\"0\"")
        })
        .unwrap_or_else(|| panic!("no running series with {model}:\n{rendered}"))
}

#[tokio::test]
async fn an_eviction_clears_the_series_of_a_model_its_successor_does_not_serve() {
    let rendered = render_with_recorder(|| {
        let (registry, monitor) = build_monitor();
        let first = ready_worker("http://w:1", "a");
        let id = registry.register(Arc::clone(&first)).unwrap();
        monitor.apply_pushed_load(&first, 0, &pushed(7), Instant::now());
        monitor.flush_pushed();
        let next = ready_worker("http://w:1", "b");
        assert!(registry.replace(&id, Arc::clone(&next)));
        polled(&monitor, &next, a_pair_answer(9, 4));

        monitor.evict_worker_loads(&first);
        monitor.flush_pending_evictions();
    });
    assert!(
        running_series_under(&rendered, "a").ends_with(" -1"),
        "{rendered}"
    );
    assert!(
        running_series_under(&rendered, "b").ends_with(" 9"),
        "{rendered}"
    );
    assert!(
        prefill_queue_series(&rendered).ends_with(" 4"),
        "{rendered}"
    );
}

#[tokio::test]
async fn an_eviction_leaves_the_series_its_successor_shares_past_the_label_cap() {
    use crate::metrics::labels_full;

    let rendered = render_with_recorder(|| {
        let _full = labels_full::hold_on_this_thread();
        let (registry, monitor) = build_monitor();
        let first = ready_worker("http://w:1", "a-model-past-the-cap");
        let id = registry.register(Arc::clone(&first)).unwrap();
        monitor.apply_pushed_load(&first, 0, &pushed(7), Instant::now());
        monitor.flush_pushed();
        let next = ready_worker("http://w:1", "another-model-past-the-cap");
        assert!(registry.replace(&id, Arc::clone(&next)));
        polled(&monitor, &next, answer_of(0, 9));

        monitor.evict_worker_loads(&first);
        monitor.flush_pending_evictions();
    });
    assert!(
        running_series_under(&rendered, "other").ends_with(" 9"),
        "{rendered}"
    );
}

#[tokio::test]
async fn an_eviction_clears_the_pair_series_with_the_load_series() {
    let rendered = render_with_recorder(|| {
        let (registry, monitor) = build_monitor();
        let worker = ready_worker("http://w:1", "m");
        let id = registry.register(Arc::clone(&worker)).unwrap();
        polled(&monitor, &worker, a_pair_answer(9, 4));
        registry.transition_status(&id, WorkerStatus::NotReady);

        monitor.evict_worker_loads(&worker);
        monitor.flush_pending_evictions();
    });
    assert!(running_series(&rendered).ends_with(" -1"), "{rendered}");
    assert!(
        prefill_queue_series(&rendered).ends_with(" -1"),
        "{rendered}"
    );
}

fn a_decode_answer(running: i32, queued: i32) -> WorkerLoadResponse {
    let mut answer = answer_of(0, running);
    answer.loads[0].disagg_mode = Some("decode".to_string());
    answer.loads[0].decode_queue_reqs = Some(queued);
    answer
}

fn series_with<'a>(rendered: &'a str, name: &str, label: &str) -> &'a str {
    rendered
        .lines()
        .find(|l| {
            l.strip_prefix(name)
                .is_some_and(|rest| rest.starts_with('{'))
                && l.contains("http://w:1")
                && l.contains(label)
                && l.contains("dp_rank=\"0\"")
        })
        .unwrap_or_else(|| panic!("no {name} series with {label}:\n{rendered}"))
}

fn decode_queue_series(rendered: &str) -> &str {
    series_with(
        rendered,
        "smg_engine_pd_decode_queue_reqs",
        "role=\"decode\"",
    )
}

#[tokio::test]
async fn an_eviction_clears_the_pair_series_of_a_role_its_successor_does_not_report() {
    let rendered = render_with_recorder(|| {
        let (registry, monitor) = build_monitor();
        let first = ready_worker("http://w:1", "m");
        let id = registry.register(Arc::clone(&first)).unwrap();
        polled(&monitor, &first, a_decode_answer(7, 5));
        let next = ready_worker("http://w:1", "m");
        assert!(registry.replace(&id, Arc::clone(&next)));
        polled(&monitor, &next, a_pair_answer(9, 4));

        monitor.evict_worker_loads(&first);
        monitor.flush_pending_evictions();
    });
    assert!(
        decode_queue_series(&rendered).ends_with(" -1"),
        "{rendered}"
    );
    assert!(
        prefill_queue_series(&rendered).ends_with(" 4"),
        "{rendered}"
    );
    assert!(running_series(&rendered).ends_with(" 9"), "{rendered}");
}

#[tokio::test]
async fn a_pushers_eviction_clears_the_role_its_polled_successor_does_not_report() {
    let rendered = render_with_recorder(|| {
        let (registry, monitor) = build_monitor();
        let first = ready_worker("http://w:1", "m");
        let id = registry.register(Arc::clone(&first)).unwrap();
        let record = pushed(7).disaggregation(3.5, 0.5, 0, 5, "decode");
        monitor.apply_pushed_load(&first, 0, &record, Instant::now());
        monitor.flush_pushed();
        let next = ready_worker("http://w:1", "m");
        assert!(registry.replace(&id, Arc::clone(&next)));
        polled(&monitor, &next, a_pair_answer(9, 4));

        monitor.evict_worker_loads(&first);
        monitor.flush_pending_evictions();
    });
    assert!(
        decode_queue_series(&rendered).ends_with(" -1"),
        "{rendered}"
    );
    assert!(
        prefill_queue_series(&rendered).ends_with(" 4"),
        "{rendered}"
    );
    assert!(running_series(&rendered).ends_with(" 9"), "{rendered}");
}

#[tokio::test]
async fn an_eviction_clears_the_pair_series_a_successor_without_a_pair_section_leaves() {
    let rendered = render_with_recorder(|| {
        let (registry, monitor) = build_monitor();
        let first = ready_worker("http://w:1", "a");
        let id = registry.register(Arc::clone(&first)).unwrap();
        polled(&monitor, &first, a_pair_answer(7, 4));
        let next = ready_worker("http://w:1", "b");
        assert!(registry.replace(&id, Arc::clone(&next)));
        polled(&monitor, &next, answer_of(0, 9));

        monitor.evict_worker_loads(&first);
        monitor.flush_pending_evictions();
    });
    assert!(
        prefill_queue_series(&rendered).ends_with(" -1"),
        "{rendered}"
    );
    assert!(
        running_series_under(&rendered, "a").ends_with(" -1"),
        "{rendered}"
    );
    assert!(
        running_series_under(&rendered, "b").ends_with(" 9"),
        "{rendered}"
    );
}

#[tokio::test]
async fn an_eviction_clears_the_series_of_a_figure_its_successor_does_not_report() {
    let rendered = render_with_recorder(|| {
        let (registry, monitor) = build_monitor();
        let first = ready_worker("http://w:1", "m");
        let id = registry.register(Arc::clone(&first)).unwrap();
        let mut answer = a_pair_answer(7, 4);
        answer.loads[0].kv_transfer_latency_ms = Some(3.0);
        answer.loads[0].max_total_num_tokens = 1000;
        polled(&monitor, &first, answer);
        let next = ready_worker("http://w:1", "m");
        assert!(registry.replace(&id, Arc::clone(&next)));
        polled(&monitor, &next, a_pair_answer(9, 6));

        monitor.evict_worker_loads(&first);
        monitor.flush_pending_evictions();
    });
    let latency = series_with(
        &rendered,
        "smg_engine_pd_kv_transfer_latency_ms",
        "role=\"prefill\"",
    );
    assert!(latency.ends_with(" -1"), "{rendered}");
    let capacity = series_with(&rendered, "smg_engine_kv_capacity_tokens", "model=\"m\"");
    assert!(capacity.ends_with(" -1"), "{rendered}");
    assert!(
        prefill_queue_series(&rendered).ends_with(" 6"),
        "{rendered}"
    );
    assert!(running_series(&rendered).ends_with(" 9"), "{rendered}");
}

#[tokio::test]
async fn a_pushing_successor_of_another_role_keeps_no_sentinel_from_its_predecessors() {
    let rendered = render_with_recorder(|| {
        let (registry, monitor) = build_monitor();
        let first = ready_worker("http://w:1", "m");
        let id = registry.register(Arc::clone(&first)).unwrap();
        polled(&monitor, &first, a_decode_answer(7, 5));
        let next = ready_worker("http://w:1", "m");
        assert!(registry.replace(&id, Arc::clone(&next)));
        let record = pushed(9).disaggregation(3.5, 0.5, 4, 0, "prefill");
        monitor.apply_pushed_load(&next, 0, &record, Instant::now());
        monitor.flush_pushed();

        monitor.evict_worker_loads(&first);
        monitor.flush_pending_evictions();
    });
    assert!(
        decode_queue_series(&rendered).ends_with(" -1"),
        "{rendered}"
    );
    assert!(
        prefill_queue_series(&rendered).ends_with(" 4"),
        "{rendered}"
    );
    assert!(running_series(&rendered).ends_with(" 9"), "{rendered}");
}

#[tokio::test]
async fn an_eviction_leaves_every_series_of_a_rank_its_successors_row_names_twice() {
    let rendered = render_with_recorder(|| {
        let (registry, monitor) = build_monitor();
        let first = ready_worker("http://w:1", "m");
        let id = registry.register(Arc::clone(&first)).unwrap();
        polled(&monitor, &first, answer_of(0, 7));
        let next = ready_worker("http://w:1", "m");
        assert!(registry.replace(&id, Arc::clone(&next)));
        let mut answer = a_pair_answer(9, 4);
        answer.loads.extend(a_decode_answer(8, 5).loads);
        answer.loads[1].max_total_num_tokens = 1000;
        polled(&monitor, &next, answer);

        monitor.evict_worker_loads(&first);
        monitor.flush_pending_evictions();
    });
    assert!(
        prefill_queue_series(&rendered).ends_with(" 4"),
        "{rendered}"
    );
    assert!(decode_queue_series(&rendered).ends_with(" 5"), "{rendered}");
    let capacity = series_with(&rendered, "smg_engine_kv_capacity_tokens", "model=\"m\"");
    assert!(capacity.ends_with(" 1000"), "{rendered}");
}

#[tokio::test]
async fn a_polled_annotated_rollup_sums_shared_ranks_and_updates_when_it_shrinks() {
    let row = |worker: &str, running: i32, waiting: i32| SchedulerLoadSnapshot {
        worker: Some(worker.to_string()),
        dp_rank: 0,
        num_running_reqs: running,
        num_waiting_reqs: waiting,
        ..Default::default()
    };
    let two_rows = WorkerLoadResponse {
        dp_rank_count: 1,
        loads: vec![row("http://a:1", 5, 2), row("http://b:1", 7, 3)],
        ..Default::default()
    };
    let shrunk = WorkerLoadResponse {
        dp_rank_count: 1,
        loads: vec![row("http://a:1", 5, 2)],
        ..Default::default()
    };

    let before_shrink = render_with_recorder(|| {
        let (registry, monitor) = build_monitor();
        let gw = ready_worker("http://w:1", "m");
        registry.register(Arc::clone(&gw)).unwrap();
        polled(&monitor, &gw, two_rows.clone());
    });
    assert!(
        running_series(&before_shrink).ends_with(" 12"),
        "{before_shrink}"
    );
    let waiting = series_with(&before_shrink, "smg_engine_waiting_requests", "model=\"m\"");
    assert!(waiting.ends_with(" 5"), "{before_shrink}");

    let after_shrink = render_with_recorder(|| {
        let (registry, monitor) = build_monitor();
        let gw = ready_worker("http://w:1", "m");
        registry.register(Arc::clone(&gw)).unwrap();
        polled(&monitor, &gw, two_rows);
        polled(&monitor, &gw, shrunk);
    });
    assert!(
        running_series(&after_shrink).ends_with(" 5"),
        "{after_shrink}"
    );
    let waiting = series_with(&after_shrink, "smg_engine_waiting_requests", "model=\"m\"");
    assert!(waiting.ends_with(" 2"), "{after_shrink}");
}

#[tokio::test]
async fn a_partial_poll_that_excludes_a_pushed_rank_clears_its_engine_gauges() {
    for flushed in [true, false] {
        for flush_after in [false, true] {
            let rendered = render_with_recorder(|| {
                let (registry, monitor) = build_monitor();
                let worker = ready_worker("http://w:1", "m");
                registry.register(Arc::clone(&worker)).unwrap();
                let now = Instant::now();
                let before = now - Duration::from_secs(1);
                monitor.apply_pushed_load(&worker, 0, &pushed(1), before);
                monitor.apply_pushed_load(&worker, 1, &pushed(8), before);
                if flushed {
                    monitor.flush_pushed();
                }
                let mut partial = answer_of(0, 2);
                partial.dp_rank_count = 2;
                let engine = vec![(Arc::clone(&worker), Some(partial))];
                let run = monitor.polls.lock().run;
                let members = std::slice::from_ref(&worker);
                assert!(monitor.publish_polled(
                    run,
                    worker.model_id(),
                    members,
                    vec![PollAnswer::new(now, 0, None, engine)]
                ));
                if flush_after {
                    monitor.apply_pushed_load(
                        &worker,
                        0,
                        &pushed(3),
                        now + Duration::from_millis(10),
                    );
                    monitor.flush_pushed();
                }
            });
            let expected_rank0 = if flush_after { " 3" } else { " 2" };
            assert!(
                running_series_of(&rendered, 0).ends_with(expected_rank0),
                "flushed={flushed}, flush_after={flush_after}:\n{rendered}"
            );
            if flushed {
                assert!(
                    running_series_of(&rendered, 1).ends_with(" -1"),
                    "flushed={flushed}, flush_after={flush_after}:\n{rendered}"
                );
            } else {
                assert!(
                    !rendered.contains("dp_rank=\"1\""),
                    "unpublished excluded rank must not export a series (flush_after={flush_after}):\n{rendered}"
                );
            }
        }
    }
}

#[tokio::test]
async fn a_partial_poll_never_exports_an_excluded_pushed_rank_after_not_ready_transition() {
    for flush_after in [false, true] {
        let rendered = render_with_recorder(|| {
            let (registry, monitor) = build_monitor();
            let worker = ready_worker("http://w:1", "m");
            let id = registry.register(Arc::clone(&worker)).unwrap();
            registry.transition_status(&id, WorkerStatus::NotReady);
            let now = Instant::now();
            let before = now - Duration::from_secs(1);
            monitor.apply_pushed_load(&worker, 0, &pushed(1), before);
            registry.transition_status(&id, WorkerStatus::Ready);
            monitor.apply_pushed_load(&worker, 1, &pushed(8), before);

            let mut partial = answer_of(0, 2);
            partial.dp_rank_count = 2;
            let engine = vec![(Arc::clone(&worker), Some(partial))];
            let run = monitor.polls.lock().run;
            let members = std::slice::from_ref(&worker);
            assert!(monitor.publish_polled(
                run,
                worker.model_id(),
                members,
                vec![PollAnswer::new(now, 0, None, engine)]
            ));
            if flush_after {
                monitor.apply_pushed_load(&worker, 0, &pushed(3), now + Duration::from_millis(10));
                monitor.flush_pushed();
            }
        });
        let expected_rank0 = if flush_after { " 3" } else { " 2" };
        assert!(
            running_series_of(&rendered, 0).ends_with(expected_rank0),
            "flush_after={flush_after}:\n{rendered}"
        );
        assert!(
            !rendered.contains("dp_rank=\"1\""),
            "flush_after={flush_after}:\n{rendered}"
        );
    }
}

#[test]
fn a_rollup_with_repeated_ranks_clears_each_written_rank_without_unseen_ranks() {
    let rendered = render_with_recorder(|| {
        let (registry, monitor) = build_monitor();
        let worker = ready_worker("http://w:1", "m");
        let id = registry.register(Arc::clone(&worker)).unwrap();
        let answer = WorkerLoadResponse {
            loads: [0, 1, 2, 2, 1, 2]
                .into_iter()
                .map(|dp_rank| SchedulerLoadSnapshot {
                    dp_rank,
                    num_running_reqs: 3,
                    worker: Some(format!("http://down-{dp_rank}:8000")),
                    ..Default::default()
                })
                .collect(),
            ..Default::default()
        };
        polled(&monitor, &worker, answer);
        registry.transition_status(&id, WorkerStatus::NotReady);
        monitor.evict_worker_loads(&worker);
        monitor.flush_pending_evictions();
    });
    for rank in [0, 1, 2] {
        assert!(
            running_series_of(&rendered, rank).ends_with(" -1"),
            "rank {rank}:\n{rendered}"
        );
    }
    assert!(!rendered.contains("dp_rank=\"3\""), "{rendered}");
}

#[test]
fn a_grouped_http_worker_clears_only_the_ranks_it_published() {
    let limit = i32::try_from(value_bounds::MAX_RANKS).unwrap();
    let rendered = render_with_recorder(|| {
        let (registry, monitor) = build_monitor();
        let mut spec = crate::worker::WorkerSpec::new("http://w:1");
        spec.dp_size = Some(value_bounds::MAX_RANKS * 2);
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::from_spec(spec)
                .model(ModelCard::new("m"))
                .build(),
        );
        worker.set_status(WorkerStatus::Ready);
        let id = registry.register(Arc::clone(&worker)).unwrap();
        polled(&monitor, &worker, answer_of(limit + 2, 5));
        registry.transition_status(&id, WorkerStatus::NotReady);
        monitor.evict_worker_loads(&worker);
        monitor.flush_pending_evictions();
    });
    assert!(
        running_series_of(&rendered, limit + 2).ends_with(" -1"),
        "{rendered}"
    );
    assert!(!rendered.contains("dp_rank=\"0\""), "{rendered}");
}

#[test]
fn a_polls_rows_wait_for_the_lock_of_the_reports() {
    let (registry, monitor) = build_monitor();
    let worker = ready_worker("http://w:1", "m");
    registry.register(Arc::clone(&worker)).unwrap();
    let reports = monitor.pushed_reports.lock();
    let tick = std::thread::spawn({
        let monitor = Arc::clone(&monitor);
        move || {
            polled(&monitor, &worker, answer_of(0, 9));
        }
    });
    std::thread::sleep(Duration::from_millis(50));
    assert!(
        monitor.load_state.snapshot().get("http://w:1").is_none(),
        "no row while the lock is held"
    );
    drop(reports);
    tick.join().unwrap();
    assert_eq!(
        rows(monitor.load_state.snapshot().get("http://w:1").unwrap()),
        vec![(0, 9)]
    );
}

#[test]
fn a_polls_answer_for_a_worker_that_left_writes_no_series() {
    let (registry, monitor) = build_monitor();
    let worker = ready_worker("http://w:1", "m");
    let id = registry.register(Arc::clone(&worker)).unwrap();
    registry.transition_status(&id, WorkerStatus::NotReady);

    let rendered = render_with_recorder(|| {
        polled(&monitor, &worker, answer_of(0, 9));
    });

    assert!(
        !rendered.contains("smg_engine_running_requests{"),
        "{rendered}"
    );
    assert!(monitor.load_state.snapshot().get("http://w:1").is_none());
}

#[tokio::test]
async fn a_far_rank_has_its_own_sentinel_and_no_rank_between() {
    let rendered = render_with_recorder(|| {
        let (registry, monitor) = build_monitor();
        let worker = ready_worker("http://w:1", "m");
        let id = registry.register(Arc::clone(&worker)).unwrap();
        for rank in [0, 63] {
            monitor.apply_pushed_load(&worker, rank, &pushed(7), Instant::now());
        }
        monitor.flush_pushed();
        registry.transition_status(&id, WorkerStatus::NotReady);

        monitor.evict_worker_loads(&worker);
        monitor.flush_pending_evictions();
    });
    assert!(
        running_series_of(&rendered, 63).ends_with(" -1"),
        "the far rank"
    );
    assert!(!rendered.contains("dp_rank=\"62\""), "a rank between");
}

fn a_report_held_through_a_flush(applied: bool) -> Arc<WorkerMonitor> {
    let (registry, monitor) = build_monitor();
    let worker = ready_worker("http://w:1", "m");
    let id = registry.register(Arc::clone(&worker)).unwrap();
    monitor.apply_pushed_load(&worker, 0, &pushed(7), Instant::now());
    monitor.flush_pushed();
    registry.transition_status(&id, WorkerStatus::NotReady);
    monitor.evict_worker_loads(&worker);
    if applied {
        monitor.flush_pending_evictions();
    }
    monitor.apply_pushed_load(&worker, 0, &pushed(9), Instant::now());
    monitor.flush_pushed();
    registry.transition_status(&id, WorkerStatus::Ready);
    monitor
}

#[tokio::test]
async fn a_report_held_through_a_flush_is_published_once_its_worker_is_ready() {
    for applied in [true, false] {
        let rendered = render_with_recorder(|| {
            let monitor = a_report_held_through_a_flush(applied);

            monitor.flush_pending_evictions();

            assert_eq!(
                published_rows(&monitor),
                vec![(0, 9)],
                "the batch applied first: {applied}"
            );
        });
        assert!(running_series(&rendered).ends_with(" 9"), "{rendered}");
    }
}

#[tokio::test]
async fn a_workers_return_publishes_the_report_held_through_a_flush() {
    let (registry, monitor, _sink, id) = recording_with_a_worker();
    let worker = registry.get(&id).unwrap();
    monitor.apply_pushed_load(&worker, 0, &pushed(7), Instant::now());
    registry.transition_status(&id, WorkerStatus::NotReady);
    assert!(
        within_two_seconds(|| !monitor.pushed_reports.lock().contains_key("http://w:1")).await,
        "the leave's eviction"
    );
    monitor.apply_pushed_load(&worker, 0, &pushed(9), Instant::now());
    settle().await;
    assert!(
        monitor.load_state.snapshot().get("http://w:1").is_none(),
        "held"
    );

    registry.transition_status(&id, WorkerStatus::Ready);

    assert!(
        within_two_seconds(|| monitor.load_state.snapshot().get("http://w:1").is_some()).await,
        "published at the return"
    );
    assert_eq!(
        rows(monitor.load_state.snapshot().get("http://w:1").unwrap()),
        vec![(0, 9)]
    );
}

#[tokio::test]
async fn an_eviction_takes_a_held_report_out_of_the_queue() {
    let (registry, monitor) = build_monitor();
    let worker = ready_worker("http://w:1", "m");
    let id = registry.register(Arc::clone(&worker)).unwrap();
    registry.transition_status(&id, WorkerStatus::NotReady);
    monitor.apply_pushed_load(&worker, 0, &pushed(9), Instant::now());
    monitor.flush_pushed();
    let gone = registry.remove(&id).unwrap();
    drop(worker);

    monitor.evict_worker_loads(&gone);
    monitor.flush_pending_evictions();

    assert_eq!(monitor.pending_pushed_len(), 0);
    assert!(!held(gone), "nothing holds the worker that is gone");
}

#[test]
fn a_reset_writes_the_sentinel_of_a_lost_pushers_engine_series() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let (registry, monitor) = build_monitor();
    let worker = ready_worker("grpc://w1:9000", "llama-3");
    let id = registry.register(Arc::clone(&worker)).unwrap();
    let rendered = render_with_recorder(|| {
        runtime.block_on(async {
            monitor.apply_pushed_load(&worker, 0, &pushed(7), Instant::now());
            monitor.flush_pushed();
            registry.transition_status(&id, WorkerStatus::NotReady);
            monitor.stop_all_groups();
        });
    });
    let running = rendered
        .lines()
        .find(|l| l.starts_with("smg_engine_running_requests{") && l.contains("grpc://w1:9000"))
        .unwrap_or_else(|| panic!("no running series:\n{rendered}"));
    assert!(running.ends_with(" -1"), "{rendered}");
}

#[tokio::test]
async fn a_reset_says_forget_for_a_lost_pusher_and_then_the_reset() {
    let (registry, monitor, sink) =
        build_recording(PollMode::Suppressed, PolledRanks::default(), true, false);
    let worker = ready_worker("http://w:1", "m");
    let id = registry.register(Arc::clone(&worker)).unwrap();
    monitor.apply_pushed_load(&worker, 0, &pushed(1), Instant::now());
    registry.remove(&id);
    sink.said.lock().clear();

    monitor.stop_all_groups();

    assert_eq!(
        *sink.said.lock(),
        vec![Said::Forget("http://w:1".to_string(), true), Said::Reset]
    );
}

mod counting_worker {
    use std::{
        any::Any,
        sync::{
            atomic::{AtomicUsize, Ordering},
            Arc,
        },
    };

    use crate::{
        connection::engine::EngineConnection,
        health::{circuit_breaker::CircuitState, resilience::ResolvedResilience},
        identity::{
            basic::{BasicWorker, ConnectionMode, Worker, WorkerType},
            error::WorkerResult,
            metadata::WorkerMetadata,
        },
        worker::WorkerStatus,
    };

    #[derive(Debug)]
    pub(super) struct CountingWorker {
        pub(super) inner: BasicWorker,
        pub(super) member_reads: Arc<AtomicUsize>,
    }

    #[async_trait::async_trait]
    impl Worker for CountingWorker {
        fn as_any(&self) -> &dyn Any {
            self.inner.as_any()
        }
        fn url(&self) -> &str {
            self.inner.url()
        }
        fn api_key(&self) -> Option<&String> {
            self.inner.api_key()
        }
        fn worker_type(&self) -> &WorkerType {
            self.member_reads.fetch_add(1, Ordering::Relaxed);
            self.inner.worker_type()
        }
        fn connection_mode(&self) -> &ConnectionMode {
            self.member_reads.fetch_add(1, Ordering::Relaxed);
            self.inner.connection_mode()
        }
        fn status(&self) -> WorkerStatus {
            self.inner.status()
        }
        fn set_status(&self, status: WorkerStatus) {
            self.inner.set_status(status);
        }
        fn load(&self) -> usize {
            self.inner.load()
        }
        fn increment_load(&self) {
            self.inner.increment_load();
        }
        fn decrement_load(&self) {
            self.inner.decrement_load();
        }
        fn routing_key_load(&self) -> usize {
            self.inner.routing_key_load()
        }
        fn routing_key_inflight(&self, routing_key: &str) -> usize {
            self.inner.routing_key_inflight(routing_key)
        }
        fn increment_routing_key_load(&self, routing_key: &str) {
            self.inner.increment_routing_key_load(routing_key);
        }
        fn decrement_routing_key_load(&self, routing_key: &str) {
            self.inner.decrement_routing_key_load(routing_key);
        }
        fn processed_requests(&self) -> usize {
            self.inner.processed_requests()
        }
        fn increment_processed(&self) {
            self.inner.increment_processed();
        }
        fn metadata(&self) -> &WorkerMetadata {
            self.member_reads.fetch_add(1, Ordering::Relaxed);
            self.inner.metadata()
        }
        fn circuit_breaker_state(&self) -> CircuitState {
            self.inner.circuit_breaker_state()
        }
        fn circuit_breaker_can_execute(&self) -> bool {
            self.inner.circuit_breaker_can_execute()
        }
        fn record_circuit_breaker_outcome(&self, success: bool) {
            self.inner.record_circuit_breaker_outcome(success);
        }
        fn resilience(&self) -> &ResolvedResilience {
            self.inner.resilience()
        }
        fn http_client(&self) -> Arc<reqwest::Client> {
            self.inner.http_client()
        }
        fn http_client_handle_if_initialized(&self) -> Option<Arc<reqwest::Client>> {
            self.inner.http_client_handle_if_initialized()
        }
        async fn check_health_async(&self) -> WorkerResult<()> {
            self.inner.check_health_async().await
        }
        async fn engine_connection(&self) -> WorkerResult<Option<Arc<dyn EngineConnection>>> {
            self.inner.engine_connection().await
        }
    }
}

async fn wait_group_condition<F>(mut check: F, what: &str)
where
    F: FnMut() -> bool,
{
    for _ in 0..1024 {
        if check() {
            return;
        }
        tokio::task::yield_now().await;
    }
    assert!(check(), "timed out waiting for {what}");
}

#[tokio::test(start_paused = true)]
async fn join_and_leave_do_not_walk_existing_group_members() {
    use std::sync::atomic::AtomicUsize;

    use counting_worker::CountingWorker;

    let mut counts = Vec::new();
    for fleet_size in [8usize, 64, 512] {
        let registry = Arc::new(WorkerRegistry::new());
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            3600,
            true,
            false,
        ));
        let reads = Arc::new(AtomicUsize::new(0));

        for index in 0..fleet_size {
            let inner = BasicWorkerBuilder::new(format!("http://127.0.0.1:{}", 50_000 + index))
                .worker_type(WorkerType::Regular)
                .model(ModelCard::new("shared-model"))
                .build();
            let worker: Arc<dyn Worker> = Arc::new(CountingWorker {
                inner,
                member_reads: Arc::clone(&reads),
            });
            registry.register(worker).expect("worker registers");
        }

        monitor.start_event_loop();
        for _ in 0..8 {
            tokio::task::yield_now().await;
        }

        let shared_key = WorkerGroupKey {
            model_id: "shared-model".to_string(),
            worker_type: WorkerType::Regular,
            connection_mode: ConnectionMode::Http,
        };
        let sentinel_key = WorkerGroupKey {
            model_id: "sentinel-model".to_string(),
            worker_type: WorkerType::Regular,
            connection_mode: ConnectionMode::Http,
        };
        assert_eq!(
            monitor.group_handles.lock()[&shared_key].interval,
            Duration::from_secs(3600)
        );

        let extra: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(format!("http://127.0.0.1:{}", 55_000 + fleet_size))
                .worker_type(WorkerType::Regular)
                .model(ModelCard::new("shared-model"))
                .build(),
        );
        let sentinel: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(format!("http://127.0.0.1:{}", 56_000 + fleet_size))
                .worker_type(WorkerType::Regular)
                .model(ModelCard::new("sentinel-model"))
                .build(),
        );
        let extra_id = registry.register(extra).expect("extra registers");
        let sentinel_id = registry.register(sentinel).expect("sentinel registers");
        reads.store(0, Ordering::Relaxed);
        wait_group_condition(
            || monitor.group_handles.lock().contains_key(&sentinel_key),
            "sentinel join after extra join",
        )
        .await;
        let join_reads = reads.load(Ordering::Relaxed);

        registry.remove(&extra_id).expect("extra removes");
        registry.remove(&sentinel_id).expect("sentinel removes");
        reads.store(0, Ordering::Relaxed);
        wait_group_condition(
            || !monitor.group_handles.lock().contains_key(&sentinel_key),
            "sentinel leave after extra leave",
        )
        .await;
        let leave_reads = reads.load(Ordering::Relaxed);

        counts.push((fleet_size, join_reads, leave_reads));
        monitor.stop().await;
    }

    assert!(
        counts
            .iter()
            .all(|&(_, join, leave)| join == 0 && leave == 0),
        "existing-member reads (fleet, join, leave): {counts:?}"
    );
}

#[tokio::test(start_paused = true)]
async fn replayed_predecessor_events_over_snapshot_do_not_corrupt_group() {
    let key = |model: &str| WorkerGroupKey {
        model_id: model.to_string(),
        worker_type: WorkerType::Regular,
        connection_mode: ConnectionMode::Http,
    };
    let make = |url: &str, model: &str, interval: Option<u64>| -> Arc<dyn Worker> {
        let mut spec = crate::worker::WorkerSpec::new(url);
        spec.load_monitor_interval_secs = interval;
        Arc::new(
            BasicWorkerBuilder::from_spec(spec)
                .worker_type(WorkerType::Regular)
                .model(ModelCard::new(model))
                .build(),
        )
    };

    let registry = Arc::new(WorkerRegistry::new());
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Blind),
        30,
        true,
        false,
    ));
    let worker_a = make("http://replay-rep:8000", "m1", Some(2));
    let worker_b = make("http://replay-rep:8000", "m1", Some(10));
    let id = registry.register(Arc::clone(&worker_a)).unwrap();
    assert!(registry.replace(&id, Arc::clone(&worker_b)));
    monitor.reconcile_from_registry();
    assert_eq!(
        monitor
            .group_handles
            .lock()
            .get(&key("m1"))
            .map(|s| s.interval),
        Some(Duration::from_secs(10))
    );

    let (tx, rx) = broadcast::channel(16);
    tx.send((
        WorkerEvent::Registered {
            worker_id: id.clone(),
            worker: Arc::clone(&worker_a),
        },
        None,
    ))
    .unwrap();
    tx.send((
        WorkerEvent::Replaced {
            worker_id: id.clone(),
            old: worker_a,
            new: Arc::clone(&worker_b),
        },
        Some(Arc::from([String::from("m1")])),
    ))
    .unwrap();
    drop(tx);
    run_event_loop(Arc::downgrade(&monitor), rx).await;
    assert_eq!(
        monitor
            .group_handles
            .lock()
            .get(&key("m1"))
            .map(|s| s.interval),
        Some(Duration::from_secs(10)),
        "replayed predecessor events must not pin predecessor override"
    );

    registry.remove(&id).unwrap();
    let (tx, rx) = broadcast::channel(16);
    tx.send((
        WorkerEvent::Removed {
            worker_id: id,
            worker: worker_b,
        },
        Some(Arc::from([String::from("m1")])),
    ))
    .unwrap();
    drop(tx);
    run_event_loop(Arc::downgrade(&monitor), rx).await;
    assert!(
        !monitor.group_handles.lock().contains_key(&key("m1")),
        "group must stop after successor removal following predecessor replay"
    );
    monitor.stop().await;

    let registry = Arc::new(WorkerRegistry::new());
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Blind),
        30,
        true,
        false,
    ));
    let worker_a = make("http://replay-reimp:8000", "m1", Some(2));
    let worker_b = make("http://replay-reimp:8000", "m1", Some(10));
    let id = registry.register(Arc::clone(&worker_b)).unwrap();
    monitor.reconcile_from_registry();

    let (tx, rx) = broadcast::channel(16);
    tx.send((
        WorkerEvent::Registered {
            worker_id: id.clone(),
            worker: Arc::clone(&worker_a),
        },
        None,
    ))
    .unwrap();
    tx.send((
        WorkerEvent::Removed {
            worker_id: id.clone(),
            worker: worker_a,
        },
        Some(Arc::from([String::from("m1")])),
    ))
    .unwrap();
    tx.send((
        WorkerEvent::Registered {
            worker_id: id,
            worker: worker_b,
        },
        None,
    ))
    .unwrap();
    drop(tx);
    run_event_loop(Arc::downgrade(&monitor), rx).await;
    assert_eq!(
        monitor
            .group_handles
            .lock()
            .get(&key("m1"))
            .map(|s| s.interval),
        Some(Duration::from_secs(10)),
        "replayed re-import sequence must keep live successor group running"
    );
    monitor.stop().await;
}

#[tokio::test(start_paused = true)]
async fn refresh_before_replace_keeps_indexed_group_polled() {
    let registry = Arc::new(WorkerRegistry::new());
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Blind),
        30,
        true,
        false,
    ));
    let key = |model: &str| WorkerGroupKey {
        model_id: model.to_string(),
        worker_type: WorkerType::Regular,
        connection_mode: ConnectionMode::Http,
    };
    let make = |url: &str, model: &str, interval: Option<u64>| -> Arc<dyn Worker> {
        let mut spec = crate::worker::WorkerSpec::new(url);
        spec.load_monitor_interval_secs = interval;
        Arc::new(
            BasicWorkerBuilder::from_spec(spec)
                .worker_type(WorkerType::Regular)
                .model(ModelCard::new(model))
                .build(),
        )
    };

    let worker_a = make("http://ref-rep:8000", "m-orig", Some(5));
    let id = registry.register(Arc::clone(&worker_a)).unwrap();
    monitor.reconcile_from_registry();
    assert_eq!(
        monitor
            .group_handles
            .lock()
            .get(&key("m-orig"))
            .map(|s| s.interval),
        Some(Duration::from_secs(5))
    );

    assert!(registry.refresh_models(&worker_a, vec![ModelCard::new("m-refreshed")]));
    let mut events_rx = registry.subscribe_monitor_events();
    let worker_b = make("http://ref-rep:8000", "m-orig", Some(2));
    assert!(registry.replace(&id, Arc::clone(&worker_b)));
    assert!(registry.refresh_models(&worker_b, vec![ModelCard::new("m-refreshed")]));

    let (tx, rx) = broadcast::channel(16);
    tx.send(events_rx.try_recv().unwrap()).unwrap();
    drop(tx);
    run_event_loop(Arc::downgrade(&monitor), rx).await;

    assert_eq!(
        monitor
            .group_handles
            .lock()
            .get(&key("m-orig"))
            .map(|s| s.interval),
        Some(Duration::from_secs(2)),
        "indexed group m-orig must remain polled at B's override after refresh before Replaced"
    );
    assert!(
        !monitor
            .group_handles
            .lock()
            .contains_key(&key("m-refreshed")),
        "unindexed refreshed model m-refreshed must not start a polling loop"
    );

    let worker_c = make("http://ref-rep:8000", "m-spec", Some(4));
    worker_c.set_models(vec![ModelCard::new("m-alt")]);
    assert!(registry.replace(&id, Arc::clone(&worker_c)));
    assert!(registry.refresh_models(&worker_c, vec![ModelCard::new("m-other")]));

    let (tx, rx) = broadcast::channel(16);
    tx.send(events_rx.try_recv().unwrap()).unwrap();
    drop(tx);
    run_event_loop(Arc::downgrade(&monitor), rx).await;

    assert!(!monitor.group_handles.lock().contains_key(&key("m-orig")));
    assert!(!monitor.group_handles.lock().contains_key(&key("m-other")));
    assert_eq!(
        monitor
            .group_handles
            .lock()
            .get(&key("m-alt"))
            .map(|s| s.interval),
        Some(Duration::from_secs(4))
    );

    registry.remove(&id).unwrap();
    let (tx, rx) = broadcast::channel(16);
    tx.send(events_rx.try_recv().unwrap()).unwrap();
    drop(tx);
    run_event_loop(Arc::downgrade(&monitor), rx).await;
    assert!(!monitor.group_handles.lock().contains_key(&key("m-alt")));
    monitor.stop().await;
}

#[tokio::test(start_paused = true)]
async fn half_indexed_multi_model_registration_reconciles_all_groups() {
    let registry = Arc::new(WorkerRegistry::new());
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Blind),
        30,
        true,
        false,
    ));
    let key = |model: &str| WorkerGroupKey {
        model_id: model.to_string(),
        worker_type: WorkerType::Regular,
        connection_mode: ConnectionMode::Http,
    };

    let peer: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://peer:8000")
            .worker_type(WorkerType::Regular)
            .model(ModelCard::new("m-second"))
            .build(),
    );
    let peer_id = registry.register(peer).unwrap();

    let mut spec = crate::worker::WorkerSpec::new("http://multi:8000");
    spec.load_monitor_interval_secs = Some(2);
    let multi: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::from_spec(spec)
            .worker_type(WorkerType::Regular)
            .models(vec![ModelCard::new("m-first"), ModelCard::new("m-second")])
            .build(),
    );

    let (reached_rx, resume_tx) = registry.arm_after_model_index_write_pause();
    let reg_for_thread = Arc::clone(&registry);
    let multi_for_thread = Arc::clone(&multi);
    let handle = std::thread::spawn(move || reg_for_thread.register(multi_for_thread).unwrap());

    reached_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("registration paused after first model");

    monitor.reconcile_from_registry();
    assert_eq!(
        monitor
            .group_handles
            .lock()
            .get(&key("m-first"))
            .map(|s| s.interval),
        Some(Duration::from_secs(2))
    );
    assert_eq!(
        monitor
            .group_handles
            .lock()
            .get(&key("m-second"))
            .map(|s| s.interval),
        Some(Duration::from_secs(30))
    );

    resume_tx.send(()).expect("resume registration");
    let multi_id = handle.join().expect("registration thread completes");

    let (tx, rx) = broadcast::channel(16);
    tx.send((
        WorkerEvent::Registered {
            worker_id: multi_id.clone(),
            worker: Arc::clone(&multi),
        },
        None,
    ))
    .unwrap();
    drop(tx);
    run_event_loop(Arc::downgrade(&monitor), rx).await;

    assert_eq!(
        monitor
            .group_handles
            .lock()
            .get(&key("m-second"))
            .map(|s| s.interval),
        Some(Duration::from_secs(2)),
        "complete Registered event must reconcile m-second with multi's override"
    );

    let peer_removed = registry.remove(&peer_id).unwrap();
    let (tx, rx) = broadcast::channel(16);
    tx.send((
        WorkerEvent::Removed {
            worker_id: peer_id,
            worker: peer_removed,
        },
        Some(Arc::from([String::from("m-second")])),
    ))
    .unwrap();
    drop(tx);
    run_event_loop(Arc::downgrade(&monitor), rx).await;
    assert_eq!(
        monitor
            .group_handles
            .lock()
            .get(&key("m-second"))
            .map(|s| s.interval),
        Some(Duration::from_secs(2)),
        "m-second must stay alive for multi after peer leaves"
    );

    registry.remove(&multi_id).unwrap();
    let (tx, rx) = broadcast::channel(16);
    tx.send((
        WorkerEvent::Removed {
            worker_id: multi_id,
            worker: multi,
        },
        Some(Arc::from([
            String::from("m-first"),
            String::from("m-second"),
        ])),
    ))
    .unwrap();
    drop(tx);
    run_event_loop(Arc::downgrade(&monitor), rx).await;
    assert!(!monitor.group_handles.lock().contains_key(&key("m-first")));
    assert!(!monitor.group_handles.lock().contains_key(&key("m-second")));
    monitor.stop().await;
}

#[tokio::test(start_paused = true)]
async fn group_summary_reconcile_tracks_overrides_replacements_and_replays() {
    let registry = Arc::new(WorkerRegistry::new());
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Blind),
        30,
        true,
        false,
    ));
    let key = |model: &str| WorkerGroupKey {
        model_id: model.to_string(),
        worker_type: WorkerType::Regular,
        connection_mode: ConnectionMode::Http,
    };
    let make = |url: &str, model: &str, interval: Option<u64>| -> Arc<dyn Worker> {
        let mut spec = crate::worker::WorkerSpec::new(url);
        spec.load_monitor_interval_secs = interval;
        Arc::new(
            BasicWorkerBuilder::from_spec(spec)
                .worker_type(WorkerType::Regular)
                .model(ModelCard::new(model))
                .build(),
        )
    };
    let wait_interval = |k: WorkerGroupKey, expected: Option<Duration>| {
        let monitor = Arc::clone(&monitor);
        async move {
            wait_group_condition(
                || monitor.group_handles.lock().get(&k).map(|s| s.interval) == expected,
                &format!("interval {expected:?} for {k}"),
            )
            .await;
        }
    };

    monitor.start_event_loop();

    let id_a = registry
        .register(make("http://w-a:8000", "m1", None))
        .unwrap();
    wait_interval(key("m1"), Some(Duration::from_secs(30))).await;

    let id_b = registry
        .register(make("http://w-b:8000", "m1", Some(5)))
        .unwrap();
    wait_interval(key("m1"), Some(Duration::from_secs(5))).await;

    let worker_c = make("http://w-c:8000", "m1", Some(2));
    let id_c = registry.register(Arc::clone(&worker_c)).unwrap();
    wait_interval(key("m1"), Some(Duration::from_secs(2))).await;

    monitor.reconcile_group(&key("m1"));
    registry.remove(&id_c).unwrap();
    wait_interval(key("m1"), Some(Duration::from_secs(5))).await;

    assert!(registry.replace(&id_b, make("http://w-b:8000", "m1", Some(8))));
    wait_interval(key("m1"), Some(Duration::from_secs(8))).await;

    assert!(registry.replace(&id_b, make("http://w-b:8000", "m2", Some(8))));
    wait_interval(key("m1"), Some(Duration::from_secs(30))).await;
    wait_interval(key("m2"), Some(Duration::from_secs(8))).await;

    registry.remove(&id_a).unwrap();
    wait_interval(key("m1"), None).await;
    registry.remove(&id_b).unwrap();
    wait_interval(key("m2"), None).await;

    monitor.stop().await;
}

#[tokio::test(start_paused = true)]
async fn refresh_models_then_remove_and_replace_leave_original_group() {
    let registry = Arc::new(WorkerRegistry::new());
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Blind),
        30,
        true,
        false,
    ));
    let key = |model: &str| WorkerGroupKey {
        model_id: model.to_string(),
        worker_type: WorkerType::Regular,
        connection_mode: ConnectionMode::Http,
    };
    let make = |url: &str, model: &str, interval: Option<u64>| -> Arc<dyn Worker> {
        let mut spec = crate::worker::WorkerSpec::new(url);
        spec.load_monitor_interval_secs = interval;
        Arc::new(
            BasicWorkerBuilder::from_spec(spec)
                .worker_type(WorkerType::Regular)
                .model(ModelCard::new(model))
                .build(),
        )
    };

    monitor.start_event_loop();

    let w1 = make("http://refresh-rm:8000", "m-old", Some(1));
    let id1 = registry.register(Arc::clone(&w1)).unwrap();
    wait_group_condition(
        || {
            monitor
                .group_handles
                .lock()
                .get(&key("m-old"))
                .is_some_and(|s| s.interval == Duration::from_secs(1))
        },
        "m-old started at 1s",
    )
    .await;

    assert!(registry.refresh_models(&w1, vec![ModelCard::new("m-new")]));
    registry.remove(&id1).unwrap();
    wait_group_condition(
        || !monitor.group_handles.lock().contains_key(&key("m-old")),
        "m-old stopped after refresh + remove",
    )
    .await;

    let w2 = make("http://refresh-rep:8000", "m-old", Some(1));
    let id2 = registry.register(Arc::clone(&w2)).unwrap();
    wait_group_condition(
        || monitor.group_handles.lock().contains_key(&key("m-old")),
        "m-old started before refresh + replace",
    )
    .await;
    assert!(registry.refresh_models(&w2, vec![ModelCard::new("m-new")]));
    assert!(registry.replace(&id2, make("http://refresh-rep:8000", "m-next", Some(5))));
    wait_group_condition(
        || monitor.group_handles.lock().contains_key(&key("m-next")),
        "m-next started after replace",
    )
    .await;
    assert!(
        !monitor.group_handles.lock().contains_key(&key("m-old")),
        "m-old handle must stop after refresh_models + replace"
    );

    monitor.stop().await;
}

#[tokio::test(start_paused = true)]
async fn rebuild_after_refresh_models_keeps_indexed_group_alive_when_peer_leaves() {
    let registry = Arc::new(WorkerRegistry::new());
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Blind),
        30,
        true,
        false,
    ));
    let key = |model: &str| WorkerGroupKey {
        model_id: model.to_string(),
        worker_type: WorkerType::Regular,
        connection_mode: ConnectionMode::Http,
    };
    let make = |url: &str, model: &str| -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .worker_type(WorkerType::Regular)
                .model(ModelCard::new(model))
                .build(),
        )
    };

    let worker_a = make("http://rebuild-a:8000", "m-orig");
    let worker_b = make("http://rebuild-b:8000", "m-orig");
    let id_a = registry.register(Arc::clone(&worker_a)).unwrap();
    let id_b = registry.register(Arc::clone(&worker_b)).unwrap();
    assert!(registry.refresh_models(&worker_a, vec![ModelCard::new("m-refreshed")]));

    monitor.start_event_loop();
    assert!(monitor.group_handles.lock().contains_key(&key("m-orig")));
    assert!(
        !monitor
            .group_handles
            .lock()
            .contains_key(&key("m-refreshed")),
        "rebuild must seed from model_index, not refreshed cards"
    );

    registry.remove(&id_b).unwrap();
    let sentinel = make("http://rebuild-sentinel:8000", "m-sentinel");
    registry.register(sentinel).unwrap();
    wait_group_condition(
        || {
            monitor
                .group_handles
                .lock()
                .contains_key(&key("m-sentinel"))
        },
        "sentinel join after B removal",
    )
    .await;
    assert!(
        monitor.group_handles.lock().contains_key(&key("m-orig")),
        "m-orig loop must stay alive for indexed worker A after B leaves"
    );

    registry.remove(&id_a).unwrap();
    wait_group_condition(
        || !monitor.group_handles.lock().contains_key(&key("m-orig")),
        "m-orig stopped after A removal",
    )
    .await;

    monitor.stop().await;
}

#[tokio::test(start_paused = true)]
async fn stale_remove_for_reused_worker_id_does_not_drop_successor() {
    let registry = Arc::new(WorkerRegistry::new());
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Blind),
        30,
        true,
        false,
    ));
    let key = |model: &str| WorkerGroupKey {
        model_id: model.to_string(),
        worker_type: WorkerType::Regular,
        connection_mode: ConnectionMode::Http,
    };
    let make = |url: &str, model: &str, interval: Option<u64>| -> Arc<dyn Worker> {
        let mut spec = crate::worker::WorkerSpec::new(url);
        spec.load_monitor_interval_secs = interval;
        Arc::new(
            BasicWorkerBuilder::from_spec(spec)
                .worker_type(WorkerType::Regular)
                .model(ModelCard::new(model))
                .build(),
        )
    };

    let w1 = make("http://mesh-w:8000", "m1", Some(5));
    let w2 = make("http://mesh-w:8000", "m1", Some(5));
    let shared_id = registry.register(Arc::clone(&w2)).unwrap();

    let old_split = make("http://mesh-split:8000", "m-a", Some(5));
    let new_split = make("http://mesh-split:8000", "m-b", Some(5));
    let split_id = registry.register(Arc::clone(&new_split)).unwrap();

    let (tx, rx) = broadcast::channel(16);
    tx.send((
        WorkerEvent::Registered {
            worker_id: shared_id.clone(),
            worker: Arc::clone(&w1),
        },
        None,
    ))
    .unwrap();
    tx.send((
        WorkerEvent::Registered {
            worker_id: shared_id.clone(),
            worker: w2,
        },
        None,
    ))
    .unwrap();
    tx.send((
        WorkerEvent::Removed {
            worker_id: shared_id,
            worker: w1,
        },
        Some(Arc::from([String::from("m1")])),
    ))
    .unwrap();

    tx.send((
        WorkerEvent::Registered {
            worker_id: split_id.clone(),
            worker: Arc::clone(&old_split),
        },
        None,
    ))
    .unwrap();
    tx.send((
        WorkerEvent::Registered {
            worker_id: split_id.clone(),
            worker: new_split,
        },
        None,
    ))
    .unwrap();
    tx.send((
        WorkerEvent::Removed {
            worker_id: split_id,
            worker: old_split,
        },
        Some(Arc::from([String::from("m-a")])),
    ))
    .unwrap();

    drop(tx);
    run_event_loop(Arc::downgrade(&monitor), rx).await;

    assert!(
        monitor.group_handles.lock().contains_key(&key("m1")),
        "delayed Removed of old handle must not drop successor sharing WorkerId"
    );
    assert!(!monitor.group_handles.lock().contains_key(&key("m-a")));
    assert!(monitor.group_handles.lock().contains_key(&key("m-b")));

    monitor.stop().await;
}

#[tokio::test(start_paused = true)]
async fn rebuild_during_removal_and_replacement_stops_pre_register_model_group() {
    let key = |model: &str| WorkerGroupKey {
        model_id: model.to_string(),
        worker_type: WorkerType::Regular,
        connection_mode: ConnectionMode::Http,
    };
    let make = |url: &str, model: &str, interval: Option<u64>| -> Arc<dyn Worker> {
        let mut spec = crate::worker::WorkerSpec::new(url);
        spec.load_monitor_interval_secs = interval;
        Arc::new(
            BasicWorkerBuilder::from_spec(spec)
                .worker_type(WorkerType::Regular)
                .model(ModelCard::new(model))
                .build(),
        )
    };

    let registry = Arc::new(WorkerRegistry::new());
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Blind),
        30,
        true,
        false,
    ));
    let worker = make("http://gap-rem:8000", "m-spec", Some(4));
    worker.set_models(vec![ModelCard::new("m-alt")]);
    let id = registry.register(Arc::clone(&worker)).unwrap();
    assert!(registry.refresh_models(&worker, vec![ModelCard::new("m-refreshed")]));

    let mut events_rx = registry.subscribe_monitor_events();
    let (reached_rx, resume_tx) = registry.arm_before_model_deindex_pause();
    let reg_thread = Arc::clone(&registry);
    let id_thread = id.clone();
    let handle = std::thread::spawn(move || reg_thread.remove(&id_thread).unwrap());

    reached_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("removal paused before model deindex");

    monitor.reconcile_from_registry();
    assert!(
        monitor.group_handles.lock().contains_key(&key("m-alt")),
        "rebuild during removal gap starts m-alt while model_index still holds it"
    );

    resume_tx.send(()).expect("resume removal");
    handle.join().expect("removal completes");

    let removed_event = events_rx.try_recv().expect("Removed event emitted");
    let (tx, rx) = broadcast::channel(4);
    tx.send(removed_event).unwrap();
    drop(tx);
    run_event_loop(Arc::downgrade(&monitor), rx).await;

    assert!(
        !monitor.group_handles.lock().contains_key(&key("m-alt")),
        "Removed must stop m-alt even after rebuild during removal gap"
    );
    monitor.stop().await;

    let registry = Arc::new(WorkerRegistry::new());
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Blind),
        30,
        true,
        false,
    ));
    let old_worker = make("http://gap-rep:8000", "m-spec", Some(4));
    old_worker.set_models(vec![ModelCard::new("m-alt")]);
    let id = registry.register(Arc::clone(&old_worker)).unwrap();
    assert!(registry.refresh_models(&old_worker, vec![ModelCard::new("m-refreshed")]));

    let mut events_rx = registry.subscribe_monitor_events();
    let (reached_rx, resume_tx) = registry.arm_before_model_deindex_pause();
    let new_worker = make("http://gap-rep:8000", "m-next", Some(6));
    let reg_thread = Arc::clone(&registry);
    let id_thread = id.clone();
    let new_thread = Arc::clone(&new_worker);
    let handle = std::thread::spawn(move || assert!(reg_thread.replace(&id_thread, new_thread)));

    reached_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("replacement paused before model deindex");

    monitor.reconcile_from_registry();
    assert!(
        monitor.group_handles.lock().contains_key(&key("m-alt")),
        "rebuild during replacement gap starts m-alt while model_index still holds it"
    );

    resume_tx.send(()).expect("resume replacement");
    handle.join().expect("replacement completes");

    let replaced_event = events_rx.try_recv().expect("Replaced event emitted");
    let (tx, rx) = broadcast::channel(4);
    tx.send(replaced_event).unwrap();
    drop(tx);
    run_event_loop(Arc::downgrade(&monitor), rx).await;

    assert!(
        !monitor.group_handles.lock().contains_key(&key("m-alt")),
        "Replaced must stop m-alt even after rebuild during replacement gap"
    );
    assert_eq!(
        monitor
            .group_handles
            .lock()
            .get(&key("m-next"))
            .map(|s| s.interval),
        Some(Duration::from_secs(6))
    );
    monitor.stop().await;
}

#[tokio::test(start_paused = true)]
async fn release_reservation_same_url_prefill_race_stops_regular_group() {
    let key = |model: &str, worker_type: WorkerType| WorkerGroupKey {
        model_id: model.to_string(),
        worker_type,
        connection_mode: ConnectionMode::Grpc,
    };
    let make = |url: &str,
                model: &str,
                worker_type: WorkerType,
                interval: Option<u64>,
                polls: Arc<AtomicUsize>|
     -> Arc<dyn Worker> {
        let mut spec = crate::worker::WorkerSpec::new(url);
        spec.load_monitor_interval_secs = interval;
        Arc::new(
            BasicWorkerBuilder::from_spec(spec)
                .worker_type(worker_type)
                .connection_mode(ConnectionMode::Grpc)
                .model(ModelCard::new(model))
                .engine_connection(CountingLoadsConnection::answering(polls, answer_of(0, 5)))
                .build(),
        )
    };

    let registry = Arc::new(WorkerRegistry::new());
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Blind),
        30,
        true,
        false,
    ));

    let url = "grpc://reuse-race:9100";
    let regular = make(
        url,
        "m-orig",
        WorkerType::Regular,
        Some(4),
        Arc::new(AtomicUsize::new(0)),
    );
    let regular_id = registry.register(Arc::clone(&regular)).unwrap();
    monitor.reconcile_from_registry();
    assert!(monitor
        .group_handles
        .lock()
        .contains_key(&key("m-orig", WorkerType::Regular)));

    assert!(registry.refresh_models(&regular, vec![ModelCard::new("m-refreshed")]));

    let mut events_rx = registry.subscribe_monitor_events();
    let (reached_rx, resume_tx) = registry.arm_after_worker_leave_pause();
    let reg_thread = Arc::clone(&registry);
    let id_thread = regular_id.clone();
    let handle = std::thread::spawn(move || reg_thread.remove(&id_thread).unwrap());

    reached_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("removal paused right after leaving workers");

    let base_refs = registry.mutation_lock_strong_count(&regular_id);
    let (step_tx, step_rx) = mpsc::channel();
    registry.arm_reservation_lock_contended(step_tx.clone());
    let reg_release = Arc::clone(&registry);
    let release_handle = std::thread::spawn(move || {
        reg_release.release_reservation(url);
        let _ = step_tx.send(false);
    });
    assert!(
        step_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("release_reservation either contended on the lock or finished"),
        "release_reservation must contend on global_routing_update while remove_inner tears down"
    );

    let prefill_polls = Arc::new(AtomicUsize::new(0));
    let prefill = make(
        url,
        "m-orig",
        WorkerType::Prefill,
        Some(6),
        Arc::clone(&prefill_polls),
    );
    let reg_prefill = Arc::clone(&registry);
    let prefill_thread = Arc::clone(&prefill);
    let prefill_handle = std::thread::spawn(move || reg_prefill.register(prefill_thread).unwrap());

    let deadline = Instant::now() + Duration::from_secs(5);
    while registry.mutation_lock_strong_count(&regular_id) <= base_refs {
        assert!(
            Instant::now() < deadline,
            "concurrent registration did not queue behind departing worker lock"
        );
        std::thread::yield_now();
    }
    assert_eq!(
        registry.get_id_by_url_or_reservation(url),
        Some(regular_id.clone()),
        "release_reservation must not unbind the URL while remove_inner is still tearing down"
    );

    resume_tx.send(()).expect("resume removal");
    handle.join().expect("removal completes");
    release_handle
        .join()
        .expect("release_reservation completes");
    let prefill_id = prefill_handle.join().expect("registration completes");
    assert_ne!(
        prefill_id, regular_id,
        "concurrent registration must receive a fresh id after removal finishes"
    );

    let (tx, rx) = broadcast::channel(8);
    while let Ok(ev) = events_rx.try_recv() {
        tx.send(ev).unwrap();
    }
    drop(tx);
    run_event_loop(Arc::downgrade(&monitor), rx).await;

    assert!(
        !monitor
            .group_handles
            .lock()
            .contains_key(&key("m-orig", WorkerType::Regular)),
        "Removed must stop (m-orig, Regular) even when a same-URL prefill successor has already reserved its URL"
    );
    assert_eq!(
        monitor
            .group_handles
            .lock()
            .get(&key("m-orig", WorkerType::Prefill))
            .map(|s| s.interval),
        Some(Duration::from_secs(6))
    );

    registry.transition_status(&prefill_id, WorkerStatus::Ready);
    poll_group_once(
        &monitor,
        &key("m-orig", WorkerType::Prefill),
        Duration::from_secs(6),
        Instant::now(),
    )
    .await;
    let snapshot = monitor.load_snapshot();
    let sample_reqs = snapshot
        .sample_for(&prefill)
        .map(|s| s.load.total_running_reqs());
    assert_eq!(
        (
            registry.get_id_by_url(url),
            prefill_polls.load(Ordering::SeqCst) >= 1,
            sample_reqs,
        ),
        (Some(prefill_id), true, Some(5)),
        "resumed removal must keep successor URL binding so poll_group polls and publishes it"
    );
    monitor.stop().await;
}

#[derive(Debug)]
struct CountingLoadsConnection {
    polls: Arc<AtomicUsize>,
    answer: Result<WorkerLoadResponse, tonic::Code>,
}

impl CountingLoadsConnection {
    fn answering(polls: Arc<AtomicUsize>, load: WorkerLoadResponse) -> Self {
        Self {
            polls,
            answer: Ok(load),
        }
    }

    fn failing(polls: Arc<AtomicUsize>, code: tonic::Code) -> Self {
        Self {
            polls,
            answer: Err(code),
        }
    }
}

#[async_trait::async_trait]
impl EngineConnection for CountingLoadsConnection {
    fn carries_admin_calls(&self) -> bool {
        false
    }

    fn is_alive(&self) -> bool {
        true
    }

    async fn health_answer(&self) -> Result<HealthAnswer, tonic::Status> {
        Err(tonic::Status::unimplemented("not scripted"))
    }

    async fn get_loads(&self) -> Result<WorkerLoadResponse, tonic::Status> {
        self.polls.fetch_add(1, Ordering::SeqCst);
        match &self.answer {
            Ok(load) => Ok(load.clone()),
            Err(code) => Err(tonic::Status::new(*code, "scripted load failure")),
        }
    }

    async fn flush_cache(&self, _timeout_s: f32) -> Result<AdminAnswer, tonic::Status> {
        Err(tonic::Status::unimplemented("not scripted"))
    }

    async fn start_profile(&self, _options: &ProfileOptions) -> Result<AdminAnswer, tonic::Status> {
        Err(tonic::Status::unimplemented("not scripted"))
    }

    async fn stop_profile(&self) -> Result<AdminAnswer, tonic::Status> {
        Err(tonic::Status::unimplemented("not scripted"))
    }

    async fn model_labels(&self) -> Result<HashMap<String, String>, tonic::Status> {
        Err(tonic::Status::unimplemented("not scripted"))
    }

    async fn server_labels(&self) -> Result<HashMap<String, String>, tonic::Status> {
        Err(tonic::Status::unimplemented("not scripted"))
    }

    async fn subscribe_kv_events(
        &self,
        _start_seq: u64,
    ) -> Result<tonic::Streaming<common::KvEventBatch>, tonic::Status> {
        Err(tonic::Status::unimplemented("not scripted"))
    }

    async fn subscribe_load_records(&self) -> Result<LoadRecordStream, tonic::Status> {
        Err(tonic::Status::unimplemented("not scripted"))
    }
}

#[tokio::test(start_paused = true)]
async fn rebuild_during_grpc_replacement_gap_does_not_poll_retired_worker() {
    let key = |model: &str| WorkerGroupKey {
        model_id: model.to_string(),
        worker_type: WorkerType::Regular,
        connection_mode: ConnectionMode::Grpc,
    };

    let registry = Arc::new(WorkerRegistry::new());
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Blind),
        30,
        true,
        false,
    ));

    let old_polls = Arc::new(AtomicUsize::new(0));
    let old_worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://gap-rep-grpc:9100")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("m-alt"))
            .engine_connection(CountingLoadsConnection::failing(
                Arc::clone(&old_polls),
                tonic::Code::Unavailable,
            ))
            .build(),
    );
    old_worker.set_status(WorkerStatus::Ready);
    let id = registry.register(Arc::clone(&old_worker)).unwrap();

    let new_polls = Arc::new(AtomicUsize::new(0));
    let new_worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://gap-rep-grpc:9100")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("m-next"))
            .engine_connection(CountingLoadsConnection::answering(
                Arc::clone(&new_polls),
                answer_of(0, 3),
            ))
            .build(),
    );

    let mut events_rx = registry.subscribe_monitor_events();
    let (reached_rx, resume_tx) = registry.arm_before_model_deindex_pause();
    let reg_thread = Arc::clone(&registry);
    let id_thread = id.clone();
    let new_thread = Arc::clone(&new_worker);
    let handle = std::thread::spawn(move || assert!(reg_thread.replace(&id_thread, new_thread)));

    reached_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("replacement paused before model deindex");

    monitor.reconcile_from_registry();
    assert!(monitor.group_handles.lock().contains_key(&key("m-alt")));

    poll_group_once(
        &monitor,
        &key("m-alt"),
        Duration::from_secs(30),
        Instant::now(),
    )
    .await;

    liveness::sweep_with(
        &new_worker,
        Duration::ZERO,
        Duration::from_secs(600),
        Duration::from_secs(600),
    );
    let gap_polls = old_polls.load(Ordering::SeqCst);
    let gap_transport_failed = new_worker
        .runtime_state()
        .unwrap()
        .transport_failure_pending();
    let gap_stall = new_worker.stall_reason();

    resume_tx.send(()).expect("resume replacement");
    handle.join().expect("replacement completes");

    assert_eq!(
        (gap_polls, gap_transport_failed, gap_stall),
        (0, false, None),
        "retired gRPC handle must not be polled or mark successor unreachable during replacement gap"
    );

    let replaced_event = events_rx.try_recv().expect("Replaced event emitted");
    let (tx, rx) = broadcast::channel(4);
    tx.send(replaced_event).unwrap();
    drop(tx);
    run_event_loop(Arc::downgrade(&monitor), rx).await;

    assert!(!monitor.group_handles.lock().contains_key(&key("m-alt")));
    assert!(monitor.group_handles.lock().contains_key(&key("m-next")));

    poll_group_once(
        &monitor,
        &key("m-next"),
        Duration::from_secs(30),
        Instant::now(),
    )
    .await;
    assert!(
        new_polls.load(Ordering::SeqCst) >= 1,
        "successor gRPC handle should be polled once m-next starts"
    );
    assert_eq!(new_worker.stall_reason(), None);
    monitor.stop().await;
}

#[tokio::test(start_paused = true)]
async fn ask_joined_wakes_indexed_group_after_refresh_models_on_ready_promotion() {
    let registry = Arc::new(WorkerRegistry::new());
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Blind),
        60,
        true,
        false,
    ));

    let polls = Arc::new(AtomicUsize::new(0));
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://refresh-join:9100")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("m-orig"))
            .engine_connection(CountingLoadsConnection::answering(
                Arc::clone(&polls),
                answer_of(0, 4),
            ))
            .build(),
    );
    assert_eq!(worker.status(), WorkerStatus::Pending);
    let id = registry.register(Arc::clone(&worker)).unwrap();

    monitor.start_event_loop();
    tokio::time::advance(Duration::from_millis(10)).await;
    for _ in 0..16 {
        tokio::task::yield_now().await;
    }
    assert_eq!(polls.load(Ordering::SeqCst), 0);

    assert!(registry.refresh_models(&worker, vec![ModelCard::new("m-refreshed")]));
    registry.transition_status(&id, WorkerStatus::Ready);

    tokio::time::advance(Duration::from_millis(50)).await;
    for _ in 0..16 {
        tokio::task::yield_now().await;
    }

    assert!(
        polls.load(Ordering::SeqCst) >= 1,
        "Pending->Ready after refresh_models must wake indexed group m-orig before the next beat"
    );
    let snapshot = monitor.load_snapshot();
    let sample = snapshot
        .sample_for(&worker)
        .expect("load sample published on join wake");
    assert!(!sample.starting);
    assert_eq!(sample.load.total_running_reqs(), 4);
    monitor.stop().await;
}

#[tokio::test(start_paused = true)]
async fn batched_removal_and_replacement_of_refreshed_workers_reconcile_original_groups() {
    let key = |model: &str| WorkerGroupKey {
        model_id: model.to_string(),
        worker_type: WorkerType::Regular,
        connection_mode: ConnectionMode::Http,
    };
    let make = |url: &str, model: &str| -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .worker_type(WorkerType::Regular)
                .model(ModelCard::new(model))
                .build(),
        )
    };

    let registry = Arc::new(WorkerRegistry::new());
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&registry),
        Arc::new(LoadReaders::Blind),
        30,
        true,
        false,
    ));

    let worker_a = make("http://batch-a:8000", "m-orig");
    let id_a = registry.register(Arc::clone(&worker_a)).unwrap();
    monitor.reconcile_from_registry();
    assert!(monitor.group_handles.lock().contains_key(&key("m-orig")));

    assert!(registry.refresh_models(&worker_a, vec![ModelCard::new("m-new")]));
    let mut events_rx = registry.subscribe_monitor_events();

    let worker_b = make("http://batch-b:8000", "m-other");
    let id_b = registry.batch_membership(2, || {
        registry.remove(&id_a).unwrap();
        registry.register(Arc::clone(&worker_b)).unwrap()
    });

    let (tx, rx) = broadcast::channel(8);
    while let Ok(ev) = events_rx.try_recv() {
        tx.send(ev).unwrap();
    }
    drop(tx);
    run_event_loop(Arc::downgrade(&monitor), rx).await;

    assert!(
        !monitor.group_handles.lock().contains_key(&key("m-orig")),
        "batched Removed must flush pre-unlink models and stop m-orig"
    );
    assert!(monitor.group_handles.lock().contains_key(&key("m-other")));

    let worker_d = make("http://batch-d:8000", "m-queued");
    let id_d = registry.register(Arc::clone(&worker_d)).unwrap();
    let reg_d = events_rx.try_recv().expect("Registered event for worker_d");
    let (tx, rx) = broadcast::channel(4);
    tx.send(reg_d).unwrap();
    drop(tx);
    run_event_loop(Arc::downgrade(&monitor), rx).await;
    assert!(monitor.group_handles.lock().contains_key(&key("m-queued")));

    assert!(registry.refresh_models(&worker_d, vec![ModelCard::new("m-queued-stale")]));
    assert!(registry.refresh_models(&worker_b, vec![ModelCard::new("m-stale")]));
    let worker_c = make("http://batch-b:8000", "m-next");

    let mut flushed_in_batch = Vec::new();
    registry.batch_membership(2, || {
        registry.remove(&id_d).unwrap();
        assert!(
            matches!(
                events_rx.try_recv(),
                Err(broadcast::error::TryRecvError::Empty)
            ),
            "Removed must remain queued while the batch is open"
        );
        assert!(registry.replace(&id_b, Arc::clone(&worker_c)));
        while let Ok(ev) = events_rx.try_recv() {
            flushed_in_batch.push(ev);
        }
    });
    assert!(
        matches!(
            events_rx.try_recv(),
            Err(broadcast::error::TryRecvError::Empty)
        ),
        "both monitor events should arrive before the batch closure returns"
    );
    assert_eq!(flushed_in_batch.len(), 2);
    assert!(matches!(
        &flushed_in_batch[0],
        (WorkerEvent::Removed { worker_id, .. }, Some(models))
            if *worker_id == id_d && models.as_ref() == ["m-queued"]
    ));
    assert!(matches!(
        &flushed_in_batch[1],
        (WorkerEvent::Replaced { worker_id, .. }, Some(models))
            if *worker_id == id_b && models.as_ref() == ["m-other"]
    ));

    let (tx, rx) = broadcast::channel(8);
    for ev in flushed_in_batch {
        tx.send(ev).unwrap();
    }
    drop(tx);
    run_event_loop(Arc::downgrade(&monitor), rx).await;

    assert!(
        !monitor.group_handles.lock().contains_key(&key("m-queued")),
        "replacement-forced batch flush must retain pre-unlink models and stop m-queued"
    );
    assert!(
        !monitor.group_handles.lock().contains_key(&key("m-other")),
        "Replaced must retain pre-unlink models and stop m-other"
    );
    assert!(!monitor
        .group_handles
        .lock()
        .contains_key(&key("m-queued-stale")));
    assert!(!monitor.group_handles.lock().contains_key(&key("m-stale")));
    assert!(monitor.group_handles.lock().contains_key(&key("m-next")));
    monitor.stop().await;
}

#[tokio::test]
async fn superseded_pushed_load_cannot_restore_retired_push_marker() {
    use crate::identity::basic::RuntimeType;

    let (registry, monitor) = build_monitor();
    let make = || -> Arc<dyn Worker> {
        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://w-superseded-push:8000")
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Sglang)
                .health_config(crate::test_support::no_health_check())
                .build(),
        );
        w.set_status(WorkerStatus::Ready);
        w
    };
    let old = make();
    let id = registry.register(Arc::clone(&old)).unwrap();
    monitor.apply_pushed_load(&old, 0, &pushed(1), Instant::now());
    let old_rt = old.runtime_state().expect("old runtime");
    assert!(old_rt.pushes_load_records());

    let next = make();
    assert!(registry.replace(&id, Arc::clone(&next)));
    let next_rt = next.runtime_state().expect("next runtime");
    assert!(
        Arc::ptr_eq(&old_rt, &next_rt),
        "same-URL replacement shares runtime"
    );

    liveness::retire_engine_stall(&next, "load stream disabled");
    assert!(
        !next_rt.pushes_load_records(),
        "retire_engine_stall must clear inherited pushed_loads on streamless replacement"
    );

    monitor.apply_pushed_load(&old, 0, &pushed(2), Instant::now());
    assert!(
        !next_rt.pushes_load_records(),
        "superseded worker load report must not restore pushed_loads on shared runtime"
    );

    monitor.apply_pushed_load(&next, 0, &pushed(3), Instant::now());
    assert!(
        next_rt.pushes_load_records(),
        "current worker's pushed load must still mark pushes_load_records"
    );
    liveness::retire_engine_stall(&old, "load stream disabled");
    assert!(
        next_rt.pushes_load_records(),
        "stale retire_engine_stall on superseded worker must not clear successor push marker"
    );
}

#[tokio::test]
async fn start_anew_replacement_retires_inherited_push_marker_before_exposing_replacement() {
    use crate::identity::basic::RuntimeType;

    let (registry, monitor) = build_monitor();
    let make = || -> Arc<dyn Worker> {
        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("grpc://w-start-anew-push:8000")
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Sglang)
                .health_config(crate::test_support::no_health_check())
                .build(),
        );
        w.set_status(WorkerStatus::Ready);
        w
    };
    let old = make();
    registry.register(Arc::clone(&old)).unwrap();
    monitor.apply_pushed_load(&old, 0, &pushed(1), Instant::now());
    let old_rt = old.runtime_state().expect("old runtime");
    assert!(old_rt.pushes_load_records());
    let rev_before = old_rt.revision();

    let next = make();
    let liveness_guard = old_rt.liveness_lock();
    let reg_bg = Arc::clone(&registry);
    let next_bg = Arc::clone(&next);
    let replace_handle = std::thread::spawn(move || {
        reg_bg.register_or_replace_starting_anew(next_bg, false);
    });

    let prepare_deadline = Instant::now() + Duration::from_secs(5);
    while old_rt.revision() == rev_before {
        assert!(
            Instant::now() < prepare_deadline,
            "StartAnew replacement never entered prepare"
        );
        std::thread::sleep(Duration::from_millis(1));
    }

    let expose_deadline = Instant::now() + Duration::from_millis(50);
    let mut exposed_before_retire = false;
    while Instant::now() < expose_deadline {
        if registry
            .get_by_url(old.url())
            .is_some_and(|w| Arc::ptr_eq(&w, &next))
        {
            exposed_before_retire = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(1));
    }

    // If `next` was exposed before retirement ran, simulate a concurrent reconciliation
    // subscribing `next` and delivering a fresh load record before `retire_engine_stall` runs.
    let push_handle = if exposed_before_retire {
        let monitor_bg = Arc::clone(&monitor);
        let next_push = Arc::clone(&next);
        let handle = std::thread::spawn(move || {
            monitor_bg.apply_pushed_load(&next_push, 0, &pushed(2), Instant::now());
        });
        let push_deadline = Instant::now() + Duration::from_secs(5);
        while monitor.pushed_reports.try_lock().is_some() {
            assert!(
                Instant::now() < push_deadline,
                "concurrent push never reached liveness_lock"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
        Some(handle)
    } else {
        None
    };

    let after_prepare_pause =
        (!exposed_before_retire).then(|| registry.arm_after_leave_prepare_pause());
    drop(liveness_guard);
    if let Some((prepared_rx, prepare_resume_tx)) = after_prepare_pause {
        prepared_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("StartAnew replacement paused after prepare and before swap");
        assert!(
            registry.is_current_handle(&old) && !registry.is_current_handle(&next),
            "old handle must remain current until write_worker_entry swaps workers"
        );
        assert!(
            !old_rt.pushes_load_records(),
            "StartAnew prepare must retire inherited pushed_loads before swap"
        );
        monitor.apply_pushed_load(&old, 0, &pushed(98), Instant::now());
        assert!(
            !old_rt.pushes_load_records(),
            "late old-handle load record arriving before swap must not restore pushed_loads after StartAnew"
        );
        let _ = prepare_resume_tx.send(());
    }
    replace_handle
        .join()
        .expect("StartAnew replacement completes");
    if let Some(handle) = push_handle {
        handle.join().expect("concurrent push completes");
    }

    let next_rt = next.runtime_state().expect("next runtime");
    assert!(Arc::ptr_eq(&old_rt, &next_rt));
    if !exposed_before_retire {
        assert!(
            !next_rt.pushes_load_records(),
            "StartAnew replacement must clear inherited pushed_loads before exposing the handle"
        );
        monitor.apply_pushed_load(&old, 0, &pushed(99), Instant::now());
        assert!(
            !next_rt.pushes_load_records(),
            "superseded worker load record must not restore pushed_loads after StartAnew"
        );
        monitor.apply_pushed_load(&next, 0, &pushed(2), Instant::now());
    }
    assert!(
        next_rt.pushes_load_records(),
        "StartAnew retirement must not erase the replacement's own pushed load marker"
    );
    assert!(
        !exposed_before_retire,
        "StartAnew must retire inherited push markers before exposing the replacement handle"
    );
}

#[tokio::test]
async fn same_backend_grpc_replacement_preserves_recovery_report_before_swap() {
    use crate::identity::basic::RuntimeType;

    let (registry, monitor) = build_monitor();
    let make = |url: &str| -> Arc<dyn Worker> {
        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(url)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Sglang)
                .health_config(crate::test_support::no_health_check())
                .build(),
        );
        w.set_status(WorkerStatus::Ready);
        w
    };

    let url = "grpc://w-same-backend-recovery:8000";
    let old = make(url);
    let old_id = registry.register(Arc::clone(&old)).unwrap();
    let old_rt = old.runtime_state().expect("old runtime");

    let mut wedged = pushed(1);
    wedged.engine_silence = Some(Duration::from_millis(5_000));
    wedged.reports_every_step = true;
    monitor.apply_pushed_load(&old, 0, &wedged, Instant::now());
    assert_eq!(old.stall_reason(), Some(StallReason::Wedged));
    assert!(old_rt.engine_stalled());

    // Pause immediately after `prepare()` and before `write_worker_entry` swaps `workers`.
    let (prepared_rx, prepare_resume_tx) = registry.arm_after_leave_prepare_pause();
    let next = make(url);
    let reg_replace = Arc::clone(&registry);
    let old_id_bg = old_id.clone();
    let next_bg = Arc::clone(&next);
    let replace_handle = std::thread::spawn(move || reg_replace.replace(&old_id_bg, next_bg));

    prepared_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("same-backend replacement paused immediately after prepare");
    assert!(
        registry.is_current_handle(&old),
        "old handle must remain current until write_worker_entry swaps workers"
    );

    // Deliver recovery report on the still-current old handle while replacement waits to swap.
    let mut recovered = pushed(1);
    recovered.engine_silence = None;
    recovered.reports_every_step = true;
    monitor.apply_pushed_load(&old, 0, &recovered, Instant::now());

    let _ = prepare_resume_tx.send(());
    assert!(
        replace_handle
            .join()
            .expect("same-backend replacement completes"),
        "same-backend replacement must succeed"
    );

    let next_rt = next.runtime_state().expect("next runtime");
    assert!(Arc::ptr_eq(&old_rt, &next_rt));
    assert_eq!(
        next.stall_reason(),
        None,
        "recovery report arriving on still-current predecessor during same-backend gRPC replacement must clear Wedged"
    );
    assert!(
        !next_rt.engine_stalled(),
        "recovery report arriving before swap must clear inherited engine_stalled"
    );

    // Once swapped, old handle is superseded and late wedged reports on it are ignored.
    monitor.apply_pushed_load(&old, 0, &wedged, Instant::now());
    assert_eq!(
        next.stall_reason(),
        None,
        "superseded old handle must not re-wedge the replacement after swap"
    );
    assert!(!next_rt.engine_stalled());
}

#[tokio::test]
async fn same_backend_grpc_replacement_blocks_old_push_from_rewedging_exposed_successor() {
    use crate::identity::basic::RuntimeType;

    let (registry, monitor) = build_monitor();
    let make = |url: &str| -> Arc<dyn Worker> {
        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(url)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Sglang)
                .health_config(crate::test_support::no_health_check())
                .build(),
        );
        w.set_status(WorkerStatus::Ready);
        w
    };

    let url = "grpc://w-same-backend-swap-race:8000";
    let old = make(url);
    let old_id = registry.register(Arc::clone(&old)).unwrap();
    let old_rt = old.runtime_state().expect("old runtime");

    // Establish an existing pushed file for `old` so a late push skips `is_current_handle`.
    let mut healthy = pushed(1);
    healthy.engine_silence = None;
    healthy.reports_every_step = true;
    monitor.apply_pushed_load(&old, 0, &healthy, Instant::now());
    assert_eq!(old.stall_reason(), None);
    assert!(!old_rt.engine_stalled());

    let (inserted_rx, insert_resume_tx) = registry.arm_after_replace_worker_insert_pause();
    let next = make(url);
    let reg_replace = Arc::clone(&registry);
    let old_id_bg = old_id.clone();
    let next_bg = Arc::clone(&next);
    let replace_handle = std::thread::spawn(move || reg_replace.replace(&old_id_bg, next_bg));

    inserted_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("replacement paused between workers.insert and supersession");
    assert!(
        registry.is_current_handle(&next),
        "successor must already be exposed in workers at the post-insert hook"
    );
    assert!(!registry.is_current_handle(&old));
    assert!(
        old_rt.try_liveness_lock().is_none(),
        "replacement must hold shared liveness_lock across workers.insert and supersession"
    );

    let mut wedged = pushed(1);
    wedged.engine_silence = Some(Duration::from_millis(5_000));
    wedged.reports_every_step = true;
    let push_done = Arc::new(AtomicBool::new(false));
    let (push_done_tx, push_done_rx) = mpsc::channel();
    let monitor_bg = Arc::clone(&monitor);
    let old_bg = Arc::clone(&old);
    let push_done_bg = Arc::clone(&push_done);
    let push_handle = std::thread::spawn(move || {
        monitor_bg.apply_pushed_load(&old_bg, 0, &wedged, Instant::now());
        push_done_bg.store(true, Ordering::Release);
        let _ = push_done_tx.send(());
    });

    let enter_deadline = Instant::now() + Duration::from_secs(5);
    while monitor.pushed_reports.try_lock().is_some() && !push_done.load(Ordering::Acquire) {
        assert!(
            Instant::now() < enter_deadline,
            "late push never entered apply_pushed_load"
        );
        std::thread::yield_now();
    }
    let completed_before_supersession =
        push_done_rx.recv_timeout(Duration::from_millis(50)).is_ok();

    let _ = insert_resume_tx.send(());
    assert!(
        replace_handle
            .join()
            .expect("same-backend replacement completes"),
        "same-backend replacement must succeed"
    );
    push_handle.join().expect("late push completes");

    let next_rt = next.runtime_state().expect("next runtime");
    assert!(Arc::ptr_eq(&old_rt, &next_rt));
    assert_eq!(
        next.stall_reason(),
        None,
        "late predecessor push after successor exposure must not re-wedge shared runtime"
    );
    assert!(
        !next_rt.engine_stalled(),
        "late predecessor push after successor exposure must not set engine_stalled"
    );
    assert!(
        !completed_before_supersession,
        "late predecessor push must stay blocked on liveness_lock until supersession completes"
    );
}

#[tokio::test]
async fn discarded_rank_64_load_record_does_not_preserve_predecessor_engine_stall() {
    use crate::identity::basic::RuntimeType;

    let (registry, monitor) = build_monitor();
    let url = "grpc://w-rank64-replace-stall:8000";
    let make = |rt_type: RuntimeType| -> Arc<dyn Worker> {
        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(url)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(rt_type)
                .health_config(crate::test_support::no_health_check())
                .build(),
        );
        w.set_status(WorkerStatus::Ready);
        w
    };

    let old = make(RuntimeType::Sglang);
    let old_id = registry.register(Arc::clone(&old)).unwrap();
    let old_rt = old.runtime_state().expect("old runtime");

    let mut wedged = pushed(1);
    wedged.engine_silence = Some(Duration::from_millis(5_000));
    wedged.reports_every_step = true;
    monitor.apply_pushed_load(&old, 0, &wedged, Instant::now());
    assert_eq!(old.stall_reason(), Some(StallReason::Wedged));
    assert!(old_rt.engine_stalled());

    let next = make(RuntimeType::Vllm);
    let (deindex_rx, deindex_resume_tx) = registry.arm_before_model_deindex_pause();
    let reg_replace = Arc::clone(&registry);
    let old_id_bg = old_id.clone();
    let next_bg = Arc::clone(&next);
    let replace_handle = std::thread::spawn(move || reg_replace.replace(&old_id_bg, next_bg));

    deindex_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("paused at before_model_deindex");
    assert!(registry.is_current_handle(&next));

    // Rank 64 on an unpinned worker marks pushed_loads live before value_bounds rejects it,
    // so it never reaches liveness::on_load_report.
    let healthy = pushed(0);
    monitor.apply_pushed_load(&next, 64, &healthy, Instant::now());
    assert!(old_rt.pushes_load_records());

    let _ = deindex_resume_tx.send(());
    assert!(
        replace_handle
            .join()
            .expect("engine-changing replacement completes"),
        "engine-changing replacement must succeed"
    );

    let next_rt = next.runtime_state().expect("next runtime");
    assert!(Arc::ptr_eq(&old_rt, &next_rt));
    assert!(
        !next_rt.engine_stalled(),
        "discarded rank-64 load record must not preserve predecessor's engine_stalled bit"
    );
    assert_eq!(
        next.stall_reason(),
        None,
        "discarded rank-64 load record must not leave replacement wedged"
    );
    assert!(next.published_available());
}

#[test]
fn incompatible_replacement_sweep_during_pre_deindex_pause_does_not_readmit_wedged_predecessor() {
    use std::sync::atomic::AtomicBool;

    use crate::{test_support::no_health_check, worker::RuntimeType};

    let registry = Arc::new(WorkerRegistry::new());
    let old_worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://wedge-deindex:9100")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Sglang)
            .health_config(no_health_check())
            .model(ModelCard::new("m-old"))
            .build(),
    );
    old_worker.set_status(WorkerStatus::Ready);
    assert!(old_worker.is_available());
    let id = registry.register(Arc::clone(&old_worker)).unwrap();
    let old_rt = old_worker.runtime_state().unwrap();
    old_rt.note_load_record();
    liveness::on_load_report(
        &old_worker,
        Some(&old_rt),
        0,
        Some(liveness::budgets().wedge),
        true,
        None,
    );
    assert_eq!(old_worker.stall_reason(), Some(StallReason::Wedged));
    assert!(old_rt.engine_stalled());
    assert_eq!(old_rt.tracked_load(), 0);
    assert!(!old_worker.is_available());

    let new_worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://wedge-deindex:9100")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Mlx)
            .health_config(no_health_check())
            .model(ModelCard::new("m-new"))
            .build(),
    );

    let (reached_rx, resume_tx) = registry.arm_before_model_deindex_pause();
    let reg_replace = Arc::clone(&registry);
    let id_replace = id.clone();
    let new_replace = Arc::clone(&new_worker);
    let replace_thread =
        std::thread::spawn(move || assert!(reg_replace.replace(&id_replace, new_replace)));

    reached_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("replacement paused before model deindex");

    assert!(old_rt.engine_stalled());
    assert_eq!(
        registry
            .get_workers_filtered(Some("m-old"), None, None, None, false)
            .len(),
        1,
        "predecessor is still indexed under m-old during pre-deindex pause"
    );

    let base_refs = registry.mutation_lock_strong_count(&id);
    let swept = Arc::new(AtomicBool::new(false));
    let reg_sweep = Arc::clone(&registry);
    let swept_flag = Arc::clone(&swept);
    let sweep_thread = std::thread::spawn(move || {
        sweep_liveness_once(&reg_sweep);
        swept_flag.store(true, Ordering::Release);
    });
    let deadline = Instant::now() + Duration::from_secs(5);
    while !swept.load(Ordering::Acquire) && registry.mutation_lock_strong_count(&id) <= base_refs {
        assert!(
            Instant::now() < deadline,
            "liveness sweep did not queue behind paused replacement lock"
        );
        std::thread::yield_now();
    }

    let pre_deindex_swept = swept.load(Ordering::Acquire);
    let pre_deindex_stall = old_worker.stall_reason();
    let pre_deindex_available = old_worker.is_available();

    resume_tx.send(()).expect("resume replacement");
    replace_thread.join().expect("replacement completes");
    sweep_thread.join().expect("sweep completes");

    assert_eq!(
        pre_deindex_stall,
        Some(StallReason::Wedged),
        "sweep during pre-deindex pause must not clear Wedged on still-indexed predecessor"
    );
    assert!(
        !pre_deindex_available,
        "sweep during pre-deindex pause must not readmit still-indexed predecessor"
    );
    assert!(
        !pre_deindex_swept,
        "liveness sweep must serialize behind replacement during pre-deindex pause"
    );
    assert!(
        !old_rt.engine_stalled(),
        "replacement clears retired engine_stalled after model deindex"
    );
    assert_eq!(
        new_worker.stall_reason(),
        None,
        "completed engine-changing replacement clears retired engine-stalled Wedged"
    );

    // Pile-wedged predecessor (engine_stalled == false) drained by replacement's fresh activity:
    // with_current_worker must still serialize sweep and skip the retired predecessor.
    let pile_old: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://wedge-deindex-pile:9100")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Sglang)
            .health_config(no_health_check())
            .model(ModelCard::new("m-pile-old"))
            .build(),
    );
    pile_old.set_status(WorkerStatus::Ready);
    let pile_id = registry.register(Arc::clone(&pile_old)).unwrap();
    let pile_rt = pile_old.runtime_state().unwrap();
    pile_old.engine_activity().unwrap().note_tracked_started();
    pile_old.set_stall(Some(StallReason::Wedged));
    assert!(!pile_rt.engine_stalled());
    assert_eq!(pile_rt.tracked_load(), 1);

    let pile_new: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://wedge-deindex-pile:9100")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Mlx)
            .health_config(no_health_check())
            .model(ModelCard::new("m-pile-new"))
            .build(),
    );
    let (reached_rx, resume_tx) = registry.arm_before_model_deindex_pause();
    let reg_replace = Arc::clone(&registry);
    let id_replace = pile_id.clone();
    let new_replace = Arc::clone(&pile_new);
    let replace_thread =
        std::thread::spawn(move || assert!(reg_replace.replace(&id_replace, new_replace)));
    reached_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("pile replacement paused before model deindex");
    assert_eq!(pile_rt.tracked_load(), 0);

    let base_refs = registry.mutation_lock_strong_count(&pile_id);
    let swept = Arc::new(AtomicBool::new(false));
    let reg_sweep = Arc::clone(&registry);
    let swept_flag = Arc::clone(&swept);
    let sweep_thread = std::thread::spawn(move || {
        sweep_liveness_once(&reg_sweep);
        swept_flag.store(true, Ordering::Release);
    });
    let deadline = Instant::now() + Duration::from_secs(5);
    while !swept.load(Ordering::Acquire)
        && registry.mutation_lock_strong_count(&pile_id) <= base_refs
    {
        assert!(
            Instant::now() < deadline,
            "liveness sweep did not queue behind paused pile replacement lock"
        );
        std::thread::yield_now();
    }
    let pre_deindex_swept = swept.load(Ordering::Acquire);
    let pre_deindex_stall = pile_old.stall_reason();
    resume_tx.send(()).expect("resume pile replacement");
    replace_thread.join().expect("pile replacement completes");
    sweep_thread.join().expect("pile sweep completes");

    assert!(!pre_deindex_swept);
    assert_eq!(pre_deindex_stall, Some(StallReason::Wedged));
    assert_eq!(
        pile_new.stall_reason(),
        Some(StallReason::Wedged),
        "retired predecessor skipped by with_current_worker must not clear shared Wedged"
    );

    sweep_liveness_once(&registry);
    assert_eq!(
        pile_new.stall_reason(),
        None,
        "subsequent sweep on live drained MLX replacement clears inherited Wedged"
    );
}
