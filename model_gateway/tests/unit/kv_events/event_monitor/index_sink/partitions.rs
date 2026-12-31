use std::{collections::HashMap, sync::Arc, time::Duration};

use async_trait::async_trait;
use kv_index::ReferenceIndexer;
use metrics_exporter_prometheus::PrometheusBuilder;
use parking_lot::Mutex;
use smg_grpc_client::common_proto::{kv_cache_event, KvEventBatch};
use smg_worker::{
    connection::engine::{
        AdminAnswer, EngineConnection, EngineConnector, HealthAnswer, LoadRecordStream, ZmqLink,
    },
    identity::basic::{ConnectionMode, Worker},
    kv_events::{
        port::{KvCursor, ResyncReason},
        KvEventCollector, SubscriptionKind,
    },
    test_support::{no_health_check, Script, ScriptedEngine},
    worker::{ProfileOptions, RuntimeType, WorkerLoadResponse, WorkerType},
};
use tokio::{sync::Notify, time::Instant as VirtualInstant};
use tonic::Status;

use super::{
    connection_reset::{
        apply_to_reference, assert_matches_reference, assert_replay_recovered, content_hash,
        event_batch, removed_event, replay_batches, snapshot_chunks, stored_event, TestHost,
    },
    series_value,
};
use crate::routers::grpc::backend_client::BasicWorkerBuilder;

const VIRTUAL_WAIT_LIMIT: Duration = Duration::from_secs(120);
const SUBSCRIBE_DEADLINE: Duration = Duration::from_secs(2);
const RECONNECT_INITIAL_STEP: Duration = Duration::from_millis(100);
const RECONNECT_FLOOR: Duration = Duration::from_millis(50);
const RECONNECT_CAP: Duration = Duration::from_secs(5);

fn assert_snapshot_wire_shape(chunks: &[KvEventBatch], first_seq: u64) {
    assert!(
        matches!(
            chunks[0]
                .events
                .first()
                .and_then(|event| event.data.as_ref()),
            Some(kv_cache_event::Data::Cleared(_))
        ),
        "snapshot chunk 0 must open with KvCacheCleared"
    );
    let seqs: Vec<u64> = chunks.iter().map(|chunk| chunk.sequence_number).collect();
    let expected: Vec<u64> = (first_seq..first_seq + chunks.len() as u64).collect();
    assert_eq!(
        seqs, expected,
        "snapshot chunks must carry consecutive sequence stamps"
    );
}

#[derive(Clone, Copy, Debug)]
enum PartitionPhase {
    Initial,
    Partitioned {
        until: VirtualInstant,
        hung_once: bool,
        last_hung: bool,
    },
    Healed,
}

#[derive(Debug)]
struct PartitionState {
    phase: PartitionPhase,
    attempts: Vec<(u64, VirtualInstant)>,
    hangs: usize,
    refusals: usize,
    post_heal_calls: usize,
    floor_violation: Option<String>,
}

#[derive(Clone, Debug)]
struct PartitionEngine {
    pre_partition: ScriptedEngine,
    post_heal: ScriptedEngine,
    partition_duration: Duration,
    post_heal_pauses: Vec<(usize, Arc<Notify>)>,
    state: Arc<Mutex<PartitionState>>,
}

impl PartitionEngine {
    fn new(
        pre_partition: Script,
        post_heal: Script,
        partition_duration: Duration,
        post_heal_pauses: Vec<(usize, Arc<Notify>)>,
    ) -> Self {
        Self {
            pre_partition: ScriptedEngine::new(pre_partition),
            post_heal: ScriptedEngine::new(post_heal),
            partition_duration,
            post_heal_pauses,
            state: Arc::new(Mutex::new(PartitionState {
                phase: PartitionPhase::Initial,
                attempts: Vec::new(),
                hangs: 0,
                refusals: 0,
                post_heal_calls: 0,
                floor_violation: None,
            })),
        }
    }

    fn worker(&self, url: &str) -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check())
                .engine_connector(Arc::new(self.clone()))
                .build(),
        )
    }

    fn attempts(&self) -> Vec<(u64, VirtualInstant)> {
        self.state.lock().attempts.clone()
    }

    fn hangs(&self) -> usize {
        self.state.lock().hangs
    }

    fn refusals(&self) -> usize {
        self.state.lock().refusals
    }

    fn floor_violation(&self) -> Option<String> {
        self.state.lock().floor_violation.clone()
    }
}

enum SubscribeAction {
    PrePartition,
    Hang,
    Refuse,
    PostHeal(usize),
}

#[async_trait]
impl EngineConnection for PartitionEngine {
    fn carries_admin_calls(&self) -> bool {
        false
    }

    fn is_alive(&self) -> bool {
        true
    }

    async fn health_answer(&self) -> Result<HealthAnswer, Status> {
        self.pre_partition.health_answer().await
    }

    async fn get_loads(&self) -> Result<WorkerLoadResponse, Status> {
        self.pre_partition.get_loads().await
    }

    async fn flush_cache(&self, timeout_s: f32) -> Result<AdminAnswer, Status> {
        self.pre_partition.flush_cache(timeout_s).await
    }

    async fn start_profile(&self, options: &ProfileOptions) -> Result<AdminAnswer, Status> {
        self.pre_partition.start_profile(options).await
    }

    async fn stop_profile(&self) -> Result<AdminAnswer, Status> {
        self.pre_partition.stop_profile().await
    }

    async fn model_labels(&self) -> Result<HashMap<String, String>, Status> {
        self.pre_partition.model_labels().await
    }

    async fn server_labels(&self) -> Result<HashMap<String, String>, Status> {
        self.pre_partition.server_labels().await
    }

    async fn subscribe_kv_events(
        &self,
        start_seq: u64,
    ) -> Result<tonic::Streaming<KvEventBatch>, Status> {
        let now = VirtualInstant::now();
        let action = {
            let mut state = self.state.lock();
            if let PartitionPhase::Partitioned { last_hung, .. } = state.phase {
                if let Some(&(_, prev_at)) = state.attempts.last() {
                    let gap = now.saturating_duration_since(prev_at);
                    let min_gap = if last_hung {
                        SUBSCRIBE_DEADLINE + RECONNECT_FLOOR
                    } else {
                        RECONNECT_FLOOR
                    };
                    if gap < min_gap {
                        let attempt = state.attempts.len();
                        state.floor_violation.get_or_insert_with(|| {
                            format!(
                                "reconnect gap {gap:?} fell below minimum {min_gap:?} on attempt {attempt}"
                            )
                        });
                        return Err(Status::unimplemented("reconnect floor violated"));
                    }
                }
            }
            state.attempts.push((start_seq, now));
            match state.phase {
                PartitionPhase::Initial => {
                    state.phase = PartitionPhase::Partitioned {
                        until: now + self.partition_duration,
                        hung_once: false,
                        last_hung: false,
                    };
                    SubscribeAction::PrePartition
                }
                PartitionPhase::Partitioned {
                    until, hung_once, ..
                } if now < until => {
                    if hung_once {
                        state.phase = PartitionPhase::Partitioned {
                            until,
                            hung_once: true,
                            last_hung: false,
                        };
                        state.refusals += 1;
                        SubscribeAction::Refuse
                    } else {
                        state.phase = PartitionPhase::Partitioned {
                            until,
                            hung_once: true,
                            last_hung: true,
                        };
                        state.hangs += 1;
                        SubscribeAction::Hang
                    }
                }
                PartitionPhase::Partitioned { .. } | PartitionPhase::Healed => {
                    state.phase = PartitionPhase::Healed;
                    let index = state.post_heal_calls;
                    state.post_heal_calls += 1;
                    SubscribeAction::PostHeal(index)
                }
            }
        };
        match action {
            SubscribeAction::PrePartition => {
                self.pre_partition.subscribe_kv_events(start_seq).await
            }
            SubscribeAction::Hang => std::future::pending().await,
            SubscribeAction::Refuse => Err(Status::unavailable("network partition")),
            SubscribeAction::PostHeal(index) => {
                if let Some((_, notify)) = self
                    .post_heal_pauses
                    .iter()
                    .find(|(pause_at, _)| *pause_at == index)
                {
                    notify.notified().await;
                }
                self.post_heal.subscribe_kv_events(start_seq).await
            }
        }
    }

    async fn subscribe_load_records(&self) -> Result<LoadRecordStream, Status> {
        self.pre_partition.subscribe_load_records().await
    }
}

#[async_trait]
impl EngineConnector for PartitionEngine {
    async fn connect_grpc(
        &self,
        _base_url: &str,
        _runtime: RuntimeType,
    ) -> Result<Arc<dyn EngineConnection>, smg_worker::worker::EngineConnectError> {
        Ok(Arc::new(self.clone()))
    }

    async fn connect_zmq(&self, _link: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
        Ok(Arc::new(self.clone()))
    }

    async fn dial_grpc(&self, _base_url: &str, _timeout: Duration) -> Result<(), String> {
        Ok(())
    }
}

async fn wait_for_partition(
    host: &TestHost,
    engine: &PartitionEngine,
    what: &str,
    mut condition: impl FnMut(&TestHost) -> bool,
) {
    host.wait_for_within(VIRTUAL_WAIT_LIMIT, what, |h| {
        if let Some(violation) = engine.floor_violation() {
            panic!("{violation}");
        }
        condition(h)
    })
    .await;
}

fn assert_partition_backoff_schedule(
    attempts: &[(u64, VirtualInstant)],
    partition_duration: Duration,
    min_healed: usize,
    max_healed: usize,
) -> usize {
    assert!(!attempts.is_empty(), "expected subscribe attempts");
    let start = attempts[0].1;
    let healed_index = attempts
        .iter()
        .position(|(_, at)| at.saturating_duration_since(start) >= partition_duration)
        .unwrap_or_else(|| {
            panic!("expected an attempt at or past {partition_duration:?}, saw {attempts:?}")
        });
    assert!(
        (min_healed..=max_healed).contains(&healed_index),
        "expected healed attempt in {min_healed}..={max_healed} across {partition_duration:?}, got {healed_index}: {attempts:?}"
    );
    let actual: Vec<Duration> = attempts[..=healed_index]
        .windows(2)
        .map(|pair| pair[1].1.saturating_duration_since(pair[0].1))
        .collect();
    let mut step = RECONNECT_INITIAL_STEP;
    for (index, &gap) in actual.iter().enumerate() {
        let deadline = if index == 1 {
            SUBSCRIBE_DEADLINE
        } else {
            Duration::ZERO
        };
        let floor = deadline + step / 2;
        let ceiling = deadline + step;
        assert!(
            (floor..=ceiling).contains(&gap),
            "partition retry gap {index} ({gap:?}) outside [{floor:?}, {ceiling:?}]: {actual:?}"
        );
        step = step.saturating_mul(2).min(RECONNECT_CAP);
    }
    let outage = attempts[healed_index].1.saturating_duration_since(start);
    assert!(
        outage >= partition_duration,
        "virtual outage must span at least {partition_duration:?}, saw {outage:?}"
    );
    healed_index
}

/// A 5-second virtual-time partition retries across the hung subscribe deadline and
/// jittered backoff ramp, then replays missed evictions and stores from cursor 3
/// without degrading the rank or leaking pre-partition runs.
#[tokio::test(start_paused = true)]
async fn five_second_partition_recovers_via_replay_cursor_without_degrading() {
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = Arc::new(recorder.handle());
    let _guard = metrics::set_default_local_recorder(&recorder);

    let batches = replay_batches();

    let engine = PartitionEngine::new(
        Script::Stream(vec![
            Ok(batches[0].clone()),
            Ok(batches[1].clone()),
            Ok(batches[2].clone()),
            Err(Status::unavailable("partition")),
        ]),
        Script::StreamOpen(vec![
            Ok(batches[3].clone()),
            Ok(batches[4].clone()),
            Ok(batches[5].clone()),
        ]),
        Duration::from_secs(5),
        Vec::new(),
    );

    let worker_url = "grpc://partition-5s-replay:9000";
    let worker_label = format!("worker=\"{worker_url}\"");
    let worker = engine.worker(worker_url);

    let host = Arc::new(TestHost::new(Arc::clone(&handle), worker_label.clone()));
    let collector = KvEventCollector::new(Arc::clone(&host));
    collector
        .on_worker_added(&worker, SubscriptionKind::Events)
        .await;

    wait_for_partition(&host, &engine, "replayed batches through seq 6", |h| {
        h.cursor(0).is_some_and(|cursor| cursor.applied == 6)
    })
    .await;

    assert_eq!(engine.floor_violation(), None);
    let attempts = engine.attempts();
    let healed_index = assert_partition_backoff_schedule(&attempts, Duration::from_secs(5), 5, 6);
    assert_eq!(attempts.len(), healed_index + 1);
    assert_eq!(engine.hangs(), 1, "first post-drop attempt hangs");
    assert_eq!(
        engine.refusals(),
        healed_index - 2,
        "refusals span the 5s partition after the hung attempt"
    );
    assert_eq!(attempts[0].0, 0, "initial subscribe starts at cursor 0");
    assert!(
        attempts[1..].iter().all(|(seq, _)| *seq == 3),
        "all partition and recovery attempts must resume from cursor 3: {attempts:?}"
    );

    assert_eq!(host.applied_at(3), (5, Some(3), Some(5.0)));
    assert_eq!(host.applied_at(4), (3, Some(4), Some(3.0)));
    assert_eq!(host.applied_at(6), (6, Some(6), Some(6.0)));
    assert_eq!(
        series_value(&handle, "smg_kv_index_blocks", &[&worker_label]),
        Some(6.0)
    );

    assert_replay_recovered(&host, worker_url, &batches);

    collector.on_worker_removed(worker_url).await;
    assert_eq!(host.index().current_size(), 0);
    let cleared_stats = host.index().chain_stats().expect("chain index stats");
    assert_eq!(cleared_stats.blocks_live, 0);
    assert_eq!(cleared_stats.runs_live, 0);
    assert_eq!(cleared_stats.runs_died, 4);
}

/// A 60-second virtual-time partition follows the full jittered backoff ramp up to
/// the 5s cap, clears pre-partition blocks on `OutOfRange` and resubscribes immediately at
/// cursor 0, then recovers cleanly from a 2-chunk complete snapshot plus live batch 1001.
#[tokio::test(start_paused = true)]
async fn sixty_second_partition_recovers_via_out_of_range_resync_and_snapshot() {
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = Arc::new(recorder.handle());
    let _guard = metrics::set_default_local_recorder(&recorder);

    let [b1, b2, b3, ..] = replay_batches();
    let snapshot = snapshot_chunks(
        1000,
        &[
            vec![stored_event(None, &[20, 21])],
            vec![stored_event(None, &[30]), stored_event(Some(30), &[31])],
        ],
        4,
        0,
    );
    assert_snapshot_wire_shape(&snapshot, 999);
    let live_1001 = event_batch(
        1001,
        vec![
            removed_event(&[31]),
            stored_event(Some(30), &[32]),
            stored_event(Some(21), &[22, 23]),
        ],
    );

    let engine = PartitionEngine::new(
        Script::Stream(vec![
            Ok(b1),
            Ok(b2),
            Ok(b3),
            Err(Status::unavailable("partition")),
        ]),
        Script::Sequence(vec![
            Script::Refuse(Status::out_of_range("cursor evicted")),
            Script::StreamOpen(vec![
                Ok(snapshot[0].clone()),
                Ok(snapshot[1].clone()),
                Ok(live_1001.clone()),
            ]),
        ]),
        Duration::from_secs(60),
        Vec::new(),
    );

    let worker_url = "grpc://partition-60s-resync:9000";
    let worker_label = format!("worker=\"{worker_url}\"");
    let worker = engine.worker(worker_url);

    let host = Arc::new(TestHost::new(Arc::clone(&handle), worker_label.clone()));
    let collector = KvEventCollector::new(Arc::clone(&host));
    collector
        .on_worker_added(&worker, SubscriptionKind::Events)
        .await;

    wait_for_partition(&host, &engine, "snapshot and live seq 1001", |h| {
        h.cursor(0).is_some_and(|cursor| cursor.applied == 1001)
    })
    .await;

    assert_eq!(engine.floor_violation(), None);
    let attempts = engine.attempts();
    let healed_index =
        assert_partition_backoff_schedule(&attempts, Duration::from_secs(60), 17, 28);
    assert_eq!(attempts.len(), healed_index + 2);
    assert_eq!(engine.hangs(), 1, "first post-drop attempt hangs");
    assert_eq!(
        engine.refusals(),
        healed_index - 2,
        "refusals span the 60s partition after the hung attempt"
    );
    assert_eq!(attempts[0].0, 0, "initial subscribe starts at cursor 0");
    assert!(
        attempts[1..=healed_index].iter().all(|(seq, _)| *seq == 3),
        "partition retries and out-of-range check must send cursor 3"
    );
    let (rejected_seq, rejected_at) = attempts[healed_index];
    let (zero_cursor_seq, zero_cursor_at) = attempts[healed_index + 1];
    assert_eq!(rejected_seq, 3);
    assert_eq!(
        zero_cursor_seq, 0,
        "post-resync snapshot subscribe must start from cursor 0"
    );
    assert_eq!(
        zero_cursor_at, rejected_at,
        "OutOfRange resync must resubscribe from cursor 0 without sleeping"
    );

    assert!(
        host.resync_snapshots().contains(&(
            ResyncReason::OutOfRange,
            0,
            0,
            Some(KvCursor::default()),
            Some(0.0),
        )),
        "OutOfRange resync must clear blocks, runs, and block gauge before snapshot delivery"
    );
    assert_eq!(host.applied_at(3), (5, Some(3), Some(5.0)));
    assert_eq!(host.applied_at(1000), (4, Some(1000), Some(4.0)));
    assert_eq!(host.applied_at(1001), (6, Some(1001), Some(6.0)));
    assert_eq!(
        series_value(&handle, "smg_kv_index_blocks", &[&worker_label]),
        Some(6.0)
    );

    let worker_id = host.index().worker_id(worker_url).expect("worker interned");
    let mut reference = ReferenceIndexer::new();
    for batch in [&snapshot[0], &snapshot[1], &live_1001] {
        apply_to_reference(&mut reference, worker_id, batch);
    }

    let pre_partition_a = vec![content_hash(1), content_hash(2), content_hash(3)];
    let pre_partition_b = vec![content_hash(10), content_hash(11)];
    let evicted_snapshot = vec![content_hash(30), content_hash(31)];
    let live_chain_a = vec![
        content_hash(20),
        content_hash(21),
        content_hash(22),
        content_hash(23),
    ];
    let live_chain_b = vec![content_hash(30), content_hash(32)];

    assert!(reference.find_matches(&pre_partition_a).is_empty());
    assert!(reference.find_matches(&pre_partition_b).is_empty());
    assert_eq!(
        reference.find_matches(&evicted_snapshot).get(&worker_id),
        Some(&1)
    );
    assert_eq!(
        reference.find_matches(&live_chain_a).get(&worker_id),
        Some(&4)
    );
    assert_eq!(
        reference.find_matches(&live_chain_b).get(&worker_id),
        Some(&2)
    );
    assert_matches_reference(
        host.index(),
        &reference,
        worker_id,
        &[
            pre_partition_a,
            pre_partition_b,
            evicted_snapshot,
            live_chain_a,
            live_chain_b,
        ],
    );

    assert_eq!(host.index().entry_count(), 6);
    let stats = host.index().chain_stats().expect("chain index stats");
    assert_eq!(stats.blocks_live, 7);
    assert_eq!(stats.runs_live, 3);
    assert_eq!(stats.runs_died, 2);

    assert_eq!(
        host.cursor(0),
        Some(KvCursor {
            applied: 1001,
            replay_pending: false,
            degraded: false,
            publisher_incarnation: 0,
        })
    );
    assert!(!host.is_rank_degraded(0));
    assert_eq!(host.degraded_ranks(), 0);
    assert_eq!(
        series_value(&handle, "smg_kv_event_degraded_ranks", &[&worker_label]),
        Some(0.0)
    );
    assert_eq!(
        series_value(
            &handle,
            "smg_kv_event_resyncs_total",
            &[&worker_label, "reason=\"out_of_range\""],
        ),
        Some(1.0)
    );
    assert_eq!(
        series_value(
            &handle,
            "smg_kv_event_resyncs_total",
            &[&worker_label, "reason=\"snapshot\""],
        ),
        Some(1.0)
    );

    collector.on_worker_removed(worker_url).await;
    assert_eq!(host.index().current_size(), 0);
    let cleared_stats = host.index().chain_stats().expect("chain index stats");
    assert_eq!(cleared_stats.blocks_live, 0);
    assert_eq!(cleared_stats.runs_live, 0);
    assert_eq!(cleared_stats.runs_died, 5);
}

/// After a 60-second partition and `OutOfRange` resync, a transient refusal grows the backoff
/// step to 200ms before a partial snapshot marks the rank degraded and resets it to 100ms.
/// Rejecting the refresh cursor with `OutOfRange` clears degraded state and retries at
/// cursor 0 immediately, where a complete snapshot plus live batch finishes recovery.
#[tokio::test(start_paused = true)]
async fn sixty_second_partition_partial_snapshot_stays_degraded_until_out_of_range_resync() {
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = Arc::new(recorder.handle());
    let _guard = metrics::set_default_local_recorder(&recorder);

    let [b1, b2, b3, ..] = replay_batches();
    let partial_snapshot = snapshot_chunks(
        1000,
        &[
            vec![stored_event(None, &[40])],
            vec![stored_event(Some(40), &[41])],
        ],
        2,
        4,
    );
    assert_snapshot_wire_shape(&partial_snapshot, 999);
    let complete_snapshot = snapshot_chunks(
        1006,
        &[
            vec![stored_event(None, &[50, 51])],
            vec![stored_event(Some(51), &[52])],
        ],
        3,
        0,
    );
    assert_snapshot_wire_shape(&complete_snapshot, 1005);
    let live_1007 = event_batch(1007, vec![stored_event(Some(52), &[53])]);
    let release_refresh = Arc::new(Notify::new());
    let release_complete = Arc::new(Notify::new());

    let engine = PartitionEngine::new(
        Script::Stream(vec![
            Ok(b1),
            Ok(b2),
            Ok(b3),
            Err(Status::unavailable("partition")),
        ]),
        Script::Sequence(vec![
            Script::Refuse(Status::out_of_range("cursor evicted")),
            Script::Refuse(Status::unavailable("still settling")),
            Script::Stream(vec![
                Ok(partial_snapshot[0].clone()),
                Ok(partial_snapshot[1].clone()),
                Err(Status::unavailable("stream refresh")),
            ]),
            Script::Refuse(Status::out_of_range("partial snapshot cursor expired")),
            Script::StreamOpen(vec![
                Ok(complete_snapshot[0].clone()),
                Ok(complete_snapshot[1].clone()),
                Ok(live_1007.clone()),
            ]),
        ]),
        Duration::from_secs(60),
        vec![
            (3, Arc::clone(&release_refresh)),
            (4, Arc::clone(&release_complete)),
        ],
    );

    let worker_url = "grpc://partition-60s-degraded:9000";
    let worker_label = format!("worker=\"{worker_url}\"");
    let worker = engine.worker(worker_url);

    let host = Arc::new(TestHost::new(Arc::clone(&handle), worker_label.clone()));
    let collector = KvEventCollector::new(Arc::clone(&host));
    collector
        .on_worker_added(&worker, SubscriptionKind::Events)
        .await;

    wait_for_partition(&host, &engine, "partial snapshot through seq 1000", |h| {
        h.cursor(0).is_some_and(|cursor| cursor.applied == 1000)
    })
    .await;

    assert!(
        host.resync_snapshots().contains(&(
            ResyncReason::OutOfRange,
            0,
            0,
            Some(KvCursor::default()),
            Some(0.0),
        )),
        "OutOfRange resync must clear pre-partition blocks before partial snapshot"
    );
    assert_eq!(host.applied_at(3), (5, Some(3), Some(5.0)));
    assert_eq!(host.applied_at(1000), (2, Some(1000), Some(2.0)));
    assert_eq!(
        series_value(&handle, "smg_kv_index_blocks", &[&worker_label]),
        Some(2.0)
    );
    assert_eq!(
        host.cursor(0),
        Some(KvCursor {
            applied: 1000,
            replay_pending: false,
            degraded: true,
            publisher_incarnation: 0,
        })
    );
    assert!(host.is_rank_degraded(0));
    assert_eq!(host.degraded_ranks(), 1);
    assert_eq!(
        series_value(&handle, "smg_kv_event_degraded_ranks", &[&worker_label]),
        Some(1.0)
    );
    let partial_stats = host.index().chain_stats().expect("chain index stats");
    assert_eq!(partial_stats.blocks_live, 2);
    assert_eq!(partial_stats.runs_live, 1);
    assert_eq!(partial_stats.runs_died, 2);

    let worker_id = host.index().worker_id(worker_url).expect("worker interned");
    let mut reference = ReferenceIndexer::new();
    for batch in [&partial_snapshot[0], &partial_snapshot[1]] {
        apply_to_reference(&mut reference, worker_id, batch);
    }
    let pre_partition = vec![content_hash(1), content_hash(2), content_hash(3)];
    let partial_chain = vec![content_hash(40), content_hash(41)];
    assert_matches_reference(
        host.index(),
        &reference,
        worker_id,
        &[pre_partition.clone(), partial_chain.clone()],
    );

    release_refresh.notify_one();
    wait_for_partition(
        &host,
        &engine,
        "second OutOfRange resync clears degraded state",
        |h| {
            h.resync_snapshots()
                .iter()
                .filter(|snapshot| snapshot.0 == ResyncReason::OutOfRange)
                .count()
                == 2
        },
    )
    .await;

    assert_eq!(host.cursor(0), Some(KvCursor::default()));
    assert!(!host.is_rank_degraded(0));
    assert_eq!(host.degraded_ranks(), 0);
    assert_eq!(
        series_value(&handle, "smg_kv_event_degraded_ranks", &[&worker_label]),
        Some(0.0)
    );
    assert_eq!(
        series_value(&handle, "smg_kv_index_blocks", &[&worker_label]),
        Some(0.0)
    );
    assert_eq!(host.index().current_size(), 0);
    assert_eq!(host.index().entry_count(), 0);
    let resynced_stats = host.index().chain_stats().expect("chain index stats");
    assert_eq!(resynced_stats.blocks_live, 0);
    assert_eq!(resynced_stats.runs_live, 0);
    assert_eq!(resynced_stats.runs_died, 3);

    release_complete.notify_one();
    wait_for_partition(&host, &engine, "complete snapshot and live seq 1007", |h| {
        h.cursor(0).is_some_and(|cursor| cursor.applied == 1007)
    })
    .await;

    assert_eq!(engine.floor_violation(), None);
    let attempts = engine.attempts();
    let healed_index =
        assert_partition_backoff_schedule(&attempts, Duration::from_secs(60), 17, 28);
    assert_eq!(attempts.len(), healed_index + 5);
    assert_eq!(engine.hangs(), 1, "first post-drop attempt hangs");
    assert_eq!(
        engine.refusals(),
        healed_index - 2,
        "refusals span the 60s partition after the hung attempt"
    );
    let (rejected_seq, rejected_at) = attempts[healed_index];
    let (settling_seq, settling_at) = attempts[healed_index + 1];
    let (partial_seq, partial_at) = attempts[healed_index + 2];
    let (refresh_rejected_seq, refresh_rejected_at) = attempts[healed_index + 3];
    let (complete_zero_seq, complete_zero_at) = attempts[healed_index + 4];
    assert_eq!(rejected_seq, 3);
    assert_eq!(settling_seq, 0);
    assert_eq!(
        settling_at, rejected_at,
        "OutOfRange resync must resubscribe from cursor 0 without sleeping"
    );
    assert_eq!(partial_seq, 0);
    let post_resync_wait = partial_at.saturating_duration_since(settling_at);
    assert!(
        (RECONNECT_FLOOR..=RECONNECT_INITIAL_STEP).contains(&post_resync_wait),
        "post-OutOfRange refusal must wait in [{RECONNECT_FLOOR:?}, {RECONNECT_INITIAL_STEP:?}], got {post_resync_wait:?}"
    );
    assert_eq!(refresh_rejected_seq, 1000);
    let post_snapshot_wait = refresh_rejected_at.saturating_duration_since(partial_at);
    assert!(
        (RECONNECT_FLOOR..=RECONNECT_INITIAL_STEP).contains(&post_snapshot_wait),
        "applied partial snapshot must reset grown 200ms step back into [{RECONNECT_FLOOR:?}, {RECONNECT_INITIAL_STEP:?}], got {post_snapshot_wait:?}"
    );
    assert_eq!(complete_zero_seq, 0);
    assert_eq!(
        complete_zero_at, refresh_rejected_at,
        "second OutOfRange resync must retry from cursor 0 without sleeping"
    );
    assert_eq!(
        host.resync_snapshots()
            .iter()
            .filter(|snapshot| {
                **snapshot
                    == (
                        ResyncReason::OutOfRange,
                        0,
                        0,
                        Some(KvCursor::default()),
                        Some(0.0),
                    )
            })
            .count(),
        2
    );

    assert_eq!(host.applied_at(1006), (3, Some(1006), Some(3.0)));
    assert_eq!(host.applied_at(1007), (4, Some(1007), Some(4.0)));
    assert_eq!(
        series_value(&handle, "smg_kv_index_blocks", &[&worker_label]),
        Some(4.0)
    );

    for batch in [&complete_snapshot[0], &complete_snapshot[1], &live_1007] {
        apply_to_reference(&mut reference, worker_id, batch);
    }
    let complete_chain = vec![
        content_hash(50),
        content_hash(51),
        content_hash(52),
        content_hash(53),
    ];
    assert_matches_reference(
        host.index(),
        &reference,
        worker_id,
        &[pre_partition, partial_chain, complete_chain],
    );

    let stats = host.index().chain_stats().expect("chain index stats");
    assert_eq!(stats.blocks_live, 4);
    assert_eq!(stats.runs_live, 1);
    assert_eq!(stats.runs_died, 3);

    assert_eq!(
        host.cursor(0),
        Some(KvCursor {
            applied: 1007,
            replay_pending: false,
            degraded: false,
            publisher_incarnation: 0,
        })
    );
    assert!(!host.is_rank_degraded(0));
    assert_eq!(host.degraded_ranks(), 0);
    assert_eq!(
        series_value(&handle, "smg_kv_event_degraded_ranks", &[&worker_label]),
        Some(0.0)
    );
    assert_eq!(
        series_value(
            &handle,
            "smg_kv_event_resyncs_total",
            &[&worker_label, "reason=\"out_of_range\""],
        ),
        Some(2.0)
    );
    assert_eq!(
        series_value(
            &handle,
            "smg_kv_event_resyncs_total",
            &[&worker_label, "reason=\"snapshot\""],
        ),
        Some(2.0)
    );
    assert_eq!(
        series_value(
            &handle,
            "smg_kv_event_stream_errors_total",
            &[&worker_label, "error=\"unavailable\""],
        ),
        Some(2.0)
    );

    collector.on_worker_removed(worker_url).await;
    assert_eq!(host.index().current_size(), 0);
    let cleared_stats = host.index().chain_stats().expect("chain index stats");
    assert_eq!(cleared_stats.blocks_live, 0);
    assert_eq!(cleared_stats.runs_live, 0);
    assert_eq!(cleared_stats.runs_died, 4);
}
