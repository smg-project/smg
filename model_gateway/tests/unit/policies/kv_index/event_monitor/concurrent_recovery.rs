use std::{
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc,
    },
    thread,
    time::Duration,
};

use dashmap::DashMap;
use kv_index::{compute_request_content_hashes, ContentHash};
use openai_protocol::{
    worker::{ConnectionMode, HealthCheckConfig, RuntimeType, WorkerStatus, WorkerType},
    UNKNOWN_MODEL_ID,
};
use parking_lot::{Condvar, Mutex};
use smg_grpc_client::common_proto::{
    kv_cache_event, KvBlock, KvBlocksRemoved, KvBlocksStored, KvCacheCleared, KvCacheEvent,
    KvEventBatch, KvSnapshotChunk,
};
use smg_worker::{
    identity::basic::Worker,
    kv_events::{
        batch_facts, batch_rank,
        port::{BatchFacts, BatchOutcome, KvCursor, KvEventSink, ResyncReason},
        KvEventCollector, KvEventFeed, KvEventHost, SubscriptionKind,
    },
    test_support::{Script, ScriptedEngine},
};
use tokio::{sync::Notify, task, time::timeout};
use tonic::Status;

use super::super::{
    index_sink::{IndexSink, OpenRow, RowId},
    KvEventMonitor, KvIndex,
};
use crate::{
    policies::{CacheAwareConfig, CacheAwarePolicy, LoadBalancingPolicy, SelectWorkerInfo},
    routers::grpc::backend_client::BasicWorkerBuilder,
};

const BLOCK_SIZE: usize = 4;
const READER_THREADS: usize = 4;
const MIN_READS_PER_PHASE: usize = 64;
const MAX_SIBLING_YIELDS: usize = 10_000;
const VIRTUAL_WAIT_LIMIT: Duration = Duration::from_secs(30);

struct GateState {
    generation: usize,
    arrived: usize,
    checkpoint_seq: usize,
    checkpoint_acked: usize,
}

/// Abortable barrier and writer-driven reader checkpoint gate so any panic unwinds immediately.
struct PhaseGate {
    participants: usize,
    aborted: AtomicBool,
    checkpoint_seq: AtomicUsize,
    state: Mutex<GateState>,
    cvar: Condvar,
}

impl PhaseGate {
    fn new(participants: usize) -> Self {
        Self {
            participants,
            aborted: AtomicBool::new(false),
            checkpoint_seq: AtomicUsize::new(0),
            state: Mutex::new(GateState {
                generation: 0,
                arrived: 0,
                checkpoint_seq: 0,
                checkpoint_acked: 0,
            }),
            cvar: Condvar::new(),
        }
    }

    fn abort(&self) {
        self.aborted.store(true, Ordering::Release);
        let _guard = self.state.lock();
        self.cvar.notify_all();
    }

    fn is_aborted(&self) -> bool {
        self.aborted.load(Ordering::Acquire)
    }

    fn checkpoint_seq(&self) -> usize {
        self.checkpoint_seq.load(Ordering::Acquire)
    }

    /// Blocks until every reader starts and completes a lookup after this call, or the gate aborts.
    fn checkpoint_and_wait(&self) -> bool {
        let reader_count = self.participants - 1;
        let mut state = self.state.lock();
        if self.is_aborted() {
            return false;
        }
        state.checkpoint_seq += 1;
        state.checkpoint_acked = 0;
        let target = state.checkpoint_seq;
        self.checkpoint_seq.store(target, Ordering::Release);
        while state.checkpoint_acked < reader_count && !self.is_aborted() {
            self.cvar.wait(&mut state);
        }
        !self.is_aborted()
    }

    fn ack_checkpoint(&self, seq: usize) {
        let reader_count = self.participants - 1;
        let mut state = self.state.lock();
        if state.checkpoint_seq == seq {
            state.checkpoint_acked += 1;
            if state.checkpoint_acked == reader_count {
                self.cvar.notify_all();
            }
        }
    }

    fn wait(&self) -> bool {
        let mut state = self.state.lock();
        if self.is_aborted() {
            return false;
        }
        let generation = state.generation;
        state.arrived += 1;
        if state.arrived == self.participants {
            state.arrived = 0;
            state.generation += 1;
            self.cvar.notify_all();
            return true;
        }
        while state.generation == generation && !self.is_aborted() {
            self.cvar.wait(&mut state);
        }
        !self.is_aborted()
    }
}

struct ScopeAbortGuard<'a> {
    gate: &'a PhaseGate,
    disarmed: bool,
}

impl<'a> ScopeAbortGuard<'a> {
    fn new(gate: &'a PhaseGate) -> Self {
        Self {
            gate,
            disarmed: false,
        }
    }

    fn disarm(&mut self) {
        self.disarmed = true;
    }
}

impl Drop for ScopeAbortGuard<'_> {
    fn drop(&mut self) {
        if !self.disarmed {
            self.gate.abort();
        }
    }
}

struct PhaseMonotonicity {
    seen: Vec<(u32, u32)>,
}

impl PhaseMonotonicity {
    fn new() -> Self {
        Self { seen: Vec::new() }
    }

    fn observe(
        &mut self,
        reader_id: usize,
        phase: usize,
        old_score: u32,
        new_score: u32,
        label: &str,
    ) {
        if let Some(&(prev_old, prev_new)) = self.seen.last() {
            assert!(
                old_score <= prev_old,
                "{label} reader {reader_id} phase {phase}: old score increased {prev_old} -> {old_score}"
            );
            assert!(
                new_score >= prev_new,
                "{label} reader {reader_id} phase {phase}: new score decreased {prev_new} -> {new_score}"
            );
            if (old_score, new_score) == (prev_old, prev_new) {
                return;
            }
        }
        self.seen.push((old_score, new_score));
    }

    fn assert_trajectory(
        &self,
        reader_id: usize,
        phase: usize,
        required: &[(u32, u32)],
        label: &str,
    ) {
        assert_eq!(
            self.seen.first().copied(),
            required.first().copied(),
            "{label} reader {reader_id} phase {phase}: unexpected initial scores; seen={:?}",
            self.seen
        );
        assert_eq!(
            self.seen.last().copied(),
            required.last().copied(),
            "{label} reader {reader_id} phase {phase}: unexpected final scores; seen={:?}",
            self.seen
        );
        let mut cursor = 0;
        for &pair in &self.seen {
            if cursor < required.len() && pair == required[cursor] {
                cursor += 1;
            }
        }
        assert_eq!(
            cursor,
            required.len(),
            "{label} reader {reader_id} phase {phase}: missing checkpoint states; required={required:?}, seen={:?}",
            self.seen
        );
    }
}

/// Runs synchronized reader/writer phases with abort guards before the first spawn and inside
/// every worker so any panic unwinds immediately without deadlocking on a barrier.
fn run_scoped_phases<R, V, W, A>(
    reader_count: usize,
    phase_count: usize,
    reader_step: R,
    reader_verify: V,
    mut writer_phase: W,
    mut after_phase: A,
) where
    R: Fn(usize, usize, &mut PhaseMonotonicity) + Sync,
    V: Fn(usize, usize, &PhaseMonotonicity) + Sync,
    W: FnMut(usize, &PhaseGate),
    A: FnMut(usize),
{
    let gate = PhaseGate::new(reader_count + 1);
    let phase_done = AtomicUsize::new(0);

    thread::scope(|scope| {
        let mut scope_guard = ScopeAbortGuard::new(&gate);
        for reader_id in 0..reader_count {
            let gate_ref = &gate;
            let phase_done_ref = &phase_done;
            let step = &reader_step;
            let verify = &reader_verify;
            scope.spawn(move || {
                let mut worker_guard = ScopeAbortGuard::new(gate_ref);
                let mut last_acked_cp = 0_usize;
                for phase in 0..phase_count {
                    if !gate_ref.wait() {
                        return;
                    }
                    let mut mono = PhaseMonotonicity::new();
                    let mut reads = 0_usize;
                    loop {
                        if gate_ref.is_aborted() {
                            return;
                        }
                        let observed_cp = gate_ref.checkpoint_seq();
                        step(reader_id, phase, &mut mono);
                        reads += 1;
                        if observed_cp > last_acked_cp {
                            last_acked_cp = observed_cp;
                            gate_ref.ack_checkpoint(observed_cp);
                        }
                        if phase_done_ref.load(Ordering::Acquire) > phase
                            && reads >= MIN_READS_PER_PHASE
                        {
                            break;
                        }
                    }
                    if gate_ref.is_aborted() {
                        return;
                    }
                    verify(reader_id, phase, &mono);
                    if !gate_ref.wait() {
                        return;
                    }
                }
                worker_guard.disarm();
            });
        }

        for phase in 0..phase_count {
            if !gate.wait() {
                break;
            }
            if !gate.checkpoint_and_wait() {
                break;
            }
            writer_phase(phase, &gate);
            if !gate.checkpoint_and_wait() {
                break;
            }
            phase_done.store(phase + 1, Ordering::Release);
            if !gate.wait() {
                break;
            }
            after_phase(phase);
        }
        scope_guard.disarm();
    });
}

fn kv_block(id: u32) -> KvBlock {
    KvBlock {
        block_hash: i64::from(id),
        token_ids: (0..BLOCK_SIZE as u32)
            .map(|offset| id * 16 + offset)
            .collect(),
        block_size: BLOCK_SIZE as i32,
        ..Default::default()
    }
}

fn prompt_tokens(ids: &[u32]) -> Vec<u32> {
    ids.iter()
        .flat_map(|&id| (0..BLOCK_SIZE as u32).map(move |offset| id * 16 + offset))
        .collect()
}

fn prompt_hashes(tokens: &[u32]) -> Vec<ContentHash> {
    compute_request_content_hashes(tokens, BLOCK_SIZE)
}

fn stored_event(parent: Option<u32>, ids: &[u32]) -> KvCacheEvent {
    KvCacheEvent {
        event_id: 0,
        data: Some(kv_cache_event::Data::Stored(KvBlocksStored {
            blocks: ids.iter().map(|&id| kv_block(id)).collect(),
            parent_block_hash: parent.map(i64::from),
            ..Default::default()
        })),
    }
}

fn removed_event(ids: &[u32]) -> KvCacheEvent {
    KvCacheEvent {
        event_id: 0,
        data: Some(kv_cache_event::Data::Removed(KvBlocksRemoved {
            block_hashes: ids.iter().map(|&id| i64::from(id)).collect(),
            ..Default::default()
        })),
    }
}

fn cleared_event() -> KvCacheEvent {
    KvCacheEvent {
        event_id: 0,
        data: Some(kv_cache_event::Data::Cleared(KvCacheCleared::default())),
    }
}

fn event_batch(sequence: u64, dp_rank: Option<i32>, events: Vec<KvCacheEvent>) -> KvEventBatch {
    KvEventBatch {
        sequence_number: sequence,
        dp_rank,
        events,
        ..Default::default()
    }
}

fn snapshot_batch(
    sequence: u64,
    dp_rank: Option<i32>,
    chunk_index: u32,
    chunk_count: u32,
    total_blocks: u64,
    events: Vec<KvCacheEvent>,
) -> KvEventBatch {
    KvEventBatch {
        sequence_number: sequence,
        dp_rank,
        events,
        snapshot: Some(KvSnapshotChunk {
            index: chunk_index,
            count: chunk_count,
            blocks: total_blocks,
            unknown_before: 0,
        }),
        ..Default::default()
    }
}

fn admit(sink: &IndexSink, id: RowId, batch: &KvEventBatch) -> BatchOutcome {
    let rank = batch_rank(batch).expect("valid test rank");
    sink.admit(id, rank, batch_facts(batch), batch)
}

fn ready_grpc_worker(url: &str, dp: Option<(usize, usize)>) -> Arc<dyn Worker> {
    let mut builder = BasicWorkerBuilder::new(url)
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::TokenSpeed)
        .health_config(HealthCheckConfig {
            disable_health_check: true,
            ..Default::default()
        });
    if let Some((rank, size)) = dp {
        builder = builder.dp_config(rank, size);
    }
    let worker = builder.build();
    worker.set_status(WorkerStatus::Ready);
    Arc::new(worker)
}

fn setup_policy(index: &Arc<KvIndex>, workers: &[Arc<dyn Worker>]) -> CacheAwarePolicy {
    let monitor = Arc::new(KvEventMonitor::new());
    monitor.set_index(UNKNOWN_MODEL_ID, Arc::clone(index));
    monitor.set_block_size(UNKNOWN_MODEL_ID, BLOCK_SIZE);
    let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
        cache_threshold: 0.0,
        eviction_interval_secs: 0,
        block_size: BLOCK_SIZE,
        ..Default::default()
    });
    policy.init_workers(workers);
    policy.set_kv_event_monitor(Some(monitor));
    policy
}

fn score_of(index: &KvIndex, hashes: &[ContentHash], worker_id: u32) -> u32 {
    index
        .find_matches(hashes, false)
        .scores
        .get(&worker_id)
        .copied()
        .unwrap_or(0)
}

fn select_tokens(policy: &CacheAwarePolicy, workers: &[Arc<dyn Worker>], tokens: &[u32]) -> usize {
    policy
        .select_worker(
            workers,
            &SelectWorkerInfo {
                tokens: Some(tokens),
                ..Default::default()
            },
        )
        .expect("healthy pool selects a worker")
}

struct PairHarness {
    index: Arc<KvIndex>,
    sink: Arc<IndexSink>,
    _row_a: Arc<OpenRow>,
    _row_b: Arc<OpenRow>,
    row_a_id: RowId,
    row_b_id: RowId,
    workers: Vec<Arc<dyn Worker>>,
    policy: CacheAwarePolicy,
    id_a: u32,
    id_b: u32,
}

impl PairHarness {
    fn new(url_a: &str, url_b: &str) -> Self {
        let index = Arc::new(KvIndex::chain());
        let sink = Arc::new(IndexSink::new(Arc::new(DashMap::new())));
        let worker_a = ready_grpc_worker(url_a, None);
        let worker_b = ready_grpc_worker(url_b, None);
        let (row_a, row_a_id) = sink
            .open(
                Arc::clone(&index),
                UNKNOWN_MODEL_ID,
                worker_a.url(),
                None,
                None,
            )
            .expect("intern worker A")
            .into_feed();
        let (row_b, row_b_id) = sink
            .open(
                Arc::clone(&index),
                UNKNOWN_MODEL_ID,
                worker_b.url(),
                None,
                None,
            )
            .expect("intern worker B")
            .into_feed();
        let id_a = index.worker_id(worker_a.url()).expect("worker A id");
        let id_b = index.worker_id(worker_b.url()).expect("worker B id");
        let workers = vec![worker_a, worker_b];
        let policy = setup_policy(&index, &workers);
        Self {
            index,
            sink,
            _row_a: row_a,
            _row_b: row_b,
            row_a_id,
            row_b_id,
            workers,
            policy,
            id_a,
            id_b,
        }
    }
}

#[test]
fn concurrent_readers_during_gap_replay_never_stall_and_converge() {
    let pair = PairHarness::new(
        "grpc://concurrent-gap-a:9000",
        "grpc://concurrent-gap-b:9000",
    );

    let ctrl_tokens = prompt_tokens(&[900, 901, 902, 903]);
    let ctrl_hashes = prompt_hashes(&ctrl_tokens);
    assert_eq!(
        admit(
            &pair.sink,
            pair.row_b_id,
            &event_batch(1, None, vec![stored_event(None, &[900, 901, 902, 903])]),
        ),
        BatchOutcome::Applied
    );

    let chains: [[u32; 4]; 4] = [[1, 2, 3, 4], [1, 2, 5, 6], [1, 2, 7, 8], [1, 2, 9, 10]];
    let tokens: Vec<Vec<u32>> = chains.iter().map(|c| prompt_tokens(c)).collect();
    let hashes: Vec<Vec<ContentHash>> = tokens.iter().map(|t| prompt_hashes(t)).collect();

    assert_eq!(
        admit(
            &pair.sink,
            pair.row_a_id,
            &event_batch(1, None, vec![stored_event(None, &[1, 2, 3])]),
        ),
        BatchOutcome::Applied
    );
    assert_eq!(
        admit(
            &pair.sink,
            pair.row_a_id,
            &event_batch(2, None, vec![stored_event(Some(3), &[4])]),
        ),
        BatchOutcome::Applied
    );

    run_scoped_phases(
        READER_THREADS,
        3,
        |reader, phase, mono| {
            assert_eq!(score_of(&pair.index, &ctrl_hashes, pair.id_b), 4);
            assert_eq!(score_of(&pair.index, &ctrl_hashes, pair.id_a), 0);
            assert_eq!(select_tokens(&pair.policy, &pair.workers, &ctrl_tokens), 1);

            let old_score = score_of(&pair.index, &hashes[phase], pair.id_a);
            let new_score = score_of(&pair.index, &hashes[phase + 1], pair.id_a);
            mono.observe(reader, phase, old_score, new_score, "gap");
            assert_eq!(score_of(&pair.index, &hashes[phase + 1], pair.id_b), 0);
            assert_eq!(
                select_tokens(&pair.policy, &pair.workers, &tokens[phase + 1]),
                0
            );
        },
        |reader, phase, mono| {
            mono.assert_trajectory(reader, phase, &[(4, 2), (3, 2), (2, 2), (2, 4)], "gap");
        },
        |phase, gate| {
            let base_seq = 2 + (phase as u64) * 3;
            let evict_hi = chains[phase][3];
            let evict_lo = chains[phase][2];
            let store_new = [chains[phase + 1][2], chains[phase + 1][3]];

            assert_eq!(
                admit(
                    &pair.sink,
                    pair.row_a_id,
                    &event_batch(base_seq + 3, None, vec![stored_event(Some(2), &store_new)]),
                ),
                BatchOutcome::Gap {
                    expected: base_seq + 1,
                    received: base_seq + 3,
                }
            );
            assert_eq!(
                pair.sink.cursor(pair.row_a_id, 0),
                Some(KvCursor {
                    applied: base_seq,
                    replay_pending: true,
                    degraded: false,
                })
            );
            if !gate.checkpoint_and_wait() {
                return;
            }
            pair.sink.reconnected(pair.row_a_id);
            assert_eq!(
                admit(
                    &pair.sink,
                    pair.row_a_id,
                    &event_batch(base_seq + 1, None, vec![removed_event(&[evict_hi])]),
                ),
                BatchOutcome::Applied
            );
            if !gate.checkpoint_and_wait() {
                return;
            }
            assert_eq!(
                admit(
                    &pair.sink,
                    pair.row_a_id,
                    &event_batch(base_seq + 2, None, vec![removed_event(&[evict_lo])]),
                ),
                BatchOutcome::Applied
            );
            if !gate.checkpoint_and_wait() {
                return;
            }
            assert_eq!(
                admit(
                    &pair.sink,
                    pair.row_a_id,
                    &event_batch(base_seq + 3, None, vec![stored_event(Some(2), &store_new)]),
                ),
                BatchOutcome::Applied
            );
        },
        |phase| {
            let expected_seq = 5 + (phase as u64) * 3;
            assert_eq!(score_of(&pair.index, &hashes[phase], pair.id_a), 2);
            assert_eq!(score_of(&pair.index, &hashes[phase + 1], pair.id_a), 4);
            assert_eq!(pair.index.worker_block_count(pair.id_a), 4);
            assert_eq!(score_of(&pair.index, &ctrl_hashes, pair.id_b), 4);
            assert_eq!(
                select_tokens(&pair.policy, &pair.workers, &tokens[phase + 1]),
                0
            );
            assert_eq!(select_tokens(&pair.policy, &pair.workers, &ctrl_tokens), 1);
            assert_eq!(
                pair.sink.cursor(pair.row_a_id, 0),
                Some(KvCursor {
                    applied: expected_seq,
                    replay_pending: false,
                    degraded: false,
                })
            );
        },
    );

    pair.sink.removed(pair.row_a_id);
    pair.sink.removed(pair.row_b_id);
    assert_eq!(pair.index.current_size(), 0);
}

#[test]
fn concurrent_readers_during_publisher_restart_preserve_peer_and_drop_stale_blocks() {
    let pair = PairHarness::new(
        "grpc://concurrent-restart-a:9000",
        "grpc://concurrent-restart-b:9000",
    );

    let ctrl_tokens = prompt_tokens(&[910, 911, 912, 913]);
    let ctrl_hashes = prompt_hashes(&ctrl_tokens);
    assert_eq!(
        admit(
            &pair.sink,
            pair.row_b_id,
            &event_batch(1, None, vec![stored_event(None, &[910, 911, 912, 913])]),
        ),
        BatchOutcome::Applied
    );

    let incarnations: [[u32; 4]; 5] = [
        [100, 101, 102, 103],
        [200, 201, 202, 203],
        [300, 301, 302, 303],
        [400, 401, 402, 403],
        [500, 501, 502, 503],
    ];
    let tokens: Vec<Vec<u32>> = incarnations.iter().map(|c| prompt_tokens(c)).collect();
    let hashes: Vec<Vec<ContentHash>> = tokens.iter().map(|t| prompt_hashes(t)).collect();

    assert_eq!(
        admit(
            &pair.sink,
            pair.row_a_id,
            &event_batch(5, None, vec![stored_event(None, &incarnations[0])]),
        ),
        BatchOutcome::Applied
    );

    run_scoped_phases(
        READER_THREADS,
        4,
        |reader, phase, mono| {
            assert_eq!(score_of(&pair.index, &ctrl_hashes, pair.id_b), 4);
            assert_eq!(score_of(&pair.index, &ctrl_hashes, pair.id_a), 0);
            assert_eq!(select_tokens(&pair.policy, &pair.workers, &ctrl_tokens), 1);

            let old_score = score_of(&pair.index, &hashes[phase], pair.id_a);
            let new_score = score_of(&pair.index, &hashes[phase + 1], pair.id_a);
            mono.observe(reader, phase, old_score, new_score, "restart");
            assert_eq!(score_of(&pair.index, &hashes[phase + 1], pair.id_b), 0);
            let picked = select_tokens(&pair.policy, &pair.workers, &tokens[phase + 1]);
            if new_score > 0 {
                assert_eq!(picked, 0, "phase {phase} new={new_score} picked={picked}");
            }
        },
        |reader, phase, mono| {
            mono.assert_trajectory(reader, phase, &[(4, 0), (0, 0), (0, 2), (0, 4)], "restart");
        },
        |phase, gate| {
            let next = &incarnations[phase + 1];
            let restart_seq = if phase % 2 == 0 {
                // Sequence 0 under an advanced cursor signals a publisher restart on a live stream.
                0
            } else {
                // Fresh connection carrying a sequence below cursor (> 1) triggers restart via fresh flag.
                pair.sink.reconnected(pair.row_a_id);
                2
            };
            assert_eq!(
                admit(
                    &pair.sink,
                    pair.row_a_id,
                    &event_batch(restart_seq, None, vec![]),
                ),
                BatchOutcome::Applied
            );
            assert_eq!(pair.index.worker_block_count(pair.id_a), 0);
            if !gate.checkpoint_and_wait() {
                return;
            }
            assert_eq!(
                admit(
                    &pair.sink,
                    pair.row_a_id,
                    &event_batch(restart_seq + 1, None, vec![stored_event(None, &next[..2])]),
                ),
                BatchOutcome::Applied
            );
            if !gate.checkpoint_and_wait() {
                return;
            }
            assert_eq!(
                admit(
                    &pair.sink,
                    pair.row_a_id,
                    &event_batch(
                        restart_seq + 2,
                        None,
                        vec![stored_event(Some(next[1]), &[next[2]])],
                    ),
                ),
                BatchOutcome::Applied
            );
            assert_eq!(
                admit(
                    &pair.sink,
                    pair.row_a_id,
                    &event_batch(
                        restart_seq + 3,
                        None,
                        vec![stored_event(Some(next[2]), &[next[3]])],
                    ),
                ),
                BatchOutcome::Applied
            );
        },
        |phase| {
            let expected_seq = if phase % 2 == 0 { 3 } else { 5 };
            assert_eq!(score_of(&pair.index, &hashes[phase], pair.id_a), 0);
            assert_eq!(score_of(&pair.index, &hashes[phase + 1], pair.id_a), 4);
            assert_eq!(pair.index.worker_block_count(pair.id_a), 4);
            assert_eq!(score_of(&pair.index, &ctrl_hashes, pair.id_b), 4);
            assert_eq!(pair.index.worker_block_count(pair.id_b), 4);
            assert_eq!(
                select_tokens(&pair.policy, &pair.workers, &tokens[phase + 1]),
                0
            );
            assert_eq!(select_tokens(&pair.policy, &pair.workers, &ctrl_tokens), 1);
            assert_eq!(
                pair.sink.cursor(pair.row_a_id, 0),
                Some(KvCursor {
                    applied: expected_seq,
                    replay_pending: false,
                    degraded: false,
                })
            );
        },
    );

    pair.sink.removed(pair.row_a_id);
    pair.sink.removed(pair.row_b_id);
    assert_eq!(pair.index.current_size(), 0);
}

#[test]
fn concurrent_readers_during_single_dp_rank_restart_keep_sibling_rank_intact() {
    let engine = "grpc://concurrent-dp-restart:9000";
    let index = Arc::new(KvIndex::chain());
    let sink = Arc::new(IndexSink::new(Arc::new(DashMap::new())));
    let worker_r0 = ready_grpc_worker(engine, Some((0, 2)));
    let worker_r1 = ready_grpc_worker(engine, Some((1, 2)));

    let pending = sink.prepare_engine(engine);
    let (_row, row_id) = sink
        .open(
            Arc::clone(&index),
            UNKNOWN_MODEL_ID,
            worker_r0.url(),
            Some(0),
            Some(pending),
        )
        .expect("intern rank 0")
        .into_feed();
    assert!(!sink.enroll_member(engine, worker_r1.url(), Some(1)));

    let id_r0 = index.worker_id(worker_r0.url()).expect("rank 0 id");
    let id_r1 = index.worker_id(worker_r1.url()).expect("rank 1 id");
    let workers = vec![worker_r0, worker_r1];
    let policy = setup_policy(&index, &workers);

    let r1_tokens = prompt_tokens(&[800, 801, 802, 803]);
    let r1_hashes = prompt_hashes(&r1_tokens);
    assert_eq!(
        admit(
            &sink,
            row_id,
            &event_batch(5, Some(1), vec![stored_event(None, &[800, 801, 802, 803])]),
        ),
        BatchOutcome::Applied
    );

    let r0_chains: [[u32; 4]; 5] = [
        [510, 511, 512, 513],
        [520, 521, 522, 523],
        [530, 531, 532, 533],
        [540, 541, 542, 543],
        [550, 551, 552, 553],
    ];
    let r0_tokens: Vec<Vec<u32>> = r0_chains.iter().map(|c| prompt_tokens(c)).collect();
    let r0_hashes: Vec<Vec<ContentHash>> = r0_tokens.iter().map(|t| prompt_hashes(t)).collect();

    assert_eq!(
        admit(
            &sink,
            row_id,
            &event_batch(5, Some(0), vec![stored_event(None, &r0_chains[0])]),
        ),
        BatchOutcome::Applied
    );

    run_scoped_phases(
        READER_THREADS,
        4,
        |reader, phase, mono| {
            assert_eq!(score_of(&index, &r1_hashes, id_r1), 4);
            assert_eq!(score_of(&index, &r1_hashes, id_r0), 0);
            assert_eq!(select_tokens(&policy, &workers, &r1_tokens), 1);

            let old_score = score_of(&index, &r0_hashes[phase], id_r0);
            let new_score = score_of(&index, &r0_hashes[phase + 1], id_r0);
            mono.observe(reader, phase, old_score, new_score, "dp-restart");
            assert_eq!(score_of(&index, &r0_hashes[phase + 1], id_r1), 0);
            let picked = select_tokens(&policy, &workers, &r0_tokens[phase + 1]);
            if new_score > 0 {
                assert_eq!(picked, 0, "phase {phase} new={new_score} picked={picked}");
            }
        },
        |reader, phase, mono| {
            mono.assert_trajectory(
                reader,
                phase,
                &[(4, 0), (0, 0), (0, 2), (0, 4)],
                "dp-restart",
            );
        },
        |phase, gate| {
            let next = &r0_chains[phase + 1];
            let (dp_rank, restart_seq) = match phase {
                0 => (Some(0), 0),
                1 => (None, 1),
                2 => {
                    sink.reconnected(row_id);
                    (Some(0), 2)
                }
                _ => (Some(0), 0),
            };
            assert_eq!(
                admit(&sink, row_id, &event_batch(restart_seq, dp_rank, vec![])),
                BatchOutcome::Applied
            );
            assert_eq!(index.worker_block_count(id_r0), 0);
            if !gate.checkpoint_and_wait() {
                return;
            }
            assert_eq!(
                admit(
                    &sink,
                    row_id,
                    &event_batch(
                        restart_seq + 1,
                        Some(0),
                        vec![stored_event(None, &next[..2])],
                    ),
                ),
                BatchOutcome::Applied
            );
            if !gate.checkpoint_and_wait() {
                return;
            }
            assert_eq!(
                admit(
                    &sink,
                    row_id,
                    &event_batch(
                        restart_seq + 2,
                        Some(0),
                        vec![stored_event(Some(next[1]), &next[2..])],
                    ),
                ),
                BatchOutcome::Applied
            );
            assert_eq!(
                admit(
                    &sink,
                    row_id,
                    &event_batch(restart_seq + 3, Some(0), vec![])
                ),
                BatchOutcome::Applied
            );
        },
        |phase| {
            let expected_r0_seq = match phase {
                0 => 3,
                1 => 4,
                2 => 5,
                _ => 3,
            };
            assert_eq!(score_of(&index, &r0_hashes[phase], id_r0), 0);
            assert_eq!(score_of(&index, &r0_hashes[phase + 1], id_r0), 4);
            assert_eq!(index.worker_block_count(id_r0), 4);
            assert_eq!(score_of(&index, &r1_hashes, id_r1), 4);
            assert_eq!(index.worker_block_count(id_r1), 4);
            assert_eq!(select_tokens(&policy, &workers, &r0_tokens[phase + 1]), 0);
            assert_eq!(select_tokens(&policy, &workers, &r1_tokens), 1);
            assert_eq!(
                sink.cursor(row_id, 0),
                Some(KvCursor {
                    applied: expected_r0_seq,
                    replay_pending: false,
                    degraded: false,
                })
            );
            assert_eq!(
                sink.cursor(row_id, 1),
                Some(KvCursor {
                    applied: 5,
                    replay_pending: false,
                    degraded: false,
                })
            );
        },
    );

    sink.removed(row_id);
    assert_eq!(index.current_size(), 0);
}

#[test]
fn concurrent_readers_during_abandoned_and_replacement_snapshots_never_stall() {
    let pair = PairHarness::new(
        "grpc://concurrent-snap-a:9000",
        "grpc://concurrent-snap-b:9000",
    );

    let ctrl_tokens = prompt_tokens(&[920, 921, 922, 923]);
    let ctrl_hashes = prompt_hashes(&ctrl_tokens);
    assert_eq!(
        admit(
            &pair.sink,
            pair.row_b_id,
            &event_batch(1, None, vec![stored_event(None, &[920, 921, 922, 923])]),
        ),
        BatchOutcome::Applied
    );

    let live_tokens = prompt_tokens(&[600, 601, 602, 603]);
    let live_hashes = prompt_hashes(&live_tokens);
    let abandoned_tokens = prompt_tokens(&[610, 611]);
    let abandoned_hashes = prompt_hashes(&abandoned_tokens);
    let replaced_tokens = prompt_tokens(&[620, 621, 622, 623]);
    let replaced_hashes = prompt_hashes(&replaced_tokens);
    let post_live_tokens = prompt_tokens(&[620, 621, 622, 624]);
    let post_live_hashes = prompt_hashes(&post_live_tokens);

    assert_eq!(
        admit(
            &pair.sink,
            pair.row_a_id,
            &event_batch(1, None, vec![stored_event(None, &[600, 601, 602, 603])]),
        ),
        BatchOutcome::Applied
    );

    run_scoped_phases(
        READER_THREADS,
        3,
        |reader, phase, mono| {
            assert_eq!(score_of(&pair.index, &ctrl_hashes, pair.id_b), 4);
            assert_eq!(score_of(&pair.index, &ctrl_hashes, pair.id_a), 0);
            assert_eq!(select_tokens(&pair.policy, &pair.workers, &ctrl_tokens), 1);

            match phase {
                0 => {
                    let old_score = score_of(&pair.index, &live_hashes, pair.id_a);
                    let new_score = score_of(&pair.index, &abandoned_hashes, pair.id_a);
                    mono.observe(reader, phase, old_score, new_score, "snapshot");
                    let picked = select_tokens(&pair.policy, &pair.workers, &abandoned_tokens);
                    if new_score > 0 {
                        assert_eq!(picked, 0, "phase 0 new={new_score} picked={picked}");
                    }
                }
                1 => {
                    let old_score = score_of(&pair.index, &abandoned_hashes, pair.id_a);
                    let new_score = score_of(&pair.index, &replaced_hashes, pair.id_a);
                    mono.observe(reader, phase, old_score, new_score, "snapshot");
                    assert_eq!(score_of(&pair.index, &replaced_hashes, pair.id_b), 0);
                    let picked = select_tokens(&pair.policy, &pair.workers, &replaced_tokens);
                    if new_score > 0 {
                        assert_eq!(picked, 0, "phase 1 new={new_score} picked={picked}");
                    }
                }
                _ => {
                    let old_depth = score_of(&pair.index, &replaced_hashes, pair.id_a);
                    let new_depth = score_of(&pair.index, &post_live_hashes, pair.id_a);
                    mono.observe(reader, phase, old_depth, new_depth, "snapshot");
                    assert_eq!(
                        select_tokens(&pair.policy, &pair.workers, &post_live_tokens),
                        0
                    );
                }
            }
        },
        |reader, phase, mono| match phase {
            0 => mono.assert_trajectory(reader, phase, &[(4, 0), (0, 2)], "snapshot"),
            1 => mono.assert_trajectory(reader, phase, &[(2, 0), (0, 2), (0, 4)], "snapshot"),
            _ => mono.assert_trajectory(reader, phase, &[(4, 3), (3, 3), (3, 4)], "snapshot"),
        },
        |phase, gate| match phase {
            0 => {
                let partial_chunk0 = snapshot_batch(
                    10,
                    None,
                    0,
                    2,
                    4,
                    vec![cleared_event(), stored_event(None, &[610, 611])],
                );
                assert_eq!(
                    admit(&pair.sink, pair.row_a_id, &partial_chunk0),
                    BatchOutcome::Applied
                );
                if !gate.checkpoint_and_wait() {
                    return;
                }
                pair.sink
                    .resync(pair.row_a_id, None, ResyncReason::SnapshotAbandoned);
                assert_eq!(
                    pair.sink.cursor(pair.row_a_id, 0),
                    Some(KvCursor::default())
                );
            }
            1 => {
                let chunk0 = snapshot_batch(
                    20,
                    None,
                    0,
                    2,
                    4,
                    vec![cleared_event(), stored_event(None, &[620, 621])],
                );
                let chunk1 = snapshot_batch(
                    21,
                    None,
                    1,
                    2,
                    4,
                    vec![stored_event(Some(621), &[622, 623])],
                );
                assert_eq!(
                    admit(&pair.sink, pair.row_a_id, &chunk0),
                    BatchOutcome::Applied
                );
                if !gate.checkpoint_and_wait() {
                    return;
                }
                assert_eq!(
                    admit(&pair.sink, pair.row_a_id, &chunk1),
                    BatchOutcome::Applied
                );
            }
            _ => {
                assert_eq!(
                    admit(
                        &pair.sink,
                        pair.row_a_id,
                        &event_batch(22, None, vec![removed_event(&[623])]),
                    ),
                    BatchOutcome::Applied
                );
                if !gate.checkpoint_and_wait() {
                    return;
                }
                assert_eq!(
                    admit(
                        &pair.sink,
                        pair.row_a_id,
                        &event_batch(23, None, vec![stored_event(Some(622), &[624])]),
                    ),
                    BatchOutcome::Applied
                );
            }
        },
        |phase| match phase {
            0 => {
                assert_eq!(
                    pair.sink.cursor(pair.row_a_id, 0),
                    Some(KvCursor::default())
                );
                assert_eq!(score_of(&pair.index, &live_hashes, pair.id_a), 0);
                assert_eq!(score_of(&pair.index, &abandoned_hashes, pair.id_a), 2);
                assert_eq!(pair.index.worker_block_count(pair.id_a), 2);
                assert_eq!(score_of(&pair.index, &ctrl_hashes, pair.id_b), 4);
            }
            1 => {
                assert_eq!(
                    pair.sink.cursor(pair.row_a_id, 0),
                    Some(KvCursor {
                        applied: 21,
                        replay_pending: false,
                        degraded: false,
                    })
                );
                assert_eq!(score_of(&pair.index, &abandoned_hashes, pair.id_a), 0);
                assert_eq!(score_of(&pair.index, &replaced_hashes, pair.id_a), 4);
                assert_eq!(pair.index.worker_block_count(pair.id_a), 4);
                assert_eq!(
                    select_tokens(&pair.policy, &pair.workers, &replaced_tokens),
                    0
                );
                assert_eq!(select_tokens(&pair.policy, &pair.workers, &ctrl_tokens), 1);
            }
            _ => {
                assert_eq!(
                    pair.sink.cursor(pair.row_a_id, 0),
                    Some(KvCursor {
                        applied: 23,
                        replay_pending: false,
                        degraded: false,
                    })
                );
                assert_eq!(score_of(&pair.index, &replaced_hashes, pair.id_a), 3);
                assert_eq!(score_of(&pair.index, &post_live_hashes, pair.id_a), 4);
                assert_eq!(pair.index.worker_block_count(pair.id_a), 4);
                assert_eq!(
                    select_tokens(&pair.policy, &pair.workers, &post_live_tokens),
                    0
                );
                assert_eq!(select_tokens(&pair.policy, &pair.workers, &ctrl_tokens), 1);
            }
        },
    );

    pair.sink.removed(pair.row_a_id);
    pair.sink.removed(pair.row_b_id);
    assert_eq!(pair.index.current_size(), 0);
}

struct CoopRow {
    inner: Arc<OpenRow>,
    in_snapshot: Arc<AtomicBool>,
    snapshot_done: Arc<AtomicBool>,
    snapshot_started: Arc<Notify>,
    updated: Arc<Notify>,
}

impl KvEventSink for CoopRow {
    type Batch = KvEventBatch;
    type Id = RowId;

    fn admit(&self, id: RowId, rank: u16, facts: BatchFacts, batch: &KvEventBatch) -> BatchOutcome {
        if let Some(chunk) = &batch.snapshot {
            if chunk.index == 0 {
                self.in_snapshot.store(true, Ordering::Release);
                self.snapshot_started.notify_one();
            }
        }
        let outcome = self.inner.admit(id, rank, facts, batch);
        if let Some(chunk) = &batch.snapshot {
            if chunk.index + 1 == chunk.count {
                self.in_snapshot.store(false, Ordering::Release);
                self.snapshot_done.store(true, Ordering::Release);
            }
        }
        self.updated.notify_waiters();
        outcome
    }

    fn reconnected(&self, id: RowId) {
        self.inner.reconnected(id);
        self.updated.notify_waiters();
    }

    fn resync(&self, id: RowId, rank: Option<u16>, reason: ResyncReason) {
        if reason == ResyncReason::SnapshotAbandoned {
            self.in_snapshot.store(false, Ordering::Release);
        }
        self.inner.resync(id, rank, reason);
        self.updated.notify_waiters();
    }

    fn cursor(&self, id: RowId, rank: u16) -> Option<KvCursor> {
        self.inner.cursor(id, rank)
    }

    fn removed(&self, id: RowId) {
        self.in_snapshot.store(false, Ordering::Release);
        self.inner.removed(id);
    }

    fn block_size(&self, model: &str) -> Option<u32> {
        self.inner.block_size(model)
    }

    fn set_block_size(&self, model: &str, size: u32) {
        self.inner.set_block_size(model, size);
    }
}

struct CoopHost {
    index: Arc<KvIndex>,
    sink: Arc<IndexSink>,
    row_id: Mutex<Option<RowId>>,
    in_snapshot: Arc<AtomicBool>,
    snapshot_done: Arc<AtomicBool>,
    snapshot_started: Arc<Notify>,
    updated: Arc<Notify>,
}

impl CoopHost {
    fn new() -> Self {
        Self {
            index: Arc::new(KvIndex::chain()),
            sink: Arc::new(IndexSink::new(Arc::new(DashMap::new()))),
            row_id: Mutex::new(None),
            in_snapshot: Arc::new(AtomicBool::new(false)),
            snapshot_done: Arc::new(AtomicBool::new(false)),
            snapshot_started: Arc::new(Notify::new()),
            updated: Arc::new(Notify::new()),
        }
    }

    fn cursor(&self, rank: u16) -> Option<KvCursor> {
        let id = (*self.row_id.lock())?;
        self.sink.cursor(id, rank)
    }

    async fn wait_for(&self, what: &str, mut condition: impl FnMut(&Self) -> bool) {
        timeout(VIRTUAL_WAIT_LIMIT, async {
            loop {
                let notified = self.updated.notified();
                tokio::pin!(notified);
                notified.as_mut().enable();
                if condition(self) {
                    return;
                }
                notified.await;
            }
        })
        .await
        .unwrap_or_else(|_| panic!("timed out waiting for {what}"));
    }
}

impl KvEventHost for CoopHost {
    type Sink = CoopRow;
    type Ticket = Arc<KvIndex>;

    fn enroll(&self, _worker: &Arc<dyn Worker>, _model: &str) -> Arc<KvIndex> {
        Arc::clone(&self.index)
    }

    fn open(
        &self,
        ticket: Arc<KvIndex>,
        worker: &Arc<dyn Worker>,
        model: &str,
    ) -> Option<KvEventFeed<CoopRow>> {
        let (inner, id) = self
            .sink
            .open(ticket, model, worker.url(), worker.dp_rank(), None)
            .ok()?
            .into_feed();
        *self.row_id.lock() = Some(id);
        self.updated.notify_waiters();
        let feed = Arc::new(CoopRow {
            inner,
            in_snapshot: Arc::clone(&self.in_snapshot),
            snapshot_done: Arc::clone(&self.snapshot_done),
            snapshot_started: Arc::clone(&self.snapshot_started),
            updated: Arc::clone(&self.updated),
        });
        Some((feed, id))
    }
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn snapshot_recovery_yields_cooperatively_on_current_thread_runtime() {
    const CHUNK_COUNT: u32 = 512;
    const SNAPSHOT_START_SEQ: u64 = 101;
    const FINAL_LIVE_SEQ: u64 = SNAPSHOT_START_SEQ + CHUNK_COUNT as u64;

    let pre_drop = event_batch(1, None, vec![stored_event(None, &[1, 2])]);
    let mut recovery_stream: Vec<Result<KvEventBatch, Status>> =
        Vec::with_capacity(CHUNK_COUNT as usize + 1);
    for idx in 0..CHUNK_COUNT {
        let block_id = 10_000 + idx;
        let mut events = Vec::with_capacity(2);
        if idx == 0 {
            events.push(cleared_event());
        }
        events.push(stored_event(None, &[block_id]));
        recovery_stream.push(Ok(snapshot_batch(
            SNAPSHOT_START_SEQ + u64::from(idx),
            None,
            idx,
            CHUNK_COUNT,
            u64::from(CHUNK_COUNT),
            events,
        )));
    }
    recovery_stream.push(Ok(event_batch(
        FINAL_LIVE_SEQ,
        None,
        vec![stored_event(Some(10_000 + CHUNK_COUNT - 1), &[20_000])],
    )));

    let engine = ScriptedEngine::new(Script::Sequence(vec![
        Script::Stream(vec![Ok(pre_drop), Err(Status::unavailable("drop"))]),
        Script::Refuse(Status::out_of_range("expired cursor")),
        Script::StreamOpen(recovery_stream),
        Script::Open,
    ]));

    let worker_url = "grpc://coop-snapshot-recovery:9000";
    let worker = engine.worker(worker_url);
    let host = Arc::new(CoopHost::new());
    let collector = KvEventCollector::new(Arc::clone(&host));

    let in_snapshot = Arc::clone(&host.in_snapshot);
    let snapshot_done = Arc::clone(&host.snapshot_done);
    let snapshot_started = Arc::clone(&host.snapshot_started);
    #[expect(
        clippy::disallowed_methods,
        reason = "sibling task is awaited before the test returns"
    )]
    let sibling = tokio::spawn(async move {
        snapshot_started.notified().await;
        let mut ticks = 0_usize;
        for _ in 0..MAX_SIBLING_YIELDS {
            if snapshot_done.load(Ordering::Acquire) {
                break;
            }
            if in_snapshot.load(Ordering::Acquire) {
                ticks += 1;
            }
            task::yield_now().await;
        }
        ticks
    });

    collector
        .on_worker_added(&worker, SubscriptionKind::Events)
        .await;

    host.wait_for("multi-chunk snapshot and live tail to converge", |h| {
        h.cursor(0)
            .is_some_and(|cursor| cursor.applied == FINAL_LIVE_SEQ)
    })
    .await;

    let sibling_ticks = timeout(VIRTUAL_WAIT_LIMIT, sibling)
        .await
        .expect("sibling task completes promptly")
        .expect("sibling task does not panic");
    assert!(
        host.snapshot_done.load(Ordering::Acquire),
        "multi-chunk snapshot must finish before convergence"
    );
    assert!(
        sibling_ticks > 0 && sibling_ticks < MAX_SIBLING_YIELDS,
        "snapshot ingestion must yield cooperatively without starving or spinning sibling (ticks={sibling_ticks})"
    );

    assert_eq!(
        host.cursor(0),
        Some(KvCursor {
            applied: FINAL_LIVE_SEQ,
            replay_pending: false,
            degraded: false,
        })
    );
    let worker_id = host.index.worker_id(worker_url).expect("worker interned");
    assert_eq!(
        host.index.worker_block_count(worker_id),
        CHUNK_COUNT as usize + 1
    );
    assert_eq!(
        score_of(
            &host.index,
            &prompt_hashes(&prompt_tokens(&[1, 2])),
            worker_id,
        ),
        0
    );
    assert_eq!(
        score_of(
            &host.index,
            &prompt_hashes(&prompt_tokens(&[10_000])),
            worker_id,
        ),
        1
    );
    assert_eq!(
        score_of(
            &host.index,
            &prompt_hashes(&prompt_tokens(&[10_000 + CHUNK_COUNT - 1, 20_000])),
            worker_id,
        ),
        2
    );

    collector.on_worker_removed(worker_url).await;
    assert_eq!(host.index.current_size(), 0);
}
