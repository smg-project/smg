use std::{collections::HashMap, sync::mpsc};

use futures::{stream, StreamExt as _};
use tonic::{
    codec::{BufferSettings, EncodeBody},
    codegen::http::StatusCode,
    Streaming,
};
use tonic_prost::{ProstDecoder, ProstEncoder};

use super::*;

const RUNS: Duration = Duration::from_secs(10);
const STAYS: Duration = Duration::from_millis(100);
/// The sequence number of the batch that [`round_calls`] expects to be admitted in place.
const IN_PLACE: u64 = 2;

/// A sink's calls in order, each with whether a task ran meanwhile.
type Calls = Vec<(&'static str, bool)>;

/// Inside each call it spawns a task and waits for it, and notes whether the task ran meanwhile.
struct ProbingSink {
    wait: Duration,
    /// Without it `resync` returns at once and is noted as `false`, so only `admit` is probed.
    probes_resync: bool,
    /// The sequence number of a batch whose probe waits [`STAYS`] instead of `wait`.
    in_place: Option<u64>,
    calls: Mutex<Calls>,
}

impl ProbingSink {
    fn probe(&self, call: &'static str, wait: Duration) {
        let (answer, answered) = mpsc::channel();
        #[expect(
            clippy::disallowed_methods,
            reason = "the task answers the sink, which waits for it"
        )]
        tokio::spawn(async move { answer.send(()).ok() });
        let ran = answered.recv_timeout(wait).is_ok();
        self.calls.lock().unwrap().push((call, ran));
    }
}

impl KvEventSink for ProbingSink {
    type Batch = KvEventBatch;
    type Id = u8;

    fn admit(&self, _: u8, _: u16, facts: BatchFacts, _: &KvEventBatch) -> BatchOutcome {
        let in_place = self.in_place == Some(facts.sequence);
        self.probe("admit", if in_place { STAYS } else { self.wait });
        BatchOutcome::Applied
    }

    fn resync(&self, _: u8, _: Option<u16>, reason: ResyncReason) {
        if self.probes_resync {
            self.probe(reason.as_str(), self.wait);
        } else {
            self.calls.lock().unwrap().push((reason.as_str(), false));
        }
    }

    fn reconnected(&self, _: u8) {}

    fn cursor(&self, _: u8, _: u16) -> Option<KvCursor> {
        None
    }

    fn removed(&self, _: u8) {}

    fn block_size(&self, _: &str) -> Option<u32> {
        None
    }

    fn set_block_size(&self, _: &str, _: u32) {}
}

/// The sink's calls for `batch` on a stream of its own. A later chunk of a snapshot finds the
/// snapshot open.
pub(super) async fn probed_calls(batch: KvEventBatch, wait: Duration) -> Calls {
    calls_of(batch, wait, true).await
}

async fn calls_of(batch: KvEventBatch, wait: Duration, probes_resync: bool) -> Calls {
    let sink = Arc::new(ProbingSink {
        wait,
        probes_resync,
        in_place: None,
        calls: Mutex::default(),
    });
    let mut open = open_before(&batch);
    let drained = Arc::clone(&sink);
    // The drain is a task of the worker thread, as in a host.
    #[expect(
        clippy::disallowed_methods,
        reason = "the case awaits the task to its end"
    )]
    let drain = tokio::spawn(async move {
        Rounds::process_stream(
            TrackedStream::new(stream::iter([Ok(batch)]), true, Instant::now()),
            None,
            URL,
            drained.as_ref(),
            7,
            &mut open,
            Some(STREAM_SILENCE_TIMEOUT),
            |_, _| {},
            |_, _, _, _| {},
        )
        .await
    });
    assert!(
        matches!(drain.await, Ok(StreamResult::Ended)),
        "the stream ends"
    );
    let calls = sink.calls.lock().unwrap().clone();
    calls
}

fn cleared(ownership: Option<&str>) -> common::KvCacheEvent {
    common::KvCacheEvent {
        event_id: 9,
        data: Some(kv_cache_event::Data::Cleared(common::KvCacheCleared {
            ownership: ownership.map(str::to_owned),
        })),
    }
}

fn clear_batch(ownership: Option<&str>) -> KvEventBatch {
    KvEventBatch {
        sequence_number: 1,
        events: vec![cleared(ownership)],
        ..Default::default()
    }
}

fn chunk_batch(index: u32, count: u32, blocks: &[(i64, usize)]) -> KvEventBatch {
    KvEventBatch {
        snapshot: Some(KvSnapshotChunk {
            index,
            count,
            blocks: blocks.len() as u64,
            unknown_before: 0,
        }),
        ..stored_batch(blocks)
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 1)]
async fn a_task_runs_while_a_clear_is_admitted() {
    let mut behind_a_store = stored_batch(&[(1, 16)]);
    behind_a_store.events.push(cleared(None));
    for (label, batch) in [
        ("one clear", clear_batch(None)),
        ("one clear that names an owner", clear_batch(Some("other"))),
        ("a clear behind a store", behind_a_store),
    ] {
        let calls = probed_calls(batch, RUNS).await;
        assert_eq!(calls, [("admit", true)], "{label}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 1)]
async fn a_task_runs_while_a_snapshots_first_chunk_is_resynced_and_admitted() {
    for (label, batch) in [
        ("the one chunk of an empty snapshot", chunk_batch(0, 1, &[])),
        (
            "the first of three small chunks",
            chunk_batch(0, 3, &[(1, 16)]),
        ),
    ] {
        let calls = probed_calls(batch, RUNS).await;
        assert_eq!(calls, [("snapshot", true), ("admit", true)], "{label}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 1)]
async fn a_task_runs_while_a_first_chunk_is_admitted_after_a_resync_that_returns_at_once() {
    let calls = calls_of(chunk_batch(0, 1, &[]), RUNS, false).await;
    assert_eq!(calls, [("snapshot", false), ("admit", true)]);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 1)]
async fn a_small_live_batch_or_later_chunk_is_admitted_in_place() {
    let mut store_and_removal = stored_batch(&[(1, 16), (2, 16)]);
    store_and_removal.events.push(common::KvCacheEvent {
        event_id: 3,
        data: Some(kv_cache_event::Data::Removed(common::KvBlocksRemoved {
            block_hashes: vec![1],
            ..Default::default()
        })),
    });
    for (label, batch) in [
        ("a store and a removal", store_and_removal),
        ("the second of three chunks", chunk_batch(1, 3, &[(1, 16)])),
        ("the last of three chunks", chunk_batch(2, 3, &[(1, 16)])),
    ] {
        let calls = probed_calls(batch, STAYS).await;
        assert_eq!(calls, [("admit", false)], "{label}");
    }
}

#[tokio::test]
async fn a_runtime_of_one_thread_clears_in_place() {
    let calls = probed_calls(clear_batch(None), STAYS).await;
    assert_eq!(calls, [("admit", false)], "a clear");
    let calls = probed_calls(chunk_batch(0, 1, &[]), STAYS).await;
    assert_eq!(
        calls,
        [("snapshot", false), ("admit", false)],
        "a snapshot's first chunk"
    );
}

/// The sink's calls in one round of a subscription to `worker`.
async fn round_calls(worker: Arc<dyn Worker>, wait: Duration) -> Calls {
    let sink = Arc::new(ProbingSink {
        wait,
        probes_resync: true,
        in_place: Some(IN_PLACE),
        calls: Mutex::default(),
    });
    let told = Arc::clone(&sink);
    // The round is a task of the worker thread, as in a host.
    #[expect(
        clippy::disallowed_methods,
        reason = "the case awaits the task to its end"
    )]
    let round = tokio::spawn(async move {
        let avail = parking_lot::Mutex::new(());
        let sub = said_subscription(&worker, &told, &avail);
        let (_keep, mut shutdown_rx) = oneshot::channel();
        Rounds::subscription_round(&sub, &mut Backoff::new(), &mut shutdown_rx).await;
    });
    round.await.expect("the round ends");
    let calls = sink.calls.lock().unwrap().clone();
    calls
}

/// An engine that streams the first of a snapshot's three chunks, is pending once, and streams the
/// batches it holds. A call that hands the thread's tasks on leaves them with the other thread until
/// the round is polled again. The pause brings that about, as the second chunk's probe shows.
struct PausingEngine(Vec<KvEventBatch>);

impl PausingEngine {
    /// A worker whose engine streams the snapshot's second chunk after the pause, then `rest`.
    fn worker(rest: Option<KvEventBatch>) -> Arc<dyn Worker> {
        let second = KvEventBatch {
            sequence_number: IN_PLACE,
            ..chunk_batch(1, 3, &[(2, 16)])
        };
        let batches = std::iter::once(second).chain(rest).collect();
        Arc::new(
            BasicWorkerBuilder::new(URL)
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check())
                .engine_connection(Self(batches))
                .build(),
        )
    }
}

fn unscripted<T>() -> Result<T, Status> {
    Err(Status::unimplemented("unscripted"))
}

#[async_trait::async_trait]
impl EngineConnection for PausingEngine {
    fn carries_admin_calls(&self) -> bool {
        false
    }

    fn is_alive(&self) -> bool {
        true
    }

    async fn health_answer(&self) -> Result<HealthAnswer, Status> {
        unscripted()
    }

    async fn get_loads(&self) -> Result<WorkerLoadResponse, Status> {
        unscripted()
    }

    async fn flush_cache(&self, _: f32) -> Result<AdminAnswer, Status> {
        unscripted()
    }

    async fn start_profile(&self, _: &ProfileOptions) -> Result<AdminAnswer, Status> {
        unscripted()
    }

    async fn stop_profile(&self) -> Result<AdminAnswer, Status> {
        unscripted()
    }

    async fn model_labels(&self) -> Result<HashMap<String, String>, Status> {
        unscripted()
    }

    async fn server_labels(&self) -> Result<HashMap<String, String>, Status> {
        unscripted()
    }

    async fn subscribe_kv_events(&self, _: u64) -> Result<Streaming<KvEventBatch>, Status> {
        let mut paused = false;
        let pause = stream::poll_fn(move |cx| {
            if std::mem::replace(&mut paused, true) {
                return Poll::Ready(None);
            }
            cx.waker().wake_by_ref();
            Poll::Pending
        });
        let batches = stream::iter([Ok(chunk_batch(0, 3, &[(1, 16)]))])
            .chain(pause)
            .chain(stream::iter(self.0.clone()).map(Ok));
        // At a yield threshold of 0 no batch is held back, so the pause reaches the round.
        let encoder = ProstEncoder::new(BufferSettings::new(1024, 0));
        let body = EncodeBody::new_server(encoder, batches, None, Default::default(), None);
        Ok(Streaming::new_response(
            ProstDecoder::default(),
            body,
            StatusCode::OK,
            None,
            None,
        ))
    }

    async fn subscribe_load_records(&self) -> Result<LoadRecordStream, Status> {
        unscripted()
    }
}

/// Rounds that end with a resync of the sink, each with the sink's calls.
fn resynced_rounds() -> [(&'static str, Arc<dyn Worker>, Calls); 4] {
    let abandoned = vec![
        ("snapshot", true),
        ("admit", true),
        ("admit", false),
        ("snapshot_abandoned", true),
    ];
    [
        (
            "an expired cursor",
            connected(Script::Refuse(Status::out_of_range(
                "the replay cursor expired",
            )))
            .0,
            vec![("out_of_range", true)],
        ),
        (
            "a subscriber that fell behind",
            connected(Script::Stream(vec![Err(Status::data_loss(
                "the subscriber fell behind",
            ))]))
            .0,
            vec![("data_loss", true)],
        ),
        (
            "a stream that ends inside a snapshot",
            PausingEngine::worker(None),
            abandoned.clone(),
        ),
        (
            "a live batch inside a snapshot",
            PausingEngine::worker(Some(stored_batch(&[(3, 16)]))),
            abandoned,
        ),
    ]
}

#[tokio::test(flavor = "multi_thread", worker_threads = 1)]
async fn a_task_runs_while_the_resync_that_ends_a_round_holds_the_sink() {
    for (label, worker, expected) in resynced_rounds() {
        assert_eq!(round_calls(worker, RUNS).await, expected, "{label}");
    }
}

#[tokio::test]
async fn a_runtime_of_one_thread_resyncs_in_place() {
    for (label, worker, expected) in resynced_rounds() {
        let in_place: Vec<_> = expected.iter().map(|&(call, _)| (call, false)).collect();
        assert_eq!(round_calls(worker, STAYS).await, in_place, "{label}");
    }
}
