use std::sync::mpsc;

use super::*;

const RUNS: Duration = Duration::from_secs(10);
const STAYS: Duration = Duration::from_millis(100);
/// The sequence number of a batch admitted in place among calls that are not: its probe waits
/// [`STAYS`].
const IN_PLACE: u64 = 2;

/// A sink's calls in order, each with whether a task ran meanwhile.
type Calls = Vec<(&'static str, bool)>;

/// Inside each call it spawns a task and waits for it, and notes whether the task ran meanwhile.
struct ProbingSink {
    wait: Duration,
    /// Without it `resync` returns at once and is noted as `false`, so only `admit` is probed.
    probes_resync: bool,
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
        let in_place = facts.sequence == IN_PLACE;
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
            TrackedStream::new(futures::stream::iter([Ok(batch)]), true, Instant::now()),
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

/// The sink's calls in one round of a subscription that the engine answers with `script`.
async fn round_calls(script: Script, wait: Duration) -> Calls {
    let sink = Arc::new(ProbingSink {
        wait,
        probes_resync: true,
        calls: Mutex::default(),
    });
    let (worker, _engine) = connected(script);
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

/// Two of a snapshot's three chunks. A call that hands the thread's tasks on leaves them with the
/// other thread until the round is polled again, so load records use up the poll's budget between
/// the chunks: the second is admitted by the thread that holds the tasks, as its probe shows.
fn open_snapshot() -> Vec<Result<KvEventBatch, Status>> {
    let record = KvEventBatch {
        load: Some(EngineLoad {
            load_only: true,
            ..Default::default()
        }),
        ..Default::default()
    };
    let second = KvEventBatch {
        sequence_number: IN_PLACE,
        ..chunk_batch(1, 3, &[(2, 16)])
    };
    let mut batches = vec![record; 130];
    batches.insert(0, chunk_batch(0, 3, &[(1, 16)]));
    batches.push(second);
    batches.into_iter().map(Ok).collect()
}

/// Rounds that end with a resync of the sink, each with the sink's calls.
fn resynced_rounds() -> [(&'static str, Script, Calls); 4] {
    let abandoned = vec![
        ("snapshot", true),
        ("admit", true),
        ("admit", false),
        ("snapshot_abandoned", true),
    ];
    let mut broken_off = open_snapshot();
    broken_off.push(Ok(stored_batch(&[(3, 16)])));
    [
        (
            "an expired cursor",
            Script::Refuse(Status::out_of_range("the replay cursor expired")),
            vec![("out_of_range", true)],
        ),
        (
            "a subscriber that fell behind",
            Script::Stream(vec![Err(Status::data_loss("the subscriber fell behind"))]),
            vec![("data_loss", true)],
        ),
        (
            "a stream that ends inside a snapshot",
            Script::Stream(open_snapshot()),
            abandoned.clone(),
        ),
        (
            "a live batch inside a snapshot",
            Script::Stream(broken_off),
            abandoned,
        ),
    ]
}

#[tokio::test(flavor = "multi_thread", worker_threads = 1)]
async fn a_task_runs_while_the_resync_that_ends_a_round_holds_the_sink() {
    for (label, script, expected) in resynced_rounds() {
        assert_eq!(round_calls(script, RUNS).await, expected, "{label}");
    }
}

#[tokio::test]
async fn a_runtime_of_one_thread_resyncs_in_place() {
    for (label, script, expected) in resynced_rounds() {
        let in_place: Vec<_> = expected.iter().map(|&(call, _)| (call, false)).collect();
        assert_eq!(round_calls(script, STAYS).await, in_place, "{label}");
    }
}
