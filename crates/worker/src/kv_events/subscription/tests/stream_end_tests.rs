use futures::stream;
use tokio::sync::mpsc;

use super::*;

#[derive(Clone, Copy, Debug)]
enum End {
    Closed,
    Failed,
    Shutdown,
    Dropped,
}

struct RecordingUnreadSink;

impl PushedLoadSink for RecordingUnreadSink {
    fn push_load(
        self: Arc<Self>,
        worker: &Arc<dyn Worker>,
        _dp_rank: i32,
        record: &EngineLoad,
        _received_at: Instant,
    ) {
        if let Some(state) = worker.runtime_state() {
            state.state_unread(0, record.prefill_pending_tokens);
        }
    }

    fn stream_connected(&self, _worker: &Arc<dyn Worker>) {}
}

/// Drains two load records, empties the roster as a stop does and hands the stream one more, then
/// ends it. When `replaced` is true, a newer stream overwrites the count at the same instant
/// before the old stream drops.
async fn left_after(end: End, replaced: bool) -> Option<(u32, u8)> {
    let (worker, _) = connected(Script::StreamOpen(Vec::new()));
    let state = worker.runtime_state().expect("a runtime");
    let sink: Arc<dyn PushedLoadSink> = Arc::new(RecordingUnreadSink);
    let weak_sink = Arc::downgrade(&sink);
    let (avail, roster) = (
        parking_lot::Mutex::new(()),
        EngineRoster::single_cell(&worker),
    );
    let sub = WorkerSubscription::<Said> {
        worker: &worker,
        worker_url: worker.url(),
        roster: Arc::clone(&roster),
        role: Role::Loads,
        model_id: "m",
        load_sink: Some(&weak_sink),
        wake: None,
        avail: &avail,
        incarnation: AtomicU64::new(0),
    };
    let (tx, rx) = mpsc::unbounded_channel();
    let batches = Box::pin(stream::unfold(rx, |mut rx| async move {
        rx.recv().await.map(|item| (item, rx))
    }));
    let record = |tokens| {
        let load = EngineLoad {
            load_only: true,
            prefill_pending_tokens: Some(tokens),
            ..Default::default()
        };
        let batch = KvEventBatch {
            dp_rank: Some(0),
            load: Some(load),
            ..Default::default()
        };
        Ok(batch)
    };
    tx.send(record(9_000)).unwrap();
    tx.send(record(9_000)).unwrap();
    let (shutdown_tx, mut shutdown_rx) = oneshot::channel();
    let (mut snapshot, opened_at) = (None, tokio::time::Instant::now().into_std());
    {
        let drained =
            Rounds::drain_stream(&sub, batches, opened_at, &mut snapshot, &mut shutdown_rx);
        tokio::pin!(drained);
        let waited = tokio::time::timeout(Duration::from_millis(50), &mut drained).await;
        assert!(waited.is_err(), "{end:?}: the stream is open");
        roster.store(Arc::new(EngineRoster::default()));
        tx.send(record(9_000)).unwrap();
        let waited = tokio::time::timeout(Duration::from_millis(50), &mut drained).await;
        assert!(
            waited.is_err(),
            "{end:?}: the record behind the stop is taken"
        );
        assert_eq!(state.unread().map(|(tokens, _)| tokens), Some(9_000));
        if replaced {
            let next_gen = next_unread_stream();
            state.state_unread(next_gen, Some(4_000));
        }
        match end {
            End::Closed => drop(tx),
            End::Failed => tx.send(Err(Status::unavailable("gone"))).unwrap(),
            End::Shutdown => shutdown_tx.send(()).unwrap(),
            End::Dropped => {}
        }
        if !matches!(end, End::Dropped) {
            drained.await;
        }
    }
    state.unread()
}

#[tokio::test(start_paused = true)]
async fn every_end_of_a_stream_forgets_the_count_it_made_even_behind_a_stop() {
    for end in [End::Closed, End::Failed, End::Shutdown, End::Dropped] {
        assert_eq!(left_after(end, false).await, None, "{end:?}");
        // A replacement stream writing at the same instant stands when the old guard drops.
        let later = left_after(end, true).await;
        assert_eq!(later.map(|(tokens, _)| tokens), Some(4_000), "{end:?}");
    }
}

#[tokio::test(start_paused = true)]
async fn roster_replacement_clears_departed_worker_unread_count() {
    let (worker_a, _) = connected(Script::StreamOpen(Vec::new()));
    let (worker_b, _) = connected(Script::StreamOpen(Vec::new()));
    let state_a = worker_a.runtime_state().expect("runtime a");
    let state_b = worker_b.runtime_state().expect("runtime b");
    let sink: Arc<dyn PushedLoadSink> = Arc::new(RecordingUnreadSink);
    let weak_sink = Arc::downgrade(&sink);
    let (avail, roster) = (
        parking_lot::Mutex::new(()),
        EngineRoster::single_cell(&worker_a),
    );
    let sub = WorkerSubscription::<Said> {
        worker: &worker_a,
        worker_url: worker_a.url(),
        roster: Arc::clone(&roster),
        role: Role::Loads,
        model_id: "m",
        load_sink: Some(&weak_sink),
        wake: None,
        avail: &avail,
        incarnation: AtomicU64::new(0),
    };
    let (tx, rx) = mpsc::unbounded_channel();
    let batches = Box::pin(stream::unfold(rx, |mut rx| async move {
        rx.recv().await.map(|item| (item, rx))
    }));
    let record = |tokens| {
        Ok(KvEventBatch {
            dp_rank: Some(0),
            load: Some(EngineLoad {
                load_only: true,
                prefill_pending_tokens: Some(tokens),
                ..Default::default()
            }),
            ..Default::default()
        })
    };
    tx.send(record(9_000)).unwrap();
    let (_shutdown_tx, mut shutdown_rx) = oneshot::channel();
    let (mut snapshot, opened_at) = (None, tokio::time::Instant::now().into_std());
    {
        let drained =
            Rounds::drain_stream(&sub, batches, opened_at, &mut snapshot, &mut shutdown_rx);
        tokio::pin!(drained);
        assert!(
            tokio::time::timeout(Duration::from_millis(50), &mut drained)
                .await
                .is_err()
        );
        assert_eq!(state_a.unread().map(|(t, _)| t), Some(9_000));
        // Replace roster [A] with [B] and forward another record: A's count must clear.
        roster.store(EngineRoster::single_cell(&worker_b).load_full());
        tx.send(record(3_000)).unwrap();
        assert!(
            tokio::time::timeout(Duration::from_millis(50), &mut drained)
                .await
                .is_err()
        );
        assert_eq!(
            state_a.unread(),
            None,
            "departed worker A cleared on roster change"
        );
        assert_eq!(state_b.unread().map(|(t, _)| t), Some(3_000));
        let (worker_b2, _) = connected(Script::StreamOpen(Vec::new()));
        assert!(worker_b2.inherit_shared_state_from(worker_b.as_ref()));
        roster.store(EngineRoster::single_cell(&worker_b2).load_full());
        tx.send(record(5_000)).unwrap();
        assert!(
            tokio::time::timeout(Duration::from_millis(50), &mut drained)
                .await
                .is_err()
        );
        assert_eq!(
            state_b.unread().map(|(t, _)| t),
            Some(5_000),
            "same-runtime handle swap keeps the successor's count"
        );
        drop(tx);
        drained.await;
    }
    assert_eq!(state_b.unread(), None, "worker B cleared at stream end");
}
