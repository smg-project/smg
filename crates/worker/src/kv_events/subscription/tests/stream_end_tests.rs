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

/// Drains two load records, empties the roster as a stop does and hands the stream one more, then
/// ends it: what the worker's count of unread prompts, made `counted_at`, reads after the end.
async fn left_after(end: End, counted_at: Instant) -> Option<(u32, i64)> {
    let (worker, _) = connected(Script::StreamOpen(Vec::new()));
    let state = worker.runtime_state().expect("a runtime");
    state.state_unread(Some((9_000, counted_at)));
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
        load_sink: None,
        wake: None,
        avail: &avail,
        incarnation: AtomicU64::new(0),
    };
    let (tx, rx) = mpsc::unbounded_channel();
    let batches = Box::pin(stream::unfold(rx, |mut rx| async move {
        rx.recv().await.map(|item| (item, rx))
    }));
    let record = || {
        let load = EngineLoad {
            load_only: true,
            ..Default::default()
        };
        let batch = KvEventBatch {
            dp_rank: Some(0),
            load: Some(load),
            ..Default::default()
        };
        Ok(batch)
    };
    tx.send(record()).unwrap();
    tx.send(record()).unwrap();
    let (shutdown_tx, mut shutdown_rx) = oneshot::channel();
    let (mut snapshot, opened_at) = (None, tokio::time::Instant::now().into_std());
    {
        let drained =
            Rounds::drain_stream(&sub, batches, opened_at, &mut snapshot, &mut shutdown_rx);
        tokio::pin!(drained);
        let waited = tokio::time::timeout(Duration::from_millis(50), &mut drained).await;
        assert!(waited.is_err(), "{end:?}: the stream is open");
        roster.store(Arc::new(EngineRoster::default()));
        tx.send(record()).unwrap();
        let waited = tokio::time::timeout(Duration::from_millis(50), &mut drained).await;
        assert!(
            waited.is_err(),
            "{end:?}: the record behind the stop is taken"
        );
        assert_eq!(state.unread().map(|(tokens, _)| tokens), Some(9_000));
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
    let minute = Duration::from_secs(60);
    for end in [End::Closed, End::Failed, End::Shutdown, End::Dropped] {
        let made = Instant::now().checked_sub(minute).expect("a minute ago");
        assert_eq!(left_after(end, made).await, None, "{end:?}");
        // A count that a later stream made stands.
        let later = left_after(end, Instant::now() + minute).await;
        assert_eq!(later.map(|(tokens, _)| tokens), Some(9_000), "{end:?}");
    }
}
