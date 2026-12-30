use futures::stream;
use tokio::sync::mpsc;

use super::*;

#[derive(Default)]
struct Heard {
    records: Mutex<Vec<Instant>>,
    ends: Mutex<Vec<Instant>>,
}

impl PushedLoadSink for Heard {
    fn push_load(
        self: Arc<Self>,
        _: &Arc<dyn Worker>,
        _: i32,
        _: &EngineLoad,
        received_at: Instant,
    ) {
        self.records.lock().unwrap().push(received_at);
    }

    fn stream_connected(&self, _: &Arc<dyn Worker>) {}

    fn stream_ended(&self, _: &Arc<dyn Worker>, last: Instant) {
        self.ends.lock().unwrap().push(last);
    }
}

#[derive(Clone, Copy, Debug)]
enum End {
    Closed,
    Failed,
    Shutdown,
    Dropped,
}

/// Drains a stream of `records` load records to its end, and says what the sink heard.
async fn heard(end: End, records: usize) -> (Vec<Instant>, Vec<Instant>) {
    let (worker, _) = connected(Script::StreamOpen(Vec::new()));
    let sink = Arc::new(Heard::default());
    let weak: Weak<dyn PushedLoadSink> = Arc::downgrade(&(Arc::clone(&sink) as Arc<_>));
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
        load_sink: Some(&weak),
        wake: None,
        avail: &avail,
        incarnation: AtomicU64::new(0),
    };
    let (tx, rx) = mpsc::unbounded_channel();
    let batches = Box::pin(stream::unfold(rx, |mut rx| async move {
        rx.recv().await.map(|item| (item, rx))
    }));
    let load = EngineLoad {
        load_only: true,
        ..Default::default()
    };
    for _ in 0..records {
        let batch = KvEventBatch {
            dp_rank: Some(0),
            load: Some(load.clone()),
            ..Default::default()
        };
        tx.send(Ok(batch)).unwrap();
    }
    let (shutdown_tx, mut shutdown_rx) = oneshot::channel();
    let (mut snapshot, opened_at) = (None, tokio::time::Instant::now().into_std());
    {
        let drained =
            Rounds::drain_stream(&sub, batches, opened_at, &mut snapshot, &mut shutdown_rx);
        tokio::pin!(drained);
        let waited = tokio::time::timeout(Duration::from_millis(50), &mut drained).await;
        assert!(waited.is_err(), "{end:?}: the stream is open");
        assert!(sink.ends.lock().unwrap().is_empty(), "{end:?}: no end yet");
        match end {
            End::Closed => drop(tx),
            End::Failed => tx.send(Err(Status::unavailable("gone"))).unwrap(),
            // The collector empties the roster of a stream that it stops.
            End::Shutdown | End::Dropped => roster.store(Arc::new(EngineRoster::default())),
        }
        if matches!(end, End::Shutdown) {
            shutdown_tx.send(()).unwrap();
        }
        if !matches!(end, End::Dropped) {
            drained.await;
        }
    }
    let ends = std::mem::take(&mut *sink.ends.lock().unwrap());
    let records = std::mem::take(&mut *sink.records.lock().unwrap());
    (records, ends)
}

#[tokio::test(start_paused = true)]
async fn the_load_sink_hears_of_every_end_of_a_stream_and_of_its_last_record() {
    for end in [End::Closed, End::Failed, End::Shutdown, End::Dropped] {
        let (records, ends) = heard(end, 2).await;
        assert_eq!(records.len(), 2, "{end:?}");
        assert_eq!(ends, records[1..], "{end:?}");
        assert_eq!(heard(end, 0).await, (vec![], vec![]), "{end:?}: none came");
    }
}
