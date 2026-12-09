//! The feed's one task: what a watched write wakes and when, its start and end, a stream's poll.

use super::*;

/// A watched write wakes no watch itself. Once its store has let its
/// locks go it wakes the feed's one task, and that task wakes the
/// parked streams: a write pays one wake however many watch.
#[tokio::test]
async fn a_watched_write_wakes_the_feeds_one_task_and_that_task_the_watches() {
    let leader = leader();
    let id = leader.register(0, 1, "model-a");
    let mut stream = leader.watch(Start::Snapshot, &[]);
    next(&mut stream).await;
    turns().await;
    let (woken, waker) = Woken::waker();
    parks(&mut stream, &waker);
    stand(&leader.objects, &leader.store, id, WorkerStatus::Ready);
    // The write is over, and on this one thread no task has had a turn
    // since: the stream is parked still.
    assert_eq!(woken.wakes(), 0, "the write woke the watch itself");
    woken.reads(1).await;
    // One wake a park: the task took the stream's waker out, and a
    // write beside a stream that has not parked again wakes nothing.
    leader.register(1, 1, "model-a");
    turns().await;
    assert_eq!(woken.wakes(), 1, "a stream woken that had not parked");
    let told = next(&mut stream).await;
    assert!(
        matches!(told.event, Some(Event::Status(_))),
        "the status write: {told:?}"
    );
}

/// Each watch parks in a slot of its own: a watched write wakes every
/// parked stream, not the last to park alone.
#[tokio::test]
async fn a_watched_write_wakes_every_stream_that_parked() {
    let leader = leader();
    let id = leader.register(0, 1, "model-a");
    let mut streams: Vec<Watching> = (0..2).map(|_| leader.watch(Start::Snapshot, &[])).collect();
    for stream in &mut streams {
        next(stream).await;
    }
    turns().await;
    let wakers: Vec<_> = (0..2).map(|_| Woken::waker()).collect();
    for (stream, (_, waker)) in streams.iter_mut().zip(&wakers) {
        parks(stream, waker);
    }
    stand(&leader.objects, &leader.store, id, WorkerStatus::Ready);
    // The write is over, and on this one thread no task has had a turn
    // since: both streams are parked still.
    for (woken, _) in &wakers {
        assert_eq!(woken.wakes(), 0, "a park or the write woke a watch");
    }
    for (woken, _) in &wakers {
        woken.reads(1).await;
    }
}

/// A write that lands before the feed's task first parks is kept for
/// it, once: the task wakes the parked streams at its first turn. A
/// wake of a parked task alone would lose that write's telling.
#[tokio::test]
async fn a_write_before_the_feeds_task_parks_is_told_at_its_first_turn() {
    let leader = leader();
    // The first watch starts the task, and on this one thread the task
    // has no turn before the write: its stream parks first.
    let mut stream = leader.watch(Start::Snapshot, &[]);
    let (woken, waker) = Woken::waker();
    assert!(poll(&mut stream, &waker).is_ready(), "the snapshot");
    parks(&mut stream, &waker);
    assert_eq!(leader.feed.teller.lock().len(), 1);
    leader.register(0, 1, "model-a");
    assert_eq!(woken.wakes(), 0, "the write woke the watch itself");
    // The task's first turn takes the kept wake.
    woken.reads(1).await;
    let told = next(&mut stream).await;
    assert!(
        matches!(told.event, Some(Event::Registered(_))),
        "the registration: {told:?}"
    );
}

/// The watches of one feed share its one task, started with the first
/// of them, and the task ends with the last feed: what it held of the
/// feed is given back.
#[tokio::test]
async fn a_feeds_watches_share_its_one_task_and_the_last_feed_ends_it() {
    let leader = leader();
    assert!(leader.feed.teller.lock().is_empty(), "before any watch");
    let streams: Vec<Watching> = (0..3).map(|_| leader.watch(Start::Snapshot, &[])).collect();
    assert_eq!(leader.feed.teller.lock().len(), 1);
    let parked = Arc::clone(&leader.feed.parked);
    drop((streams, leader));
    // Turns and no clock: the last feed went with the streams, and its
    // task, which held the list of parked streams, ends at the
    // runtime's next turn.
    for _ in 0..10_000 {
        if Arc::strong_count(&parked) == 1 {
            return;
        }
        tokio::task::yield_now().await;
    }
    panic!("{} still hold the list", Arc::strong_count(&parked) - 1);
}

/// A feed counts a live task alone. One whose runtime went away has
/// ended, though the feed's set still holds it: the feed's next watch
/// starts another, which wakes that watch at a write.
#[test]
fn a_feed_whose_task_ended_with_its_runtime_starts_another_at_its_next_watch() {
    let leader = leader();
    let runtime = || {
        Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("a runtime")
    };
    // The feed's first watch, and its task with it, on a runtime that
    // goes away.
    let first = runtime();
    first.block_on(async {
        let mut stream = leader.watch(Start::Snapshot, &[]);
        next(&mut stream).await;
    });
    drop(first);
    runtime().block_on(async {
        let mut stream = leader.watch(Start::Snapshot, &[]);
        next(&mut stream).await;
        turns().await;
        // Parked ahead of the write: a stream that polls reads a write
        // with no task, and a live task alone wakes one that waits.
        let (woken, waker) = Woken::waker();
        parks(&mut stream, &waker);
        leader.register(0, 1, "model-a");
        woken.reads(1).await;
        let told = next(&mut stream).await;
        assert!(
            matches!(told.event, Some(Event::Registered(_))),
            "the registration: {told:?}"
        );
    });
}

/// A write that lands between a stream's read and its park is told by
/// that poll: the stream steps once more after it parked. The feed's
/// task took the parked wakers before the park here, the order that
/// would leave a stream parked beside its entry.
#[tokio::test]
async fn a_write_between_a_streams_read_and_its_park_is_told_by_that_poll() {
    let leader = leader();
    let mut stream = leader.watch(Start::Snapshot, &[]);
    next(&mut stream).await;
    let now = time::Instant::now();
    assert!(stream.step(now).is_pending(), "the log holds nothing yet");
    // The write lands and the feed's task has its turn: nobody is
    // parked for it to wake.
    leader.register(0, 1, "model-a");
    turns().await;
    let (woken, waker) = Woken::waker();
    let told = stream.park(&waker, now);
    assert!(
        matches!(told, Poll::Ready(Some(Ok(_)))),
        "the stream parked beside its entry: {told:?}"
    );
    assert_eq!(woken.wakes(), 0);
}

/// A stream that comes back to a log that stands as its last read left
/// it takes no lock of the log: its poll after an event does not wait
/// for a lock another holds.
#[tokio::test]
async fn a_stream_takes_no_lock_of_a_log_that_has_not_moved() {
    let leader = leader();
    let mut stream = leader.watch(Start::Snapshot, &[]);
    next(&mut stream).await;
    leader.register(0, 1, "model-a");
    next(&mut stream).await;
    let (polled, parked) = mpsc::channel();
    let parked = thread::scope(|scope| {
        let held = leader.feed.log.held();
        scope.spawn(|| {
            let _ = polled.send(poll(&mut stream, Waker::noop()).is_pending());
        });
        let parked = parked.recv_timeout(Duration::from_secs(10));
        drop(held);
        parked
    });
    assert_eq!(parked, Ok(true), "the poll waited for the log's lock");
}
