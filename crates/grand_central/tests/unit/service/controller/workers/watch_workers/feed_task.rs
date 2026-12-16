//! After unlocking the store, a watched write wakes only the feed task. On one thread
//! that task cannot wake the parked streams until the test yields.

use super::*;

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
    assert_eq!(woken.wakes(), 0, "the write woke the watch itself");
    woken.reads(1).await;
    // The task consumes the waker. Another write cannot wake this stream until it parks again.
    leader.register(1, 1, "model-a");
    turns().await;
    assert_eq!(woken.wakes(), 1, "a stream woken that had not parked");
    let told = next(&mut stream).await;
    assert!(
        matches!(told.event, Some(Event::Status(_))),
        "the status write: {told:?}"
    );
}

/// Each watch needs its own parking slot.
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
    for (woken, _) in &wakers {
        assert_eq!(woken.wakes(), 0, "a park or the write woke a watch");
    }
    for (woken, _) in &wakers {
        woken.reads(1).await;
    }
}

/// The feed must keep one wake even if its task has yet to park.
#[tokio::test]
async fn a_write_before_the_feeds_task_parks_is_told_at_its_first_turn() {
    let leader = leader();
    // The first watch starts the task. Park the stream and write before yielding.
    let mut stream = leader.watch(Start::Snapshot, &[]);
    let (woken, waker) = Woken::waker();
    assert!(poll(&mut stream, &waker).is_ready(), "the snapshot");
    parks(&mut stream, &waker);
    assert_eq!(leader.feed.teller.lock().len(), 1);
    leader.register(0, 1, "model-a");
    assert_eq!(woken.wakes(), 0, "the write woke the watch itself");
    woken.reads(1).await;
    let told = next(&mut stream).await;
    assert!(
        matches!(told.event, Some(Event::Registered(_))),
        "the registration: {told:?}"
    );
}

#[tokio::test]
async fn a_feeds_watches_share_its_one_task_and_the_last_feed_ends_it() {
    let leader = leader();
    assert!(leader.feed.teller.lock().is_empty(), "before any watch");
    let streams: Vec<Watching> = (0..3).map(|_| leader.watch(Start::Snapshot, &[])).collect();
    assert_eq!(leader.feed.teller.lock().len(), 1);
    let parked = Arc::clone(&leader.feed.parked);
    drop((streams, leader));
    // The task releases the parked list when it exits on the next turn.
    for _ in 0..10_000 {
        if Arc::strong_count(&parked) == 1 {
            return;
        }
        tokio::task::yield_now().await;
    }
    panic!("{} still hold the list", Arc::strong_count(&parked) - 1);
}

/// The feed's set can still contain a task whose runtime has shut down.
#[test]
fn a_feed_whose_task_ended_with_its_runtime_starts_another_at_its_next_watch() {
    let leader = leader();
    let runtime = || {
        Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("a runtime")
    };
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
        // Park first. A poll could read the write even without a live feed task to wake us.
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

/// Parking must recheck the log in case the task already took the wakers for this write.
#[tokio::test]
async fn a_write_between_a_streams_read_and_its_park_is_told_by_that_poll() {
    let leader = leader();
    let mut stream = leader.watch(Start::Snapshot, &[]);
    next(&mut stream).await;
    let now = time::Instant::now();
    assert!(stream.step(now).is_pending(), "the log holds nothing yet");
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
