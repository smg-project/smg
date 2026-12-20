//! A watcher resuming from a previous run holds a proven list. A fresh leader with an
//! unproven list holds the stream open and silent if the position indicates another history.
//! From the first held step until settlement or the time bound, the leader makes no decisions,
//! even across reconnects. Losing leadership ends the stream.

use super::*;

/// This position falls below the fresh log's first write, which comes after 9,000.
fn place_of_the_run_before() -> Position {
    let before = leading(journaled_from(&LeasePlace::Process, 1_000));
    before.register(0, 1, "model-a");
    before.head()
}

#[tokio::test(start_paused = true)]
async fn a_fresh_leader_holds_a_watch_of_the_run_before_until_its_rows_are_proven_and_settled() {
    let held = place_of_the_run_before();
    let run = fresh(9_000);
    assert!(!run.store.decides_nothing(clock()), "no watch is held yet");
    let mut stream = run.watch(Start::After(held), &[]);
    parks(&mut stream, Waker::noop());
    assert!(run.store.decides_nothing(clock()));
    drop(stream);
    assert!(run.store.decides_nothing(clock()));
    let mut stream = run.watch(Start::After(held), &[]);
    parks(&mut stream, Waker::noop());

    time::sleep(QUARTER).await;
    let id = run.register(1, 1, "model-a");
    time::sleep(SETTLE + LOOK + 2 * QUARTER).await;
    parks(&mut stream, Waker::noop());
    // The settle time starts at the first proof, one LOOK after the write.
    stand(&run.objects, &run.store, id, WorkerStatus::Ready);
    time::sleep(SETTLE + 2 * QUARTER).await;
    parks(&mut stream, Waker::noop());
    assert!(run.store.decides_nothing(clock()));
    time::sleep(LOOK).await;
    let floor = run.feed.log.floor();
    let word = next(&mut stream).await;
    assert_eq!(
        word.event,
        Some(Event::SnapshotRequired(proto::SnapshotRequired {
            oldest_seq: floor.seq + 1,
        }))
    );
    assert!(stream.next().await.is_none(), "one word, then the end");
    assert!(!run.store.decides_nothing(clock()));
}

/// The bound applies even with no rows or a pending verdict.
#[tokio::test(start_paused = true)]
async fn a_held_watch_is_told_to_start_again_at_the_bound_whatever_the_rows_read() {
    for registers in [true, false] {
        let held = place_of_the_run_before();
        let run = fresh(9_000);
        let mut stream = run.watch(Start::After(held), &[]);
        parks(&mut stream, Waker::noop());
        time::sleep(QUARTER).await;
        if registers {
            run.register(1, 1, "model-a");
        }
        time::sleep(MemoryStore::UNPROVEN_FOR - LOOK - 2 * QUARTER).await;
        parks(&mut stream, Waker::noop());
        assert!(run.store.decides_nothing(clock()), "{registers}");
        time::sleep(2 * LOOK).await;
        let word = next(&mut stream).await;
        assert!(
            matches!(word.event, Some(Event::SnapshotRequired(_))),
            "{registers}: {word:?}"
        );
        assert!(stream.next().await.is_none(), "one word, then the end");
        assert_eq!(run.store.list_proof(), None, "the rows proved nothing");
        assert!(!run.store.decides_nothing(clock()), "{registers}");
    }
}

/// Poll inside the wake as another runtime thread might. If `leap` is set, advance once
/// after the first pending poll at or past its target, before the feed task resumes.
struct PollsAgain {
    stream: Mutex<Watching>,
    leap: Mutex<Option<(time::Instant, Duration)>>,
    told: Mutex<Vec<Option<Result<proto::WorkerEvent, Status>>>>,
    heard: Notify,
}

impl Wake for PollsAgain {
    fn wake(self: Arc<Self>) {
        let waker = Waker::from(Arc::clone(&self));
        if let Poll::Ready(told) = poll(&mut self.stream.lock(), &waker) {
            self.told.lock().push(told);
            self.heard.notify_one();
            return;
        }
        let now = time::Instant::now();
        let due = self.leap.lock().take_if(|(at, _)| now >= *at);
        if let Some((_, by)) = due {
            // A wake cannot wait. The first poll of `advance` moves time before yielding to timers.
            let _ = Future::poll(
                pin!(time::advance(by)),
                &mut Context::from_waker(Waker::noop()),
            );
            assert_eq!(now.elapsed(), by, "the clock moved");
        }
    }
}

/// Even if the bound passes mid-wake, the task owes a final look and wake without a write.
#[tokio::test(start_paused = true)]
async fn a_stream_that_parks_behind_the_last_wake_ahead_of_the_bound_is_woken_behind_it() {
    let held = place_of_the_run_before();
    let run = fresh(9_000);
    let taken = time::Instant::now();
    // The task's looks fall a quarter behind each second of the word.
    time::sleep(QUARTER).await;
    let polls = Arc::new(PollsAgain {
        stream: Mutex::new(run.watch(Start::After(held), &[])),
        leap: Mutex::new(Some((taken + MemoryStore::UNPROVEN_FOR - LOOK, LOOK))),
        told: Mutex::default(),
        heard: Notify::new(),
    });
    let waker = Waker::from(Arc::clone(&polls));
    parks(&mut polls.stream.lock(), &waker);
    let heard = time::timeout(2 * MemoryStore::UNPROVEN_FOR, polls.heard.notified());
    heard
        .await
        .expect("a held stream is woken behind the bound with no write");
    assert!(polls.leap.lock().is_none(), "the clock leapt in a wake");
    let told = std::mem::take(&mut *polls.told.lock());
    let [Some(Ok(word))] = told.as_slice() else {
        panic!("one word: {told:?}");
    };
    assert!(
        matches!(word.event, Some(Event::SnapshotRequired(_))),
        "{word:?}"
    );
}

/// Writes can defer every timer tick, so the task must check the bound on every turn.
#[tokio::test(start_paused = true)]
async fn a_list_written_more_often_than_a_look_is_proven_at_the_first_write_behind_its_bound() {
    let held = place_of_the_run_before();
    let run = fresh(9_000);
    let taken = time::Instant::now();
    let polls = Arc::new(PollsAgain {
        stream: Mutex::new(run.watch(Start::After(held), &[])),
        leap: Mutex::default(),
        told: Mutex::default(),
        heard: Notify::new(),
    });
    parks(&mut polls.stream.lock(), &Waker::from(Arc::clone(&polls)));
    // A verdict lands twice a look, at quarters: none at the bound itself.
    time::sleep(QUARTER).await;
    let id = run.register(1, 1, "model-a");
    let mut ready = false;
    let mut write = || {
        ready = !ready;
        let to = [WorkerStatus::NotReady, WorkerStatus::Ready][usize::from(ready)];
        stand(&run.objects, &run.store, id, to);
    };
    while taken.elapsed() + LOOK / 2 < MemoryStore::UNPROVEN_FOR {
        time::sleep(LOOK / 2).await;
        write();
    }
    turns().await;
    let last = time::Instant::now();
    assert!(run.store.list_owes_a_look(), "each write put the look off");
    assert!(polls.told.lock().is_empty(), "held ahead of the bound");

    time::sleep(LOOK / 2).await;
    write();
    turns().await;
    assert!(
        last.elapsed() < LOOK,
        "no look's time passed since that write"
    );
    assert!(
        taken.elapsed() > MemoryStore::UNPROVEN_FOR,
        "behind the bound"
    );
    let told = std::mem::take(&mut *polls.told.lock());
    let [Some(Ok(word))] = told.as_slice() else {
        panic!("one word: {told:?}");
    };
    assert!(
        matches!(word.event, Some(Event::SnapshotRequired(_))),
        "{word:?}"
    );
    assert!(
        !run.store.list_owes_a_look(),
        "the write's turn read the bound and turned the word"
    );
}

#[tokio::test(start_paused = true)]
async fn a_snapshots_start_and_a_resume_this_log_holds_are_not_held_under_an_unproven_list() {
    let run = fresh(9_000);
    run.register(0, 1, "model-a");
    let held = run.head();
    let mut first = run.watch(Start::Snapshot, &[]);
    let page = next(&mut first).await;
    let Some(Event::Snapshot(rows)) = page.event else {
        panic!("a snapshot first: {page:?}");
    };
    assert_eq!(rows.workers.len(), 1);
    let second = run.register(1, 1, "model-a");
    let mut resumed = run.watch(Start::After(held), &[]);
    let event = next(&mut resumed).await;
    let Some(Event::Registered(row)) = &event.event else {
        panic!("the write after the held place: {event:?}");
    };
    assert_eq!((row.id, event.seq), (second.0, held.seq + 1));
    let now = clock();
    assert!(run.store.list_unproven(now) && !run.store.decides_nothing(now));
}

/// An evicted sequence with a nonzero term counts as this run even during another hold.
#[tokio::test(start_paused = true)]
async fn a_watcher_of_this_run_that_the_ring_let_go_is_not_held_under_an_unproven_list() {
    async fn told_at_once(run: &Leader, held: Position) {
        let floor = run.feed.log.floor();
        let mut stream = run.watch(Start::After(held), &[]);
        let word = next(&mut stream).await;
        assert_eq!(
            word.event,
            Some(Event::SnapshotRequired(proto::SnapshotRequired {
                oldest_seq: floor.seq + 1,
            }))
        );
        assert!(stream.next().await.is_none(), "one word, then the end");
    }

    let run = fresh(9_000);
    let id = run.register(0, 1, "model-a");
    let held = run.head();
    for flip in 0..WATCHED_EVENTS + 2 {
        let status = if flip % 2 == 0 {
            WorkerStatus::Ready
        } else {
            WorkerStatus::NotReady
        };
        stand(&run.objects, &run.store, id, status);
    }
    assert!(
        held.seq < run.feed.log.floor().seq,
        "the ring let the place go"
    );
    let now = clock();
    assert!(run.store.list_unproven(now), "the list is unproven still");
    told_at_once(&run, held).await;
    assert!(run.store.list_unproven(now) && !run.store.decides_nothing(now));

    let term = held.term;
    let before_the_start = Position { seq: 8_999, term };
    let past_the_head = Position {
        seq: run.head().seq + 1,
        term,
    };
    let under_no_term = Position {
        seq: held.seq,
        term: 0,
    };
    for lost in [before_the_start, past_the_head, under_no_term] {
        let mut stream = run.watch(Start::After(lost), &[]);
        parks(&mut stream, Waker::noop());
        assert!(run.store.decides_nothing(clock()), "{lost:?}");
    }
    told_at_once(&run, held).await;
}

/// The feed task checks settlement from its start (here, the first watch), held watch or none.
#[tokio::test(start_paused = true)]
async fn a_list_proven_before_a_watcher_resumes_holds_no_watch() {
    let held = place_of_the_run_before();
    let run = fresh(9_000);
    let id = run.register(1, 1, "model-a");
    stand(&run.objects, &run.store, id, WorkerStatus::Ready);
    let mut first = run.watch(Start::Snapshot, &[]);
    next(&mut first).await;
    time::sleep(SETTLE + LOOK + QUARTER).await;
    assert!(!run.store.list_unproven(clock()));
    let mut stream = run.watch(Start::After(held), &[]);
    let word = next(&mut stream).await;
    assert!(
        matches!(word.event, Some(Event::SnapshotRequired(_))),
        "{word:?}"
    );
    assert!(!run.store.decides_nothing(clock()));
}

/// The role change must wake even a held stream.
#[tokio::test(start_paused = true)]
async fn a_lead_that_ends_under_the_hold_ends_the_held_stream() {
    let held = place_of_the_run_before();
    let run = fresh(9_000);
    let mut stream = run.watch(Start::After(held), &[]);
    turns().await;
    let (woken, waker) = Woken::waker();
    parks(&mut stream, &waker);
    run.role.send_replace(None);
    woken.reads(1).await;
    let ended = last_word(&mut stream).await;
    assert_eq!(
        (ended.code(), ended.message()),
        (
            Code::Aborted,
            "this replica no longer leads under the watch's term"
        )
    );
}

/// On the standby's first take, inherited rows count as proven even with a pending verdict.
#[tokio::test]
async fn a_standby_that_takes_the_lead_over_its_leaders_rows_holds_no_watch() {
    let leader = leader();
    leader.register(0, 1, "model-a");
    let mut standby = standby();
    standby.follows(&leader);
    assert_eq!(
        standby.elector.tick(Instant::now()).expect("a tick"),
        TickOutcome::Acquired { term: 2 }
    );
    // The election's report tells the store a take ahead of its term.
    let taken = clock();
    standby.store.lead_taken(2, true);
    standby.store.set_term(2);
    standby.lag.forget();
    standby.role.send_replace(Some(2));
    let source = Source {
        store: Arc::clone(&standby.store),
        objects: Arc::clone(&standby.objects),
        feed: standby.feed.clone(),
        fence: standby.elector.fence(),
        role: standby.role.subscribe(),
        term: Some(2),
        follows: Arc::clone(&standby.sync),
    };
    let lost = Position {
        seq: standby.feed.log.head().seq + 5,
        term: 2,
    };
    let start = Start::After(lost);
    let opened = open(
        source,
        &standby.readers,
        &told("gateway-a"),
        start,
        Vec::new(),
    );
    let mut stream = opened.expect("a seat for the watch");
    let word = next(&mut stream).await;
    assert!(
        matches!(word.event, Some(Event::SnapshotRequired(_))),
        "{word:?}"
    );
    assert!(!standby.store.list_unproven(taken) && !standby.store.decides_nothing(taken));
}

#[tokio::test(start_paused = true)]
async fn an_unsynced_standby_holds_a_resumed_watch_over_its_rows_until_settled() {
    let leader = leader();
    let id = leader.register(0, 1, "model-a");
    stand(&leader.objects, &leader.store, id, WorkerStatus::Ready);
    let mut standby = standby();
    standby.follows(&leader);
    assert_eq!(
        standby.elector.tick(Instant::now()).expect("a tick"),
        TickOutcome::Acquired { term: 2 }
    );
    standby.store.lead_taken(2, false);
    standby.store.set_term(2);
    standby.store.lead_opened(clock());
    standby.lag.forget();
    standby.role.send_replace(Some(2));
    let source = Source {
        store: Arc::clone(&standby.store),
        objects: Arc::clone(&standby.objects),
        feed: standby.feed.clone(),
        fence: standby.elector.fence(),
        role: standby.role.subscribe(),
        term: Some(2),
        follows: Arc::clone(&standby.sync),
    };
    let lost = Position {
        seq: standby.feed.log.head().seq + 5,
        term: 2,
    };
    let mut stream = open(
        source,
        &standby.readers,
        &told("gateway-a"),
        Start::After(lost),
        Vec::new(),
    )
    .expect("a seat for the watch");
    parks(&mut stream, Waker::noop());
    assert!(standby.store.decides_nothing(clock()));
    time::sleep(SETTLE + LOOK + QUARTER).await;
    let word = next(&mut stream).await;
    assert!(
        matches!(word.event, Some(Event::SnapshotRequired(_))),
        "{word:?}"
    );
    assert!(!standby.store.decides_nothing(clock()));
}

#[tokio::test(start_paused = true)]
async fn a_later_unsynced_takeover_cannot_inherit_an_earlier_leads_settle_time() {
    let leader = leader();
    let id = leader.register(0, 1, "model-a");
    stand(&leader.objects, &leader.store, id, WorkerStatus::Ready);
    let mut standby = standby();
    standby.follows(&leader);
    assert_eq!(
        standby.elector.tick(Instant::now()).expect("a tick"),
        TickOutcome::Acquired { term: 2 }
    );
    standby.store.lead_taken(2, false);
    standby.store.set_term(2);
    standby.store.lead_opened(clock());
    standby.lag.forget();
    standby.role.send_replace(Some(2));
    standby
        .feed
        .start(standby.role.subscribe(), Arc::clone(&standby.store));
    // Let Looks record the first lead's proof epoch (first tick at LOOK) and stop just before settlement.
    time::sleep(SETTLE + QUARTER).await;
    assert!(standby.store.list_unproven(clock()));

    // A later unsynced takeover opens while the role channel coalesces None into Some(4).
    standby.store.lead_taken(4, false);
    standby.store.set_term(4);
    standby.store.lead_opened(clock());
    standby.role.send_replace(None);
    standby.role.send_replace(Some(4));
    time::sleep(LOOK + QUARTER).await;
    assert!(
        standby.store.list_unproven(clock()),
        "the new unsynced takeover inherited the earlier settle timestamp"
    );
    time::sleep(SETTLE + LOOK).await;
    assert!(!standby.store.list_unproven(clock()));
}

#[test]
fn a_delayed_look_starts_settling_only_after_the_lead_opens() {
    let run = leader();
    let id = run.register(0, 1, "model-a");
    stand(&run.objects, &run.store, id, WorkerStatus::Ready);
    run.store.lead_taken(2, false);

    let t0 = Instant::now();
    let clock = Arc::new(Mutex::new(t0));
    let guard = run.store.lock_workers();
    let (started_tx, started_rx) = mpsc::channel();
    let look_store = Arc::clone(&run.store);
    let look_clock = Arc::clone(&clock);
    let waiter = thread::spawn(move || {
        let mut looks = Looks::default();
        started_tx.send(()).expect("signal start");
        looks.look(&look_store, || *look_clock.lock());
        looks
    });
    started_rx.recv().expect("thread started");
    thread::sleep(Duration::from_millis(20));

    let opened = t0 + SETTLE;
    *clock.lock() = opened;
    run.store.lead_opened(opened);
    drop(guard);

    let mut looks = waiter.join().expect("look thread");
    let before_settle = opened + SETTLE - Duration::from_millis(1);
    looks.look(&run.store, || before_settle);
    assert!(
        run.store.list_unproven(before_settle),
        "a look blocked before lead_opened credited its wait toward SETTLE"
    );
    let at_settle = opened + SETTLE;
    looks.look(&run.store, || at_settle);
    assert!(!run.store.list_unproven(at_settle));
}

/// A membership or status change resets the settle time, as does a look without proof.
#[test]
fn the_rows_are_settled_once_they_read_proven_at_one_epoch_for_the_settle_time() {
    let start = Instant::now();
    let at = |looks: u32| start + looks * LOOK;
    let short = SETTLE - Duration::from_millis(1);
    let mut looks = Looks::default();
    assert!(!looks.settled(None, at(0)), "no proof");
    assert!(!looks.settled(Some(7), at(1)), "the first sight of it");
    assert!(!looks.settled(Some(7), at(1) + short));
    assert!(!looks.settled(Some(8), at(1) + SETTLE));
    assert!(!looks.settled(Some(8), at(1) + SETTLE + short));
    assert!(!looks.settled(None, at(20)));
    assert!(!looks.settled(Some(8), at(21)));
    assert!(looks.settled(Some(8), at(21) + SETTLE));
}

#[test]
fn a_runs_log_starts_at_a_place_drawn_below_the_bound_and_apart_from_another_runs() {
    let starts: Vec<u64> = (0..64)
        .map(|_| journaled(&LeasePlace::Process, 1).1.head().seq)
        .collect();
    assert!(
        starts.iter().all(|&first| first < FIRST_PLACES),
        "{starts:?}"
    );
    let mut apart = starts.clone();
    apart.sort_unstable();
    apart.dedup();
    assert_eq!(apart.len(), starts.len(), "{starts:?}");
}
