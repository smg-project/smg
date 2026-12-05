//! A fresh leader's hold of a watch of the run before: which watch is held, and what ends the hold.

use super::*;

/// The place a watcher holds of the run before: one this run's log, which
/// starts after 9,000, does not hold.
fn place_of_the_run_before() -> Position {
    let before = leading(journaled_from(&LeasePlace::Process, 1_000));
    before.register(0, 1, "model-a");
    before.head()
}

/// A fresh run leads a list nobody has proven, and a watcher that
/// resumes there from a place of the run before holds a proven one. Its
/// stream is held, open and silent, while no row stands and while a row
/// waits for its verdict. It is told to start again once the rows have
/// read proven for the settle time, and not before. From its first held
/// step to that word the leader decides nothing, whether a held stream
/// stands or was cut.
#[tokio::test(start_paused = true)]
async fn a_fresh_leader_holds_a_watch_of_the_run_before_until_its_rows_are_proven_and_settled() {
    let held = place_of_the_run_before();
    let run = fresh(9_000);
    assert!(!run.store.decides_nothing(clock()), "no watch is held yet");
    let mut stream = run.watch(Start::After(held), &[]);
    parks(&mut stream, Waker::noop());
    assert!(run.store.decides_nothing(clock()));
    // The held stream is cut and its watcher dials again: the word stood
    // through the gap, and the next stream is held as the first was.
    drop(stream);
    assert!(run.store.decides_nothing(clock()));
    let mut stream = run.watch(Start::After(held), &[]);
    parks(&mut stream, Waker::noop());

    // The run's first registration lands and waits for its verdict,
    // longer than the settle time.
    time::sleep(QUARTER).await;
    let id = run.register(1, 1, "model-a");
    time::sleep(SETTLE + LOOK + 2 * QUARTER).await;
    parks(&mut stream, Waker::noop());
    // The verdict lands. The rows read proven, and have not for the
    // settle time: the first look behind a write is one look behind it.
    stand(&run.objects, &run.store, id, WorkerStatus::Ready);
    time::sleep(SETTLE + 2 * QUARTER).await;
    parks(&mut stream, Waker::noop());
    assert!(run.store.decides_nothing(clock()));
    // The next look finds them settled.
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

/// The word's bound ends the hold whatever the rows read. A watcher held
/// while a row still waits for its verdict, or while no row stands, is
/// told to start again at the bound, and the leader decides from there.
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
        // Inside the bound by more than a look: held.
        time::sleep(MemoryStore::UNPROVEN_FOR - LOOK - 2 * QUARTER).await;
        parks(&mut stream, Waker::noop());
        assert!(run.store.decides_nothing(clock()), "{registers}");
        // Past it by a look: the look at the bound woke the stream.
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

/// A watcher's waker that polls its stream again inside the wake, as a
/// runtime's other thread may while the feed's task still passes its
/// wakes. It keeps what the stream told. Once, at its first wake at or
/// behind the instant of `leap`, it moves the clock on by `leap`'s time
/// behind that poll: the stream then stands parked ahead of the task's
/// next line.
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
            // Nothing can wait inside a wake. `advance` moves the paused
            // clock at its first poll, and waits only to let timers run.
            let _ = Future::poll(
                pin!(time::advance(by)),
                &mut Context::from_waker(Waker::noop()),
            );
            assert_eq!(now.elapsed(), by, "the clock moved");
        }
    }
}

/// The look that finds the bound passed is made whatever the clock reads
/// when the feed's task turns. A held stream is woken by the last look
/// ahead of the bound and polled inside that wake, as on a runtime's
/// other thread: it reads the hold and parks behind the task's wake. The
/// bound passes ahead of the task's next turn, which finds the word no
/// longer unproven by the clock. The task looks all the same, turns the
/// word and wakes the stream: its watcher is told to start again by that
/// wake alone, with no write and no poll of the case's.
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

/// The feed's task reads the word's bound at every turn, whatever woke it.
/// A list written more often than a look puts every look off, so the task
/// makes none. The first write behind the bound turns the word all the
/// same: its wake tells a held watch to start again, and the task owes no
/// look from there.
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
    // The last write ahead of the bound had its turn: no look was made.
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

/// A watch that asks for a snapshot is never held, and neither is one
/// that resumes at a place this run's log holds. Under an unproven list
/// each is answered as ever, and turns no word: the leader decides.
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

/// The hold is for a place of another history alone. A watcher of this
/// run that the ring let go while the list is unproven holds this run's
/// list, an older copy. It is told to start again at once, as ever, and
/// turns no word: the leader decides. A place the log cannot tell is
/// held as another history's: one before the place its line started at,
/// one past its head, one under no term. The first of them turns the
/// word, and a watcher of this run is told at once beside it still.
#[tokio::test(start_paused = true)]
async fn a_watcher_of_this_run_that_the_ring_let_go_is_not_held_under_an_unproven_list() {
    /// `run` tells a watcher that resumes from `held` to start again at
    /// its first step.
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
    // The ring turns over: more writes than it retains.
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

/// The feed's task looks from its start, held watch or none. A list that
/// was proven and settled before a watcher of the run before resumed
/// holds no stream: the watcher is told to start again at once, and the
/// leader decided throughout.
#[tokio::test(start_paused = true)]
async fn a_list_proven_before_a_watcher_resumes_holds_no_watch() {
    let held = place_of_the_run_before();
    let run = fresh(9_000);
    let id = run.register(1, 1, "model-a");
    stand(&run.objects, &run.store, id, WorkerStatus::Ready);
    // A watch that asks for a snapshot starts the feed's task.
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

/// A lead that ends under the hold ends the held stream as it ends any
/// other: the role's word wakes it, and it is told that its replica no
/// longer leads.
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

/// A standby that takes the lead holds its leader's rows, so its list is
/// proven at the take, a row that waits for its verdict and all. A
/// watcher that resumes there from a place its log does not hold is told
/// to start again at once, as ever, and the new leader decides.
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
    standby.store.lead_taken(taken);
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

/// The rows are settled once they have read proven at one epoch for the
/// settle time. An epoch that moved starts the time again, and so does a
/// look that finds no proof.
#[test]
fn the_rows_are_settled_once_they_read_proven_at_one_epoch_for_the_settle_time() {
    let start = Instant::now();
    let at = |looks: u32| start + looks * LOOK;
    let short = SETTLE - Duration::from_millis(1);
    let mut looks = Looks::default();
    assert!(!looks.settled(None, at(0)), "no proof");
    assert!(!looks.settled(Some(7), at(1)), "the first sight of it");
    assert!(!looks.settled(Some(7), at(1) + short));
    // A row or a status was written: the time starts again.
    assert!(!looks.settled(Some(8), at(1) + SETTLE));
    assert!(!looks.settled(Some(8), at(1) + SETTLE + short));
    // A row waits for its verdict: what was seen is forgotten.
    assert!(!looks.settled(None, at(20)));
    assert!(!looks.settled(Some(8), at(21)));
    assert!(looks.settled(Some(8), at(21) + SETTLE));
}

#[test]
fn a_runs_log_starts_at_a_place_drawn_below_the_bound_and_apart_from_another_runs() {
    let starts: Vec<u64> = (0..64)
        .map(|_| journaled(&LeasePlace::Process, 1).1.log.head().seq)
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
