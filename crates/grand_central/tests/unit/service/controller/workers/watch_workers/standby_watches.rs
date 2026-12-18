//! A standby's watch: what it is told of its applier's writes, its hold, its sync, and its end.

use super::*;

/// A bound a case waits out: short, and long against a host that is held
/// between a frame and the poll behind it.
const BRIEF: Duration = Duration::from_millis(200);

/// A standby's watch reads the standby's own log: the snapshot is its
/// leader's rows at the leader's place, and each event its applier lands
/// is told at the leader's place and term. The word that nobody leads
/// here is told at every move of a standby's serve, and ends no such
/// watch.
#[tokio::test]
async fn a_standbys_watch_is_told_what_its_applier_lands_at_the_leaders_places() {
    let leader = leader();
    let first = leader.register(0, 1, "model-a");
    let standby = standby();
    standby.follows(&leader);
    let mut stream = standby.watch(Start::Snapshot, &[]);
    let page = next(&mut stream).await;
    let at = leader.head();
    assert_eq!(
        (page.seq, page.term, page.membership_epoch),
        (at.seq, at.term, leader.store.epoch())
    );
    let Some(Event::Snapshot(rows)) = page.event else {
        panic!("a snapshot first");
    };
    let ids: Vec<u64> = rows.workers.iter().map(|row| row.id).collect();
    assert_eq!((ids, rows.last), (vec![first.0], true));

    standby.role.send_replace(None);
    let second = leader.register(1, 1, "model-a");
    stand(&leader.objects, &leader.store, second, WorkerStatus::Ready);
    standby.follows(&leader);
    let registered = next(&mut stream).await;
    let Some(Event::Registered(row)) = &registered.event else {
        panic!("a registration: {registered:?}");
    };
    assert_eq!(row.id, second.0);
    let ready = next(&mut stream).await;
    assert_eq!(
        ready.event,
        Some(Event::Status(proto::StatusChanged {
            worker_id: second.0,
            old: proto::WorkerStatus::Pending as i32,
            new: proto::WorkerStatus::Ready as i32,
            health: proto::HealthFlag::Healthy as u32,
        }))
    );
    let head = leader.head();
    assert_eq!(
        [registered, ready].map(|told| (told.seq, told.term, told.membership_epoch)),
        [
            (head.seq - 1, head.term, leader.store.epoch() - 1),
            (head.seq, head.term, leader.store.epoch())
        ]
    );
}

/// A standby that is restored from its leader's snapshot drops the log
/// its watches stood in: an open tail is told to start again, and a watch
/// that starts again reads the restored rows at the snapshot's place.
#[tokio::test]
async fn a_standby_that_is_restored_tells_its_watch_to_start_again() {
    let leader = leader();
    leader.register(0, 1, "model-a");
    let standby = standby();
    standby.follows(&leader);
    let mut stream = standby.watch(Start::Snapshot, &[]);
    next(&mut stream).await;

    leader.register(1, 1, "model-a");
    let cut = leader.objects.checkpoint(&leader.store);
    let restored = standby.follower.restore(cut, None, Default::default());
    assert!(matches!(restored, Ok(true)), "{restored:?}");
    let word = next(&mut stream).await;
    assert!(
        matches!(word.event, Some(Event::SnapshotRequired(_))),
        "{word:?}"
    );
    assert!(stream.next().await.is_none(), "one word, then the end");

    let mut again = standby.watch(Start::Snapshot, &[]);
    let page = next(&mut again).await;
    let at = leader.head();
    assert_eq!((page.seq, page.term), (at.seq, at.term));
    let Some(Event::Snapshot(rows)) = page.event else {
        panic!("a snapshot first");
    };
    assert_eq!(rows.workers.len(), 2);
}

/// A standby's watch stands through its own replica's take where its next
/// step finds the fence leading. The log it reads goes on under the term
/// taken, and the replica's own writes are told there. The standby's loop
/// forgets its frame once the replica holds the lease, and a watch under
/// a term reads no sync. From then the watch stands under that term, and
/// the word that its replica does not lead ends it.
#[tokio::test]
async fn a_standbys_watch_stands_through_its_replicas_take_and_ends_with_that_lead() {
    let leader = leader();
    leader.register(0, 1, "model-a");
    let mut standby = standby();
    standby.follows(&leader);
    let mut stream = standby.watch(Start::Snapshot, &[]);
    let page = next(&mut stream).await;

    assert_eq!(
        standby.elector.tick(Instant::now()).expect("a tick"),
        TickOutcome::Acquired { term: 2 }
    );
    standby.store.set_term(2);
    standby.lag.forget();
    standby.role.send_replace(Some(2));
    let facts = WorkerFacts {
        key: key(1),
        engine: key(1),
        incarnation: 1,
        models: vec!["model-a".to_owned()],
        dp_size: 1,
        ..WorkerFacts::default()
    };
    let laid = standby
        .objects
        .upsert(&standby.store, facts, Registrant::Control);
    let id = laid.expect("a registration").id();
    let told = next(&mut stream).await;
    let Some(Event::Registered(row)) = &told.event else {
        panic!("the promoted replica's own write: {told:?}");
    };
    // The term's start took the place after the leader's last event.
    assert_eq!((row.id, told.seq, told.term), (id.0, page.seq + 2, 2));

    standby.role.send_replace(None);
    let ended = last_word(&mut stream).await;
    assert_eq!(
        (ended.code(), ended.message()),
        (
            Code::Aborted,
            "this replica no longer leads under the watch's term"
        )
    );
}

/// A standby's watch ends where nobody is left to tell its replica's
/// role: the serve is over.
#[tokio::test]
async fn a_standbys_watch_ends_where_its_replicas_serve_is_over() {
    let leader = leader();
    let standby = standby();
    standby.follows(&leader);
    let mut stream = standby.watch(Start::Snapshot, &[]);
    next(&mut stream).await;
    drop(standby.role);
    let ended = last_word(&mut stream).await;
    assert_eq!(
        (ended.code(), ended.message()),
        (Code::Aborted, "this replica is stopping")
    );
    assert!(stream.next().await.is_none(), "the end");
}

/// A standby's applier hands a status the models its row serves, so a
/// watch of one model at a standby is told that model's rows and their
/// statuses alone.
#[tokio::test]
async fn a_standbys_watch_of_one_model_is_told_the_rows_that_serve_it() {
    let leader = leader();
    let mine = leader.register(0, 1, "model-a");
    let other = leader.register(1, 1, "model-b");
    let standby = standby();
    standby.follows(&leader);
    let mut stream = standby.watch(Start::Snapshot, &["model-a"]);
    let page = next(&mut stream).await;
    let Some(Event::Snapshot(page)) = page.event else {
        panic!("a snapshot: {page:?}");
    };
    assert_eq!(
        page.workers.iter().map(|row| row.id).collect::<Vec<_>>(),
        [mine.0]
    );

    // A status of the other model's row is not told; the next, of its
    // own, is.
    for id in [other, mine] {
        stand(&leader.objects, &leader.store, id, WorkerStatus::Ready);
    }
    standby.follows(&leader);
    let status = next(&mut stream).await;
    let Some(Event::Status(status)) = status.event else {
        panic!("a status: {status:?}");
    };
    assert_eq!(status.worker_id, mine.0);
}

/// A watcher that took its leader's last event resumes at a standby that
/// has not applied it yet: the standby's log is the leader's, a write
/// behind. The stream is held, not told to start again, and tells the
/// tail after its place once the applier lands that place.
#[tokio::test]
async fn a_standbys_watch_resumed_ahead_of_its_log_is_held_until_its_applier_lands_the_place() {
    let leader = leader();
    leader.register(0, 1, "model-a");
    let standby = standby();
    standby.follows(&leader);
    leader.register(1, 1, "model-a");
    let taken = leader.head();
    let third = leader.register(2, 1, "model-a");

    let mut stream = standby.watch(Start::After(taken), &[]);
    turns().await;
    let (woken, waker) = Woken::waker();
    parks(&mut stream, &waker);
    standby.follows(&leader);
    woken.reads(1).await;
    let told = next(&mut stream).await;
    let Some(Event::Registered(row)) = &told.event else {
        panic!("the write after the place it took: {told:?}");
    };
    assert_eq!(
        (row.id, told.seq, told.term),
        (third.0, taken.seq + 1, taken.term)
    );
}

/// A place a standby's log cannot come to holds no stream: each is told
/// to start again at once. The furthest place the log may come to, and a
/// place under a later term than its head's, are held.
#[tokio::test]
async fn a_standbys_watch_resumed_where_its_log_cannot_come_is_told_to_start_again() {
    let leader = leader();
    leader.register(0, 1, "model-a");
    // The leader's store enters a later term: its head stands under it,
    // and so does the head of the standby that follows it.
    leader.store.set_term(3);
    let (standby, unled) = (standby(), standby());
    standby.follows(&leader);
    let head = standby.feed.log.head();
    assert_eq!((head, head.term), (leader.head(), 3));
    let floor = standby.feed.log.floor();
    let retained = u64::try_from(WATCHED_EVENTS).expect("a count of events");
    let lost = [
        // Further past the head than the log retains: a leader that held
        // it restores this standby, and its log restarts.
        Position {
            seq: head.seq + retained + 1,
            term: head.term,
        },
        // Past the head under a term below the head's: no leader's terms
        // fall.
        Position {
            seq: head.seq + 1,
            term: head.term - 1,
        },
    ];
    for place in lost {
        let mut stream = standby.watch(Start::After(place), &[]);
        let word = next(&mut stream).await;
        assert_eq!(
            word.event,
            Some(Event::SnapshotRequired(proto::SnapshotRequired {
                oldest_seq: floor.seq + 1,
            })),
            "{place:?}"
        );
        assert!(stream.next().await.is_none(), "one word, then the end");
    }
    let held = [
        Position {
            seq: head.seq + retained,
            term: head.term,
        },
        Position {
            seq: head.seq + 1,
            term: head.term + 1,
        },
    ];
    for place in held {
        let mut stream = standby.watch(Start::After(place), &[]);
        let (_, waker) = Woken::waker();
        parks(&mut stream, &waker);
    }

    // No term names a history, at a standby whose head names none either.
    let head = unled.feed.log.head();
    assert_eq!(head.term, 0);
    let place = Position {
        seq: head.seq + 1,
        term: 0,
    };
    let mut stream = unled.watch(Start::After(place), &[]);
    let word = next(&mut stream).await;
    assert!(
        matches!(word.event, Some(Event::SnapshotRequired(_))),
        "{word:?}"
    );
}

/// A held place of a leader that died is never landed: the later leader's
/// term starts before it. The hold ends where the head's term passes the
/// place's, and the stream is told to start again.
#[tokio::test]
async fn a_standbys_held_watch_is_told_to_start_again_where_a_later_term_starts_before_its_place() {
    let leader = leader();
    leader.register(0, 1, "model-a");
    let standby = standby();
    standby.follows(&leader);
    // Two writes the leader told a watcher and no standby.
    leader.register(1, 1, "model-a");
    leader.register(2, 1, "model-a");
    let lost = leader.head();
    let mut stream = standby.watch(Start::After(lost), &[]);
    turns().await;
    let (woken, waker) = Woken::waker();
    parks(&mut stream, &waker);

    // The later leader's term starts at the place after the standby's
    // head: the held place is past the head still, under a lower term.
    standby.lands(&Entry {
        at: Position {
            seq: lost.seq - 1,
            term: lost.term + 1,
        },
        event: Written::Term,
    });
    woken.reads(1).await;
    let word = next(&mut stream).await;
    assert!(
        matches!(word.event, Some(Event::SnapshotRequired(_))),
        "{word:?}"
    );
    assert!(stream.next().await.is_none(), "one word, then the end");
}

/// A watcher held ahead of its standby's log is not held through that
/// standby's own take of the lead. The place it holds is a write of the
/// leader that left, which this replica never applied. The take wakes the
/// parked stream with no row written. Its step finds its own replica
/// leading, and a replica that leads holds no place past its own head. So
/// the stream is told to start again at the take, and does not wait for
/// that replica's first write. The standby holds a row of its leader, so
/// the list it leads is proven at the take.
#[tokio::test]
async fn a_standbys_held_watch_is_told_to_start_again_at_its_own_replicas_take() {
    let leader = leader();
    leader.register(0, 1, "model-a");
    let mut standby = standby();
    standby.follows(&leader);
    // Two writes the leader told a watcher and no standby.
    leader.register(1, 1, "model-a");
    leader.register(2, 1, "model-a");
    let lost = leader.head();
    let mut stream = standby.watch(Start::After(lost), &[]);
    turns().await;
    let (woken, waker) = Woken::waker();
    parks(&mut stream, &waker);

    // The take, as the serve makes it: the lease, the list's word, the
    // term's start, the forgotten frame, then the role's word. No row is
    // written.
    assert_eq!(
        standby.elector.tick(Instant::now()).expect("a tick"),
        TickOutcome::Acquired { term: 2 }
    );
    standby.store.lead_taken(2, true);
    standby.store.set_term(2);
    standby.lag.forget();
    standby.role.send_replace(Some(2));
    // The new term started one place past the standby's head: the held
    // place is past the head still.
    let head = standby.feed.log.head();
    assert_eq!((head.seq, head.term), (lost.seq - 1, 2));
    woken.reads(1).await;
    let word = next(&mut stream).await;
    assert!(
        matches!(word.event, Some(Event::SnapshotRequired(_))),
        "{word:?}"
    );
    assert!(stream.next().await.is_none(), "one word, then the end");
}

/// A standby that holds no row leads an unproven list from its take. A
/// watcher it held ahead of its log is then held on, as a leader holds a
/// watcher of another run: the place it holds is another history's, and
/// the list it holds is a proven one. It is told to start again where
/// the word ends: here at the bound, since no row was registered.
#[tokio::test(start_paused = true)]
async fn a_standby_that_takes_the_lead_over_no_row_holds_its_held_watch_on() {
    let leader = leader();
    let mut standby = standby();
    // The standby follows its leader's term and no row: the leader told
    // its two registrations to a watcher and to no standby.
    standby.follows(&leader);
    leader.register(1, 1, "model-a");
    leader.register(2, 1, "model-a");
    let lost = leader.head();
    let mut stream = standby.watch(Start::After(lost), &[]);
    parks(&mut stream, Waker::noop());

    assert_eq!(
        standby.elector.tick(Instant::now()).expect("a tick"),
        TickOutcome::Acquired { term: 2 }
    );
    // The take's own step opens the lead: the list's bound counts from
    // there.
    standby.store.lead_taken(2, true);
    standby.store.set_term(2);
    standby.store.lead_opened(clock());
    standby.lag.forget();
    standby.role.send_replace(Some(2));
    parks(&mut stream, Waker::noop());
    assert!(standby.store.decides_nothing(clock()));
    time::sleep(MemoryStore::UNPROVEN_FOR + LOOK + QUARTER).await;
    let word = next(&mut stream).await;
    assert!(
        matches!(word.event, Some(Event::SnapshotRequired(_))),
        "{word:?}"
    );
    assert!(stream.next().await.is_none(), "one word, then the end");
}

/// A standby's watch stands while its standby is synced and ends at the
/// lapse of that sync: no sooner, and at the first step behind it. Frames
/// that land inside the bound keep the watch open past the lapse of the
/// frame it was opened under: a stream notes no instant of its own. The
/// end is the refusal of a watch's open by a standby that is not synced,
/// with the leader its lease names.
///
/// Each poll is held to the lapse that stood before it: a poll that
/// stands began ahead of that lapse, and the watch ends no sooner than
/// it. A host that is held makes the case less sharp and never red.
#[tokio::test]
async fn a_standbys_watch_ends_at_the_lapse_of_its_standbys_sync_and_not_before() {
    let leader = leader();
    leader.register(0, 1, "model-a");
    let standby = standby_within(BRIEF);
    standby.follows(&leader);
    // Frames land until half a bound past the lapse of the first.
    let fed_until = standby.lapse().map(|first| first + BRIEF / 2);
    let mut stream = standby.watch(Start::Snapshot, &[]);
    let (_, waker) = Woken::waker();
    let ended = loop {
        if fed_until.is_some_and(|until| Instant::now() < until) {
            standby.lag.applied(Instant::now());
        }
        let lapse = standby.lapse();
        let began = Instant::now();
        match poll(&mut stream, &waker) {
            Poll::Ready(Some(Err(ended))) => {
                assert!(
                    lapse.is_none_or(|lapse| Instant::now() >= lapse),
                    "the watch ended ahead of its standby's lapse"
                );
                break ended;
            }
            stood => assert!(
                lapse.is_some_and(|lapse| began < lapse),
                "the watch stood past its standby's lapse: {stood:?}"
            ),
        }
        time::sleep(BRIEF / 16).await;
    };
    assert_eq!(Follows::named_by(&ended), "127.0.0.1:1");
    assert!(stream.next().await.is_none(), "the end");
}

/// A watcher whose watch a standby ended resumes at the leader that end
/// names, from the place of the last event it took. It is told every
/// event since, the ones its standby never applied among them, and none
/// twice.
#[tokio::test]
async fn a_watcher_its_standby_ended_resumes_at_the_leader_and_misses_no_event() {
    let leader = leader();
    leader.register(0, 1, "model-a");
    let standby = standby();
    standby.follows(&leader);
    let mut stream = standby.watch(Start::Snapshot, &[]);
    next(&mut stream).await;
    let second = leader.register(1, 1, "model-a");
    standby.follows(&leader);
    let taken = next(&mut stream).await;
    let Some(Event::Registered(row)) = &taken.event else {
        panic!("a registration: {taken:?}");
    };
    assert_eq!(row.id, second.0);

    // The standby is cut off: its leader's next write does not reach it,
    // and its sync goes.
    let third = leader.register(2, 1, "model-a");
    standby.lag.forget();
    let ended = last_word(&mut stream).await;
    assert_eq!(Follows::named_by(&ended), "127.0.0.1:1");
    assert!(stream.next().await.is_none(), "the end");

    let place = Position {
        seq: taken.seq,
        term: taken.term,
    };
    let mut resumed = leader.watch(Start::After(place), &[]);
    let told = next(&mut resumed).await;
    let Some(Event::Registered(row)) = &told.event else {
        panic!("the write its standby never applied: {told:?}");
    };
    assert_eq!(
        (row.id, told.seq, told.term),
        (third.0, taken.seq + 1, taken.term)
    );
    let (_, waker) = Woken::waker();
    parks(&mut resumed, &waker);
}

/// A standby's loop forgets its frame where its lease names another
/// leader's term, and once its own replica holds the lease. Either ends
/// that standby's watches at their next step, ahead of any bound: a
/// change of leader does not wait for the sync's lapse. The end names the
/// leader that lease names: the new one, or nobody where the lease names
/// this replica and its fence does not lead yet.
#[tokio::test]
async fn a_standbys_watch_ends_at_once_where_its_standbys_frame_is_forgotten() {
    for (holder, named) in [("controller-2@127.0.0.1:3", "127.0.0.1:3"), (STANDBY, "")] {
        let leader = leader();
        leader.register(0, 1, "model-a");
        let standby = standby();
        standby.follows(&leader);
        let mut stream = standby.watch(Start::Snapshot, &[]);
        next(&mut stream).await;
        turns().await;
        let (woken, waker) = Woken::waker();
        parks(&mut stream, &waker);

        // The election's sight of the take, the loop's forgetting, and
        // the role's word that the serve tells at that turn of the lag.
        standby.standing.send_replace(lease_names(holder, 2));
        standby.lag.forget();
        standby.role.send_replace(None);
        woken.reads(1).await;
        let ended = last_word(&mut stream).await;
        assert_eq!(Follows::named_by(&ended), named, "{holder}");
        assert!(stream.next().await.is_none(), "the end");
    }
}

/// A watcher that resumes ahead of its standby's log is held for the
/// applier. Where that standby is no longer synced the hold ends as its
/// other watches do. A standby cut off from its leader never lands the
/// place, so the watcher is sent on to the leader.
#[tokio::test]
async fn a_standbys_held_watch_ends_where_its_standby_is_no_longer_synced() {
    let leader = leader();
    leader.register(0, 1, "model-a");
    let standby = standby();
    standby.follows(&leader);
    leader.register(1, 1, "model-a");
    let taken = leader.head();

    let mut stream = standby.watch(Start::After(taken), &[]);
    turns().await;
    let (woken, waker) = Woken::waker();
    parks(&mut stream, &waker);
    standby.lag.forget();
    standby.role.send_replace(None);
    woken.reads(1).await;
    let ended = last_word(&mut stream).await;
    assert_eq!(Follows::named_by(&ended), "127.0.0.1:1");
    assert!(stream.next().await.is_none(), "the end");
}

/// A standby's sync is read where the fence is: before the cut is taken,
/// before each page of a snapshot and before each entry of a read is
/// handed over. A watch at any of the three ends there, though its next
/// page and its next entry were ready before the sync was gone.
#[tokio::test]
async fn a_standbys_sync_is_read_before_the_cut_and_before_each_page_and_each_entry() {
    let leader = leader();
    leader.register(0, 1, "model-a");
    let standby = standby();
    standby.follows(&leader);
    // One watch inside a read of its tail: the read took three entries,
    // and the watcher one of them.
    let mut tailing = standby.watch(Start::Snapshot, &[]);
    next(&mut tailing).await;
    let wide = 3;
    for n in 1..=wide {
        leader.register_wide(n);
    }
    standby.follows(&leader);
    next(&mut tailing).await;
    // One inside its snapshot's pages, a wide row a page: one page taken.
    let mut paging = standby.watch(Start::Snapshot, &[]);
    let page = next(&mut paging).await;
    assert!(
        matches!(&page.event, Some(Event::Snapshot(rows)) if !rows.last),
        "a first page of several"
    );
    // And one not started.
    let mut unstarted = standby.watch(Start::Snapshot, &[]);

    standby.lag.forget();
    for stream in [&mut tailing, &mut paging, &mut unstarted] {
        let (taken, ended) = to_the_last_word(stream, wide).await;
        assert_eq!(taken, 0, "handed over after the sync was gone");
        assert_eq!(Follows::named_by(&ended), "127.0.0.1:1");
        assert!(stream.next().await.is_none(), "the end");
    }
}

/// A watch its standby ended gives its seat back when the transport lets
/// the stream go, as every watch does. The watcher's next open is not
/// refused for the watches that ended.
#[tokio::test]
async fn a_watch_its_standby_ended_gives_its_seat_back() {
    let standby = standby();
    let open = || standby.opens(standby.role.subscribe(), Start::Snapshot, &[]);
    let mut streams: Vec<Watching> = (0..WATCHES_MAX)
        .map(|_| open().expect("a seat for the watch"))
        .collect();
    let refused = open().expect_err("a watch past the principal's ceiling");
    assert_eq!(refused.code(), Code::ResourceExhausted);

    standby.lag.forget();
    for stream in &mut streams {
        assert_eq!(last_word(stream).await.code(), Code::Unavailable);
        assert!(stream.next().await.is_none(), "the end");
    }
    // Ended and not let go yet: the seats are the streams'.
    assert_eq!(standby.readers.open_of(&told("gateway-a")), WATCHES_MAX);
    drop(streams);
    assert_eq!(standby.readers.open_of(&told("gateway-a")), 0);
    open().expect("a seat given back");
}

/// A watch under a term reads no sync. A leader follows nobody and its
/// lag holds no frame: asked, it would refuse as a standby that is not
/// synced. Its watch is cut, told its tail and parked all the same.
#[tokio::test]
async fn a_watch_under_a_term_reads_no_sync() {
    let leader = leader();
    assert!(
        leader.sync.at(Instant::now()).is_err(),
        "the kit's leader holds no frame of a leader's"
    );
    leader.register(0, 1, "model-a");
    let mut stream = leader.watch(Start::Snapshot, &[]);
    next(&mut stream).await;
    let second = leader.register(1, 1, "model-a");
    let told = next(&mut stream).await;
    let Some(Event::Registered(row)) = &told.event else {
        panic!("a registration: {told:?}");
    };
    assert_eq!(row.id, second.0);
    let (_, waker) = Woken::waker();
    parks(&mut stream, &waker);
}

/// The role's word wakes a standby's parked watch, and the step it wakes
/// finds the sync standing: nothing ends. The serve tells that word at
/// every move while its replica does not lead, so such a watch pays one
/// read of the lag a move and parks again.
#[tokio::test]
async fn a_word_of_the_role_that_finds_the_sync_standing_ends_no_standbys_watch() {
    let leader = leader();
    leader.register(0, 1, "model-a");
    let standby = standby();
    standby.follows(&leader);
    let mut stream = standby.watch(Start::Snapshot, &[]);
    next(&mut stream).await;
    turns().await;
    let (woken, waker) = Woken::waker();
    for wakes in 1..=3 {
        parks(&mut stream, &waker);
        standby.role.send_replace(None);
        woken.reads(wakes).await;
    }
    parks(&mut stream, &waker);

    // The watch is whole: the next event its applier lands is told.
    let second = leader.register(1, 1, "model-a");
    standby.follows(&leader);
    let told = next(&mut stream).await;
    let Some(Event::Registered(row)) = &told.event else {
        panic!("a registration: {told:?}");
    };
    assert_eq!(row.id, second.0);
}

/// The serve's own teller ends a standby's parked watch at the lapse of
/// its sync, with no poll of its transport and no write to its log. The
/// teller's loop moves at that lapse and tells there, as at every move,
/// that this replica does not lead. The word wakes the parked stream,
/// and the step it wakes reads the sync gone. Told at its change alone,
/// the word would not be told there, and the watch would stay parked at
/// a standby cut off from its leader.
#[tokio::test]
async fn a_standbys_parked_watch_is_ended_at_the_lapse_by_the_serves_teller_of_the_role() {
    let leader = leader();
    leader.register(0, 1, "model-a");
    let standby = standby_within(BRIEF);
    standby.follows(&leader);
    // The teller as the serve runs it: over this replica's fence, its
    // election's sights and its lag. Its first words are told ahead of
    // the watch.
    let (phase, readiness) = detached(
        standby.elector.fence(),
        standby.standing.subscribe(),
        Arc::clone(&standby.lagged),
    );
    phase.send_replace(Phase::Serving);
    let (_stop, stopped) = watch::channel(false);
    let (word, role) = watch::channel(None);
    let mut teller = JoinSet::new();
    teller.spawn(tell_role(readiness, stopped, Vec::new(), word));
    turns().await;

    let lapse = standby.lapse();
    let mut stream = standby
        .opens(role, Start::Snapshot, &[])
        .expect("a seat for the watch");
    turns().await;
    let (woken, waker) = Woken::waker();
    // The transport takes the page and comes back for more: the stream
    // parks. A host held past the bound ends the watch here, at its
    // lapse, and the case has nothing to show.
    while let Poll::Ready(told) = poll(&mut stream, &waker) {
        if !matches!(told, Some(Ok(_))) {
            assert!(
                lapse.is_none_or(|lapse| Instant::now() >= lapse),
                "the watch ended ahead of its standby's lapse: {told:?}"
            );
            return;
        }
    }
    // From here the stream is polled behind a wake alone. The first wake
    // is the teller's word at the lapse, and the watch ends there.
    woken.passes(0).await;
    let Poll::Ready(Some(Err(ended))) = poll(&mut stream, &waker) else {
        panic!("the word at the lapse found the watch standing");
    };
    assert_eq!(Follows::named_by(&ended), "127.0.0.1:1");
    assert!(stream.next().await.is_none(), "the end");
}
