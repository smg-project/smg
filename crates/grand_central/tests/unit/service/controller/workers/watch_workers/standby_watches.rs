use super::*;

const BRIEF: Duration = Duration::from_millis(200);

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

#[tokio::test]
async fn a_same_position_restore_invalidates_cached_cuts_and_tells_live_watches_to_start_again() {
    let leader_a = leader();
    leader_a.register(0, 1, "model-a");
    let standby = standby();
    standby.follows(&leader_a);
    let mut live = standby.watch(Start::Snapshot, &[]);
    let first_page = next(&mut live).await;
    let at = leader_a.head();
    assert_eq!((first_page.seq, first_page.term), (at.seq, at.term));
    let Some(Event::Snapshot(rows_a)) = first_page.event else {
        panic!("initial snapshot");
    };
    assert_eq!(rows_a.workers.len(), 1);
    assert_eq!(rows_a.workers[0].url, key(0));

    // A second leader under the same term writes a different worker at the identical (term, seq).
    let leader_b = leader();
    leader_b.register(99, 1, "model-a");
    assert_eq!(leader_b.head(), at);
    let cut_b = leader_b.objects.checkpoint(&leader_b.store);
    assert_eq!(cut_b.at, at);
    let restored = standby.follower.restore(cut_b, None, Default::default());
    assert!(matches!(restored, Ok(true)), "{restored:?}");

    // While `live` is still open (keeping Readers' cache alive), GetSnapshot / new watches must
    // see the replacement worker instead of the stale cached cut from leader A.
    let cached = standby
        .readers
        .cut(true, &standby.objects, &standby.store)
        .expect("a cut");
    assert_eq!(
        cached
            .rows
            .iter()
            .map(|r| r.facts.key.as_str())
            .collect::<Vec<_>>(),
        vec![key(99).as_str()],
        "cached cut must reflect restored replacement rows at identical (term, seq)"
    );

    let mut fresh = standby.watch(Start::Snapshot, &[]);
    let fresh_page = next(&mut fresh).await;
    let Some(Event::Snapshot(rows_b)) = fresh_page.event else {
        panic!("fresh snapshot");
    };
    assert_eq!(
        rows_b
            .workers
            .iter()
            .map(|w| w.url.as_str())
            .collect::<Vec<_>>(),
        vec![key(99).as_str()],
        "new watch must not reuse pre-restore cached cut"
    );

    // The live tail cursor from before the restore must receive SnapshotRequired.
    let word = time::timeout(BRIEF, live.next())
        .await
        .expect("live watch must wake on same-position restore")
        .expect("live watch must yield SnapshotRequired")
        .expect("ok event");
    assert!(
        matches!(word.event, Some(Event::SnapshotRequired(_))),
        "expected SnapshotRequired, got {word:?}"
    );
    assert!(live.next().await.is_none());
}

#[tokio::test]
async fn a_resumed_watch_misses_no_same_position_restore_between_open_caught_up_and_first_poll() {
    let leader_a = leader();
    leader_a.register(0, 1, "model-a");
    let standby = standby();
    standby.follows(&leader_a);
    let at = leader_a.head();

    // Case 1: admitted as caught_up, then a same-position restore lands before the first poll.
    let mut resumed = standby.watch(Start::After(at), &[]);
    assert!(resumed.caught_up(), "caught up before restore");

    let leader_b = leader();
    leader_b.register(99, 1, "model-a");
    assert_eq!(leader_b.head(), at);
    let cut_b = leader_b.objects.checkpoint(&leader_b.store);
    assert!(matches!(
        standby.follower.restore(cut_b, None, Default::default()),
        Ok(true)
    ));

    let word = time::timeout(BRIEF, resumed.next())
        .await
        .expect("resumed watch must not park after same-position restore before first poll")
        .expect("resumed watch must yield SnapshotRequired")
        .expect("ok event");
    assert!(
        matches!(word.event, Some(Event::SnapshotRequired(_))),
        "expected SnapshotRequired, got {word:?}"
    );
    assert!(resumed.next().await.is_none());

    // Case 2: opened, then a same-position restore lands before caught_up() is checked.
    let standby_b = super::standby();
    standby_b.follows(&leader_a);
    let mut opened = standby_b.watch(Start::After(at), &[]);
    let leader_c = leader();
    leader_c.register(100, 1, "model-a");
    assert_eq!(leader_c.head(), at);
    let cut_c = leader_c.objects.checkpoint(&leader_c.store);
    assert!(matches!(
        standby_b.follower.restore(cut_c, None, Default::default()),
        Ok(true)
    ));

    assert!(
        !opened.caught_up(),
        "watch opened before a same-position restore must not report caught_up"
    );
    let word = time::timeout(BRIEF, opened.next())
        .await
        .expect("watch opened before restore must emit SnapshotRequired")
        .expect("word")
        .expect("ok event");
    assert!(
        matches!(word.event, Some(Event::SnapshotRequired(_))),
        "expected SnapshotRequired, got {word:?}"
    );
    assert!(opened.next().await.is_none());
}

#[tokio::test]
async fn a_watch_reconnecting_after_a_same_position_restore_gets_snapshot_required() {
    let leader_a = leader();
    leader_a.register(0, 1, "model-a");
    let standby = standby();
    standby.follows(&leader_a);
    let at = leader_a.head();

    // Leader A advances past this standby's head before the standby restores B at `at`.
    leader_a.register(1, 1, "model-a");
    let a_ahead = leader_a.head();
    assert_eq!((a_ahead.seq, a_ahead.term), (at.seq + 1, at.term));

    let leader_b = leader();
    leader_b.register(99, 1, "model-a");
    assert_eq!(leader_b.head(), at);
    let cut_b = leader_b.objects.checkpoint(&leader_b.store);
    assert!(matches!(
        standby.follower.restore(cut_b, None, Default::default()),
        Ok(true)
    ));

    // A gateway holding leader A's (term, seq) reconnects after B's restore: the reused floor is
    // ambiguous and must not report caught_up or park.
    let mut reconnected = standby.watch(Start::After(at), &[]);
    assert!(
        !reconnected.caught_up(),
        "reconnecting at a reused floor after same-position restore must not report caught_up"
    );
    let word = time::timeout(BRIEF, reconnected.next())
        .await
        .expect("reconnected watch must emit SnapshotRequired instead of parking")
        .expect("word")
        .expect("ok event");
    assert!(
        matches!(word.event, Some(Event::SnapshotRequired(_))),
        "expected SnapshotRequired, got {word:?}"
    );
    assert!(reconnected.next().await.is_none());
    drop(reconnected);

    // A gateway holding A's (T, n+1) before B writes n+1 must not park waiting to attach to B.
    let mut before_b_writes = standby.watch(Start::After(a_ahead), &[]);
    assert!(!before_b_writes.caught_up());
    let word = time::timeout(BRIEF, before_b_writes.next())
        .await
        .expect("stale cursor ahead of reused floor must emit SnapshotRequired instead of parking")
        .expect("word")
        .expect("ok event");
    assert!(
        matches!(word.event, Some(Event::SnapshotRequired(_))),
        "expected SnapshotRequired, got {word:?}"
    );
    assert!(before_b_writes.next().await.is_none());
    drop(before_b_writes);

    // Taking a fresh snapshot delivers B's rows and still tails subsequent writes from B's floor.
    let mut fresh = standby.watch(Start::Snapshot, &[]);
    let page = next(&mut fresh).await;
    let Some(Event::Snapshot(rows)) = page.event else {
        panic!("expected snapshot, got {page:?}");
    };
    assert_eq!(
        rows.workers
            .iter()
            .map(|w| w.url.as_str())
            .collect::<Vec<_>>(),
        vec![key(99).as_str()]
    );
    let added = leader_b.register(101, 1, "model-a");
    standby.follows(&leader_b);
    let next_event = next(&mut fresh).await;
    let Some(Event::Registered(row)) = next_event.event else {
        panic!("expected registration after snapshot, got {next_event:?}");
    };
    assert_eq!(row.id, added.0);

    // Once B writes its own (T, n+1), A's unverified (T, n+1) cursor must still get
    // SnapshotRequired rather than reporting caught_up over B's different rows.
    let after = leader_b.head();
    assert_eq!(after, a_ahead);
    let mut stale_after = standby.watch(Start::After(a_ahead), &[]);
    assert!(
        !stale_after.caught_up(),
        "cursor past local restore high-water mark under a reused term must not report caught_up"
    );
    let word = time::timeout(BRIEF, stale_after.next())
        .await
        .expect("stale cursor under reused term must emit SnapshotRequired")
        .expect("word")
        .expect("ok event");
    assert!(
        matches!(word.event, Some(Event::SnapshotRequired(_))),
        "expected SnapshotRequired, got {word:?}"
    );
    assert!(stale_after.next().await.is_none());
    drop(stale_after);

    // Once a higher non-reused term lands, resumes under that term work normally.
    leader_b.store.set_term(at.term + 1);
    standby.follows(&leader_b);
    let next_term = leader_b.head();
    assert_eq!(next_term.term, at.term + 1);
    let resumed = standby.watch(Start::After(next_term), &[]);
    assert!(
        resumed.caught_up(),
        "position under a later non-reused term must resume normally"
    );
}

#[tokio::test]
async fn a_same_term_rollback_does_not_park_a_stale_watch_before_or_after_restore() {
    let leader_a = leader();
    leader_a.register(0, 1, "model-a");
    leader_a.register(1, 1, "model-a");
    let standby = standby();
    standby.follows(&leader_a);
    let ahead = leader_a.head();

    // Case 1: watch admitted at A's (T, n+1) before standby rolls back to B's (T, n).
    let mut admitted = standby.watch(Start::After(ahead), &[]);
    assert!(admitted.caught_up(), "caught up before rollback");

    let leader_b = leader();
    leader_b.register(99, 1, "model-a");
    let rolled_back = leader_b.head();
    assert_eq!(rolled_back.term, ahead.term);
    assert!(rolled_back.seq < ahead.seq);
    let cut_b = leader_b.objects.checkpoint(&leader_b.store);
    assert!(matches!(
        standby.follower.restore(cut_b, None, Default::default()),
        Ok(true)
    ));

    let word = time::timeout(BRIEF, admitted.next())
        .await
        .expect("admitted watch must not park after same-term rollback")
        .expect("word")
        .expect("ok event");
    assert!(
        matches!(word.event, Some(Event::SnapshotRequired(_))),
        "expected SnapshotRequired, got {word:?}"
    );
    assert!(admitted.next().await.is_none());

    // Case 2: watch reconnecting with A's (T, n+1) after the rollback must also not park.
    let mut reconnected = standby.watch(Start::After(ahead), &[]);
    assert!(!reconnected.caught_up());
    let word = time::timeout(BRIEF, reconnected.next())
        .await
        .expect("reconnected watch must not park after same-term rollback")
        .expect("word")
        .expect("ok event");
    assert!(
        matches!(word.event, Some(Event::SnapshotRequired(_))),
        "expected SnapshotRequired, got {word:?}"
    );
    assert!(reconnected.next().await.is_none());
}

#[tokio::test(start_paused = true)]
async fn a_same_writer_backlog_resync_keeps_a_behind_watch_held_and_post_restore_cursors_valid_across_promotion(
) {
    use crate::service::elector::Take;

    let take_a = Take {
        holder: "leader-a".to_owned(),
        stamp: 11,
    };
    let take_b = Take {
        holder: "leader-b".to_owned(),
        stamp: 22,
    };

    let leader_a = leader();
    leader_a.register(0, 1, "model-a");
    let mut standby = standby();
    standby.follows(&leader_a);
    standby
        .feed
        .log
        .note_take(leader_a.head().term, None, true, take_a.clone());

    // Leader A adds worker 1 at `cut_at` (still present in snapshot), then removes worker 1 at
    // `removed_at`, then adds worker 2 at `after_remove`.
    let w1 = leader_a.register(1, 1, "model-a");
    let cut_a = leader_a.objects.checkpoint(&leader_a.store);
    let cut_at = cut_a.at;
    assert!(leader_a.objects.remove(&leader_a.store, w1, 1).is_some());
    let removed_at = leader_a.head();
    assert_eq!(
        (removed_at.seq, removed_at.term),
        (cut_at.seq + 1, cut_at.term)
    );
    let w2 = leader_a.register(2, 1, "model-a");
    let after_remove = leader_a.head();

    // Standby restores Leader A's earlier `cut_a` (same term, same take, forward seq): a synced
    // standby at `cut_at` must hold a watcher whose cursor is `removed_at` rather than emitting
    // SnapshotRequired (which would let the gateway install `cut_a` and revive removed worker 1).
    let restored = standby
        .feed
        .log
        .restoring_as(Some(&(take_a.clone(), cut_at.term)), || {
            standby.follower.restore(cut_a, None, Default::default())
        });
    assert!(matches!(restored, Ok(true)), "{restored:?}");

    let mut behind_watch = standby.watch(Start::After(removed_at), &[]);
    let (woken, waker) = Woken::waker();
    parks(&mut behind_watch, &waker);

    // Once standby catches up to `after_remove`, the held watch delivers only `w2` without a
    // snapshot, and post-restore cursors under term 1 remain valid in `holds`.
    standby.follows(&leader_a);
    woken.reads(1).await;
    let event = next(&mut behind_watch).await;
    let Some(Event::Registered(row)) = &event.event else {
        panic!("expected post-remove registration, got {event:?}");
    };
    assert_eq!(
        (row.id, event.seq, event.term),
        (w2.0, after_remove.seq, after_remove.term)
    );
    drop(behind_watch);

    let resumed = standby.watch(Start::After(after_remove), &[]);
    assert!(
        resumed.caught_up(),
        "post-restore cursor under same writer must resume"
    );
    drop(resumed);

    // Failover to term 2 (even with an unproven list): retained term-1 cursors must resume via
    // `holds` without emitting SnapshotRequired or engaging the unproven-list hold.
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
    let mut failover_watch = open(
        source,
        &standby.readers,
        &told("gateway-b"),
        Start::After(removed_at),
        Vec::new(),
    )
    .expect("failover watch opens");
    let event = time::timeout(BRIEF, failover_watch.next())
        .await
        .expect("retained term-1 cursor must resume immediately on promoted leader")
        .expect("event")
        .expect("ok");
    let Some(Event::Registered(row)) = &event.event else {
        panic!("expected w2 registration across promotion, got {event:?}");
    };
    assert_eq!(row.id, w2.0);
    assert!(
        !standby.store.decides_nothing(clock()),
        "valid retained term-1 cursor must not engage the unproven-list hold"
    );
    drop(failover_watch);

    // Converse: a different-take forward restore under term 1 still marks term 1 reused and
    // rejects stale cursors with SnapshotRequired.
    let leader_c = leader();
    leader_c.register(0, 1, "model-a");
    let leader_b = leader();
    leader_b.register(90, 1, "model-a");
    leader_b.register(91, 1, "model-a");
    let cut_b = leader_b.objects.checkpoint(&leader_b.store);
    let cut_b_at = cut_b.at;
    let standby_other = super::standby();
    standby_other.follows(&leader_c);
    assert!(cut_b_at.seq > standby_other.feed.log.head().seq);
    standby_other
        .feed
        .log
        .note_take(cut_b_at.term, None, true, take_a);
    let restored = standby_other
        .feed
        .log
        .restoring_as(Some(&(take_b, cut_b_at.term)), || {
            standby_other
                .follower
                .restore(cut_b, None, Default::default())
        });
    assert!(matches!(restored, Ok(true)), "{restored:?}");
    let mut stale = standby_other.watch(Start::After(cut_b_at), &[]);
    assert!(!stale.caught_up());
    let word = time::timeout(BRIEF, stale.next())
        .await
        .expect("different-take restore must emit SnapshotRequired")
        .expect("word")
        .expect("ok");
    assert!(matches!(word.event, Some(Event::SnapshotRequired(_))));
}

#[tokio::test(start_paused = true)]
async fn a_watch_parked_across_a_same_writer_restore_does_not_hold_decisions_after_promotion() {
    use crate::service::elector::Take;

    let take_a = Take {
        holder: "leader-a".to_owned(),
        stamp: 11,
    };
    let take_b = Take {
        holder: "leader-b".to_owned(),
        stamp: 22,
    };

    let leader_a = leader();
    leader_a.register(0, 1, "model-a");
    let mut standby = standby();
    standby.follows(&leader_a);
    standby
        .feed
        .log
        .note_take(leader_a.head().term, None, true, take_a.clone());

    leader_a.register(1, 1, "model-a");
    let cut_a = leader_a.objects.checkpoint(&leader_a.store);
    let cut_at = cut_a.at;
    leader_a.register(2, 1, "model-a");
    let target = leader_a.head();
    assert_eq!((target.seq, target.term), (cut_at.seq + 1, cut_at.term));

    // Park the watch on `(T, n+1)` before the same-writer restore at `(T, n)`.
    let mut parked = standby.watch(Start::After(target), &[]);
    parks(&mut parked, Waker::noop());

    let restored = standby
        .feed
        .log
        .restoring_as(Some(&(take_a.clone(), cut_at.term)), || {
            standby.follower.restore(cut_a, None, Default::default())
        });
    assert!(matches!(restored, Ok(true)), "{restored:?}");
    parks(&mut parked, Waker::noop());

    // Replay reaches `target` and standby promotes with an unproven list before the next poll.
    standby.follows(&leader_a);
    assert!(standby.feed.holds(target, None));
    assert_eq!(
        standby.elector.tick(Instant::now()).expect("a tick"),
        TickOutcome::Acquired { term: 2 }
    );
    standby.store.lead_taken(2, false);
    standby.store.set_term(2);
    standby.store.lead_opened(clock());
    standby.lag.forget();
    standby.role.send_replace(Some(2));
    assert!(standby.store.list_unproven(clock()));

    let polled = poll(&mut parked, Waker::noop());
    assert!(
        !standby.store.decides_nothing(clock()),
        "watch parked across verified same-writer restore must not engage holds_watch after promotion"
    );
    let Poll::Ready(Some(Ok(word))) = polled else {
        panic!("expected SnapshotRequired after restart invalidation, got {polled:?}");
    };
    assert!(matches!(word.event, Some(Event::SnapshotRequired(_))));
    assert!(parked.next().await.is_none());

    // Converse: a foreign-writer restore marks term 1 reused, so the parked watch still holds.
    let leader_a2 = leader();
    leader_a2.register(0, 1, "model-a");
    let mut standby_other = super::standby();
    standby_other.follows(&leader_a2);
    standby_other
        .feed
        .log
        .note_take(leader_a2.head().term, None, true, take_a);

    let leader_b = leader();
    leader_b.register(90, 1, "model-a");
    leader_b.register(91, 1, "model-a");
    let cut_b = leader_b.objects.checkpoint(&leader_b.store);
    let cut_b_at = cut_b.at;
    leader_b.register(92, 1, "model-a");
    let foreign_target = leader_b.head();
    assert_eq!(
        (foreign_target.seq, foreign_target.term),
        (cut_b_at.seq + 1, cut_b_at.term)
    );

    let mut foreign_watch = standby_other.watch(Start::After(foreign_target), &[]);
    parks(&mut foreign_watch, Waker::noop());

    let restored = standby_other
        .feed
        .log
        .restoring_as(Some(&(take_b, cut_b_at.term)), || {
            standby_other
                .follower
                .restore(cut_b, None, Default::default())
        });
    assert!(matches!(restored, Ok(true)), "{restored:?}");
    standby_other.follows(&leader_b);
    assert!(!standby_other.feed.holds(foreign_target, None));
    assert_eq!(
        standby_other.elector.tick(Instant::now()).expect("a tick"),
        TickOutcome::Acquired { term: 2 }
    );
    standby_other.store.lead_taken(2, false);
    standby_other.store.set_term(2);
    standby_other.store.lead_opened(clock());
    standby_other.lag.forget();
    standby_other.role.send_replace(Some(2));

    parks(&mut foreign_watch, Waker::noop());
    assert!(
        standby_other.store.decides_nothing(clock()),
        "foreign-writer restore must still engage holds_watch on unproven promotion"
    );
    time::sleep(MemoryStore::UNPROVEN_FOR + LOOK + QUARTER).await;
    let word = next(&mut foreign_watch).await;
    assert!(matches!(word.event, Some(Event::SnapshotRequired(_))));
    assert!(foreign_watch.next().await.is_none());
}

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

#[tokio::test]
async fn a_watch_ahead_of_its_standby_under_another_take_of_the_term_starts_again_at_once() {
    use crate::service::elector::Take;

    let leader = leader();
    leader.register(0, 1, "model-a");
    let standby = standby();
    standby.follows(&leader);
    let take = Take {
        holder: "leader-a".to_owned(),
        stamp: 11,
    };
    standby.feed.log.note_take(1, None, true, take);
    leader.register(1, 1, "model-a");
    let ahead = leader.head();
    let written_by = |stamp: u64, holder: &str| proto::WatchWorkersRequest {
        resume_term: 1,
        resume_acquired_at_micros: stamp,
        resume_acquired_by: holder.to_owned(),
        ..Default::default()
    };
    for (stamp, holder) in [(11, "leader-a"), (0, "")] {
        let waits = standby.watch(Start::After(ahead), &[]);
        parks(
            &mut waits.resumed_by(&written_by(stamp, holder)),
            &Woken::waker().1,
        );
    }
    let lost = standby.watch(Start::After(ahead), &[]);
    let word = next(&mut lost.resumed_by(&written_by(11, "leader-b"))).await;
    assert!(
        matches!(word.event, Some(Event::SnapshotRequired(_))),
        "{word:?}"
    );
}

#[tokio::test]
async fn a_restore_between_snapshot_pages_tells_the_watch_to_start_again() {
    use crate::service::elector::Take;

    let of = |holder: &str| Take {
        holder: holder.to_owned(),
        stamp: 11,
    };
    let (ours, other) = (of("leader-a"), of("leader-b"));
    let mine = leader();
    let theirs = leader();
    for leader in [&mine, &theirs] {
        leader.register_wide(0);
        leader.register_wide(1);
    }
    let term = mine.head().term;
    for restore_take in [other, ours.clone()] {
        let standby = standby();
        standby.follows(&mine);
        standby.feed.log.note_take(term, None, true, ours.clone());
        let mut stream = standby.watch(Start::Snapshot, &[]);
        let first = next(&mut stream).await;
        assert!(
            matches!(first.event, Some(Event::Snapshot(ref page)) if !page.last),
            "{first:?}"
        );
        assert_eq!(first.acquired_by, "leader-a");

        let cut = theirs.objects.checkpoint(&theirs.store);
        let restored = standby
            .feed
            .log
            .restoring_as(Some(&(restore_take, term)), || {
                standby.follower.restore(cut, None, Default::default())
            });
        assert!(matches!(restored, Ok(true)), "{restored:?}");
        let word = next(&mut stream).await;
        assert!(
            matches!(word.event, Some(Event::SnapshotRequired(_))),
            "restore between snapshot pages must end with SnapshotRequired, got {word:?}"
        );
        assert_eq!(
            (word.acquired_at_micros, word.acquired_by.as_str()),
            (0, "")
        );
    }
}

#[tokio::test]
async fn a_standbys_watch_resumed_where_its_log_cannot_come_is_told_to_start_again() {
    let leader = leader();
    leader.register(0, 1, "model-a");
    leader.store.set_term(3);
    let (standby, unled) = (standby(), standby());
    standby.follows(&leader);
    let head = standby.feed.log.head();
    assert_eq!((head, head.term), (leader.head(), 3));
    let floor = standby.feed.log.floor();
    let retained = u64::try_from(WATCHED_EVENTS).expect("a count of events");
    let lost = [
        Position {
            seq: head.seq + retained + 1,
            term: head.term,
        },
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

#[tokio::test]
async fn a_standbys_held_watch_is_told_to_start_again_where_a_later_term_starts_before_its_place() {
    let leader = leader();
    leader.register(0, 1, "model-a");
    let standby = standby();
    standby.follows(&leader);
    leader.register(1, 1, "model-a");
    leader.register(2, 1, "model-a");
    let lost = leader.head();
    let mut stream = standby.watch(Start::After(lost), &[]);
    turns().await;
    let (woken, waker) = Woken::waker();
    parks(&mut stream, &waker);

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

#[tokio::test]
async fn a_standbys_held_watch_is_told_to_start_again_at_its_own_replicas_take() {
    let leader = leader();
    leader.register(0, 1, "model-a");
    let mut standby = standby();
    standby.follows(&leader);
    leader.register(1, 1, "model-a");
    leader.register(2, 1, "model-a");
    let lost = leader.head();
    let mut stream = standby.watch(Start::After(lost), &[]);
    turns().await;
    let (woken, waker) = Woken::waker();
    parks(&mut stream, &waker);

    // The take, as the serve makes it: the lease, the list's word, the term's start, the
    // forgotten frame, then the role's word. No row is written.
    assert_eq!(
        standby.elector.tick(Instant::now()).expect("a tick"),
        TickOutcome::Acquired { term: 2 }
    );
    standby.store.lead_taken(2, true);
    standby.store.set_term(2);
    standby.lag.forget();
    standby.role.send_replace(Some(2));
    // The new term started one place past the standby's head: the held place is past it still.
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

#[tokio::test(start_paused = true)]
async fn a_standby_that_takes_the_lead_over_no_row_holds_its_held_watch_on() {
    for restore_first in [false, true] {
        let leader = leader();
        let mut standby = standby();
        standby.follows(&leader);
        let empty = leader.objects.checkpoint(&leader.store);
        leader.register(1, 1, "model-a");
        leader.register(2, 1, "model-a");
        let lost = leader.head();
        let mut stream = standby.watch(Start::After(lost), &[]);
        parks(&mut stream, Waker::noop());
        if restore_first {
            let restored = standby.follower.restore(empty, None, Default::default());
            assert!(matches!(restored, Ok(true)), "{restored:?}");
        }

        assert_eq!(
            standby.elector.tick(Instant::now()).expect("a tick"),
            TickOutcome::Acquired { term: 2 }
        );
        // The take's own step opens the lead: the list's bound counts from there.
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
}

#[tokio::test]
async fn a_standbys_watch_ends_at_the_lapse_of_its_standbys_sync_and_not_before() {
    let leader = leader();
    leader.register(0, 1, "model-a");
    let standby = standby_within(BRIEF);
    standby.follows(&leader);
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

        standby.standing.send_replace(lease_names(holder, 2));
        standby.lag.forget();
        standby.role.send_replace(None);
        woken.reads(1).await;
        let ended = last_word(&mut stream).await;
        assert_eq!(Follows::named_by(&ended), named, "{holder}");
        assert!(stream.next().await.is_none(), "the end");
    }
}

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

#[tokio::test]
async fn a_standbys_sync_is_read_before_the_cut_and_before_each_page_and_each_entry() {
    let leader = leader();
    leader.register(0, 1, "model-a");
    let standby = standby();
    standby.follows(&leader);
    let mut tailing = standby.watch(Start::Snapshot, &[]);
    next(&mut tailing).await;
    let wide = 3;
    for n in 1..=wide {
        leader.register_wide(n);
    }
    standby.follows(&leader);
    next(&mut tailing).await;
    let mut paging = standby.watch(Start::Snapshot, &[]);
    let page = next(&mut paging).await;
    assert!(
        matches!(&page.event, Some(Event::Snapshot(rows)) if !rows.last),
        "a first page of several"
    );
    let mut unstarted = standby.watch(Start::Snapshot, &[]);

    standby.lag.forget();
    for stream in [&mut tailing, &mut paging, &mut unstarted] {
        let (taken, ended) = to_the_last_word(stream, wide).await;
        assert_eq!(taken, 0, "handed over after the sync was gone");
        assert_eq!(Follows::named_by(&ended), "127.0.0.1:1");
        assert!(stream.next().await.is_none(), "the end");
    }
}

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
    assert_eq!(standby.readers.open_of(&told("gateway-a")), WATCHES_MAX);
    drop(streams);
    assert_eq!(standby.readers.open_of(&told("gateway-a")), 0);
    open().expect("a seat given back");
}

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

    let second = leader.register(1, 1, "model-a");
    standby.follows(&leader);
    let told = next(&mut stream).await;
    let Some(Event::Registered(row)) = &told.event else {
        panic!("a registration: {told:?}");
    };
    assert_eq!(row.id, second.0);
}

#[tokio::test]
async fn a_standbys_parked_watch_is_ended_at_the_lapse_by_the_serves_teller_of_the_role() {
    let leader = leader();
    leader.register(0, 1, "model-a");
    let standby = standby_within(BRIEF);
    standby.follows(&leader);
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
    // The transport takes the page and comes back for more: the stream parks. A host held past
    // the bound ends the watch here, at its lapse, and the case has nothing to show.
    while let Poll::Ready(told) = poll(&mut stream, &waker) {
        if !matches!(told, Some(Ok(_))) {
            assert!(
                lapse.is_none_or(|lapse| Instant::now() >= lapse),
                "the watch ended ahead of its standby's lapse: {told:?}"
            );
            return;
        }
    }
    woken.passes(0).await;
    let Poll::Ready(Some(Err(ended))) = poll(&mut stream, &waker) else {
        panic!("the word at the lapse found the watch standing");
    };
    assert_eq!(Follows::named_by(&ended), "127.0.0.1:1");
    assert!(stream.next().await.is_none(), "the end");
}
