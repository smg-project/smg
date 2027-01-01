use super::*;

fn leader_as(identity: &str) -> Leader {
    let (store, log, feed) = journaled_from(&LeasePlace::File("shared".into()), 0);
    let mut elector =
        Elector::alone(identity, ElectionSettings::default()).expect("valid settings");
    let at = Instant::now();
    let Ok(TickOutcome::Acquired { term }) = elector.tick(at) else {
        panic!("a free lease is taken at the first tick");
    };
    store.set_term(term);
    if let Some(record) = elector.observed() {
        log.note_take(term, None, false, record.take());
    }
    let first_take = elector.observed().map(|record| (term, record.take()));
    Leader {
        elector,
        objects: holder(&store),
        store,
        log,
        feed,
        role: watch::channel(Some(term)).0,
        term,
        at,
        first_take,
    }
}

fn worker(key: &str) -> WorkerFacts {
    WorkerFacts {
        key: key.to_owned(),
        engine: key.to_owned(),
        incarnation: 1,
        models: vec!["m".to_owned()],
        dp_size: 1,
        ..WorkerFacts::default()
    }
}

fn row_keys(objects: &Objects<Members>, store: &MemoryStore) -> Vec<String> {
    objects
        .checkpoint(store)
        .rows
        .into_iter()
        .map(|row| row.facts.key)
        .collect()
}

#[test]
fn a_reconnect_with_matching_term_take_and_seq_resumes_incrementally() {
    let leader_a = leader_as("leader-a@10.0.0.1:30100");
    leader_a.registers(worker("http://alpha:8000"));
    let head_a = leader_a.log.head();
    let source_a = leader_a.replication();

    let (store, log, _) = journaled_from(&LeasePlace::File("shared".into()), 0);
    let objects = holder(&store);
    let follower = standby::Follower::new(Arc::clone(&store), log, Arc::clone(&objects));
    let mut first = joined_with(
        &source_a,
        STANDBY,
        leader_a.term,
        START,
        None,
        0,
        leader_a.at,
    );
    follower
        .apply(&batch(first.look(leader_a.at)), leader_a.at)
        .expect("follows leader A");
    let (place, take_a) = follower.place_with_take();
    assert_eq!(place, head_a);
    assert!(take_a.is_some());
    drop(first);

    leader_a.registers(worker("http://alpha-2:8000"));
    let mut resumed = joined_with(
        &source_a,
        STANDBY,
        leader_a.term,
        place,
        take_a.as_ref(),
        0,
        leader_a.at,
    );
    assert!(matches!(resumed.restore, Restore::No));
    assert_eq!(
        source_a.standing.said(leader_a.term, STANDBY, head_a.seq),
        Some(true)
    );
    let delta = batch(resumed.look(leader_a.at));
    assert!(!delta.resync_required);
    assert_eq!(delta.first_seq, head_a.seq + 1);
    assert_eq!(delta.events.len(), 1);
    follower
        .apply(&delta, leader_a.at)
        .expect("applies incremental delta");
    assert_eq!(
        row_keys(&objects, &store),
        vec!["http://alpha-2:8000", "http://alpha:8000"]
    );
}

#[test]
fn a_standby_from_another_take_under_a_reused_term_is_restored_from_a_snapshot() {
    let leader_a = leader_as("leader-a@10.0.0.1:30100");
    let leader_b = leader_as("leader-b@10.0.0.2:30100");
    assert_eq!(leader_a.term, leader_b.term);
    leader_a.registers(worker("http://alpha:8000"));
    leader_b.registers(worker("http://beta:8000"));
    let head = leader_b.log.head();
    assert_eq!(leader_a.log.head(), head);

    let (store, log, _) = journaled_from(&LeasePlace::File("shared".into()), 0);
    let objects = holder(&store);
    let follower = standby::Follower::new(Arc::clone(&store), log, Arc::clone(&objects));
    let mut feed_a = joined_with(
        &leader_a.replication(),
        STANDBY,
        leader_a.term,
        START,
        None,
        0,
        leader_a.at,
    );
    follower
        .apply(&batch(feed_a.look(leader_a.at)), leader_a.at)
        .expect("follows A");
    let (place, take_a) = follower.place_with_take();
    assert_eq!(place, head);
    assert_eq!(row_keys(&objects, &store), vec!["http://alpha:8000"]);

    let source_b = leader_b.replication();
    let take_b = leader_b.elector.observed().expect("take B").take();
    for wrong in [
        take_a.expect("take A recorded"),
        Take {
            holder: take_b.holder.clone(),
            stamp: take_b.stamp + 1,
        },
        Take {
            holder: "other@10.0.0.9:30100".to_owned(),
            stamp: take_b.stamp,
        },
    ] {
        let mut feed_b = joined_with(
            &source_b,
            STANDBY,
            leader_b.term,
            place,
            Some(&wrong),
            0,
            leader_b.at,
        );
        assert!(
            matches!(feed_b.restore, Restore::Word(Why::Take(p)) if p == head),
            "expected snapshot restore on diverged take {wrong:?}, got {:?}",
            feed_b.restore
        );
        assert_eq!(
            source_b.standing.said(leader_b.term, STANDBY, head.seq),
            Some(false),
            "diverged standby must not be counted as synced before snapshot"
        );
        let word = batch(feed_b.look(leader_b.at));
        assert!(word.resync_required);
        let mut staged = follower.staging();
        let part = batch(feed_b.look(leader_b.at));
        assert_eq!(part.acquired_by, take_b.holder);
        assert_eq!(part.acquired_at_micros, take_b.stamp);
        let (cut, told, spending) = staged
            .take(&part, leader_b.at)
            .expect("snapshot part")
            .expect("whole snapshot");
        let at = cut.at;
        assert_eq!(
            follower.restore(cut, told.as_ref(), spending),
            Ok(true),
            "snapshot replaces diverged rows"
        );
        follower.note_restored(at, &part);
        assert_eq!(row_keys(&objects, &store), vec!["http://beta:8000"]);
        assert_eq!(
            source_b.standing.said(leader_b.term, STANDBY, head.seq),
            Some(false),
            "not synced until standby acknowledges restored cut"
        );
        feed_b.ack(head.seq);
        assert_eq!(
            source_b.standing.said(leader_b.term, STANDBY, head.seq),
            Some(true)
        );
        assert_eq!(follower.place_with_take().1.as_ref(), Some(&take_b));
    }
}

#[test]
fn a_cross_term_failover_after_term_reuse_separates_matching_and_diverged_standbys() {
    let leader_a = leader_as("leader-a@10.0.0.1:30100");
    let leader_b = leader_as("leader-b@10.0.0.2:30100");
    leader_a.registers(worker("http://alpha:8000"));
    leader_b.registers(worker("http://beta:8000"));
    let head_1 = leader_b.log.head();
    let take_a = leader_a.elector.observed().expect("take A").take();
    let take_b = leader_b.elector.observed().expect("take B").take();

    let (store_c, log_c, feed_c) = journaled_from(&LeasePlace::File("shared".into()), 0);
    let objects_c = holder(&store_c);
    let follower_c = standby::Follower::new(
        Arc::clone(&store_c),
        Arc::clone(&log_c),
        Arc::clone(&objects_c),
    );
    let mut feed_b = joined_with(
        &leader_b.replication(),
        "leader-c",
        leader_b.term,
        START,
        None,
        0,
        leader_b.at,
    );
    follower_c
        .apply(&batch(feed_b.look(leader_b.at)), leader_b.at)
        .expect("C follows B");
    assert_eq!(follower_c.place_with_take(), (head_1, Some(take_b.clone())));

    let mut elector_c =
        Elector::alone("leader-c@10.0.0.3:30100", ElectionSettings::default()).expect("valid");
    let at_c = leader_b.at;
    let _ = elector_c.step_down(Some(leader_b.term), at_c);
    let Ok(TickOutcome::Acquired { term: term_c }) =
        elector_c.tick_with_readiness(at_c, true, |term, take, synced| {
            let ok = election::taken(&store_c, term, synced);
            if ok {
                log_c.note_take(term, None, false, take.clone());
            }
            ok
        })
    else {
        panic!("C acquires term 2");
    };
    assert!(term_c > leader_b.term);
    let source_c = Replication::new(
        Arc::clone(&store_c),
        Arc::clone(&log_c),
        elector_c.fence(),
        objects_c,
        Wakes::new(feed_c.moved(), watch::channel(Some(term_c)).1),
    );

    let from_a = joined_with(&source_c, STANDBY, term_c, head_1, Some(&take_a), 0, at_c);
    assert!(
        matches!(from_a.restore, Restore::Word(Why::Take(p)) if p == head_1),
        "standby from diverged take A under term 1 must snapshot on leader C, got {:?}",
        from_a.restore
    );
    assert_eq!(
        source_c.standing.said(term_c, STANDBY, head_1.seq),
        Some(false)
    );

    let mut from_b = joined_with(
        &source_c,
        "standby-b",
        term_c,
        head_1,
        Some(&take_b),
        0,
        at_c,
    );
    assert!(matches!(from_b.restore, Restore::No));
    let delta = batch(from_b.look(at_c));
    assert!(!delta.resync_required);
    assert_eq!(delta.term, term_c);
}

#[test]
fn a_replica_that_joins_late_learns_who_wrote_the_terms_before_its_leaders() {
    let leader_a = leader_as("leader-a@10.0.0.1:30100");
    leader_a.registers(worker("http://alpha:8000"));
    let (place, at) = (leader_a.log.head(), leader_a.at);
    let take_a = leader_a.elector.observed().expect("take A").take();
    let replica = || {
        let (store, log, feed) = journaled_from(&LeasePlace::File("shared".into()), 0);
        let objects = holder(&store);
        let follower =
            standby::Follower::new(Arc::clone(&store), Arc::clone(&log), Arc::clone(&objects));
        (store, log, feed, objects, follower)
    };
    let (store_b, log_b, feed_b, objects_b, follower_b) = replica();
    let mut from_a = joined_with(&leader_a.replication(), "b", 1, START, None, 0, at);
    let live = batch(from_a.look(at));
    follower_b.apply(&live, at).expect("B follows A");
    let mut elector_b =
        Elector::alone("leader-b@10.0.0.2:30100", ElectionSettings::default()).expect("valid");
    let _ = elector_b.step_down(Some(leader_a.term), at);
    let took = elector_b.tick_with_readiness(at, true, |term, take, synced| {
        log_b.restoring_as(Some(&(take.clone(), term)), || {
            election::taken(&store_b, term, synced)
        })
    });
    assert!(matches!(took, Ok(TickOutcome::Acquired { term: 2 })));
    let take_b = elector_b.observed().expect("take B").take();
    let source_b = Replication::new(
        Arc::clone(&store_b),
        Arc::clone(&log_b),
        elector_b.fence(),
        objects_b,
        Wakes::new(feed_b.moved(), watch::channel(Some(2)).1),
    );

    let (_, log, _, _, follower) = replica();
    let mut from_b = joined_with(&source_b, "late", 2, START, None, 0, at);
    for _ in 0..64 {
        if log.head() == log_b.head() {
            break;
        }
        let sent = batch(from_b.look(at));
        follower.apply(&sent, at).expect("the late one follows B");
    }
    assert_eq!(log.head(), log_b.head());
    assert_eq!(log.writer(0, 1), Some(Some(take_a.clone())));
    assert!(log.holds_of(place, Some(&take_a)));
    assert!(
        !log.holds_of(place, Some(&take_b)),
        "another take of term 1"
    );
    let same_holder_other_stamp = Take {
        holder: take_a.holder.clone(),
        stamp: take_a.stamp + 1,
    };
    assert!(
        !log.holds_of(place, Some(&same_holder_other_stamp)),
        "same holder with another stamp"
    );
    let joins = log.join_at(place, 3, &take_b, Some(&take_a));
    assert_eq!(joins, JoinPlace::Held(place), "a standby that A led");
}

#[test]
fn a_promotion_into_a_term_already_followed_records_no_take() {
    let take = Take {
        holder: "local-leader@10.0.0.2:30100".to_owned(),
        stamp: 22,
    };
    let at = Instant::now();
    for (case, follow_store) in [("store-and-log", true), ("log-only", false)] {
        let (store, log, _) = journaled_from(&LeasePlace::File("shared".into()), 0);
        if follow_store {
            let objects = holder(&store);
            let follower = standby::Follower::new(Arc::clone(&store), Arc::clone(&log), objects);
            let unstamped = proto::ReplicationBatch {
                first_seq: 1,
                term: 1,
                events: vec![proto::ReplicationEvent {
                    event: Some(Sent::TermStart(proto::TermStart {})),
                }],
                head_seq: 1,
                ..Default::default()
            };
            follower.apply(&unstamped, at).expect("follows term 1");
        } else {
            log.join(Position { seq: 1, term: 1 })
                .expect("log follows term 1");
        }
        let restarts = log.head_and_restarts().1;
        let started = log.restoring_as(Some(&(take.clone(), 1)), || {
            election::taken(&store, 1, true)
        });
        assert!(
            !started,
            "{case}: promotion into an already-followed term must return false"
        );
        assert_eq!(
            log.writer(restarts, 1),
            Some(None),
            "{case}: taken returned false, so term 1 keeps no take"
        );
    }
}

#[test]
fn a_quiet_historical_term_restores_a_late_replica_instead_of_losing_its_writer() {
    let leader_0 = leader_as("leader-0@10.0.0.1:30100");
    leader_0.registers(worker("http://shared-1:8000"));
    let after_first = leader_0.log.head();
    let at = leader_0.at;
    let take_0 = leader_0.elector.observed().expect("take 0").take();
    let replica = || {
        let (store, log, feed) = journaled_from(&LeasePlace::File("shared".into()), 0);
        let objects = holder(&store);
        let follower =
            standby::Follower::new(Arc::clone(&store), Arc::clone(&log), Arc::clone(&objects));
        (store, log, feed, objects, follower)
    };

    let (store_a, log_a, _, objects_a, follower_a) = replica();
    let mut feed_0a = joined_with(&leader_0.replication(), "a", 1, START, None, 0, at);
    follower_a
        .apply(&batch(feed_0a.look(at)), at)
        .expect("A follows 0");
    let mut elector_a =
        Elector::alone("leader-a@10.0.0.2:30100", ElectionSettings::default()).expect("valid");
    let _ = elector_a.step_down(Some(1), at);
    let took_a = elector_a.tick_with_readiness(at, true, |term, take, synced| {
        log_a.restoring_as(Some(&(take.clone(), term)), || {
            election::taken(&store_a, term, synced)
        })
    });
    assert!(matches!(took_a, Ok(TickOutcome::Acquired { term: 2 })));
    let take_a = elector_a.observed().expect("take A").take();
    let _ = objects_a.upsert(&store_a, worker("http://phantom:8000"), Registrant::Control);
    let diverged_place = log_a.head();

    leader_0.registers(worker("http://shared-2:8000"));
    let (store_b, log_b, feed_b, objects_b, follower_b) = replica();
    let mut feed_0b = joined_with(&leader_0.replication(), "b", 1, START, None, 0, at);
    follower_b
        .apply(&batch(feed_0b.look(at)), at)
        .expect("B follows 0");
    let mut elector_b =
        Elector::alone("leader-b@10.0.0.3:30100", ElectionSettings::default()).expect("valid");
    let _ = elector_b.step_down(Some(1), at);
    let took_b = elector_b.tick_with_readiness(at, true, |term, take, synced| {
        log_b.restoring_as(Some(&(take.clone(), term)), || {
            election::taken(&store_b, term, synced)
        })
    });
    assert!(matches!(took_b, Ok(TickOutcome::Acquired { term: 2 })));
    let take_b = elector_b.observed().expect("take B").take();
    assert_eq!(log_b.head(), diverged_place);
    let source_b = Replication::new(
        Arc::clone(&store_b),
        Arc::clone(&log_b),
        elector_b.fence(),
        objects_b,
        Wakes::new(feed_b.moved(), watch::channel(Some(2)).1),
    );

    let (store_c, log_c, feed_c, objects_c, follower_c) = replica();
    let mut feed_bc = joined_with(&source_b, "c", 2, START, None, 0, at);
    for _ in 0..64 {
        if log_c.head() == log_b.head() {
            break;
        }
        follower_c
            .apply(&batch(feed_bc.look(at)), at)
            .expect("C follows B");
    }
    assert_eq!(log_c.head(), log_b.head());
    let mut elector_c =
        Elector::alone("leader-c@10.0.0.4:30100", ElectionSettings::default()).expect("valid");
    let _ = elector_c.step_down(Some(2), at);
    let took_c = elector_c.tick_with_readiness(at, true, |term, take, synced| {
        log_c.restoring_as(Some(&(take.clone(), term)), || {
            election::taken(&store_c, term, synced)
        })
    });
    assert!(matches!(took_c, Ok(TickOutcome::Acquired { term: 3 })));
    let take_c = elector_c.observed().expect("take C").take();
    let source_c = Replication::new(
        Arc::clone(&store_c),
        Arc::clone(&log_c),
        elector_c.fence(),
        objects_c,
        Wakes::new(feed_c.moved(), watch::channel(Some(3)).1),
    );

    for (name, resume_at, resume_take) in [
        ("late-fresh", START, None),
        ("late-from-t1", after_first, Some(&take_0)),
    ] {
        let (store_d, log_d, _, objects_d, follower_d) = replica();
        if resume_at != START {
            let mut seed = joined_with(&leader_0.replication(), name, 1, START, None, 0, at);
            let first = batch(seed.look(at));
            let prefix = proto::ReplicationBatch {
                events: first.events[..2].to_vec(),
                ..first
            };
            follower_d.apply(&prefix, at).expect("seed through seq 2");
            assert_eq!(log_d.head(), after_first);
        }
        let mut from_c = joined_with(&source_c, name, 3, resume_at, resume_take, 0, at);
        let mut saw_resync = false;
        let mut staged = None;
        for _ in 0..64 {
            if log_d.head() == log_c.head() {
                break;
            }
            let sent = batch(from_c.look(at));
            if sent.resync_required {
                saw_resync = true;
                staged = Some(follower_d.staging());
            } else if let Some(staging) = staged.as_mut() {
                if let Some((cut, told, spending)) = staging.take(&sent, at).expect("part") {
                    staged = None;
                    let cut_at = cut.at;
                    let restored = log_d.restoring_as(Some(&(take_c.clone(), 3)), || {
                        follower_d.restore(cut, told.as_ref(), spending)
                    });
                    assert_eq!(restored, Ok(true));
                    assert_eq!(cut_at, log_c.head());
                }
            } else {
                follower_d.apply(&sent, at).expect("applies batch");
            }
        }
        assert_eq!(log_d.head(), log_c.head(), "{name}: did not catch up");
        assert!(
            !log_d.holds_of(diverged_place, Some(&take_a)),
            "{name}: must not accept take A's diverged cursor at {diverged_place:?}"
        );
        assert!(saw_resync, "{name}: quiet historical term must resync");
        assert_eq!(
            row_keys(&objects_d, &store_d),
            vec!["http://shared-1:8000", "http://shared-2:8000"]
        );
    }

    // Converse: a standby already synced to take B at (2, 4) resumes incrementally on C.
    let mut synced_b = joined_with(
        &source_c,
        "synced-b",
        3,
        diverged_place,
        Some(&take_b),
        0,
        at,
    );
    assert!(matches!(synced_b.restore, Restore::No));
    let delta = batch(synced_b.look(at));
    assert!(!delta.resync_required);
    assert_eq!(delta.term, 3);
}

#[test]
fn a_reconnect_with_missing_or_partial_take_and_nonzero_seq_forces_a_snapshot() {
    let leader = leader_as("leader-a@10.0.0.1:30100");
    leader.registers(worker("http://alpha:8000"));
    let head = leader.log.head();
    let source = leader.replication();
    let take = leader.elector.observed().expect("take").take();

    let fresh = joined_with(&source, STANDBY, leader.term, START, None, 0, leader.at);
    assert!(matches!(fresh.restore, Restore::No));

    for (stamp, holder_id) in [
        (0, String::new()),
        (take.stamp, String::new()),
        (0, take.holder.clone()),
    ] {
        let hello = proto::ReplicaHello {
            replica_id: STANDBY.to_owned(),
            last_applied_seq: head.seq,
            last_applied_term: head.term,
            last_applied_acquired_at_micros: stamp,
            last_applied_acquired_by: holder_id,
            ..proto::ReplicaHello::default()
        };
        let feed = Feed::join(
            &source,
            STANDBY,
            leader.term,
            take.clone(),
            &hello,
            leader.at,
        );
        assert!(
            matches!(feed.restore, Restore::Word(Why::NoTake(p)) if p == head),
            "stamp={stamp} must force snapshot with Why::NoTake, got {:?}",
            feed.restore
        );
        if let Restore::Word(why) = feed.restore {
            let text = why.to_string();
            assert!(
                text.contains("names no take this leader can match")
                    && !text.contains("written by another take"),
                "unexpected restore reason: {text}"
            );
        }
        assert_eq!(
            source.standing.said(leader.term, STANDBY, head.seq),
            Some(false)
        );
    }

    // Leader that never learned the writer of an earlier retained term also reports Why::NoTake.
    let (store_u, log_u, feed_u) = journaled_from(&LeasePlace::File("shared".into()), 0);
    let objects_u = holder(&store_u);
    store_u.set_term(1);
    let _ = objects_u.upsert(&store_u, worker("http://unknown:8000"), Registrant::Control);
    let head_u = log_u.head();
    let mut elector_u =
        Elector::alone("leader-u@10.0.0.4:30100", ElectionSettings::default()).expect("valid");
    let _ = elector_u.step_down(Some(1), leader.at);
    let Ok(TickOutcome::Acquired { term: term_u }) =
        elector_u.tick_with_readiness(leader.at, true, |term, take, synced| {
            let ok = election::taken(&store_u, term, synced);
            if ok {
                log_u.note_take(term, None, false, take.clone());
            }
            ok
        })
    else {
        panic!("leader-u acquires term 2");
    };
    let source_u = Replication::new(
        Arc::clone(&store_u),
        Arc::clone(&log_u),
        elector_u.fence(),
        objects_u,
        Wakes::new(feed_u.moved(), watch::channel(Some(term_u)).1),
    );
    let unknown = joined_with(
        &source_u,
        STANDBY,
        term_u,
        head_u,
        Some(&take),
        0,
        leader.at,
    );
    assert!(
        matches!(unknown.restore, Restore::Word(Why::NoTake(p)) if p == head_u),
        "unknown leader-side take must report Why::NoTake, got {:?}",
        unknown.restore
    );
}
