//! Each decider has a lease file. Restore and gateway removal can leave ends queued for a busy
//! decider's next take. A release queued first for the same lease prevents a second notice.
//! Moving channel ends into a thread scope lets unwinding release the threads waiting on them.

use super::*;

/// What a store told on any thread, by the store's address, in the order
/// told: a lease's counter, and what was said of it or none for its issue.
static TOLD_ACROSS: Mutex<Vec<(usize, u64, Option<Said>)>> = Mutex::new(Vec::new());

fn told_across(store: &MemoryStore, lease: LeaseId, said: Option<Said>) {
    let entry = (
        std::ptr::from_ref(store).addr(),
        lease.0 & 0xffff_ffff,
        said,
    );
    TOLD_ACROSS
        .lock()
        .expect("no case fails under it")
        .push(entry);
}

#[test]
fn a_lease_is_told_issued_before_any_holder_ends_it() {
    fn ended(
        store: &MemoryStore,
        _: &StoreSnapshot,
        found: &Sides,
        said: Said,
        _: Option<DecisionSlot>,
    ) {
        told_across(store, found.record.lease.id, Some(said));
    }
    let store = hosted(MemoryStore::new());
    let a = ready(&store, "http://a:1");
    MemoryStore::set_term(&store, 1);
    store.tell_through(ended);
    let t0 = Instant::now();
    let issue = |at: Instant, parked: &dyn Fn()| {
        let record = LeaseRecord {
            dispatch_deadline: t0 + Duration::from_millis(1),
            ..booking(GatewayId(1), 0, a, at)
        };
        let issued = store.issue_decided(record, |lease| {
            told_across(&store, lease.id, None);
            parked();
        });
        issued.expect("minted under the store's term");
    };
    let issue = &issue;
    let (reached, parked) = mpsc::sync_channel(1);
    let (go, word) = mpsc::sync_channel::<()>(1);
    let (done, swept) = mpsc::sync_channel(1);
    std::thread::scope(|scope| {
        // The first issuer is parked in its tell, under the turn.
        scope.spawn(move || {
            issue(t0, &|| {
                reached.send(()).expect("the case hears the tell");
                word.recv_timeout(PATIENCE)
                    .expect("the case lets the issuer go");
            });
        });
        parked
            .recv_timeout(PATIENCE)
            .expect("the first issue tells");
        // The second issue must wait for the turn before sweeping the first lease.
        scope.spawn(move || {
            issue(t0 + Duration::from_secs(1), &|| ());
            done.send(()).expect("the case waits for the sweep");
        });
        let early = swept.recv_timeout(Duration::from_millis(100));
        assert!(early.is_err(), "the sweep waits for the issue's tell");
        go.send(()).expect("the issuer holds the other end");
        swept.recv_timeout(PATIENCE).expect("the second issue ends");
    });
    let me = std::ptr::from_ref(&store).addr();
    let told = TOLD_ACROSS.lock().expect("no case fails under it");
    let mine = told.iter().filter(|(by, ..)| *by == me);
    let mine: Vec<_> = mine.map(|(_, lease, said)| (*lease, *said)).collect();
    let abandoned = Some(Said::Released(None, ReleaseReason::Abandoned));
    // Even the second lease, already due at issue, must be announced before it expires.
    assert_eq!(mine, [(1, None), (2, None), (1, abandoned), (2, abandoned)]);
}

/// A handed frame runs under the issuing decider's name even while another file's turn is held.
#[test]
fn a_decider_issues_into_its_own_file_and_a_leases_id_names_it() {
    static NAMES: Mutex<Vec<(LeaseId, Option<DecisionSlot>)>> = Mutex::new(Vec::new());
    fn named(_: &MemoryStore, _: &StoreSnapshot, found: &Sides, _: Said, by: Option<DecisionSlot>) {
        let mut names = NAMES.lock().expect("no case fails under it");
        names.push((found.record.lease.id, by));
    }
    let store = Arc::new(hosted(MemoryStore::new()).with_decision_slots(3));
    assert_eq!(store.decision_slots(), 3);
    let a = ready(&store, "http://a:1");
    MemoryStore::set_term(&store, 1);
    store.tell_through(named);
    let (gateway, now) = (GatewayId(1), Instant::now());
    let issue = |decider: u8| {
        let _acting = DecisionSlot::new(decider).enter();
        let record = booking(gateway, 0, a, now);
        let lease = store.issue_decided(record, |_| ());
        lease.expect("minted under the store's term").id
    };
    let (second, third) = (issue(1), issue(2));
    assert!(
        third.0.abs_diff(second.0) > 1,
        "a file mints in a block of its own: {second:?} {third:?}"
    );
    let (reached, parked) = mpsc::sync_channel(1);
    let (go, word) = mpsc::sync_channel::<()>(1);
    std::thread::scope(|scope| {
        let (parked, go) = (parked, go);
        let store = &store;
        // The third decider holds its own turn, parked in an issue's hook.
        scope.spawn(move || {
            let _acting = DecisionSlot::new(2).enter();
            let record = booking(gateway, 0, a, now);
            let issued = store.issue_decided(record, |_| {
                reached.send(()).expect("the case hears the issue");
                word.recv_timeout(PATIENCE)
                    .expect("the case lets the issuer go");
            });
            issued.expect("minted under the store's term");
        });
        parked.recv_timeout(PATIENCE).expect("the issue tells");
        let on_file = MemoryStore::get(store, gateway, second);
        assert_eq!(on_file.map(|record| record.lease.id), Some(second));
        store.hand(&Hand::new(gateway), second, GONE);
        assert_eq!(MemoryStore::get(store, gateway, second), None);
        go.send(()).expect("the issuer holds the other end");
    });
    store.hand(&Hand::new(gateway), third, GONE);
    let names = NAMES.lock().expect("no case fails under it");
    let (second, third) = (
        (second, DecisionSlot::new(1)),
        (third, DecisionSlot::new(2)),
    );
    assert_eq!(*names, [second, third].map(|(lease, by)| (lease, Some(by))));
    drop(names);
    assert_eq!(MemoryStore::live(&store, gateway), 1);
}

#[test]
fn a_restore_leaves_a_working_deciders_leases_to_its_next_take() {
    let now = Instant::now();
    let (store, a, ids) = handed_bed(2, now);
    let leader = hosted(MemoryStore::new());
    assert_eq!(ready(&leader, "http://a:1"), a);
    let cut = leader.checkpoint();
    let (began, working) = mpsc::sync_channel(1);
    let (look, asked) = mpsc::sync_channel::<()>(1);
    let (looked, seen) = mpsc::sync_channel(1);
    std::thread::scope(|scope| {
        let (working, look, seen) = (working, look, seen);
        let store = &store;
        scope.spawn(move || {
            let at_work = store.at_work();
            began.send(()).expect("the case waits for the seat");
            asked
                .recv_timeout(PATIENCE)
                .expect("the case asks for the look");
            at_work.apply();
            looked
                .send(told_ids())
                .expect("the case waits for the look");
        });
        working
            .recv_timeout(PATIENCE)
            .expect("the thread is at work");
        store.hand(&Hand::new(GatewayId(1)), ids[0], GONE);
        assert!(store.restore_from(cut));
        assert_eq!(MemoryStore::live(store, GatewayId(1)), 2);
        assert_eq!(told_ids(), []);
        look.send(())
            .expect("the thread at work waits for the word");
        let removed = Said::Released(None, ReleaseReason::WorkerRemoved);
        assert_eq!(
            seen.recv_timeout(PATIENCE).expect("the look"),
            [(1, GONE), (2, removed)]
        );
    });
    assert_eq!(MemoryStore::live(&store, GatewayId(1)), 0);
    assert_eq!(store.queued(), 0);
    assert_eq!(in_flight(&store), [(a, 0)]);
}

/// A stream end, sweep or read must leave queued work to the busy decider.
#[test]
fn no_thread_acts_at_a_file_beside_the_thread_at_work() {
    let now = Instant::now();
    let (store, _, ids) = handed_bed(2, now);
    let (began, working) = mpsc::sync_channel(1);
    let (look, asked) = mpsc::sync_channel::<()>(1);
    let (looked, seen) = mpsc::sync_channel(1);
    std::thread::scope(|scope| {
        let (working, look, seen) = (working, look, seen);
        let store = &store;
        scope.spawn(move || {
            let at_work = store.at_work();
            began.send(()).expect("the case waits for the seat");
            asked
                .recv_timeout(PATIENCE)
                .expect("the case asks for the look");
            at_work.apply();
            looked
                .send(told_ids())
                .expect("the case waits for the look");
        });
        working
            .recv_timeout(PATIENCE)
            .expect("the thread is at work");
        let hand = Hand::new(GatewayId(1));
        store.hand(&hand, ids[0], GONE);
        store.hand_back(hand);
        let late = now + Duration::from_secs(60);
        assert!(MemoryStore::expire(store, late).is_empty());
        assert_eq!(MemoryStore::live(store, GatewayId(1)), 2);
        assert_eq!(told_ids(), []);
        look.send(())
            .expect("the thread at work waits for the word");
        assert_eq!(seen.recv_timeout(PATIENCE).expect("the look"), [(1, GONE)]);
    });
    assert_eq!(MemoryStore::live(&store, GatewayId(1)), 1);
}

/// The decider marks itself busy, then takes the turn to wait out any hand already notifying
/// under its name before the first decision.
#[test]
fn a_decider_takes_up_its_work_behind_a_hand_that_tells_at_its_file() {
    type Ends = (mpsc::SyncSender<()>, mpsc::Receiver<()>);
    static ENDS: Mutex<Option<Ends>> = Mutex::new(None);
    fn parks(_: &MemoryStore, _: &StoreSnapshot, _: &Sides, _: Said, _: Option<DecisionSlot>) {
        let ends = ENDS.lock().expect("no case fails under it").take();
        if let Some((reached, word)) = ends {
            reached.send(()).expect("the case hears the tell");
            word.recv_timeout(PATIENCE)
                .expect("the case lets the teller go");
        }
    }
    let store = Arc::new(hosted(MemoryStore::new()).with_decision_slots(2));
    let a = ready(&store, "http://a:1");
    MemoryStore::set_term(&store, 1);
    store.tell_through(parks);
    let (gateway, now) = (GatewayId(1), Instant::now());
    let lease = {
        let _acting = DecisionSlot::new(1).enter();
        let record = booking(gateway, 0, a, now);
        let lease = store.issue_decided(record, |_| ());
        lease.expect("minted under the store's term").id
    };
    let (reached, parked) = mpsc::sync_channel(1);
    let (go, word) = mpsc::sync_channel::<()>(1);
    *ENDS.lock().expect("no case fails under it") = Some((reached, word));
    let (began, working) = mpsc::sync_channel(1);
    std::thread::scope(|scope| {
        let (parked, go, working) = (parked, go, working);
        let store = &store;
        // The hand takes the idle file's turn and blocks in the notification.
        scope.spawn(move || store.hand(&Hand::new(gateway), lease, GONE));
        // Bound the wait in case the notification never runs.
        let told = parked.recv_timeout(PATIENCE);
        told.expect("the hand's tell");
        scope.spawn(move || {
            let _acting = DecisionSlot::new(1).enter();
            let at_work = store.at_work();
            began.send(()).expect("the case waits for the seat");
            drop(at_work);
        });
        let early = working.recv_timeout(Duration::from_millis(250));
        assert!(early.is_err(), "a decider worked beside a hand's tell");
        go.send(()).expect("the teller holds the other end");
        let at_work = working.recv_timeout(PATIENCE);
        at_work.expect("the decider is at work behind the tell");
    });
    assert_eq!(MemoryStore::live(&store, gateway), 0);
}

/// With a busy decider, the hand must yield on a full ring without dropping frames.
#[test]
fn a_full_ring_stops_its_hand_until_the_thread_at_work_applied() {
    let now = Instant::now();
    let room = u64::try_from(MemoryStore::HANDOVER).expect("the ring's room is a count");
    let (store, a, ids) = handed_bed(room + 1, now);
    let (began, working) = mpsc::sync_channel(1);
    let (look, asked) = mpsc::sync_channel::<()>(1);
    let (looked, seen) = mpsc::sync_channel(1);
    let (handed, through) = mpsc::sync_channel(1);
    std::thread::scope(|scope| {
        let (working, look, seen, through) = (working, look, seen, through);
        let (store, ids) = (&store, &ids);
        scope.spawn(move || {
            let at_work = store.at_work();
            began.send(()).expect("the case waits for the seat");
            asked
                .recv_timeout(PATIENCE)
                .expect("the case asks for the look");
            at_work.apply();
            drop(at_work);
            looked
                .send(told_ids())
                .expect("the case waits for the look");
        });
        working
            .recv_timeout(PATIENCE)
            .expect("the thread is at work");
        scope.spawn(move || {
            let hand = Hand::new(GatewayId(1));
            for id in ids {
                store.hand(&hand, *id, GONE);
            }
            handed
                .send(told_ids())
                .expect("the case waits for the hand");
        });
        let early = through.recv_timeout(Duration::from_millis(250));
        assert!(early.is_err(), "the hand was through a full ring");
        look.send(())
            .expect("the thread at work waits for the word");
        let by_hand = through.recv_timeout(PATIENCE);
        let by_hand = by_hand.expect("the hand is through");
        // Only after the decider leaves may the hand apply the extra frame, still in order.
        let mut applied = seen.recv_timeout(PATIENCE).expect("the look");
        assert!(applied.len() >= MemoryStore::HANDOVER);
        applied.extend(by_hand);
        assert!(applied.iter().map(|(lease, _)| *lease).eq(1..=room + 1));
    });
    assert_eq!(in_flight(&store), [(a, 0)]);
}

/// An idle file has no new issues to expire overdue leases. The sweep skips busy files.
#[test]
fn the_sweep_ends_a_resting_files_due_leases_under_its_deciders_name() {
    static NAMES: Mutex<Vec<(LeaseId, Option<DecisionSlot>)>> = Mutex::new(Vec::new());
    fn named(_: &MemoryStore, _: &StoreSnapshot, found: &Sides, _: Said, by: Option<DecisionSlot>) {
        let mut names = NAMES.lock().expect("no case fails under it");
        names.push((found.record.lease.id, by));
    }
    let store = Arc::new(hosted(MemoryStore::new()).with_decision_slots(2));
    let a = ready(&store, "http://a:1");
    MemoryStore::set_term(&store, 1);
    store.tell_through(named);
    let (gateway, now) = (GatewayId(1), Instant::now());
    let issue = |decider: u8| {
        let _acting = DecisionSlot::new(decider).enter();
        let record = booking(gateway, 0, a, now);
        let lease = store.issue_decided(record, |_| ());
        lease.expect("minted under the store's term").id
    };
    let (first, second) = (issue(0), issue(1));
    let late = now + Duration::from_secs(60);
    let ended = |store: &MemoryStore| {
        let ended = MemoryStore::expire(store, late);
        ended
            .iter()
            .map(|found| found.record.lease.id)
            .collect::<Vec<_>>()
    };
    let (began, working) = mpsc::sync_channel(1);
    let (leave, asked) = mpsc::sync_channel::<()>(1);
    std::thread::scope(|scope| {
        let (working, leave) = (working, leave);
        let store = &store;
        scope.spawn(move || {
            let _acting = DecisionSlot::new(0).enter();
            let _at_work = store.at_work();
            began.send(()).expect("the case waits for the seat");
            asked
                .recv_timeout(PATIENCE)
                .expect("the case says when to leave");
        });
        working
            .recv_timeout(PATIENCE)
            .expect("the decider is at work");
        assert_eq!(ended(store), [second]);
        leave.send(()).expect("the decider waits for the word");
    });
    assert_eq!(ended(&store), [first]);
    let names = NAMES.lock().expect("no case fails under it");
    let told = [
        (second, DecisionSlot::new(1)),
        (first, DecisionSlot::new(0)),
    ];
    assert_eq!(*names, told.map(|(lease, by)| (lease, Some(by))));
    drop(names);
    assert_eq!(in_flight(&store), [(a, 0)]);
}

#[test]
fn a_gateways_doors_reach_its_leases_in_every_file() {
    let store = hosted(MemoryStore::new()).with_decision_slots(3);
    let a = ready(&store, "http://a:1");
    MemoryStore::set_term(&store, 1);
    let (ours, theirs, now) = (GatewayId(1), GatewayId(2), Instant::now());
    let issue = |decider: u8, gateway| {
        let _acting = DecisionSlot::new(decider).enter();
        let record = booking(gateway, 0, a, now);
        let lease = store.issue_decided(record, |_| ());
        lease.expect("minted under the store's term").id
    };
    let leases = [issue(0, ours), issue(1, ours), issue(2, ours)];
    let other = issue(1, theirs);
    let doors: &MemoryStore = &store;
    assert_eq!((doors.live(ours), doors.live(theirs)), (3, 1));
    assert_eq!(in_flight(&store), [(a, 4)]);
    // Here restore ends the gateway's omitted leases across files and spares the other gateway.
    let kept = doors.get(ours, leases[2]).expect("on its decider's file");
    assert_eq!(doors.restore(ours, &[kept]), 1);
    let on_file = leases.map(|lease| doors.get(ours, lease).is_some());
    assert_eq!(on_file, [false, false, true]);
    assert_eq!(in_flight(&store), [(a, 2)]);
    assert_eq!(doors.drop_gateways(&[ours, theirs]), [1, 1]);
    assert_eq!(doors.get(theirs, other), None);
    assert_eq!(in_flight(&store), [(a, 0)]);
}

/// Following a repeated or older term must not restart block allocation.
#[test]
fn a_followed_terms_start_raises_every_file_and_starts_the_blocks_under_it() {
    let standby = hosted(MemoryStore::new()).with_decision_slots(2);
    let term: &MemoryStore = &standby;
    term.set_term(3);
    let (gateway, now) = (GatewayId(1), Instant::now());
    let issue = |decider: u8, under: u64| {
        let _acting = DecisionSlot::new(decider).enter();
        standby.issue_decided(lease(gateway, 0, under, now), |_| ())
    };
    issue(1, 3).expect("minted under the term the standby stood at");
    standby.follow_term(Position { seq: 1, term: 7 });
    assert_eq!(term.term(), 7);
    assert_eq!(
        standby.kept_terms(),
        [3],
        "the rise is told the ids on file"
    );
    for decider in [0, 1] {
        let minted = issue(decider, 7).map(|lease| lease.id.0 >> 32);
        assert_eq!(minted, Ok(7), "the file of decider {decider}");
    }
    standby.follow_term(Position { seq: 2, term: 5 });
    assert_eq!(term.term(), 7);
}

/// The same block can belong to different deciders in successive terms.
#[test]
fn a_lease_of_the_term_before_is_found_in_its_file_behind_a_rise() {
    static NAMES: Mutex<Vec<(LeaseId, Option<DecisionSlot>)>> = Mutex::new(Vec::new());
    fn named(_: &MemoryStore, _: &StoreSnapshot, found: &Sides, _: Said, by: Option<DecisionSlot>) {
        let mut names = NAMES.lock().expect("no case fails under it");
        names.push((found.record.lease.id, by));
    }
    let store = hosted(MemoryStore::new()).with_decision_slots(3);
    let a = ready(&store, "http://a:1");
    MemoryStore::set_term(&store, 1);
    store.tell_through(named);
    let (gateway, now) = (GatewayId(1), Instant::now());
    let issue = |decider: u8, term: u64| {
        let _acting = DecisionSlot::new(decider).enter();
        let record = LeaseRecord {
            target: a,
            ..lease(gateway, 0, term, now)
        };
        let lease = store.issue_decided(record, |_| ());
        lease.expect("minted under the store's term").id
    };
    let before = issue(2, 1);
    MemoryStore::set_term(&store, 2);
    let after = issue(1, 2);
    assert_eq!(before.0 & 0xffff_ffff, after.0 & 0xffff_ffff);
    assert_eq!(store.kept_terms(), [1]);
    let hand = Hand::new(gateway);
    store.hand(&hand, before, GONE);
    store.hand(&hand, after, GONE);
    let names = NAMES.lock().expect("no case fails under it");
    let told = [
        (before, DecisionSlot::new(2)),
        (after, DecisionSlot::new(1)),
    ];
    assert_eq!(*names, told.map(|(lease, by)| (lease, Some(by))));
    drop(names);
    assert_eq!(MemoryStore::live(&store, gateway), 0);
}

/// Every lifecycle panic counts. A normal return resets the streak.
#[test]
fn a_streak_of_lifecycle_faults_says_its_first_alone() {
    let store = hosted(MemoryStore::new());
    assert!(store.call_faulted());
    assert!(!store.call_faulted());
    store.call_returned();
    assert_eq!(store.lifecycle_faults(), 2);
    assert!(store.call_faulted());
    assert_eq!(store.lifecycle_faults(), 3);
}

/// With one file every id is settled. With more files and a term within 31 bits, neither issue
/// nor restore here files ids from unclaimed blocks of that term or terms that can still lead.
#[test]
fn a_door_files_no_id_whose_file_a_claim_would_name_anew() {
    let (gateway, now) = (GatewayId(1), Instant::now());
    let by_hand = |term: u64, counter: u64| lease(gateway, term << 32 | counter, term.min(3), now);
    let store = hosted(MemoryStore::new()).with_decision_slots(2);
    let a = ready(&store, "http://a:1");
    MemoryStore::set_term(&store, 3);
    let doors: &MemoryStore = &store;
    assert_eq!(doors.issue(by_hand(3, 9)), Err(LeaseRefused::Unclaimed));
    assert_eq!(doors.issue(by_hand(4, 9)), Err(LeaseRefused::Unclaimed));
    assert_eq!(doors.restore(gateway, &[by_hand(3, 9), by_hand(4, 9)]), 0);
    assert_eq!(doors.issue(by_hand(2, 9)), Ok(()));
    assert!(doors.get(gateway, LeaseId(2 << 32 | 9)).is_some());
    let minted = {
        let _acting = DecisionSlot::new(1).enter();
        let record = LeaseRecord {
            target: a,
            ..lease(gateway, 0, 3, now)
        };
        let issued = store.issue_decided(record, |_| ());
        issued.expect("minted under the store's term").id
    };
    assert_eq!(minted, LeaseId(3 << 32 | 1));
    assert_eq!(doors.issue(by_hand(3, 9)), Ok(()));
    assert_eq!(doors.restore(gateway, &[by_hand(3, 9), by_hand(2, 9)]), 2);
    let hand = Hand::new(gateway);
    store.hand(&hand, LeaseId(3 << 32 | 9), GONE);
    assert_eq!(doors.get(gateway, LeaseId(3 << 32 | 9)), None);
    assert_eq!(doors.live(gateway), 1);
    let one = hosted(MemoryStore::new());
    MemoryStore::set_term(&one, 3);
    assert_eq!(MemoryStore::issue(&one, by_hand(3, 9)), Ok(()));
    assert_eq!(MemoryStore::restore(&one, gateway, &[by_hand(4, 9)]), 1);
}

/// Recheck the file under its turn because a claim can redirect the id while the caller waits.
#[test]
fn a_door_that_waited_behind_a_claim_files_its_id_where_the_claim_named_it() {
    let (gateway, now) = (GatewayId(1), Instant::now());
    let store = hosted(MemoryStore::new()).with_decision_slots(2);
    let a = ready(&store, "http://a:1");
    MemoryStore::set_term(&store, 3);
    let store = &store;
    let record = LeaseRecord {
        target: a,
        ..lease(gateway, 0, 3, now)
    };
    // The unclaimed second block initially points to the first file.
    let by_hand = lease(gateway, 3 << 32 | 1 << 20 | 9, 3, now);
    let (reached, parked) = mpsc::sync_channel(1);
    let (go, word) = mpsc::sync_channel::<()>(1);
    let filed = std::thread::scope(|scope| {
        scope.spawn(move || {
            let _acting = DecisionSlot::new(0).enter();
            let issued = store.issue_decided(record, |_| {
                reached.send(()).expect("the case hears the tell");
                word.recv().expect("the case lets the issuer go");
            });
            issued.expect("minted under the store's term");
        });
        parked.recv().expect("the issue tells");
        // No hook confirms the wait. A late caller can see the claim immediately and pass too.
        let door = scope.spawn(move || MemoryStore::issue(store, by_hand));
        std::thread::sleep(Duration::from_millis(200));
        let _acting = DecisionSlot::new(1).enter();
        let second = store.issue_decided(record, |_| ());
        go.send(()).expect("the issuer holds the other end");
        let filed = door.join().expect("the door returns");
        (second.map(|lease| lease.id), filed)
    });
    assert_eq!(filed, (Ok(LeaseId(3 << 32 | 1 << 20)), Ok(())));
    assert!(MemoryStore::get(store, gateway, by_hand.lease.id).is_some());
}

/// Once minting stops beyond 31 bits, no later claim or rise can change an id's file.
#[test]
fn the_doors_file_every_id_once_the_term_is_past_31_bits() {
    let (gateway, now) = (GatewayId(1), Instant::now());
    let by_hand = |term: u64, counter: u64| lease(gateway, term << 32 | counter, term, now);
    let store = hosted(MemoryStore::new()).with_decision_slots(2);
    MemoryStore::set_term(&store, 4);
    let doors: &MemoryStore = &store;
    let (unclaimed, never) = (by_hand(4, 9), by_hand(10, 5 << 20 | 1));
    assert_eq!(doors.issue(unclaimed), Err(LeaseRefused::Unclaimed));
    MemoryStore::set_term(&store, 1 << 31);
    assert_eq!(
        (doors.issue(unclaimed), doors.issue(never)),
        (Ok(()), Ok(()))
    );
    let on_file = |record: LeaseRecord| doors.get(gateway, record.lease.id).is_some();
    assert!(on_file(unclaimed) && on_file(never));
    assert_eq!(doors.restore(gateway, &[unclaimed, never]), 2);
    assert!(on_file(unclaimed) && on_file(never));
}

/// Even at the decider limit, initial leases must not trigger handover at the three-quarter mark.
#[test]
fn the_first_leases_of_the_most_deciders_are_far_below_the_terms_mark() {
    let store = hosted(MemoryStore::new()).with_decision_slots(256);
    let a = ready(&store, "http://a:1");
    MemoryStore::set_term(&store, 1);
    let (gateway, now) = (GatewayId(1), Instant::now());
    let first = |decider: u8| {
        let _acting = DecisionSlot::new(decider).enter();
        let record = booking(gateway, 0, a, now);
        let lease = store.issue_decided(record, |_| ());
        lease.expect("minted under the store's term").id.0 & 0xffff_ffff
    };
    let counters: Vec<u64> = (0..=u8::MAX).map(first).collect();
    let mark = 3_u64 << 30;
    let highest = counters.iter().max().copied().unwrap_or(mark);
    assert!(highest * 12 <= mark, "{highest} beside the mark {mark}");
    assert_eq!(MemoryStore::live(&store, gateway), 256);
    assert_eq!(in_flight(&store), [(a, 256)]);
}

#[test]
fn the_files_laid_for_deciders_keep_the_word_and_the_fault_count() {
    use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
    static HEARD: AtomicUsize = AtomicUsize::new(0);
    fn counted(_: &MemoryStore, _: &StoreSnapshot, _: &Sides, _: Said, _: Option<DecisionSlot>) {
        HEARD.fetch_add(1, SeqCst);
    }
    let store = hosted(MemoryStore::new());
    store.tell_through(counted);
    assert!(store.call_faulted());
    let store = store.with_decision_slots(2);
    assert_eq!((store.decision_slots(), store.lifecycle_faults()), (2, 1));
    let a = ready(&store, "http://a:1");
    MemoryStore::set_term(&store, 1);
    let (gateway, now) = (GatewayId(1), Instant::now());
    let record = booking(gateway, 0, a, now);
    let lease = store.issue_decided(record, |_| ());
    let lease = lease.expect("minted under the store's term").id;
    store.hand(&Hand::new(gateway), lease, GONE);
    assert_eq!(HEARD.load(SeqCst), 1, "told through the word given before");
}

/// Reconfiguring the files would strand the lease.
#[test]
#[should_panic(expected = "a store's files are laid before a lease is filed")]
fn a_store_with_a_lease_on_file_is_not_laid_for_deciders() {
    let store = hosted(MemoryStore::new());
    let filed = MemoryStore::issue(&store, lease(GatewayId(1), 1, 0, Instant::now()));
    filed.expect("a lease");
    drop(store.with_decision_slots(2));
}

/// The guard must check every file under its own turn.
#[test]
#[should_panic(expected = "a store's files are laid before a lease is filed")]
fn a_store_with_a_lease_on_a_later_file_is_not_laid_again() {
    let store = hosted(MemoryStore::new()).with_decision_slots(4);
    let a = ready(&store, "http://a:1");
    MemoryStore::set_term(&store, 1);
    {
        let _acting = DecisionSlot::new(3).enter();
        let record = booking(GatewayId(1), 0, a, Instant::now());
        let issued = store.issue_decided(record, |_| ());
        issued.expect("minted under the store's term");
    }
    drop(store.with_decision_slots(8));
}

/// Gateway removal queues `Expired` for the busy decider.
#[test]
fn a_gateways_let_go_leaves_a_working_deciders_leases_to_its_next_take() {
    let now = Instant::now();
    let (store, a, ids) = handed_bed(2, now);
    let (began, working) = mpsc::sync_channel(1);
    let (look, asked) = mpsc::sync_channel::<()>(1);
    let (looked, seen) = mpsc::sync_channel(1);
    std::thread::scope(|scope| {
        let (working, look, seen) = (working, look, seen);
        let store = &store;
        scope.spawn(move || {
            let at_work = store.at_work();
            began.send(()).expect("the case waits for the seat");
            asked
                .recv_timeout(PATIENCE)
                .expect("the case asks for the look");
            at_work.apply();
            looked
                .send(told_ids())
                .expect("the case waits for the look");
        });
        working
            .recv_timeout(PATIENCE)
            .expect("the thread is at work");
        store.hand(&Hand::new(GatewayId(1)), ids[0], GONE);
        let let_go = MemoryStore::drop_gateways(store, &[GatewayId(1)]);
        assert_eq!(let_go, [2]);
        assert_eq!(MemoryStore::live(store, GatewayId(1)), 2);
        assert_eq!(told_ids(), []);
        look.send(())
            .expect("the thread at work waits for the word");
        let expired = Said::Released(None, ReleaseReason::Expired);
        assert_eq!(
            seen.recv_timeout(PATIENCE).expect("the look"),
            [(1, GONE), (2, expired)]
        );
    });
    assert_eq!(MemoryStore::live(&store, GatewayId(1)), 0);
    assert_eq!(in_flight(&store), [(a, 0)]);
    // As with release, the sweep must skip the queue entries left by these ends.
    assert!(MemoryStore::expire(&store, now + Duration::from_secs(6)).is_empty());
    assert_eq!(store.queued(), 0);
}
