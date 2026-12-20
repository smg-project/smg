//! Lease frames can wait for a busy thread or a watch. Notifications run under the file's turn.
//! Each run loads one snapshot at its first notification. Frames applied together form one run,
//! as do the leases expired by one issue or by one sweep of a file.

use super::*;

#[test]
fn a_frame_handed_where_nobody_is_at_work_is_applied_by_its_hand() {
    let now = Instant::now();
    let (store, a, ids) = handed_bed(2, now);
    let hand = Hand::new(GatewayId(1));
    let dispatch = Said::Dispatched(Dispatch::default(), now);
    store.hand(&hand, ids[0], dispatch);
    // No later turn should be needed to report the state the frame found.
    let kept = told();
    assert_eq!(kept.len(), 1);
    assert_eq!(
        (kept[0].0.lease.id, kept[0].0.state, kept[0].1),
        (ids[0], LeaseState::ISSUED, dispatch)
    );
    store.hand(&hand, ids[0], dispatch);
    store.hand(&hand, ids[0], GONE);
    store.hand(&hand, ids[0], GONE);
    store.hand(&hand, LeaseId(99), GONE);
    assert_eq!(told_ids(), [(1, GONE)]);
    assert_eq!(in_flight(&store), [(a, 1)]);
}

#[test]
fn a_frame_handed_while_a_thread_is_at_work_is_left_to_that_thread() {
    let now = Instant::now();
    let (store, a, ids) = handed_bed(3, now);
    let hand = Hand::new(GatewayId(1));
    let at_work = store.at_work();
    store.hand(&hand, ids[0], GONE);
    assert_eq!((told_ids(), in_flight(&store)), (vec![], vec![(a, 3)]));
    at_work.apply();
    assert_eq!(
        (told_ids(), in_flight(&store)),
        (vec![(1, GONE)], vec![(a, 2)])
    );
    store.hand(&hand, ids[1], GONE);
    let (_, ended) = issued_at(&store, a, now);
    assert_eq!((ended, told_ids()), (vec![], vec![(2, GONE)]));
    store.hand(&hand, ids[2], GONE);
    assert_eq!(told_ids(), []);
    drop(at_work);
    assert_eq!(
        (told_ids(), in_flight(&store)),
        (vec![(3, GONE)], vec![(a, 1)])
    );
}

thread_local! {
    /// Keep compared snapshots alive so their addresses cannot be reused.
    static UNDER: RefCell<Vec<*const StoreSnapshot>> = const { RefCell::new(Vec::new()) };
    static LATER: Cell<bool> = const { Cell::new(true) };
}

/// Publish during the first notification to expose a second load in the same batch.
/// Setting this veto publishes in every build. The join publishes only with the controller.
fn under(store: &MemoryStore, world: &StoreSnapshot, _: &Sides, _: Said, _: Option<DecisionSlot>) {
    UNDER.with_borrow_mut(|under| under.push(std::ptr::from_ref(world)));
    if LATER.replace(false) {
        let b = ready(store, "http://b:1");
        let until = Instant::now() + Duration::from_secs(60);
        store.gateway_veto(GatewayId(9), b, Some(until));
    }
}

/// Returns the snapshot after setup and IDs of term 1 leases with [`issued_at`]'s deadline.
fn under_bed(
    leases: u64,
    now: Instant,
) -> (Arc<MemoryStore>, WorkerId, Vec<LeaseId>, Arc<StoreSnapshot>) {
    let store = Arc::new(hosted(MemoryStore::new()));
    store.tell_through(under);
    let a = ready(&store, "http://a:1");
    MemoryStore::set_term(&store, 1);
    let ids = (0..leases).map(|_| LeaseId(1 << 32 | issued_at(&store, a, now).0));
    let ids = ids.collect();
    let first = store.snapshot();
    (store, a, ids, first)
}

/// The watcher's next look or first step back at work applies frames left for it.
#[test]
fn a_frame_handed_under_a_watch_is_left_to_the_watching_thread() {
    let now = Instant::now();
    let (store, a, ids) = handed_bed(3, now);
    let hand = Hand::new(GatewayId(1));
    let mut place = store.at_work();
    assert_eq!(
        place.look(),
        LookOutcome::Quiet,
        "three leases stand on the file"
    );
    assert_eq!(store.watches(), 1);
    store.hand(&hand, ids[0], GONE);
    assert_eq!((told_ids(), in_flight(&store)), (vec![], vec![(a, 3)]));
    assert_eq!(place.look(), LookOutcome::Fed);
    assert_eq!(
        (told_ids(), in_flight(&store)),
        (vec![(1, GONE)], vec![(a, 2)])
    );
    store.hand(&hand, ids[1], GONE);
    assert_eq!(told_ids(), []);
    place.work();
    assert_eq!(
        (told_ids(), in_flight(&store)),
        (vec![(2, GONE)], vec![(a, 1)])
    );
}

/// Only a look that finds a lease starts a watch. In-process callers that rest each time keep none.
#[test]
fn a_watch_starts_at_a_look_and_stands_through_a_job() {
    let now = Instant::now();
    let (store, a, ids) = handed_bed(3, now);
    let hand = Hand::new(GatewayId(1));
    let mut place = store.at_work();
    assert_eq!(store.watches(), 0, "at work, and no look yet");
    store.hand(&hand, ids[0], GONE);
    assert_eq!(told_ids(), [], "left to the thread at work");
    place.rest();
    assert_eq!((told_ids(), store.watches()), (vec![(1, GONE)], 0));
    place.work();
    assert_eq!(store.watches(), 0, "a job starts no watch");
    assert_eq!(
        place.look(),
        LookOutcome::Quiet,
        "two leases stand on the file"
    );
    assert_eq!(store.watches(), 1);
    place.work();
    assert_eq!(store.watches(), 1, "the watch stands through the job");
    store.hand(&hand, ids[1], GONE);
    assert_eq!(told_ids(), []);
    place.apply();
    assert_eq!(
        (told_ids(), in_flight(&store)),
        (vec![(2, GONE)], vec![(a, 1)])
    );
}

/// Even a missing lease's frame counts for scheduling if queued at the look and leases remain.
#[test]
fn a_look_says_whether_it_applied_a_frame() {
    let now = Instant::now();
    let (store, a, ids) = handed_bed(3, now);
    let hand = Hand::new(GatewayId(1));
    let mut place = store.at_work();
    assert_eq!(place.look(), LookOutcome::Quiet, "nothing was handed");
    store.hand(&hand, ids[0], GONE);
    assert_eq!(place.look(), LookOutcome::Fed);
    assert_eq!(place.look(), LookOutcome::Quiet, "the ring is empty again");
    store.hand(&hand, ids[0], GONE);
    assert_eq!(place.look(), LookOutcome::Fed);
    store.hand(&hand, ids[1], GONE);
    place.work();
    assert_eq!(place.look(), LookOutcome::Quiet);
    assert_eq!(in_flight(&store), [(a, 1)]);
}

/// Once the watch ends, the thread owes no further look.
#[test]
fn a_look_that_finds_no_lease_on_file_ends_the_watch() {
    let now = Instant::now();
    let (store, a, ids) = handed_bed(1, now);
    let hand = Hand::new(GatewayId(1));
    let mut place = store.at_work();
    assert_eq!(place.look(), LookOutcome::Quiet);
    store.hand(&hand, ids[0], GONE);
    assert_eq!(place.look(), LookOutcome::Ended);
    assert_eq!(store.watches(), 0);
    assert_eq!(
        (told_ids(), in_flight(&store)),
        (vec![(1, GONE)], vec![(a, 0)])
    );
    let (second, _) = issued_at(&store, a, now);
    store.hand(&hand, LeaseId(1 << 32 | second), GONE);
    assert_eq!(
        (told_ids(), in_flight(&store)),
        (vec![(second, GONE)], vec![(a, 0)])
    );
    assert_eq!(
        place.look(),
        LookOutcome::Ended,
        "no lease stands, and no watch"
    );
}

/// Clear the flag before the final look to catch frames left between an empty look and the clear.
#[test]
fn a_watch_ends_behind_one_more_look() {
    let now = Instant::now();
    let (store, a, ids) = handed_bed(2, now);
    let hand = Hand::new(GatewayId(1));
    let mut place = store.at_work();
    assert_eq!(place.look(), LookOutcome::Quiet);
    store.hand(&hand, ids[0], GONE);
    assert_eq!(told_ids(), []);
    // A lease found in that gap keeps the watch alive.
    assert_eq!(place.end_watch(), LookOutcome::Fed);
    assert_eq!(
        (told_ids(), in_flight(&store), store.watches()),
        (vec![(1, GONE)], vec![(a, 1)], 1)
    );
    store.hand(&hand, ids[1], GONE);
    assert_eq!(told_ids(), [], "left to the watch that stands");
    assert_eq!(place.end_watch(), LookOutcome::Ended);
    assert_eq!(
        (told_ids(), in_flight(&store), store.watches()),
        (vec![(2, GONE)], vec![(a, 0)], 0)
    );
    let (third, _) = issued_at(&store, a, now);
    store.hand(&hand, LeaseId(1 << 32 | third), GONE);
    assert_eq!(told_ids(), [(third, GONE)]);
}

/// Rest and drop end the watch even if leases remain.
#[test]
fn a_place_that_rests_or_drops_ends_its_watch() {
    let now = Instant::now();
    let (store, a, ids) = handed_bed(4, now);
    let hand = Hand::new(GatewayId(1));
    let mut place = store.at_work();
    assert_eq!(place.look(), LookOutcome::Quiet);
    store.hand(&hand, ids[0], GONE);
    assert_eq!(told_ids(), []);
    place.rest();
    assert_eq!((told_ids(), store.watches()), (vec![(1, GONE)], 0));
    store.hand(&hand, ids[1], GONE);
    assert_eq!(told_ids(), [(2, GONE)]);
    place.work();
    assert_eq!(place.look(), LookOutcome::Quiet);
    store.hand(&hand, ids[2], GONE);
    assert_eq!(told_ids(), []);
    drop(place);
    assert_eq!((told_ids(), store.watches()), (vec![(3, GONE)], 0));
    store.hand(&hand, ids[3], GONE);
    assert_eq!(
        (told_ids(), in_flight(&store)),
        (vec![(4, GONE)], vec![(a, 0)])
    );
}

/// While the watcher waits, the sweep must apply queued dispatches before checking deadlines.
#[test]
fn the_sweep_applies_at_a_watched_file_whose_thread_waits() {
    let now = Instant::now();
    let (store, a, ids) = handed_bed(2, now);
    let hand = Hand::new(GatewayId(1));
    let mut place = store.at_work();
    assert_eq!(place.look(), LookOutcome::Quiet);
    let dispatch = Said::Dispatched(Dispatch::default(), now);
    store.hand(&hand, ids[0], dispatch);
    assert_eq!(told_ids(), []);
    let ended = MemoryStore::expire(&store, now + Duration::from_secs(6));
    let ended: Vec<_> = ended.iter().map(|found| found.record.lease.id).collect();
    assert_eq!(ended, [ids[1]]);
    let abandoned = Said::Released(None, ReleaseReason::Abandoned);
    assert_eq!(told_ids(), [(1, dispatch), (2, abandoned)]);
    assert_eq!(in_flight(&store), [(a, 1)]);
    assert_eq!(
        place.look(),
        LookOutcome::Quiet,
        "the dispatched lease stands"
    );
}

/// After unwind the sweep must apply a pending release even with an empty deadline queue.
#[test]
fn the_sweep_applies_a_release_left_before_an_unwind() {
    let now = Instant::now();
    let (store, a, ids) = handed_bed(1, now);
    let hand = Hand::new(GatewayId(1));
    let dispatch = Said::Dispatched(Dispatch::default(), now);
    store.hand(&hand, ids[0], dispatch);
    assert_eq!(told_ids(), [(1, dispatch)]);
    assert!(MemoryStore::expire(&store, now + Duration::from_secs(6)).is_empty());
    assert_eq!(store.queued(), 0, "the dispatched lease's place is popped");

    let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut place = store.at_work();
        assert_eq!(place.look(), LookOutcome::Quiet);
        store.hand(&hand, ids[0], GONE);
        assert_eq!(told_ids(), []);
        panic!("leave the release for the sweep");
    }));
    assert!(unwound.is_err());

    assert!(MemoryStore::expire(&store, now + Duration::from_secs(6)).is_empty());
    assert_eq!(
        (told_ids(), in_flight(&store)),
        (vec![(1, GONE)], vec![(a, 0)])
    );
}

#[test]
fn a_full_ring_under_a_watch_is_applied_by_its_hand() {
    let now = Instant::now();
    let room = u64::try_from(MemoryStore::HANDOVER).expect("the ring's room is a count");
    let (store, a, ids) = handed_bed(room + 2, now);
    let hand = Hand::new(GatewayId(1));
    let mut place = store.at_work();
    assert_eq!(place.look(), LookOutcome::Quiet);
    for id in &ids[..MemoryStore::HANDOVER] {
        store.hand(&hand, *id, GONE);
    }
    assert_eq!(told_ids(), [], "the ring holds its room");
    // The hand drains the full ring in order while the watcher waits, leaving its own frame queued.
    store.hand(&hand, ids[MemoryStore::HANDOVER], GONE);
    let applied = told_ids();
    assert_eq!(applied.len(), MemoryStore::HANDOVER);
    assert!(applied.iter().map(|(lease, _)| *lease).eq(1..=room));
    assert_eq!(
        place.look(),
        LookOutcome::Fed,
        "one lease stands behind the look"
    );
    assert_eq!(
        (told_ids(), in_flight(&store)),
        (vec![(room + 1, GONE)], vec![(a, 1)])
    );
}

/// If lease reports may cause refusal, apply idle watchers' frames. Busy threads apply their own.
#[test]
fn a_place_applies_what_waits_at_the_other_files_whose_threads_wait() {
    let now = Instant::now();
    let store = Arc::new(hosted(MemoryStore::new()).with_decision_slots(2));
    let a = ready(&store, "http://a:1");
    MemoryStore::set_term(&store, 1);
    let (said, heard_of) = mpsc::sync_channel(1);
    let (go, word) = mpsc::sync_channel::<()>(1);
    std::thread::scope(|scope| {
        // Move both endpoints into the scope so unwinding disconnects the waiting thread.
        let (heard_of, go) = (heard_of, go);
        let store = &store;
        scope.spawn(move || {
            let _acting = DecisionSlot::new(1).enter();
            let ids: Vec<_> = (0..2).map(|_| issued_at(store, a, now).0).collect();
            let mut place = store.at_work();
            assert_eq!(
                place.look(),
                LookOutcome::Quiet,
                "two leases stand on its file"
            );
            let second = ids[1];
            said.send(ids).expect("the case hears the ids");
            word.recv_timeout(PATIENCE).expect("the case's word");
            place.work();
            said.send(Vec::new()).expect("the case hears the work");
            word.recv_timeout(PATIENCE).expect("the case's word");
            drop(place);
            assert_eq!(
                told_ids(),
                [(second, GONE)],
                "what waited is its own as it leaves"
            );
        });
        let _acting = DecisionSlot::new(0).enter();
        let place = store.at_work();
        let ids = heard_of.recv_timeout(PATIENCE).expect("the watch stands");
        let hand = Hand::new(GatewayId(1));
        drop(told());
        store.hand(&hand, LeaseId(1 << 32 | ids[0]), GONE);
        assert_eq!(told_ids(), [], "left to the watch");
        place.apply_waiting();
        assert_eq!(told_ids(), [(ids[0], GONE)]);
        go.send(()).expect("the other thread waits");
        heard_of.recv_timeout(PATIENCE).expect("the work began");
        store.hand(&hand, LeaseId(1 << 32 | ids[1]), GONE);
        place.apply_waiting();
        assert_eq!(told_ids(), [], "left to the thread at work");
        go.send(()).expect("the other thread waits");
    });
    assert_eq!(in_flight(&store), [(a, 0)]);
}

/// The callback holds the unwatched file's turn. Trying to take it again would fail.
#[test]
fn a_places_apply_takes_no_turn_at_a_file_that_shows_no_watch() {
    thread_local! {
        static PLACE: RefCell<Option<AtWork>> = const { RefCell::new(None) };
        static TOLD: Cell<u32> = const { Cell::new(0) };
    }
    fn under(_: &MemoryStore, _: &StoreSnapshot, _: &Sides, _: Said, _: Option<DecisionSlot>) {
        PLACE.with_borrow(|place| place.as_ref().expect("the case's place").apply_waiting());
        TOLD.set(TOLD.get() + 1);
    }
    let now = Instant::now();
    let store = Arc::new(hosted(MemoryStore::new()).with_decision_slots(2));
    store.tell_through(under);
    let a = ready(&store, "http://a:1");
    MemoryStore::set_term(&store, 1);
    let lease = {
        let _acting = DecisionSlot::new(1).enter();
        issued_at(&store, a, now).0
    };
    let _acting = DecisionSlot::new(0).enter();
    PLACE.set(Some(store.at_work()));
    store.hand(&Hand::new(GatewayId(1)), LeaseId(1 << 32 | lease), GONE);
    assert_eq!(TOLD.get(), 1, "the release was told under its file's turn");
    PLACE.set(None);
    assert_eq!(in_flight(&store), [(a, 0)]);
}

/// When lease reports can cause refusal, `apply_waiting` must wait for the turn `apply` only tries.
#[test]
fn a_places_apply_applies_what_was_handed_at_its_own_file() {
    let (store, a, ids) = handed_bed(1, Instant::now());
    let place = store.at_work();
    store.hand(&Hand::new(GatewayId(1)), ids[0], GONE);
    assert_eq!(told_ids(), [], "left to the thread at work");
    place.apply_waiting();
    assert_eq!(told_ids(), [(ids[0].0 & 0xffff_ffff, GONE)]);
    assert_eq!(in_flight(&store), [(a, 0)]);
}

/// After `apply_waiting`, one count read must see the release even if the watcher starts work.
#[test]
fn a_places_apply_reads_behind_a_watchs_frames_beside_a_job_that_begins() {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::SeqCst};

    const ROUNDS: u64 = 20_000;
    // Vary the delay in spins between allowing the job to start and applying pending frames.
    const SPINS: u64 = 64;
    const WATCHES: u64 = 1;
    const TAKE_UP: u64 = 2;
    const WORKS: u64 = 3;
    const OVER: u64 = 4;

    // Stop the waiting thread even if the test unwinds.
    struct Leaves<'a>(&'a AtomicBool);
    impl Drop for Leaves<'_> {
        fn drop(&mut self) {
            self.0.store(true, SeqCst);
        }
    }

    let now = Instant::now();
    let store = Arc::new(hosted(MemoryStore::new()).with_decision_slots(2));
    let a = ready(&store, "http://a:1");
    MemoryStore::set_term(&store, 1);
    let (word, lease, left) = (AtomicU64::new(0), AtomicU64::new(0), AtomicBool::new(false));
    std::thread::scope(|scope| {
        let (store, word, lease, left) = (&store, &word, &lease, &left);
        scope.spawn(move || {
            let _acting = DecisionSlot::new(1).enter();
            let mut place = store.at_work();
            // Spin while waiting for the job. Yield outside the race to avoid losing a time slice
            // on a busy host.
            let heard = |wanted: u64, pause: fn()| {
                while word.load(SeqCst) != wanted {
                    if left.load(SeqCst) {
                        return false;
                    }
                    pause();
                }
                true
            };
            loop {
                let id = issued_at(store, a, now).0;
                assert_ne!(
                    place.look(),
                    LookOutcome::Ended,
                    "a lease stands on the file"
                );
                lease.store(id, SeqCst);
                word.store(WATCHES, SeqCst);
                if !heard(TAKE_UP, std::hint::spin_loop) {
                    return;
                }
                place.work();
                drop(told());
                word.store(WORKS, SeqCst);
                if !heard(OVER, std::thread::yield_now) {
                    return;
                }
            }
        });
        let _leaves = Leaves(left);
        let _acting = DecisionSlot::new(0).enter();
        let place = store.at_work();
        let hand = Hand::new(GatewayId(1));
        let wait_for = |wanted: u64| {
            let since = Instant::now();
            while word.load(SeqCst) != wanted {
                assert!(
                    since.elapsed() < PATIENCE,
                    "the other thread's word {wanted}"
                );
                std::thread::yield_now();
            }
        };
        for round in 1..=ROUNDS {
            wait_for(WATCHES);
            drop(told());
            store.hand(&hand, LeaseId(1 << 32 | lease.load(SeqCst)), GONE);
            // Under the turn, the watcher marks itself busy and then applies any pending frames.
            let begins = round % 2 == 0;
            if begins {
                word.store(TAKE_UP, SeqCst);
                for _ in 0..round / 2 % SPINS {
                    std::hint::spin_loop();
                }
            }
            place.apply_waiting();
            assert_eq!(
                booked_on(store, a),
                Some(0),
                "round {round}: the read is behind the release's apply"
            );
            if !begins {
                assert!(!told().is_empty(), "round {round}: this place applied it");
                word.store(TAKE_UP, SeqCst);
            }
            wait_for(WORKS);
            word.store(OVER, SeqCst);
        }
    });
}

/// Measures uncontended calls with empty rings, including the caller's own turn.
#[test]
#[ignore = "a measurement for the Numbers table, run by name"]
fn a_places_apply_at_the_other_files_measured() {
    use std::io::Write as _;

    const CALLS: u32 = 1_000_000;
    let mut out = std::io::stdout();
    let now = Instant::now();
    for (files, watched) in [(1_u8, false), (2, false), (8, false), (2, true), (8, true)] {
        let store = Arc::new(hosted(MemoryStore::new()).with_decision_slots(usize::from(files)));
        let a = ready(&store, "http://a:1");
        MemoryStore::set_term(&store, 1);
        let others = if watched { 1..files } else { 0..0 };
        let _watches: Vec<AtWork> = others
            .map(|other| {
                let _acting = DecisionSlot::new(other).enter();
                let mut place = store.at_work();
                issued_at(&store, a, now);
                assert_ne!(
                    place.look(),
                    LookOutcome::Ended,
                    "a lease stands on the file"
                );
                place
            })
            .collect();
        let _acting = DecisionSlot::new(0).enter();
        let place = store.at_work();
        let since = Instant::now();
        for _ in 0..CALLS {
            place.apply_waiting();
        }
        let nanos = since.elapsed().as_nanos() / u128::from(CALLS);
        let shown = if watched {
            "a watch at each other"
        } else {
            "no watch"
        };
        writeln!(
            out,
            "a place's apply, {files} files, {shown}, nothing waiting: {nanos} ns a call"
        )
        .expect("stdout");
    }
}

#[test]
fn the_frames_of_a_take_are_told_under_one_world() {
    let (store, _, ids, first) = under_bed(3, Instant::now());
    let hand = Hand::new(GatewayId(1));
    let at_work = store.at_work();
    store.hand(&hand, ids[0], GONE);
    store.hand(&hand, ids[1], GONE);
    at_work.apply();
    let later = store.snapshot();
    assert!(!Arc::ptr_eq(&later, &first), "a later world stands");
    let (first, later) = (Arc::as_ptr(&first), Arc::as_ptr(&later));
    assert_eq!(UNDER.take(), [first, first], "one load for the take");
    store.hand(&hand, ids[2], GONE);
    at_work.apply();
    assert_eq!(UNDER.take(), [later], "the next take's own");
}

#[test]
fn the_leases_an_issue_ends_are_told_under_one_world() {
    let now = Instant::now();
    let (store, a, _, first) = under_bed(3, now);
    // All three are past due; an issue ends two at most, so the next issue ends the third.
    let late = now + Duration::from_secs(6);
    issued_at(&store, a, late);
    let later = store.snapshot();
    assert!(!Arc::ptr_eq(&later, &first), "a later world stands");
    let (first, later) = (Arc::as_ptr(&first), Arc::as_ptr(&later));
    assert_eq!(
        UNDER.take(),
        [first, first],
        "one load for the issue's ends"
    );
    issued_at(&store, a, late);
    assert_eq!(UNDER.take(), [later], "the next issue's own");
}

#[test]
fn the_leases_a_sweep_ends_in_a_file_are_told_under_one_world() {
    let now = Instant::now();
    let (store, _, ids, first) = under_bed(3, now);
    let ended = MemoryStore::expire(&store, now + Duration::from_secs(6));
    assert_eq!(ended.len(), ids.len());
    assert!(
        !Arc::ptr_eq(&store.snapshot(), &first),
        "a later world stands"
    );
    let first = Arc::as_ptr(&first);
    assert_eq!(
        UNDER.take(),
        [first, first, first],
        "one load for the sweep"
    );
}

/// Separate loads are a known limitation. Sharing one would give both runs the first snapshot.
#[test]
fn an_issues_frames_and_its_ends_are_told_under_a_load_each() {
    let now = Instant::now();
    let (store, a, ids, first) = under_bed(2, now);
    let hand = Hand::new(GatewayId(1));
    let at_work = store.at_work();
    store.hand(&hand, ids[0], GONE);
    issued_at(&store, a, now + Duration::from_secs(6));
    drop(at_work);
    let later = store.snapshot();
    assert!(!Arc::ptr_eq(&later, &first), "a later world stands");
    assert_eq!(
        UNDER.take(),
        [Arc::as_ptr(&first), Arc::as_ptr(&later)],
        "a load for each run"
    );
}

/// `apply` tries once before reading counts. Another file's decision may hold the turn for a read.
#[test]
fn a_thread_at_work_does_not_wait_for_a_held_turn_before_its_reads() {
    let store = Arc::new(hosted(MemoryStore::new()));
    let a = ready(&store, "http://a:1");
    MemoryStore::set_term(&store, 1);
    let t0 = Instant::now();
    let (began, working) = mpsc::sync_channel(1);
    let (look, asked) = mpsc::sync_channel::<()>(1);
    let (reached, parked) = mpsc::sync_channel(1);
    let (go, word) = mpsc::sync_channel::<()>(1);
    let (looked, seen) = mpsc::sync_channel(1);
    let store = &store;
    std::thread::scope(|scope| {
        // Start work before contention so the initial lock cannot block the test.
        scope.spawn(move || {
            let at_work = store.at_work();
            began.send(()).expect("the case waits for the seat");
            asked
                .recv_timeout(PATIENCE)
                .expect("the case asks for the look");
            at_work.apply();
            looked.send(()).expect("the case waits for the look");
        });
        working
            .recv_timeout(PATIENCE)
            .expect("the thread is at work");
        // Another holder is parked under the turn, in an issue's tell.
        scope.spawn(move || {
            let record = booking(GatewayId(1), 0, a, t0);
            let issued = store.issue_decided(record, |_| {
                reached.send(()).expect("the case hears the tell");
                word.recv_timeout(PATIENCE)
                    .expect("the case lets the issuer go");
            });
            issued.expect("minted under the store's term");
        });
        parked.recv_timeout(PATIENCE).expect("the issue tells");
        look.send(())
            .expect("the thread at work waits for the word");
        let early = seen.recv_timeout(Duration::from_secs(2));
        go.send(()).expect("the issuer holds the other end");
        assert!(early.is_ok(), "the look waited for the turn");
    });
    assert!(store.unlocked());
}

#[test]
fn a_dispatch_handed_in_time_saves_its_lease_from_the_deadlines_end() {
    let t0 = Instant::now();
    let (store, a, ids) = handed_bed(2, t0);
    let hand = Hand::new(GatewayId(1));
    let _at_work = store.at_work();
    let in_time = t0 + Duration::from_secs(1);
    store.hand(
        &hand,
        ids[0],
        Said::Dispatched(Dispatch::default(), in_time),
    );
    // As in a sweep, a later issue must apply queued dispatches before expiring leases.
    let late = t0 + Duration::from_secs(6);
    assert_eq!(issued_at(&store, a, late).1, [2]);
    let state = |id| MemoryStore::get(&store, GatewayId(1), id).map(|record| record.state);
    assert_eq!(state(ids[0]), Some(LeaseState::Dispatched { at: in_time }));
    assert_eq!(state(ids[1]), None);
}

#[test]
fn a_full_ring_makes_its_caller_apply_and_no_frame_is_dropped() {
    let now = Instant::now();
    let room = u64::try_from(MemoryStore::HANDOVER).expect("the ring's room is a count");
    let (store, a, ids) = handed_bed(room + 1, now);
    let hand = Hand::new(GatewayId(1));
    let at_work = store.at_work();
    for id in &ids {
        store.hand(&hand, *id, GONE);
    }
    // This caller can drain the full ring itself because it is the thread at work.
    let applied = told_ids();
    assert_eq!(applied.len(), MemoryStore::HANDOVER);
    assert!(applied.iter().map(|(lease, _)| *lease).eq(1..=room));
    drop(at_work);
    assert_eq!(
        (told_ids(), in_flight(&store)),
        (vec![(room + 1, GONE)], vec![(a, 0)])
    );
}

#[test]
fn a_streams_end_applies_what_it_handed() {
    let now = Instant::now();
    let (store, a, ids) = handed_bed(2, now);
    let at_work = store.at_work();
    let hand = Hand::new(GatewayId(1));
    store.hand(&hand, ids[0], GONE);
    store.hand(&hand, ids[1], GONE);
    assert_eq!(told_ids(), []);
    // The stream's end does not wait for the thread at work.
    store.hand_back(hand);
    assert_eq!(
        (told_ids(), in_flight(&store)),
        (vec![(1, GONE), (2, GONE)], vec![(a, 0)])
    );
    drop(at_work);
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "taken first or not at all")]
fn a_tell_that_takes_a_door_of_the_leases_is_refused_in_a_debug_build() {
    fn takes_a_door(
        store: &MemoryStore,
        _: &StoreSnapshot,
        _: &Sides,
        _: Said,
        _: Option<DecisionSlot>,
    ) {
        let _live = MemoryStore::live(store, GatewayId(1));
    }
    let store = hosted(MemoryStore::new());
    let a = ready(&store, "http://a:1");
    MemoryStore::set_term(&store, 1);
    store.tell_through(takes_a_door);
    let record = booking(GatewayId(1), 0, a, Instant::now());
    let issued = store.issue_decided(record, |_| ());
    let hand = Hand::new(GatewayId(1));
    store.hand(&hand, issued.expect("minted").id, GONE);
}

/// The leaver must signal departure before its last check or a frame may wait for another turn.
#[test]
fn a_frame_handed_as_a_thread_leaves_its_work_is_applied_by_one_of_the_two() {
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::SeqCst};
    static HEARD: AtomicUsize = AtomicUsize::new(0);
    fn counted(_: &MemoryStore, _: &StoreSnapshot, _: &Sides, _: Said, _: Option<DecisionSlot>) {
        HEARD.fetch_add(1, SeqCst);
    }
    const ROUNDS: usize = 100_000;
    /// How long the rounds run at most: past it the case asks no more.
    const RUN: Duration = Duration::from_secs(20);
    const BOUND: Duration = Duration::from_secs(60);
    /// Tells the case's two threads to end, where the case unwinds too.
    struct Ends<'a>(&'a AtomicUsize);
    impl Drop for Ends<'_> {
        fn drop(&mut self) {
            self.0.store(usize::MAX, SeqCst);
        }
    }
    let store = Arc::new(hosted(MemoryStore::new()));
    let a = ready(&store, "http://a:1");
    MemoryStore::set_term(&store, 1);
    store.tell_through(counted);
    let (gateway, now) = (GatewayId(1), Instant::now());
    let marks = [const { AtomicUsize::new(0) }; 4];
    let lease = AtomicU64::new(0);
    let (mut short, mut ran) = (0_usize, 0_usize);
    std::thread::scope(|scope| {
        let (store, [round, set, go, done], lease) = (&store, &marks, &lease);
        let next = move |seen: usize| loop {
            let asked = round.load(SeqCst);
            if asked != seen {
                break asked;
            }
            std::hint::spin_loop();
        };
        let start = move |asked: usize, spins: usize| {
            set.fetch_add(1, SeqCst);
            while go.load(SeqCst) != asked && round.load(SeqCst) != usize::MAX {
                std::hint::spin_loop();
            }
            for _ in 0..spins {
                std::hint::spin_loop();
            }
        };
        scope.spawn(move || {
            let mut asked = next(0);
            while asked != usize::MAX {
                let at_work = store.at_work();
                start(asked, asked / 24 % 24);
                drop(at_work);
                done.fetch_add(1, SeqCst);
                asked = next(asked);
            }
        });
        scope.spawn(move || {
            let hand = Hand::new(gateway);
            let mut asked = next(0);
            while asked != usize::MAX {
                let id = LeaseId(lease.load(SeqCst));
                start(asked, asked % 24);
                store.hand(&hand, id, GONE);
                done.fetch_add(1, SeqCst);
                asked = next(asked);
            }
        });
        // Bound the waits and stop both threads on unwind so a failure cannot strand either thread.
        let _ends = Ends(round);
        let wait = |count: &AtomicUsize, asked: usize| {
            while count.load(SeqCst) != 2 * asked {
                assert!(now.elapsed() < BOUND, "a thread of the case stopped");
                std::hint::spin_loop();
            }
        };
        for asked in 1..=ROUNDS {
            if now.elapsed() > RUN {
                break;
            }
            let record = booking(gateway, 0, a, now);
            let issued = store.issue_decided(record, |_| ());
            lease.store(issued.expect("minted under the store's term").id.0, SeqCst);
            let before = HEARD.load(SeqCst);
            round.store(asked, SeqCst);
            wait(set, asked);
            go.store(asked, SeqCst);
            wait(done, asked);
            short += usize::from(HEARD.load(SeqCst) == before);
            ran = asked;
        }
    });
    assert!(ran > 0, "no round ran");
    assert_eq!(short, 0, "of {ran} rounds, a handed frame waited on a lull");
}

/// The leaver waits for the held turn to report the frame without another lease call.
#[test]
fn a_thread_that_leaves_its_work_waits_for_a_held_turn() {
    use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
    static HEARD: AtomicUsize = AtomicUsize::new(0);
    fn counted(_: &MemoryStore, _: &StoreSnapshot, _: &Sides, _: Said, _: Option<DecisionSlot>) {
        HEARD.fetch_add(1, SeqCst);
    }
    let store = Arc::new(hosted(MemoryStore::new()));
    let a = ready(&store, "http://a:1");
    MemoryStore::set_term(&store, 1);
    store.tell_through(counted);
    let (gateway, now) = (GatewayId(1), Instant::now());
    let first = store
        .issue_decided(booking(gateway, 0, a, now), |_| ())
        .expect("minted under the store's term");
    let (began, working) = mpsc::sync_channel(1);
    let (leave, asked) = mpsc::sync_channel::<()>(1);
    let (reached, parked) = mpsc::sync_channel(1);
    let (go, word) = mpsc::sync_channel::<()>(1);
    let (left, gone) = mpsc::sync_channel(1);
    let (early, before) = std::thread::scope(|scope| {
        let store = &store;
        scope.spawn(move || {
            let at_work = store.at_work();
            began.send(()).expect("the case waits for the seat");
            asked
                .recv_timeout(PATIENCE)
                .expect("the case says when to leave");
            drop(at_work);
            left.send(()).expect("the case waits for the leaver");
        });
        working
            .recv_timeout(PATIENCE)
            .expect("the thread is at work");
        // Another holder is parked under the turn, in an issue's hook.
        scope.spawn(move || {
            let record = booking(gateway, 0, a, now);
            let issued = store.issue_decided(record, |_| {
                reached.send(()).expect("the case hears the issue");
                word.recv_timeout(PATIENCE)
                    .expect("the case lets the issuer go");
            });
            issued.expect("minted under the store's term");
        });
        parked.recv_timeout(PATIENCE).expect("the issue tells");
        let hand = Hand::new(gateway);
        let before = HEARD.load(SeqCst);
        store.hand(&hand, first.id, GONE);
        leave
            .send(())
            .expect("the thread at work waits for the word");
        let early = gone.recv_timeout(Duration::from_millis(250)).is_ok();
        go.send(()).expect("the issuer holds the other end");
        (early, before)
    });
    assert!(!early, "the leaver was through under a held turn");
    let told = HEARD.load(SeqCst) - before;
    assert_eq!(
        told, 1,
        "the leaver applies what was handed under the held turn"
    );
}

/// Formatting under the turn must skip the lease count to avoid taking the turn recursively.
#[test]
fn the_store_is_printed_from_under_its_leases_turn() {
    thread_local!(static PRINTED: RefCell<String> = const { RefCell::new(String::new()) });
    fn prints(store: &MemoryStore, _: &StoreSnapshot, _: &Sides, _: Said, _: Option<DecisionSlot>) {
        PRINTED.with(|printed| *printed.borrow_mut() = format!("{store:?}"));
    }
    let store = hosted(MemoryStore::new());
    let a = ready(&store, "http://a:1");
    MemoryStore::set_term(&store, 1);
    store.tell_through(prints);
    let record = booking(GatewayId(1), 0, a, Instant::now());
    let issued = store.issue_decided(record, |_| ());
    let hand = Hand::new(GatewayId(1));
    store.hand(&hand, issued.expect("minted").id, GONE);
    let under = PRINTED.with(|printed| printed.borrow().clone());
    assert!(under.contains("leases: under the turn"), "{under}");
    let free = format!("{store:?}");
    assert!(free.contains("leases: 0"), "{free}");
}

#[test]
fn frames_handed_from_other_threads_are_all_applied_whoever_is_at_work() {
    const STREAMS: usize = 4;
    const ROUNDS: usize = 2_000;
    let store = Arc::new(hosted(MemoryStore::new()));
    let a = ready(&store, "http://a:1");
    MemoryStore::set_term(&store, 1);
    let (gateway, t0) = (GatewayId(1), Instant::now());
    std::thread::scope(|scope| {
        let mut streams = Vec::new();
        for _ in 0..STREAMS {
            let (issued, ids) = mpsc::channel::<LeaseId>();
            let store = &store;
            scope.spawn(move || {
                let hand = Hand::new(gateway);
                for id in ids {
                    store.hand(&hand, id, Said::Dispatched(Dispatch::default(), t0));
                    store.hand(&hand, id, GONE);
                }
                store.hand_back(hand);
            });
            streams.push(issued);
        }
        // Vary whether a decider is working so both hands and the decider can apply frames.
        for round in 0..ROUNDS {
            let _at_work = (round % 3 != 0).then(|| store.at_work());
            for stream in &streams {
                let record = booking(gateway, 0, a, t0);
                let lease = store
                    .issue_decided(record, |_| ())
                    .expect("minted under the store's term");
                stream.send(lease.id).expect("its stream reads on");
            }
        }
    });
    assert_eq!(MemoryStore::live(&store, gateway), 0);
    assert_eq!(in_flight(&store), [(a, 0)]);
}

/// The file determines the decider across threads. An unnamed single-file store reports none.
#[test]
fn a_leases_events_are_told_under_its_files_decider() {
    let issue = |store: &MemoryStore, a| {
        let record = booking(GatewayId(1), 0, a, Instant::now());
        let issued = store.issue_decided(record, |_| ());
        issued.expect("minted under the store's term").id
    };
    let store = hosted(MemoryStore::new()).with_decision_slots(4);
    let a = ready(&store, "http://a:1");
    MemoryStore::set_term(&store, 1);
    store.tell_through(heard);
    // Without an acting decider, issuance here defaults to the first file.
    let fourth = {
        let _acting = DecisionSlot::new(3).enter();
        issue(&store, a)
    };
    let first = issue(&store, a);
    let hand = Hand::new(GatewayId(1));
    store.hand(&hand, fourth, GONE);
    store.hand(&hand, first, GONE);
    assert_eq!(
        told_by(),
        [Some(DecisionSlot::new(3)), Some(DecisionSlot::new(0))]
    );
    let plain = hosted(MemoryStore::new());
    let a = ready(&plain, "http://a:1");
    MemoryStore::set_term(&plain, 1);
    plain.tell_through(heard);
    let named = {
        let _acting = DecisionSlot::new(3).enter();
        issue(&plain, a)
    };
    plain.hand(&Hand::new(GatewayId(1)), named, GONE);
    assert_eq!(told_by(), [None]);
}

#[cfg(feature = "controller")]
#[test]
fn a_wait_for_handed_frames_ends_at_those_frames_whatever_is_handed_after() {
    use std::sync::mpsc::channel;

    let now = Instant::now();
    let (store, _, ids) = handed_bed(2, now);
    let hand = Hand::new(GatewayId(1));
    let (working, started) = channel();
    let (apply, applying) = channel::<()>();
    let (applied, done) = channel();
    let (leave, leaving) = channel::<()>();
    let mut marks = Vec::new();
    // The answers are asserted once the thread at work has left, so a failed one cannot hang.
    let (before, after) = std::thread::scope(|scope| {
        let store = &store;
        scope.spawn(move || {
            let at_work = store.at_work();
            let _ = working.send(());
            if applying.recv().is_ok() {
                at_work.apply();
                let _ = applied.send(());
            }
            let _ = leaving.recv();
        });
        let _ = started.recv();
        store.hand(&hand, ids[0], GONE);
        let before = store.applied_through(&mut marks);
        let _ = apply.send(());
        let _ = done.recv();
        store.hand(&Hand::new(GatewayId(2)), ids[1], GONE);
        let after = store.applied_through(&mut marks);
        drop(leave);
        (before, after)
    });
    assert!(!before, "the frame waits for the thread at work");
    assert!(after, "a later frame does not extend the wait");
}

#[cfg(feature = "controller")]
#[test]
fn a_wait_ends_once_a_frame_read_between_its_count_and_its_pop_is_applied() {
    use std::sync::mpsc::channel;

    let now = Instant::now();
    let (store, _, ids) = handed_bed(1, now);
    let at = store.file_of(ids[0]);
    let (working, started) = channel();
    let (apply, applying) = channel::<()>();
    let (applied, done) = channel();
    let mut marks = Vec::new();
    let answers = std::thread::scope(|scope| {
        let store = &store;
        scope.spawn(move || {
            let at_work = store.at_work();
            let _ = working.send(());
            if applying.recv().is_ok() {
                at_work.apply();
                let _ = applied.send(());
            }
        });
        let _ = started.recv();
        store.hand(&Hand::new(GatewayId(1)), ids[0], GONE);
        store.between_count_and_pop(at, true);
        let between = store.applied_through(&mut marks);
        store.between_count_and_pop(at, false);
        let waiting = store.applied_through(&mut marks);
        let _ = apply.send(());
        let _ = done.recv();
        (between, waiting, store.applied_through(&mut marks))
    });
    assert_eq!(
        answers,
        (false, false, true),
        "the wait ends once the one frame handed is applied"
    );
}

#[cfg(feature = "controller")]
#[test]
fn a_wait_ends_under_traffic_that_each_of_its_reads_finds_between_a_count_and_a_pop() {
    use std::sync::mpsc::channel;

    let now = Instant::now();
    let (store, _, ids) = handed_bed(3, now);
    let at = store.file_of(ids[0]);
    let (working, started) = channel();
    let (apply, applying) = channel::<()>();
    let (applied, done) = channel();
    let mut marks = Vec::new();
    let answers = std::thread::scope(|scope| {
        let store = &store;
        scope.spawn(move || {
            let at_work = store.at_work();
            let _ = working.send(());
            while applying.recv().is_ok() {
                at_work.apply();
                let _ = applied.send(());
            }
        });
        let _ = started.recv();
        let mut answers = Vec::new();
        for (gateway, id) in (1..).zip(&ids) {
            store.hand(&Hand::new(GatewayId(gateway)), *id, GONE);
            store.between_count_and_pop(at, true);
            answers.push(store.applied_through(&mut marks));
            store.between_count_and_pop(at, false);
            let _ = apply.send(());
            let _ = done.recv();
        }
        drop(apply);
        answers
    });
    assert_eq!(
        (answers[0], answers[2]),
        (false, true),
        "the wait ends though each of its reads counts a frame twice"
    );
}

#[cfg(feature = "controller")]
#[test]
fn a_wait_passes_a_held_turn_and_applies_only_through_its_mark_on_a_free_turn() {
    let now = Instant::now();
    let store = Arc::new(hosted(MemoryStore::new()));
    let a = ready(&store, "http://a:1");
    MemoryStore::set_term(&store, 1);
    let issue = |gateway| {
        store
            .issue_decided(booking(GatewayId(gateway), 0, a, now), |_| ())
            .expect("minted under the store's term")
            .id
    };
    let (first, later) = (issue(1), issue(2));
    let (reported, reports) = mpsc::channel();
    store.tell_through(move |store, _, sides, _, _| {
        let id = sides.record.lease.id;
        if id == first {
            store.hand(&Hand::new(GatewayId(2)), later, GONE);
        }
        reported.send(id).expect("the case reads the reports");
    });
    let mut watch = store.at_work();
    assert_eq!(watch.look(), LookOutcome::Quiet);

    let (locked, held) = mpsc::channel();
    let mut marks = Vec::new();
    let (busy, free) = std::thread::scope(|scope| {
        let (release, released) = mpsc::channel();
        let store = &store;
        let issuer = scope.spawn(move || {
            store
                .issue_decided(booking(GatewayId(3), 0, a, now), |_| {
                    locked.send(()).expect("the case waits for the turn");
                    released
                        .recv_timeout(PATIENCE)
                        .expect("the poll returns while the issuer holds the turn");
                })
                .expect("minted under the store's term");
        });
        let mut poll = || {
            (
                store.applied_through(&mut marks),
                reports.try_iter().collect::<Vec<_>>(),
            )
        };
        held.recv_timeout(PATIENCE)
            .expect("the issuer has the turn");
        store.hand(&Hand::new(GatewayId(1)), first, GONE);
        let busy = poll();
        release.send(()).expect("the issuer holds the turn");
        issuer.join().expect("the issuer releases the turn");
        (busy, poll())
    });
    for (turn, actual, expected) in [
        ("held", busy, (false, vec![])),
        ("free", free, (true, vec![first])),
    ] {
        assert_eq!(actual, expected, "the turn is {turn}");
    }
    assert_eq!(watch.look(), LookOutcome::Fed);
    assert_eq!(reports.try_recv(), Ok(later));
}

#[cfg(feature = "controller")]
fn pause_after_pop(
    store: &MemoryStore,
    patience: Duration,
) -> (mpsc::Receiver<()>, mpsc::Sender<()>) {
    let (paused, pause) = mpsc::channel();
    let (resume, resumed) = mpsc::channel();
    let resumed = Mutex::new(resumed);
    store.tell_through(move |_, _, _, _, _| {
        paused.send(()).expect("the case waits for the report");
        let resumed = resumed.lock().expect("the case's pause is intact");
        assert_ne!(
            resumed.recv_timeout(patience),
            Err(mpsc::RecvTimeoutError::Timeout),
            "timed out waiting to resume a popped report"
        );
    });
    (pause, resume)
}

#[cfg(feature = "controller")]
#[test]
#[should_panic(expected = "timed out waiting to resume a popped report")]
fn a_paused_report_fails_the_test_if_its_resume_times_out() {
    let store = Arc::new(hosted(MemoryStore::new()));
    let (_pause, _resume) = pause_after_pop(&store, Duration::ZERO);
    let a = ready(&store, "http://a:1");
    MemoryStore::set_term(&store, 1);
    let lease = LeaseId(1 << 32 | issued_at(&store, a, Instant::now()).0);
    store.hand(&Hand::new(GatewayId(1)), lease, GONE);
}

#[cfg(feature = "controller")]
#[test]
fn a_wait_that_counted_a_frame_twice_ends_at_a_later_lower_count() {
    use std::sync::mpsc::channel;

    let now = Instant::now();
    let store = Arc::new(hosted(MemoryStore::new()));
    let (pause, resume) = pause_after_pop(&store, PATIENCE);
    let a = ready(&store, "http://a:1");
    MemoryStore::set_term(&store, 1);
    let ids: Vec<_> = (0..3)
        .map(|_| LeaseId(1 << 32 | issued_at(&store, a, now).0))
        .collect();
    let at = store.file_of(ids[0]);
    let (working, started) = channel();
    let (apply, applying) = channel::<()>();
    let mut marks = Vec::new();
    std::thread::scope(|scope| {
        let (store, resume, apply) = (&store, resume, apply);
        let decider = scope.spawn(move || {
            let at_work = store.at_work();
            let _ = working.send(());
            if applying.recv().is_ok() {
                at_work.apply();
            }
        });
        let _ = started.recv();
        let hand = Hand::new(GatewayId(1));
        store.hand(&hand, ids[0], GONE);
        store.hand(&hand, ids[1], GONE);
        store.between_count_and_pop(at, true);
        assert!(
            !store.applied_through(&mut marks),
            "both reports are queued"
        );
        store.between_count_and_pop(at, false);
        let _ = apply.send(());
        pause
            .recv_timeout(PATIENCE)
            .expect("the first frame is told");
        assert!(
            !store.applied_through(&mut marks),
            "the first report is applying"
        );
        store.hand(&hand, ids[2], GONE);
        for (report, through) in [("second original", false), ("later", true)] {
            resume.send(()).expect("the decider is paused");
            pause.recv_timeout(PATIENCE).expect("the report was popped");
            assert_eq!(
                store.applied_through(&mut marks),
                through,
                "{report} report is applying"
            );
        }
        drop(resume);
        decider.join().expect("the decider applies every frame");
    });
}

#[cfg(feature = "controller")]
#[test]
fn a_file_a_wait_found_through_stays_through_whatever_is_handed_to_it_after() {
    use std::sync::mpsc::channel;

    let now = Instant::now();
    let store = Arc::new(hosted(MemoryStore::new()).with_decision_slots(2));
    let a = ready(&store, "http://a:1");
    MemoryStore::set_term(&store, 1);
    let issue = |file| {
        let _acting = DecisionSlot::new(file).enter();
        LeaseId(1 << 32 | issued_at(&store, a, now).0)
    };
    let (first, later, other) = (issue(0), issue(0), issue(1));
    let at = store.file_of(first);
    let hand = Hand::new(GatewayId(1));
    let mut marks = Vec::new();
    let answers = std::thread::scope(|scope| {
        let store = &store;
        let [apply_first, apply_other] = [0, 1].map(|file| {
            let (working, started) = channel();
            let (apply, applying) = channel::<()>();
            let (applied, done) = channel();
            scope.spawn(move || {
                let _acting = DecisionSlot::new(file).enter();
                let at_work = store.at_work();
                let _ = working.send(());
                while applying.recv().is_ok() {
                    at_work.apply();
                    let _ = applied.send(());
                }
            });
            let _ = started.recv();
            move || {
                let _ = apply.send(());
                let _ = done.recv();
            }
        });
        store.hand(&hand, first, GONE);
        store.hand(&hand, other, GONE);
        // The first file's one frame counts twice in its mark.
        store.between_count_and_pop(at, true);
        let counted_twice = store.applied_through(&mut marks);
        store.between_count_and_pop(at, false);
        apply_first();
        let drained = store.applied_through(&mut marks);
        store.hand(&hand, later, GONE);
        apply_other();
        [counted_twice, drained, store.applied_through(&mut marks)]
    });
    assert_eq!(
        answers,
        [false, false, true],
        "a frame handed to a drained file does not hold the wait"
    );
}

#[cfg(feature = "controller")]
#[test]
fn a_wait_holds_while_the_last_frame_popped_is_still_being_applied() {
    use std::sync::mpsc::channel;

    let now = Instant::now();
    let store = Arc::new(hosted(MemoryStore::new()));
    let (pause, resume) = pause_after_pop(&store, PATIENCE);
    let a = ready(&store, "http://a:1");
    MemoryStore::set_term(&store, 1);
    let lease = LeaseId(1 << 32 | issued_at(&store, a, now).0);
    let (working, started) = channel();
    let (apply, applying) = channel::<()>();
    let mut marks = Vec::new();
    let answers = std::thread::scope(|scope| {
        let (store, apply) = (&store, apply);
        let decider = scope.spawn(move || {
            let at_work = store.at_work();
            let _ = working.send(());
            if applying.recv().is_ok() {
                at_work.apply();
            }
        });
        let _ = started.recv();
        store.hand(&Hand::new(GatewayId(1)), lease, GONE);
        let _ = apply.send(());
        pause.recv_timeout(PATIENCE).expect("the decider is told");
        let applying = store.applied_through(&mut marks);
        drop(resume);
        decider
            .join()
            .expect("the decider finishes applying the frame");
        (applying, store.applied_through(&mut marks))
    });
    assert_eq!(
        answers,
        (false, true),
        "the wait ends once the popped frame is applied"
    );
}
