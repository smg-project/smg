use std::{
    panic::{catch_unwind, AssertUnwindSafe},
    sync::{
        atomic::{AtomicU64, Ordering},
        mpsc as std_mpsc, Arc,
    },
    thread,
    time::{Duration, Instant},
};

use parking_lot::Mutex;

use crate::{
    engine::{
        decision_slot::DecisionSlot,
        sticky_sessions::SessionVerdict,
        view::{fingerprint, Session, WorkerId},
    },
    store::{
        memory::{CountAskedAgain, UNSAID},
        DecodeMark, DecodeSide, GatewayId, Hand, LeaseRecord, LeaseState, Listed, MemoryStore,
        PickRecord, Sides,
    },
    tracking::lease::{Dispatch, Lease, LeaseId, ReleaseReason, Said, Side, DISPATCH_TTL},
};

const PATIENCE: Duration = Duration::from_secs(5);

type GateTx = std_mpsc::SyncSender<()>;
type Gate = (GateTx, std_mpsc::Receiver<()>);

struct TestCounts<'a>(&'a Arc<[AtomicU64; 2]>);

impl CountAskedAgain for TestCounts<'_> {
    fn record(&self, ended: bool) {
        self.0[usize::from(ended)].fetch_add(1, Ordering::Relaxed);
    }
}

fn channel_gate() -> Gate {
    std_mpsc::sync_channel(1)
}

fn wait_at_gate((reached, resume): Gate) {
    reached.send(()).expect("signal reached");
    resume.recv_timeout(PATIENCE).expect("receive resume");
}

fn release_handle<T>((resume, handle): (GateTx, thread::JoinHandle<T>)) -> T {
    resume.send(()).expect("release worker thread");
    handle.join().expect("join worker thread")
}

fn waiting_record(gateway: GatewayId, request: u64, now: Instant) -> LeaseRecord {
    LeaseRecord {
        lease: Lease {
            generation: 1,
            ..Lease::default()
        },
        gateway,
        request,
        target: WorkerId(1),
        picked: PickRecord::default(),
        decode: None,
        untold: false,
        term: 1,
        issued_at: now,
        dispatch_deadline: now + DISPATCH_TTL,
        state: LeaseState::ISSUED,
    }
}

fn waiting_decode_side() -> DecodeSide {
    DecodeSide {
        target: WorkerId(2),
        picked: PickRecord::default(),
        session: Session::NONE,
        session_verdict: SessionVerdict::None,
        state: LeaseState::ISSUED,
        tokens: 0,
        target_index: 0,
        untold: false,
    }
}

fn hold_shard(store: &Arc<MemoryStore>, slot: u8) -> (GateTx, thread::JoinHandle<()>) {
    let (reached_tx, reached_rx) = channel_gate();
    let (resume_tx, resume_rx) = channel_gate();
    let store = Arc::clone(store);
    let handle = thread::spawn(move || {
        let _acting = DecisionSlot::new(slot).enter();
        let _working = store.at_work();
        wait_at_gate((reached_tx, resume_rx));
    });
    reached_rx
        .recv_timeout(PATIENCE)
        .expect("shard entered at_work");
    (resume_tx, handle)
}

fn lock_file_during_issue(
    store: &Arc<MemoryStore>,
    slot: u8,
    gateway: GatewayId,
    request: u64,
    now: Instant,
) -> (GateTx, thread::JoinHandle<LeaseId>) {
    let (reached_tx, reached_rx) = channel_gate();
    let (resume_tx, resume_rx) = channel_gate();
    let store = Arc::clone(store);
    let handle = thread::spawn(move || {
        let _acting = DecisionSlot::new(slot).enter();
        let record = waiting_record(gateway, request, now);
        store
            .issue_decided(record, |_| {
                let _ = reached_tx.send(());
                let _ = resume_rx.recv();
            })
            .expect("issue lease under term")
            .id
    });
    reached_rx
        .recv_timeout(PATIENCE)
        .expect("file turn locked inside issue_decided");
    (resume_tx, handle)
}

fn req_fp(n: u64) -> u64 {
    fingerprint(&n.to_le_bytes())
}

fn file_has_waiting(store: &MemoryStore, at: usize, key: (GatewayId, u64)) -> bool {
    store.files[at].take().has_waiting(key, None)
}

fn ask_counted(
    store: &MemoryStore,
    gateway: GatewayId,
    request: u64,
    counts: &Arc<[AtomicU64; 2]>,
) {
    store.asked_again_counted(gateway, request, None, TestCounts(counts));
}

fn ask_counted_before(
    store: &MemoryStore,
    gateway: GatewayId,
    request: u64,
    before: Instant,
    counts: &Arc<[AtomicU64; 2]>,
) {
    store.asked_again_counted(gateway, request, Some(before), TestCounts(counts));
}

#[test]
fn waiting_detection_tracks_multi_key_pair_restore_and_taken_up() {
    let gw = GatewayId(7);
    let other = GatewayId(8);
    let one_file = MemoryStore::new();
    let now = one_file.clock_now();
    MemoryStore::set_term(&one_file, 1);
    let single_a = one_file
        .issue_decided(waiting_record(gw, 42, now), |_| {})
        .expect("single a")
        .id;
    let single_b = one_file
        .issue_decided(waiting_record(gw, 42, now), |_| {})
        .expect("single b")
        .id;
    let unrelated = one_file
        .issue_decided(waiting_record(gw, 43, now), |_| {})
        .expect("unrelated")
        .id;
    let other_gw = one_file
        .issue_decided(waiting_record(other, 42, now), |_| {})
        .expect("other gw")
        .id;
    assert!(one_file.asked_again(gw, 42));
    assert!(!one_file.asked_again(gw, 42));
    assert!(MemoryStore::get(&one_file, gw, single_a).is_none());
    assert!(MemoryStore::get(&one_file, gw, single_b).is_none());
    assert!(MemoryStore::get(&one_file, gw, unrelated).is_some());
    assert!(MemoryStore::get(&one_file, other, other_gw).is_some());

    let store = Arc::new(MemoryStore::new().with_decision_slots(4));
    MemoryStore::set_term(&store, 1);
    let _acting = DecisionSlot::new(0).enter();

    let (k1, k2, k3) = {
        let _slot1 = DecisionSlot::new(1).enter();
        let k1 = store
            .issue_decided(waiting_record(gw, 10, now), |_| {})
            .expect("k1")
            .id;
        let k2 = store
            .issue_decided(waiting_record(gw, 10, now), |_| {})
            .expect("k2")
            .id;
        let k3 = store
            .issue_decided(waiting_record(gw, 10, now), |_| {})
            .expect("k3")
            .id;
        (k1, k2, k3)
    };
    assert!(file_has_waiting(&store, 1, (gw, 10)));
    assert!(!file_has_waiting(&store, 1, (other, 10)));
    assert!(!file_has_waiting(&store, 1, (gw, 11)));
    assert!(store.released(gw, k2, None, ReleaseReason::ClientGone));
    assert!(file_has_waiting(&store, 1, (gw, 10)));
    assert!(store.released(gw, k1, None, ReleaseReason::ClientGone));
    assert!(file_has_waiting(&store, 1, (gw, 10)));
    assert!(store.dispatched(gw, k3, Dispatch::default(), now));
    assert!(!file_has_waiting(&store, 1, (gw, 10)));

    let pair_id = {
        let _slot1 = DecisionSlot::new(1).enter();
        let mut rec = waiting_record(gw, 11, now);
        rec.decode = Some(DecodeMark);
        let mut decode = waiting_decode_side();
        decode.state = LeaseState::Chosen;
        store
            .issue_decided_pair(rec, decode, UNSAID, |_| {})
            .expect("chosen pair")
            .id
    };
    let prefill_disp = Dispatch {
        side: Side::Prefill,
        target_index: 0,
        ..Dispatch::default()
    };
    let decode_disp = Dispatch {
        side: Side::Decode,
        target_index: 0,
        ..Dispatch::default()
    };
    assert!(file_has_waiting(&store, 1, (gw, 11)));
    assert!(store.dispatched(gw, pair_id, prefill_disp, now));
    assert!(!file_has_waiting(&store, 1, (gw, 11)));
    let _ = store
        .issue_decided_decode(gw, pair_id, waiting_decode_side(), now, |_| {})
        .expect("issue decode");
    assert!(file_has_waiting(&store, 1, (gw, 11)));
    assert!(store.take_back_decode(gw, pair_id, ReleaseReason::Abandoned));
    assert!(!file_has_waiting(&store, 1, (gw, 11)));

    let slot2_id = {
        let _slot2 = DecisionSlot::new(2).enter();
        let id = store
            .issue_decided(waiting_record(other, 402, now), |_| {})
            .expect("slot 2")
            .id;
        assert!(store.released(other, id, None, ReleaseReason::ClientGone));
        id
    };
    let mut restored = waiting_record(other, 401, now);
    restored.lease.id = slot2_id;
    assert_eq!(store.restore(other, &[restored]), 1);
    assert!(store.asked_again(other, 401));
    assert!(MemoryStore::get(&store, other, slot2_id).is_none());

    let df_id = {
        let _slot2 = DecisionSlot::new(2).enter();
        let id = store
            .issue_decided(waiting_record(other, 403, now), |_| {})
            .expect("claim slot 2")
            .id;
        assert!(store.released(other, id, None, ReleaseReason::ClientGone));
        id
    };
    let mut df_rec = waiting_record(other, 557, now);
    df_rec.lease.id = df_id;
    df_rec.decode = Some(DecodeMark);
    let df_sides = Sides {
        record: df_rec,
        decode: Some(waiting_decode_side()),
    };
    assert_eq!(
        store.remember(df_sides, [false, true], now),
        Listed::Sent([None, Some(0)])
    );
    let hand = Hand::new(other);
    store.hand(&hand, df_id, Said::Dispatched(decode_disp, now));
    store.hand_back(hand);
    assert!(store.asked_again(other, 557));
    let after = store.sides(other, df_id).expect("dispatched decode stands");
    assert_eq!(
        after.record.state,
        LeaseState::Released(ReleaseReason::Abandoned)
    );
    assert!(matches!(
        after.decode.expect("decode").state,
        LeaseState::Dispatched { .. }
    ));

    let (taken_pair, sibling) = {
        let _slot1 = DecisionSlot::new(1).enter();
        let mut rec = waiting_record(gw, 777, now);
        rec.decode = Some(DecodeMark);
        let pair = store
            .issue_decided_pair(rec, waiting_decode_side(), UNSAID, |_| {})
            .expect("pair")
            .id;
        let sib = store
            .issue_decided(waiting_record(gw, 777, now), |_| {})
            .expect("sibling")
            .id;
        (pair, sib)
    };
    assert!(store.dispatched(gw, taken_pair, prefill_disp, now));
    let past_due = now + DISPATCH_TTL + Duration::from_secs(1);
    let _ = store.expire(past_due);
    assert!(store.dispatched(gw, taken_pair, decode_disp, past_due));
    let live_sib = {
        let _slot1 = DecisionSlot::new(1).enter();
        store
            .issue_decided(waiting_record(gw, 777, past_due), |_| {})
            .expect("live sibling")
            .id
    };
    assert!(MemoryStore::get(&store, gw, sibling).is_none());
    assert!(store.asked_again(gw, 777));
    assert!(MemoryStore::get(&store, gw, live_sib).is_none());
}

#[test]
fn sync_cross_file_scan_notifies_under_foreign_slot_respects_ring_and_skips_unrelated() {
    let store = Arc::new(MemoryStore::new().with_decision_slots(4));
    let notified = Arc::new(Mutex::new(Vec::new()));
    let panic_on: Arc<Mutex<Option<LeaseId>>> = Arc::default();
    let (heard, panic_cb) = (Arc::clone(&notified), Arc::clone(&panic_on));
    store.tell_through(move |_, _, sides, _, slot| {
        let id = sides.record.lease.id;
        heard.lock().push((id, slot));
        assert!(
            panic_cb.lock().take_if(|target| *target == id).is_none(),
            "targeted notifier unwind"
        );
    });
    MemoryStore::set_term(&store, 1);
    let now = store.clock_now();
    let gw = GatewayId(9);
    let slot = |num| Some(DecisionSlot::new(num));
    let issue = |shard: u8, req: u64| {
        let _acting = DecisionSlot::new(shard).enter();
        store
            .issue_decided(waiting_record(gw, req_fp(req), now), |_| {})
            .expect("issue")
            .id
    };
    let counts = Arc::new([AtomicU64::new(0), AtomicU64::new(0)]);
    let tally = || [0, 1].map(|idx| counts[idx].load(Ordering::Relaxed));
    let hand = Hand::new(gw);

    // Unapplied own file: another thread is `at_work` on slot 0 -> decider did not act.
    let held0 = hold_shard(&store, 0);
    {
        let _acting = DecisionSlot::new(0).enter();
        ask_counted(&store, gw, req_fp(1), &counts);
    }
    release_handle(held0);
    assert_eq!(tally(), [0, 0]);

    let _acting = DecisionSlot::new(0).enter();

    // Idle foreign shard + own shard + dispatched shard + unknown id.
    let cross_a = issue(2, 101);
    let cross_b = issue(2, 101);
    let own_lease = issue(0, 102);
    let dispatched_lease = issue(3, 103);
    assert!(store.dispatched(gw, dispatched_lease, Dispatch::default(), now));
    ask_counted(&store, gw, req_fp(101), &counts);
    ask_counted(&store, gw, req_fp(102), &counts);
    ask_counted(&store, gw, req_fp(103), &counts);
    ask_counted(&store, gw, req_fp(999), &counts);
    assert_eq!(tally(), [2, 2]);
    let seen = notified.lock().clone();
    assert_eq!(seen.len(), 3);
    assert!(seen.contains(&(cross_a, slot(2))));
    assert!(seen.contains(&(cross_b, slot(2))));
    assert!(seen.contains(&(own_lease, slot(0))));

    // Idle foreign shard ring-before-abandon: Dispatched waiting in ring saves the lease.
    let own_saved_pair = issue(0, 201);
    let foreign_dispatched = issue(1, 201);
    store.hand_past_a_cleared_watch(
        &hand,
        foreign_dispatched,
        Said::Dispatched(Dispatch::default(), now),
    );
    ask_counted(&store, gw, req_fp(201), &counts);
    assert!(MemoryStore::get(&store, gw, own_saved_pair).is_none());
    assert!(matches!(
        MemoryStore::get(&store, gw, foreign_dispatched)
            .expect("dispatched foreign lease survives")
            .state,
        LeaseState::Dispatched { .. }
    ));
    assert_eq!(tally(), [2, 3]);

    // Unrelated foreign file with a waiting ring frame is skipped before `applied`.
    let untouched = issue(1, 202);
    store.hand_past_a_cleared_watch(&hand, untouched, Said::Dispatched(Dispatch::default(), now));
    ask_counted(&store, gw, req_fp(9998), &counts);
    assert!(store.files[1].shown.hands.waits());
    assert_eq!(tally(), [3, 3]);
    assert!(store.dispatched(gw, untouched, Dispatch::default(), now));

    // Busy or turn-locked foreign shard is skipped without blocking in sync scan.
    let busy_lease = issue(1, 301);
    let held1 = hold_shard(&store, 1);
    ask_counted(&store, gw, req_fp(301), &counts);
    assert_eq!(tally(), [4, 3]);
    release_handle(held1);
    assert!(MemoryStore::get(&store, gw, busy_lease).is_some());

    let locked = lock_file_during_issue(&store, 1, gw, req_fp(302), now);
    ask_counted(&store, gw, req_fp(301), &counts);
    assert_eq!(tally(), [5, 3]);
    let _ = release_handle(locked);
    assert!(store.asked_again(gw, req_fp(301)));
    assert!(MemoryStore::get(&store, gw, busy_lease).is_none());

    // Synchronous notifier unwind on own file and idle foreign file still records `ended` once.
    let u_own = issue(0, 401);
    *panic_on.lock() = Some(u_own);
    assert!(catch_unwind(AssertUnwindSafe(|| {
        ask_counted(&store, gw, req_fp(401), &counts);
    }))
    .is_err());
    assert!(MemoryStore::get(&store, gw, u_own).is_none());
    assert_eq!(tally(), [5, 4]);

    let u_foreign = issue(2, 402);
    *panic_on.lock() = Some(u_foreign);
    assert!(catch_unwind(AssertUnwindSafe(|| {
        ask_counted(&store, gw, req_fp(402), &counts);
    }))
    .is_err());
    assert!(MemoryStore::get(&store, gw, u_foreign).is_none());
    assert_eq!(tally(), [5, 5]);
}

#[test]
fn foreign_cutoff_preserves_newer_leases_and_skips_active_shards_without_locking() {
    let store = Arc::new(MemoryStore::new().with_decision_slots(3));
    MemoryStore::set_term(&store, 1);
    let t0 = store.clock_now();
    let t1 = t0 + Duration::from_millis(1);
    let t2 = t0 + Duration::from_millis(2);
    let gw = GatewayId(17);
    let counts = Arc::new([AtomicU64::new(0), AtomicU64::new(0)]);
    let tally = || [0, 1].map(|idx| counts[idx].load(Ordering::Relaxed));

    let issue_at = |shard: u8, req: u64, at: Instant| {
        let _acting = DecisionSlot::new(shard).enter();
        store
            .issue_decided(waiting_record(gw, req_fp(req), at), |_| {})
            .expect("issue")
            .id
    };

    // Foreign leases at t0 (< t1), t1 (== t1), and t2 (> t1) for the same key.
    let older = issue_at(1, 701, t0);
    let equal = issue_at(1, 701, t1);
    let newer = issue_at(1, 701, t2);
    let own_newer = issue_at(0, 702, t2);

    let _acting = DecisionSlot::new(0).enter();
    assert!(store.files[1]
        .take()
        .has_waiting((gw, req_fp(701)), Some(t1)));
    assert!(!store.files[1]
        .take()
        .has_waiting((gw, req_fp(701)), Some(t0 - Duration::from_nanos(1))));

    // Stale ask at cutoff `t1`: abandons `older` (< t1) and `equal` (== t1), leaves `newer` (> t1) standing.
    ask_counted_before(&store, gw, req_fp(701), t1, &counts);
    assert!(MemoryStore::get(&store, gw, older).is_none());
    assert!(MemoryStore::get(&store, gw, equal).is_none());
    assert!(MemoryStore::get(&store, gw, newer).is_some());
    assert_eq!(tally(), [0, 1]);

    // A second stale ask at `t1` finds no matching foreign lease <= t1 and records `none`.
    ask_counted_before(&store, gw, req_fp(701), t1, &counts);
    assert!(MemoryStore::get(&store, gw, newer).is_some());
    assert_eq!(tally(), [1, 1]);

    // Own shard is FIFO-ordered and still abandons `own_newer` regardless of foreign cutoff.
    ask_counted_before(&store, gw, req_fp(702), t0, &counts);
    assert!(MemoryStore::get(&store, gw, own_newer).is_none());
    assert_eq!(tally(), [1, 2]);

    // Ask at `t2` abandons `newer` (== t2).
    ask_counted_before(&store, gw, req_fp(701), t2, &counts);
    assert!(MemoryStore::get(&store, gw, newer).is_none());
    assert_eq!(tally(), [1, 3]);

    // Active shard (`!may_act`) is skipped before `try_take()` even when its turn is unlocked.
    let busy_lease = issue_at(2, 703, t0);
    let held2 = hold_shard(&store, 2);
    ask_counted_before(&store, gw, req_fp(703), t2, &counts);
    release_handle(held2);
    assert!(MemoryStore::get(&store, gw, busy_lease).is_some());
    assert_eq!(tally(), [2, 3]);
}

#[test]
fn active_foreign_shard_turn_is_never_stalled_by_cross_file_asked_again() {
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Barrier,
    };

    let store = Arc::new(MemoryStore::new().with_decision_slots(4));
    MemoryStore::set_term(&store, 1);
    let now = store.clock_now();
    let gw = GatewayId(31);
    {
        let _acting = DecisionSlot::new(1).enter();
        for i in 0..1_024_u64 {
            let _ = store
                .issue_decided(waiting_record(gw, req_fp(10_000 + i), now), |_| {})
                .expect("seed live lease on active shard");
        }
    }

    let barrier = Arc::new(Barrier::new(4));
    let done = Arc::new(AtomicUsize::new(0));
    let stalls = Arc::new(AtomicUsize::new(0));
    let counts = Arc::new([AtomicU64::new(0), AtomicU64::new(0)]);
    let mut handles = Vec::new();

    // Thread 1 holds `at_work` on shard 1 and probes `try_take()` continuously across 200+ rounds.
    {
        let (store, barrier, done, stalls) = (
            Arc::clone(&store),
            Arc::clone(&barrier),
            Arc::clone(&done),
            Arc::clone(&stalls),
        );
        handles.push(thread::spawn(move || {
            let _acting = DecisionSlot::new(1).enter();
            let _working = store.at_work();
            barrier.wait();
            let mut rounds = 0_usize;
            while rounds < 200 || done.load(Ordering::Acquire) < 3 {
                if store.files[1].try_take().is_none() {
                    stalls.fetch_add(1, Ordering::Relaxed);
                }
                rounds += 1;
                thread::yield_now();
            }
        }));
    }

    // Shards 0, 2, 3 each hammer 200 rounds of cross-file `asked_again_counted`.
    for slot in [0_u8, 2, 3] {
        let (store, barrier, done, counts) = (
            Arc::clone(&store),
            Arc::clone(&barrier),
            Arc::clone(&done),
            Arc::clone(&counts),
        );
        handles.push(thread::spawn(move || {
            let _acting = DecisionSlot::new(slot).enter();
            barrier.wait();
            for r in 0..200_u64 {
                ask_counted_before(&store, gw, req_fp(900_000 + r), now, &counts);
            }
            done.fetch_add(1, Ordering::Release);
        }));
    }

    for h in handles {
        h.join().expect("join thread");
    }
    assert_eq!(
        stalls.load(Ordering::Relaxed),
        0,
        "active shard 1 turn must never be stalled by cross-file asked_again"
    );
    assert_eq!(
        counts[0].load(Ordering::Relaxed) + counts[1].load(Ordering::Relaxed),
        600
    );
}

#[test]
fn concurrent_foreign_cutoff_never_revokes_newer_leases() {
    use std::sync::Barrier;

    let store = Arc::new(MemoryStore::new().with_decision_slots(4));
    MemoryStore::set_term(&store, 1);
    let t0 = store.clock_now();
    let cutoff = t0 + Duration::from_millis(10);
    let older_t = cutoff - Duration::from_nanos(1);
    let newer_t = cutoff + Duration::from_nanos(1);
    let gw = GatewayId(32);

    let barrier = Arc::new(Barrier::new(4));
    let counts = Arc::new([AtomicU64::new(0), AtomicU64::new(0)]);
    let mut issuers = Vec::new();
    let mut askers = Vec::new();

    // Shards 1 and 2 each issue 200 older (cutoff - 1ns) and 200 newer (cutoff + 1ns) leases.
    for slot in [1_u8, 2] {
        let (store, barrier) = (Arc::clone(&store), Arc::clone(&barrier));
        issuers.push(thread::spawn(move || {
            let _acting = DecisionSlot::new(slot).enter();
            let mut older_ids = Vec::with_capacity(200);
            let mut newer_ids = Vec::with_capacity(200);
            barrier.wait();
            for r in 0..200_u64 {
                let req = req_fp(50_000 + u64::from(slot) * 1_000 + r);
                let old_id = store
                    .issue_decided(waiting_record(gw, req, older_t), |_| {})
                    .expect("issue older")
                    .id;
                let new_id = store
                    .issue_decided(waiting_record(gw, req, newer_t), |_| {})
                    .expect("issue newer")
                    .id;
                older_ids.push(old_id);
                newer_ids.push(new_id);
            }
            (older_ids, newer_ids)
        }));
    }

    // Shards 0 and 3 concurrently run 200 rounds of `asked_again_counted(..., Some(cutoff), ...)`.
    for (slot, target_shard) in [(0_u8, 1_u64), (3_u8, 2_u64)] {
        let (store, barrier, counts) = (
            Arc::clone(&store),
            Arc::clone(&barrier),
            Arc::clone(&counts),
        );
        askers.push(thread::spawn(move || {
            let _acting = DecisionSlot::new(slot).enter();
            barrier.wait();
            for r in 0..200_u64 {
                let req = req_fp(50_000 + target_shard * 1_000 + r);
                ask_counted_before(&store, gw, req, cutoff, &counts);
            }
        }));
    }

    let mut all_older = Vec::with_capacity(400);
    let mut all_newer = Vec::with_capacity(400);
    for h in issuers {
        let (old_ids, new_ids) = h.join().expect("join issuer");
        all_older.extend(old_ids);
        all_newer.extend(new_ids);
    }
    for h in askers {
        h.join().expect("join asker");
    }

    // Final deterministic sweep at `cutoff` catches any older lease issued after its concurrent ask.
    let _acting = DecisionSlot::new(0).enter();
    for target_shard in [1_u64, 2] {
        for r in 0..200_u64 {
            let req = req_fp(50_000 + target_shard * 1_000 + r);
            ask_counted_before(&store, gw, req, cutoff, &counts);
        }
    }

    let revoked_newer = all_newer
        .iter()
        .filter(|&&id| MemoryStore::get(&store, gw, id).is_none())
        .count();
    let surviving_older = all_older
        .iter()
        .filter(|&&id| MemoryStore::get(&store, gw, id).is_some())
        .count();
    assert_eq!(revoked_newer, 0, "no newer lease (> cutoff) may be revoked");
    assert_eq!(
        surviving_older, 0,
        "every older lease (< cutoff) must be abandoned"
    );
}
