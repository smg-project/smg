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
    store.files[at].take().has_waiting(key)
}

fn ask_counted(
    store: &MemoryStore,
    gateway: GatewayId,
    request: u64,
    counts: &Arc<[AtomicU64; 2]>,
) {
    store.asked_again_counted(gateway, request, TestCounts(counts));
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
