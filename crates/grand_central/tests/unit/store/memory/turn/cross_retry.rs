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

fn asked_record(gw: GatewayId, request: u64, received: Instant, decided: Instant) -> LeaseRecord {
    let waited = decided - received;
    LeaseRecord {
        picked: PickRecord::default().having_waited(waited),
        ..waiting_record(gw, request, decided)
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

fn hold_file(store: &Arc<MemoryStore>, slot: u8) -> (GateTx, thread::JoinHandle<()>) {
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
        .expect("a thread is at work at the file");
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
    let _ = store.asked_again_counted(gateway, request, None, TestCounts(counts));
}

fn ask_received(
    store: &MemoryStore,
    gateway: GatewayId,
    request: u64,
    received: Instant,
    counts: &Arc<[AtomicU64; 2]>,
) -> bool {
    store.asked_again_counted(gateway, request, Some(received), TestCounts(counts))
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
    // Its gateway listed it, so the prefill that waits is the gateway's to send or give up.
    assert!(!store.asked_again(other, 557));
    let after = store.sides(other, df_id).expect("the listed pair stands");
    assert_eq!(after.record.state, LeaseState::ISSUED);
    assert!(matches!(
        after.decode.expect("decode").state,
        LeaseState::Dispatched { .. }
    ));

    // A decode called after its prefill's dispatch ends at its own deadline while the prefill
    // stands, and a late dispatch takes it up again.
    let (taken_pair, sibling) = {
        let _slot1 = DecisionSlot::new(1).enter();
        let mut rec = waiting_record(gw, 777, now);
        rec.decode = Some(DecodeMark);
        let mut decode = waiting_decode_side();
        decode.state = LeaseState::Chosen;
        let pair = store
            .issue_decided_pair(rec, decode, UNSAID, |_| {})
            .expect("pair")
            .id;
        let sib = store
            .issue_decided(waiting_record(gw, 777, now), |_| {})
            .expect("sibling")
            .id;
        (pair, sib)
    };
    assert!(store.dispatched(gw, taken_pair, prefill_disp, now));
    let _ = store
        .issue_decided_decode(gw, taken_pair, waiting_decode_side(), now, |_| {})
        .expect("issue decode");
    let decode_state = || {
        let sides = store.sides(gw, taken_pair).expect("the prefill stands");
        sides.decode.expect("decode").state
    };
    let past_due = now + DISPATCH_TTL + Duration::from_secs(1);
    let _ = store.expire(past_due);
    assert_eq!(
        decode_state(),
        LeaseState::Released(ReleaseReason::Abandoned)
    );
    assert!(store.dispatched(gw, taken_pair, decode_disp, past_due));
    let taken_up = LeaseState::Dispatched { at: past_due };
    assert_eq!(decode_state(), taken_up);
    assert!(!file_has_waiting(&store, 1, (gw, 777)));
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
    assert_eq!(decode_state(), taken_up);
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
    let issue = |file: u8, req: u64| {
        let _acting = DecisionSlot::new(file).enter();
        store
            .issue_decided(waiting_record(gw, req_fp(req), now), |_| {})
            .expect("issue")
            .id
    };
    let counts = Arc::new([AtomicU64::new(0), AtomicU64::new(0)]);
    let tally = || [0, 1].map(|idx| counts[idx].load(Ordering::Relaxed));
    let hand = Hand::new(gw);

    // Unapplied own file: another thread is `at_work` on slot 0 -> decider did not act.
    let held0 = hold_file(&store, 0);
    {
        let _acting = DecisionSlot::new(0).enter();
        ask_counted(&store, gw, req_fp(1), &counts);
    }
    release_handle(held0);
    assert_eq!(tally(), [0, 0]);

    let _acting = DecisionSlot::new(0).enter();

    // Idle foreign file, own file, a file whose lease is dispatched, unknown id.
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

    // Idle foreign file, ring before abandon: Dispatched waiting in ring saves the lease.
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

    // Busy or turn-locked foreign file is skipped without blocking in sync scan.
    let busy_lease = issue(1, 301);
    let held1 = hold_file(&store, 1);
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
fn a_lease_tells_whether_its_ask_waited_as_long_as_a_span() {
    let unit = Duration::from_micros(256);
    let tick = Duration::from_nanos(1);
    let long = unit * 254;
    let year = Duration::from_secs(1 << 25);
    let none = PickRecord::default();
    let waited = |wait| PickRecord::default().having_waited(wait);
    for (record, span, told) in [
        (none, Duration::ZERO, Some(true)),
        (none, tick, None),
        (none, year, None),
        (waited(Duration::ZERO), Duration::ZERO, Some(true)),
        (waited(Duration::ZERO), tick, None),
        (waited(Duration::ZERO), unit - tick, None),
        (waited(Duration::ZERO), unit, Some(false)),
        (waited(unit * 3 - tick), unit * 2, Some(true)),
        (waited(unit * 3 - tick), unit * 2 + tick, None),
        (waited(unit * 3), unit * 3, Some(true)),
        (waited(unit * 3), unit * 4 - tick, None),
        (waited(unit * 3), unit * 4, Some(false)),
        (waited(long - tick), long, Some(false)),
        (waited(long), long, Some(true)),
        (waited(long), long + tick, None),
        (waited(long), year, None),
        (waited(year), long, Some(true)),
        (waited(year), year, None),
    ] {
        assert_eq!(record.waited_for(span), told, "{record:?} {span:?}");
    }
}

#[test]
fn a_retry_ends_the_leases_of_earlier_asks_and_a_late_ask_says_a_later_one_stands() {
    let store = Arc::new(MemoryStore::new().with_decision_slots(3));
    MemoryStore::set_term(&store, 1);
    let start = store.clock_now();
    let ms = |ms: u64| start + Duration::from_millis(ms);
    let gw = GatewayId(17);
    let counts = Arc::new([AtomicU64::new(0), AtomicU64::new(0)]);
    let tally = || [0, 1].map(|idx| counts[idx].load(Ordering::Relaxed));
    // A lease for request `req` on `file` whose ask was received and decided at these milliseconds.
    let lease = |file: u8, req: u64, received: u64, decided: u64| {
        let _acting = DecisionSlot::new(file).enter();
        let record = asked_record(gw, req_fp(req), ms(received), ms(decided));
        store.issue_decided(record, |_| {}).expect("issue").id
    };
    let ask_from = |file: u8, req: u64, received: u64| {
        let _acting = DecisionSlot::new(file).enter();
        ask_received(&store, gw, req_fp(req), ms(received), &counts)
    };
    let gone = |id: LeaseId| MemoryStore::get(&store, gw, id).is_none();

    // Received first, whether decided before the retry's receipt or after it.
    let earlier = [(0, 0), (0, 4), (0, 60), (1, 4)].map(|(at, decided)| lease(1, 701, at, decided));
    assert!(!ask_from(0, 701, 2));
    assert!(earlier.into_iter().all(gone));
    assert_eq!(tally(), [0, 1]);

    // A later ask's lease stands, and the late ask says so each time, on any file.
    let older = lease(1, 702, 0, 4);
    let newer = [(1, 3, 3), (2, 3, 5)].map(|(file, at, decided)| lease(file, 702, at, decided));
    assert!(ask_from(0, 702, 2));
    assert!(gone(older) && !newer.into_iter().any(gone));
    assert_eq!(tally(), [0, 2]);
    assert!(ask_from(0, 702, 2));
    assert!(!newer.into_iter().any(gone));
    assert_eq!(tally(), [1, 2]);
    assert!(!ask_from(0, 702, 4));
    assert!(newer.into_iter().all(gone));
    assert_eq!(tally(), [1, 3]);

    // The decider's own file is ordered by its queue, whatever the receipt.
    let own = lease(0, 703, 3, 3);
    assert!(!ask_from(0, 703, 1));
    assert!(gone(own));

    // Another request's lease and another gateway's say nothing.
    let other = lease(1, 704, 3, 3);
    assert!(!ask_from(0, 705, 1));
    let elsewhere = DecisionSlot::new(0).enter();
    let stranger = GatewayId(18);
    assert!(!ask_received(&store, stranger, req_fp(704), ms(1), &counts));
    drop(elsewhere);
    assert!(!gone(other));

    // A wait nobody stated, or one too long to state: the lease stands and says nothing.
    let unsaid = {
        let _acting = DecisionSlot::new(1).enter();
        let unstated = store.issue_decided(waiting_record(gw, req_fp(706), ms(4)), |_| {});
        [unstated.expect("issue").id, lease(1, 706, 0, 5_000)]
    };
    assert!(!ask_from(0, 706, 2));
    assert!(!unsaid.into_iter().any(gone));

    let busy = lease(2, 707, 0, 0);
    let held = hold_file(&store, 2);
    assert!(!ask_from(0, 707, 2));
    release_handle(held);
    assert!(!gone(busy));
}

#[test]
fn a_later_ask_that_runs_during_a_late_ones_scan_keeps_its_lease() {
    let store = Arc::new(MemoryStore::new().with_decision_slots(3));
    let pause: Arc<Mutex<Option<Gate>>> = Arc::default();
    let at_abandon = Arc::clone(&pause);
    store.tell_through(move |_, _, _, _, _| {
        if let Some(gate) = at_abandon.lock().take() {
            wait_at_gate(gate);
        }
    });
    MemoryStore::set_term(&store, 1);
    let t0 = store.clock_now();
    let [t1, t2] = [1, 2].map(|ms| t0 + Duration::from_millis(ms));
    let gw = GatewayId(19);
    let issue_at = |file: u8, at: Instant| {
        let _acting = DecisionSlot::new(file).enter();
        let issued = store.issue_decided(asked_record(gw, req_fp(1), at, at), |_| {});
        issued.expect("issue").id
    };

    // The late ask is held at the lease it ends on file 1, ahead of file 2.
    let first = issue_at(1, t0);
    let ((reached_tx, reached), (go, go_rx)) = (channel_gate(), channel_gate());
    *pause.lock() = Some((reached_tx, go_rx));
    let late = {
        let store = Arc::clone(&store);
        thread::spawn(move || {
            let _acting = DecisionSlot::new(0).enter();
            ask_received(&store, gw, req_fp(1), t1, &Arc::default())
        })
    };
    reached.recv_timeout(PATIENCE).expect("held on file 1");
    let newer = issue_at(2, t2);
    assert!(release_handle((go, late)), "the first ask is late");
    assert!(MemoryStore::get(&store, gw, first).is_none());
    assert!(MemoryStore::get(&store, gw, newer).is_some());
}

#[test]
fn a_retry_spares_a_pair_its_gateway_lists_whether_on_file_remembered_or_new() {
    let store = MemoryStore::new().with_decision_slots(2);
    MemoryStore::set_term(&store, 1);
    let now = store.clock_now();
    let gw = GatewayId(20);
    for (request, stands) in [(1, "on file"), (2, "remembered"), (3, "new")] {
        let mut page = Sides {
            record: waiting_record(gw, request, now),
            decode: Some(waiting_decode_side()),
        };
        page.record.decode = Some(DecodeMark);
        let id = {
            let _acting = DecisionSlot::new(1).enter();
            let issued =
                store.issue_decided_pair(page.record, waiting_decode_side(), UNSAID, |_| {});
            issued.expect("issue pair").id
        };
        let mut at = now;
        if stands == "remembered" {
            at += DISPATCH_TTL;
            assert_eq!(store.expire(at).len(), 1);
        } else if stands == "new" {
            assert!(store.released(gw, id, None, ReleaseReason::ClientGone));
        }
        page.record.lease.id = id;
        let sent = Listed::Sent([Some(0), Some(0)]);
        assert_eq!(store.remember(page, [true, true], at), sent, "{stands}");

        let sent = LeaseState::Dispatched { at };
        for (side, decode) in [(Side::Prefill, LeaseState::ISSUED), (Side::Decode, sent)] {
            let dispatch = Dispatch {
                side,
                ..Dispatch::default()
            };
            assert!(store.dispatched(gw, id, dispatch, at), "{stands}");
            assert!(!store.asked_again(gw, request), "{stands}");
            let sides = store.sides(gw, id).expect("the pair stands");
            assert_eq!(sides.record.state, sent, "{stands}");
            assert_eq!(sides.decode.expect("decode").state, decode, "{stands}");
        }
    }
}

#[test]
fn a_retry_walks_the_leases_that_wait_and_not_those_dispatched() {
    let store = MemoryStore::new().with_decision_slots(2);
    MemoryStore::set_term(&store, 1);
    let now = store.clock_now();
    let gw = GatewayId(18);
    let ids: Vec<LeaseId> = {
        let _acting = DecisionSlot::new(1).enter();
        let issue = |req| store.issue_decided(waiting_record(gw, req_fp(req), now), |_| {});
        let ids = (0..512).map(|req| issue(req).expect("issue").id);
        ids.collect()
    };
    let places = || store.files[1].take().due.len();
    assert_eq!(places(), 512);
    for &id in &ids[1..] {
        assert!(store.dispatched(gw, id, Dispatch::default(), now));
    }
    assert!(!file_has_waiting(&store, 1, (gw, req_fp(999))));
    assert_eq!(places(), 1, "the lease that waits keeps its place");
    assert!(file_has_waiting(&store, 1, (gw, req_fp(0))));
    assert_eq!(store.live(gw), 512);
    let past_due = now + DISPATCH_TTL;
    assert_eq!(store.expire(past_due).len(), 1, "and its deadline");
    assert_eq!(store.live(gw), 511);
}

#[test]
fn retries_beside_a_decider_leave_places_for_the_leases_that_wait_alone() {
    const ROUNDS: u64 = 64;
    const A_ROUND: u64 = 32;

    let store = MemoryStore::new().with_decision_slots(4);
    MemoryStore::set_term(&store, 1);
    let now = store.clock_now();
    let gw = GatewayId(33);
    let issuer = Mutex::new(());
    // Each round of file 1's decider leaves one lease waiting and dispatches the rest, while the
    // others ask for requests it holds nothing for, and once more when it is done.
    thread::scope(|threads| {
        let (store, issuer) = (&store, &issuer);
        let issuing = issuer.lock();
        for file in [0, 2, 3] {
            threads.spawn(move || {
                let _acting = DecisionSlot::new(file).enter();
                let miss = || ask_received(store, gw, u64::from(file), now, &Arc::default());
                for _ in 0..256 {
                    let _ = miss();
                }
                drop(issuer.lock());
                let _ = miss();
            });
        }
        let _acting = DecisionSlot::new(1).enter();
        let _issuing = issuing;
        for round in 0..ROUNDS {
            for at in 0..A_ROUND {
                let request = req_fp(round * A_ROUND + at);
                let filed = store.issue_decided(waiting_record(gw, request, now), |_| {});
                let id = filed.expect("issue").id;
                assert!(at == 0 || store.dispatched(gw, id, Dispatch::default(), now));
            }
        }
    });
    let waiting = usize::try_from(ROUNDS).expect("a count");
    let places = store.files[1].take().due.len();
    assert_eq!(places, waiting, "the next retry walks these alone");
    assert_eq!(store.live(gw), waiting * 32);
    let ended = store.expire(now + DISPATCH_TTL).len();
    assert_eq!(ended, waiting, "none lost its deadline");
}

#[test]
fn an_active_foreign_files_turn_is_never_stalled_by_a_retry() {
    let store = Arc::new(MemoryStore::new().with_decision_slots(4));
    MemoryStore::set_term(&store, 1);
    let now = store.clock_now();
    let gw = GatewayId(31);
    let counts = Arc::new([AtomicU64::new(0), AtomicU64::new(0)]);
    let _acting = DecisionSlot::new(1).enter();
    for i in 0..1_024_u64 {
        let _ = store
            .issue_decided(waiting_record(gw, req_fp(10_000 + i), now), |_| {})
            .expect("seed live lease on the active file");
    }

    // This thread is at work at file 1 and tries its turn for as long as the others ask.
    let stalls = thread::scope(|threads| {
        let _working = store.at_work();
        let askers = [0_u8, 2, 3].map(|file| {
            let (store, counts) = (&store, &counts);
            threads.spawn(move || {
                let _acting = DecisionSlot::new(file).enter();
                for r in 0..200_u64 {
                    let _ = ask_received(store, gw, req_fp(900_000 + r), now, counts);
                }
            })
        });
        let (mut rounds, mut stalls) = (0, 0);
        while rounds < 200 || !askers.iter().all(thread::ScopedJoinHandle::is_finished) {
            stalls += usize::from(store.files[1].try_take().is_none());
            rounds += 1;
            thread::yield_now();
        }
        stalls
    });
    assert_eq!(stalls, 0, "the active file's turn is never held by a retry");
    assert_eq!(
        counts[0].load(Ordering::Relaxed) + counts[1].load(Ordering::Relaxed),
        600
    );
}

/// One of two threads that go on together; a dead one fails the other's next [`Self::meet`].
struct Meeting(GateTx, std_mpsc::Receiver<()>);

impl Meeting {
    fn of_two() -> [Self; 2] {
        let ((a_tx, a_rx), (b_tx, b_rx)) = (channel_gate(), channel_gate());
        [Self(a_tx, b_rx), Self(b_tx, a_rx)]
    }

    fn meet(&self) {
        self.0.send(()).expect("the other thread runs");
        self.1
            .recv_timeout(PATIENCE)
            .expect("the other thread comes");
    }
}

#[test]
fn a_late_ask_never_ends_the_lease_a_later_ask_issues_beside_it() {
    const ROUNDS: u64 = 4_000;

    let store = MemoryStore::new().with_decision_slots(4);
    MemoryStore::set_term(&store, 1);
    let start = store.clock_now();
    let gw = GatewayId(32);
    let counts = Arc::new([AtomicU64::new(0), AtomicU64::new(0)]);
    let (store, counts) = (&store, &counts);

    // Two pairs of threads: in each round one decider files the first ask's lease, runs the last ask
    // of the request and files its lease, while the other runs the ask received between the two.
    let runs = thread::scope(|threads| {
        let pairs = [(0_u8, 1_u8), (2, 3)].map(|(late_file, later_file)| {
            let [here, there] = Meeting::of_two();
            let key = move |round: u64| req_fp(u64::from(later_file) * 100_000 + round);
            let at = move |round: u64, ms: u64| start + Duration::from_millis(8 * round + ms);
            let later = threads.spawn(move || {
                let _acting = DecisionSlot::new(later_file).enter();
                let issue = |round, received| {
                    let record = asked_record(gw, key(round), at(round, received), at(round, 6));
                    store.issue_decided(record, |_| {}).expect("issue").id
                };
                let stands = |id| MemoryStore::get(store, gw, id).is_some();
                let (mut survived, mut revoked) = (0, 0);
                for round in 0..ROUNDS {
                    let earlier = issue(round, 0);
                    here.meet();
                    let _ = ask_received(store, gw, key(round), at(round, 4), counts);
                    let own = issue(round, 4);
                    here.meet();
                    survived += u64::from(stands(earlier));
                    revoked += u64::from(!stands(own));
                    let _ = store.released(gw, own, None, ReleaseReason::ClientGone);
                }
                (survived, revoked)
            });
            let late = threads.spawn(move || {
                let _acting = DecisionSlot::new(late_file).enter();
                for round in 0..ROUNDS {
                    there.meet();
                    for _ in 0..8 {
                        let _ = ask_received(store, gw, key(round), at(round, 2), counts);
                    }
                    there.meet();
                }
            });
            (later, late)
        });
        pairs.map(|(later, late)| {
            let ran = later.join().expect("join the later asks");
            late.join().expect("join the late asks");
            ran
        })
    });
    for (survived, revoked) in runs {
        assert_eq!(survived, 0, "the first ask's lease ends in every round");
        assert_eq!(revoked, 0, "the later ask's lease stands in every round");
    }
}
