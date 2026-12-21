use super::*;
use crate::{engine::in_process::Turned, service::proto::completed::Class};

type Bed = (Arc<MemoryStore>, Arc<Objects<Members>>);

fn crossed_at_two(right: bool) -> AppliedSpec {
    full_at_two(right, serde_json::json!(25))
}

fn full_at_two(right: bool, reopen: serde_json::Value) -> AppliedSpec {
    let document = PolicySpec::preset("round_robin").expect("a preset of this build");
    let load_limit = serde_json::json!({
        "limit": 1,
        "metrics": [{ "name": "sent.requests" }],
        "reopen_at_percent": reopen,
    });
    granting(
        document,
        serde_json::json!({ "single": [load_limit] }),
        right,
    )
}

pub(super) fn granting(
    document: PolicySpec,
    load_limits: serde_json::Value,
    right: bool,
) -> AppliedSpec {
    granting_at(document, load_limits, right, 1)
}

pub(super) fn granting_at(
    mut document: PolicySpec,
    load_limits: serde_json::Value,
    right: bool,
    generation: u64,
) -> AppliedSpec {
    document.generation = generation;
    let queues = if right {
        serde_json::json!([
            {
                "priority": -1,
                "size": 8,
                "timeout_ms": 1000,
                "can_preempt": true,
            },
            { "priority": -11, "size": 8, "timeout_ms": 1000, "preemptible": "before_first_byte" },
        ])
    } else {
        serde_json::json!([{ "priority": -1, "size": 8, "timeout_ms": 1000 }])
    };
    let written = serde_json::json!({
        "load_limits": load_limits,
        "scheduler": {
            "mode": "enforce",
            "retry_after_s": { "min": 1, "max": 2 },
            "size": 8,
            "queues": queues,
        },
    });
    let admission = serde_json::from_value(written).expect("a well-formed admission");
    document.admissions.insert("batch".to_owned(), admission);
    document.bindings[0].admission = Some("batch".to_owned());
    let catalog = StageRegistry::builtin().holding_requests();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    applied.expect("the document validates for a host that holds requests")
}

fn arrival(id: u8, ticket: Option<u64>) -> proto::DecideRequest {
    let mut frame = frame_of(id, ticket);
    frame.facts.as_mut().expect("the frame's facts").priority = -5;
    frame
}

fn leased(bed: &Bed, id: u8) -> Lease {
    let filed = filed(bed, id, 1).expect("the store files the lease");
    filed.expect("a pick")
}

fn leased_naming(bed: &Bed, id: u8, number: u32, priority: i32) -> Lease {
    let (store, objects) = bed;
    let mut frame = frame_of(id, None);
    frame.named_worker = Some(number);
    frame.facts.as_mut().expect("the frame's facts").priority = priority;
    let request = Checked::new(frame).expect("a frame the record holds");
    let now = Instant::now();
    let taken = taken_at(&request, GATEWAY, (now, now), None);
    let (mut frames, own) = (FrameBuffers::default(), Part::default());
    let loads = Arc::new(LoadSnapshot::default());
    let filed = store.deciding(|world| {
        let decided = decide(store, world, objects, &taken, &mut frames, &loads, &own);
        let (decision, booked) = decided.expect("the engine decides");
        issue(store, world, objects, &taken, 1, &decision, booked)
    });
    filed.expect("the store files the lease").expect("a pick")
}

fn leased_in(bed: &Bed, id: u8, band: i32) -> Lease {
    let (store, objects) = bed;
    let mut frame = frame_of(id, None);
    frame.facts.as_mut().expect("the frame's facts").priority = band;
    let request = Checked::new(frame).expect("a frame the record holds");
    let now = Instant::now();
    let taken = taken_at(&request, GATEWAY, (now, now), None);
    let (mut frames, own) = (FrameBuffers::default(), Part::default());
    let loads = Arc::new(LoadSnapshot::default());
    let filed = store.deciding(|world| {
        let decided = decide(store, world, objects, &taken, &mut frames, &loads, &own);
        let (decision, booked) = decided.expect("the engine decides");
        issue(store, world, objects, &taken, 1, &decision, booked)
    });
    filed.expect("the store files the lease").expect("a pick")
}

fn send(bed: &Bed, hand: &Hand, lease: &Lease) {
    let frame = a_dispatched(lease.id.0);
    lifecycle::dispatched(&bed.0, hand, &frame, Instant::now()).expect("the frame reads");
}

/// Send in order so the controller hears request 2 last.
fn two_sent(bed: &Bed, hand: &Hand) -> [Lease; 2] {
    [1, 2].map(|id| {
        let lease = leased(bed, id);
        send(bed, hand, &lease);
        lease
    })
}

fn ended_with_no_byte(lease: &Lease) -> proto::Completed {
    proto::Completed {
        status: 499,
        class: Class::Cancelled.into(),
        ttft_micros: 0,
        tokens_in: 0,
        tokens_out: 0,
        ..a_completed(lease.id.0, lease.booked)
    }
}

pub(super) fn session_of(store: &MemoryStore, gateway: GatewayId) -> Arc<Turned> {
    store.with_snapshot(|world| world.front().turned_of(gateway))
}

pub(super) fn turned(store: &MemoryStore, gateway: GatewayId) -> Vec<u64> {
    session_of(store, gateway).take()
}

pub(super) fn pass(store: &MemoryStore) {
    store.with_snapshot(|world| world.applied().sweep(Instant::now()));
}

/// `by == None` groups arrivals outside the contract's four priorities. No match returns `None`.
pub(super) fn counted_out(store: &MemoryStore) -> Option<u64> {
    store.with_snapshot(|world| {
        let admitted = world.spec().engine().admitted();
        let mut count = None;
        admitted.expect("an admission is on").put_outs(|row| {
            if row.admission == "batch" && row.band == Some(-100) && row.by.is_none() {
                count = Some(row.count);
            }
        });
        count
    })
}

/// In log order, frames sent, requests put out and attempts lost.
pub(super) fn tries(store: &MemoryStore) -> [u64; 3] {
    store.with_snapshot(|world| world.front().tries())
}

fn untold(store: &MemoryStore) -> u64 {
    store.with_snapshot(|world| world.front().untold())
}

#[test]
fn the_room_of_a_lease_put_out_goes_to_the_arrivals_ticket_over_a_crossed_load_limit() {
    let bed = bed_of(crossed_at_two(true));
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let session = session_of(store, GATEWAY);
    let sent = two_sent(&bed, &hand);
    assert_eq!(counted_out(store), None, "nobody was put out yet");

    let ticket = ticket_of(&answered(&bed, arrival(3, None), OTHER, false));
    assert_eq!(
        session.take_named(),
        [sent[1].id.0],
        "the lease whose send was heard last"
    );
    assert_eq!(counted_out(store), None, "named, and not put out yet");
    assert_eq!(tries(store), [0, 0, 0], "its lease has not ended");
    assert_eq!(untold(store), 0, "its gateway's list took the name");
    pass(store);
    assert!(turned(store, OTHER).is_empty(), "the load limit is full");

    completed(store, &hand, &ended_with_no_byte(&sent[1])).expect("the frame reads");
    assert_eq!(counted_out(store), Some(1), "counted at the lease's end");
    assert_eq!(tries(store), [0, 1, 0], "the try put a request out");
    assert_eq!(
        turned(store, OTHER),
        [ticket],
        "the room goes to the ticket in the call that hears the end"
    );
    let placed = answered(&bed, arrival(3, Some(ticket)), OTHER, false);
    assert!(placed.pick().is_some(), "its turn came: {placed:?}");
    assert!(session.take_named().is_empty(), "one arrival names one");
}

#[test]
fn a_named_lease_that_ends_behind_its_first_byte_leaves_no_room_owed() {
    let bed = bed_of(crossed_at_two(true));
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let session = session_of(store, GATEWAY);
    let sent = two_sent(&bed, &hand);
    let ticket = ticket_of(&answered(&bed, arrival(3, None), OTHER, false));
    assert_eq!(session.take_named(), [sent[1].id.0]);
    let turns = session_of(store, OTHER);

    let ended = a_completed(sent[1].id.0, sent[1].booked);
    completed(store, &hand, &ended).expect("the frame reads");
    assert_eq!(tries(store), [0, 0, 1], "the try was lost to a first byte");
    assert_eq!(counted_out(store), None, "its first byte went");
    assert_eq!(turns.take(), [ticket], "one worker has room again");
    pass(store);
    assert!(turns.take().is_empty());
}

#[test]
fn a_lease_that_nobody_named_leaves_the_list_at_its_end() {
    let bed = bed_of(full_at_two(true, serde_json::json!(90)));
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let session = session_of(store, GATEWAY);
    // Send the first pick last. Round robin must revisit its worker on the third pick.
    let ends = leased(&bed, 1);
    let stays = leased(&bed, 2);
    send(&bed, &hand, &stays);
    send(&bed, &hand, &ends);
    let ended = ended_with_no_byte(&ends);
    completed(store, &hand, &ended).expect("the frame reads");
    assert_eq!(tries(store), [0, 0, 0], "nobody named it");
    assert_eq!(counted_out(store), None);

    pass(store);
    let unsent = leased(&bed, 4);
    assert_eq!(unsent.booked, ends.booked, "the worker that reopened");
    let _ticket = ticket_of(&answered(&bed, arrival(3, None), OTHER, false));
    assert_eq!(
        session.take_named(),
        [stays.id.0],
        "the lease that ended stands on no list"
    );
}

#[test]
fn an_arrival_names_no_lease_whose_send_was_not_heard() {
    let bed = bed_of(crossed_at_two(true));
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let session = session_of(store, GATEWAY);
    let first = leased(&bed, 1);
    send(&bed, &hand, &first);
    let _unsent = leased(&bed, 2);

    let _ticket = ticket_of(&answered(&bed, arrival(3, None), OTHER, false));
    assert_eq!(session.take_named(), [first.id.0], "the one that was sent");
}

#[test]
fn an_arrival_names_no_lease_whose_dispatch_named_no_target_under_any_side() {
    let sides = [
        proto::Side::Single,
        proto::Side::Prefill,
        proto::Side::Decode,
        proto::Side::Encode,
    ];
    for side in sides {
        let bed = bed_of(crossed_at_two(true));
        let store = &bed.0;
        let hand = open(store, GATEWAY);
        let session = session_of(store, GATEWAY);
        let untaken = leased(&bed, 1);
        let frame = proto::Dispatched {
            target_index: 5,
            side: side.into(),
            ..a_dispatched(untaken.id.0)
        };
        lifecycle::dispatched(store, &hand, &frame, Instant::now()).expect("the frame reads");
        let fillers = [2, 3].map(|id| {
            let lease = leased_in(&bed, id, -50);
            send(&bed, &hand, &lease);
            lease
        });

        let _ticket = ticket_of(&answered(&bed, arrival(4, None), OTHER, false));
        assert_eq!(
            session.take_named(),
            [fillers[1].id.0],
            "{side:?}: the send heard last that the counts hold"
        );
    }
}

#[test]
fn a_request_whose_frame_names_its_worker_is_listed_as_any_other() {
    let bed = bed_of(crossed_at_two(true));
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let session = session_of(store, GATEWAY);
    let first = leased(&bed, 1);
    send(&bed, &hand, &first);
    let naming = leased_naming(&bed, 2, 0, -100);
    send(&bed, &hand, &naming);

    let _ticket = ticket_of(&answered(&bed, arrival(3, None), OTHER, false));
    assert_eq!(session.take_named(), [naming.id.0], "the send heard last");
}

#[test]
fn a_named_lease_released_as_abandoned_was_put_out() {
    let bed = bed_of(crossed_at_two(true));
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let session = session_of(store, GATEWAY);
    let sent = two_sent(&bed, &hand);
    let ticket = ticket_of(&answered(&bed, arrival(3, None), OTHER, false));
    assert_eq!(session.take_named(), [sent[1].id.0]);

    let abandoned = proto::Released {
        reason: Reason::Abandoned.into(),
        ..a_released(sent[1].id.0)
    };
    lifecycle::released(store, &hand, &abandoned).expect("the frame reads");
    assert_eq!(counted_out(store), Some(1));
    assert_eq!(tries(store), [0, 1, 0]);
    assert_eq!(
        turned(store, OTHER),
        [ticket],
        "the room goes on in the call that hears the release"
    );
}

#[test]
fn a_gateway_whose_session_took_no_list_is_told_no_lease() {
    let bed = bed_of(crossed_at_two(true));
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let _sent = two_sent(&bed, &hand);
    assert_eq!(untold(store), 0, "nobody is named yet");
    let _ticket = ticket_of(&answered(&bed, arrival(3, None), OTHER, false));
    assert_eq!(untold(store), 1, "the name that no list took");
    assert!(session_of(store, GATEWAY).take_named().is_empty());
}

#[test]
fn under_a_document_that_states_no_right_nobody_is_named() {
    let bed = bed_of(crossed_at_two(false));
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let session = session_of(store, GATEWAY);
    let sent = two_sent(&bed, &hand);
    let ticket = ticket_of(&answered(&bed, arrival(3, None), OTHER, false));
    assert!(session.take_named().is_empty(), "no entry states the right");
    let turns = session_of(store, OTHER);

    completed(store, &hand, &ended_with_no_byte(&sent[1])).expect("the frame reads");
    assert_eq!(tries(store), [0, 0, 0]);
    assert_eq!(counted_out(store), None);
    assert_eq!(turns.take(), [ticket], "one worker has room again");
    pass(store);
    assert!(turns.take().is_empty());
}

#[test]
fn a_named_preemption_does_not_land_in_a_detached_list_after_lead_taken() {
    use std::{
        future::Future,
        pin::pin,
        sync::{
            atomic::{AtomicBool, Ordering},
            mpsc,
        },
        task::{Context, Wake, Waker},
        thread,
        time::Duration,
    };

    // 1. Naming runs under Tickets::file so lead_taken/leave_all cannot clear the gateway list
    //    between the lookup and Turned::name().
    let bed = bed_of(crossed_at_two(true));
    let hand = open(&bed.0, GATEWAY);
    let session = session_of(&bed.0, GATEWAY);
    let sent = two_sent(&bed, &hand);

    let named_guard = session.lock_named();
    let bed_seek = (Arc::clone(&bed.0), Arc::clone(&bed.1));
    let seeker = thread::spawn(move || {
        let _ = answered(&bed_seek, arrival(3, None), OTHER, false);
    });

    let evict_until = Instant::now() + Duration::from_secs(2);
    let mut evicted = false;
    while Instant::now() < evict_until {
        if bed.0.with_snapshot(|world| {
            let admitted = world.spec().engine().admitted().expect("admission is on");
            sent.iter()
                .any(|lease| admitted.out_was_put_out(lease.id.0))
        }) {
            evicted = true;
            break;
        }
        thread::yield_now();
    }
    assert!(
        evicted,
        "seeker must evict a listed request before name_out"
    );

    let lock_until = Instant::now() + Duration::from_secs(1);
    while Instant::now() < lock_until {
        let locked = bed
            .0
            .with_snapshot(|world| world.front().tickets_file_is_locked());
        if locked {
            break;
        }
        thread::yield_now();
    }

    let (lead_tx, lead_rx) = mpsc::channel();
    let store_lead = Arc::clone(&bed.0);
    let leader = thread::spawn(move || {
        store_lead.with_snapshot(|world| world.front().lead_taken(3 << LeaseId::MINTED_UNDER));
        let _ = lead_tx.send(());
    });
    let lead_finished_under_named = lead_rx.recv_timeout(Duration::from_millis(50)).is_ok();
    drop(named_guard);
    seeker.join().expect("seeker exits cleanly");
    leader.join().expect("leader exits cleanly");

    assert!(
        session.take_named().is_empty(),
        "lead_taken must not leave a stale named lease in the detached Turned"
    );
    assert!(
        !lead_finished_under_named,
        "lead_taken must wait for name_out to finish under Tickets::file"
    );

    // 2. A Turned::told() waker notified by name_out observes both Tickets::file and Turned::named
    //    unlocked.
    struct CheckUnlockedOnNamed {
        store: Arc<MemoryStore>,
        session: Arc<Turned>,
        woke: AtomicBool,
        file_unlocked: AtomicBool,
        taken: Mutex<Vec<u64>>,
    }

    impl Wake for CheckUnlockedOnNamed {
        fn wake(self: Arc<Self>) {
            self.wake_by_ref();
        }

        fn wake_by_ref(self: &Arc<Self>) {
            self.woke.store(true, Ordering::SeqCst);
            let unlocked = !self
                .store
                .with_snapshot(|world| world.front().tickets_file_is_locked());
            self.file_unlocked.store(unlocked, Ordering::SeqCst);
            *self.taken.lock() = self.session.take_named();
        }
    }

    let (done_tx, done_rx) = mpsc::channel();
    let runner = thread::spawn(move || {
        let bed = bed_of(crossed_at_two(true));
        let hand = open(&bed.0, GATEWAY);
        let session = session_of(&bed.0, GATEWAY);
        let sent = two_sent(&bed, &hand);
        let check = Arc::new(CheckUnlockedOnNamed {
            store: Arc::clone(&bed.0),
            session: Arc::clone(&session),
            woke: AtomicBool::new(false),
            file_unlocked: AtomicBool::new(false),
            taken: Mutex::new(Vec::new()),
        });
        let waker = Waker::from(Arc::clone(&check));
        let mut cx = Context::from_waker(&waker);
        let mut told = pin!(session.told());
        assert!(told.as_mut().poll(&mut cx).is_pending());

        let _ = answered(&bed, arrival(3, None), OTHER, false);
        assert!(check.woke.load(Ordering::SeqCst), "told waker ran");
        assert!(
            check.file_unlocked.load(Ordering::SeqCst),
            "Tickets::file must be unlocked when name_out notifies Turned::told()"
        );
        assert_eq!(
            *check.taken.lock(),
            [sent[1].id.0],
            "Turned::named must be unlocked when name_out notifies Turned::told()"
        );
        let _ = done_tx.send(());
    });
    done_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("name_out notification must not deadlock on Tickets::file or Turned::named");
    runner.join().expect("runner exits cleanly");
}

fn kept_outs(store: &MemoryStore) -> usize {
    use crate::engine::framework::admission::booked::tests::outs;

    store.with_snapshot(|world| {
        let engine = world.spec().engine();
        outs(engine.admitted().expect("an admission is on"))
    })
}

#[test]
fn a_late_single_dispatch_to_an_alternate_worker_lists_against_that_worker() {
    for primary_overloaded in [true, false] {
        let bed = bed_of(crossed_at_two(true));
        let store = &bed.0;
        let hand = open(store, GATEWAY);
        let session = session_of(store, GATEWAY);

        let mut revived_frame = frame_of(1, None);
        revived_frame.facts.as_mut().expect("facts").priority = -11;
        let revived_request = Checked::new(revived_frame).expect("a frame");
        let now = Instant::now();
        let taken = taken_at(&revived_request, GATEWAY, (now, now), None);
        let (mut frames, own) = (FrameBuffers::default(), Part::default());
        let loads = Arc::new(LoadSnapshot::default());
        let filed = store.deciding(|world| {
            let decided = decide(store, world, &bed.1, &taken, &mut frames, &loads, &own);
            let (decision, booked) = decided.expect("the engine decides");
            issue(store, world, &bed.1, &taken, 1, &decision, booked)
        });
        let revived = filed.expect("filed").expect("pick");

        let sides = store.sides(GATEWAY, revived.id).expect("single on file");
        let primary = sides.record.target_at(0).expect("primary target").0;
        let alternate = sides.record.target_at(1).expect("alternate target").0;
        assert_ne!(primary, alternate, "pick names a distinct alternate worker");

        let after_ttl = sides.record.dispatch_deadline + Duration::from_secs(1);
        assert_eq!(store.expire(after_ttl).len(), 1, "single lease expires");

        let targets = if primary_overloaded {
            [primary, primary]
        } else {
            [primary, alternate]
        };
        let high_a = leased_naming(&bed, 2, targets[0].0 as u32, -1);
        let high_b = leased_naming(&bed, 3, targets[1].0 as u32, -1);
        for high in [&high_a, &high_b] {
            let mut frame = a_dispatched(high.id.0);
            frame.target_index = 0;
            lifecycle::dispatched(store, &hand, &frame, after_ttl)
                .expect("high-priority dispatch reads");
        }
        pass(store);

        let mut late = a_dispatched(revived.id.0);
        late.target_index = 1;
        lifecycle::dispatched(store, &hand, &late, after_ttl + Duration::from_secs(1))
            .expect("late alternate dispatch reads");
        pass(store);

        assert_eq!(
            kept_outs(store),
            1,
            "revived lease should be listed after late dispatch"
        );

        let mut arr = arrival(4, None);
        arr.facts.as_mut().expect("facts").priority = -1;
        let ticket = ticket_of(&answered(&bed, arr, OTHER, false));
        let named = session.take_named();
        println!("PRIMARY OVERLOADED? {primary_overloaded} NAMED: {named:?}");
        if primary_overloaded {
            assert_eq!(
                session.take_named(),
                [revived.id.0],
                "revived single on alternate worker is evicted to reopen capacity"
            );
            let cancelled = proto::Completed {
                status: 499,
                class: Class::Cancelled.into(),
                ttft_micros: 0,
                tokens_in: 0,
                tokens_out: 0,
                ..a_completed(revived.id.0, alternate)
            };
            completed(store, &hand, &cancelled).expect("cancellation reads");
            assert_eq!(counted_out(store), Some(1), "eviction counted");
            assert_eq!(
                turned(store, OTHER),
                [ticket],
                "evicting the revived single on alternate hands the turn to the arrival"
            );
        } else {
            assert!(
                session.take_named().is_empty(),
                "revived single on overloaded alternate cannot reopen capacity"
            );
        }
    }
}
