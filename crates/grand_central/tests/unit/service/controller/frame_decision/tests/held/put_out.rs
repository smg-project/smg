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
    document: PolicySpec,
    load_limits: serde_json::Value,
    right: bool,
    generation: u64,
) -> AppliedSpec {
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
    queued_at(document, load_limits, queues, generation)
}

fn queued_at(
    mut document: PolicySpec,
    load_limits: serde_json::Value,
    queues: serde_json::Value,
    generation: u64,
) -> AppliedSpec {
    document.generation = generation;
    let written = serde_json::json!({
        "load_limits": load_limits,
        "scheduler": {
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

fn leased_frame((store, objects): &Bed, frame: proto::DecideRequest) -> Lease {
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

fn leased_naming(bed: &Bed, id: u8, number: u32) -> Lease {
    let mut frame = frame_of(id, None);
    frame.named_worker = Some(number);
    leased_frame(bed, frame)
}

fn leased_in(bed: &Bed, id: u8, band: i32) -> Lease {
    let mut frame = frame_of(id, None);
    frame.facts.as_mut().expect("the frame's facts").priority = band;
    leased_frame(bed, frame)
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

/// The controller's page, by `result`: sent, put out, lost and untold.
fn tries_shown(store: &MemoryStore) -> Vec<String> {
    let mut page = String::new();
    store.deciding(|world| world.applied().render_series(&mut page));
    let rows = page.lines();
    let rows = rows.filter_map(|row| row.strip_prefix("smg_policy_admission_preempt_tries_total"));
    rows.map(str::to_owned).collect()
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
    assert_eq!(tries_shown(store)[1], r#"{result="put-out"} 1"#);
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
    let lost = [
        r#"{result="sent"} 0"#,
        r#"{result="put-out"} 0"#,
        r#"{result="lost"} 1"#,
        r#"{result="untold"} 0"#,
    ];
    assert_eq!(tries_shown(store), lost);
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
    let naming = leased_naming(&bed, 2, 0);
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
    assert_eq!(tries_shown(store)[3], r#"{result="untold"} 1"#);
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

    let evict_until = Instant::now() + Duration::from_secs(60);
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

    let lock_until = Instant::now() + Duration::from_secs(60);
    let locked = || {
        bed.0
            .with_snapshot(|world| world.front().tickets_file_is_locked())
    };
    while !locked() && Instant::now() < lock_until {
        thread::yield_now();
    }
    assert!(locked(), "seeker must hold Tickets::file at name_out");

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
        .recv_timeout(Duration::from_secs(60))
        .expect("name_out notification must not deadlock on Tickets::file or Turned::named");
    runner.join().expect("runner thread exits cleanly");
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
    for block_primary in [true, false] {
        let bed = bed_of(crossed_at_two(true));
        let (store, objects) = &bed;
        let hand = open(store, GATEWAY);
        let session = session_of(store, GATEWAY);

        let revived = leased(&bed, 1);
        let sides = store.sides(GATEWAY, revived.id).expect("single on file");
        let primary = sides.record.target_at(0).expect("primary target").0;
        let alternate = sides.record.target_at(1).expect("alternate target").0;
        assert_ne!(primary, alternate, "pick names a distinct alternate worker");

        let after_ttl = sides.record.dispatch_deadline + Duration::from_secs(1);
        assert_eq!(store.expire(after_ttl).len(), 1, "single lease expires");

        let late = proto::Dispatched {
            target_index: 1,
            ..a_dispatched(revived.id.0)
        };
        lifecycle::dispatched(store, &hand, &late, after_ttl + Duration::from_secs(1))
            .expect("late alternate dispatch reads");
        pass(store);

        assert_eq!(
            kept_outs(store),
            1,
            "revived lease should be listed after late dispatch"
        );

        if block_primary {
            stand(objects, store, alternate, WorkerStatus::NotReady);
            pass(store);
            let blocker = leased_in(&bed, 2, -5);
            assert_eq!(blocker.booked, primary, "blocker fills primary worker");
            send(&bed, &hand, &blocker);
            pass(store);

            let _ticket = ticket_of(&answered(&bed, arrival(3, None), OTHER, false));
            assert!(
                session.take_named().is_empty(),
                "arrival blocked on primary must not evict revived lease dispatched to alternate"
            );
        } else {
            stand(objects, store, primary, WorkerStatus::NotReady);
            pass(store);

            let ticket = ticket_of(&answered(&bed, arrival(3, None), OTHER, false));
            assert_eq!(
                session.take_named(),
                [revived.id.0],
                "revived single on alternate worker is evicted to reopen capacity"
            );
            let cancelled = proto::Completed {
                served: alternate.0,
                ..ended_with_no_byte(&revived)
            };
            completed(store, &hand, &cancelled).expect("cancellation reads");
            assert_eq!(counted_out(store), Some(1), "eviction counted");
            assert_eq!(tries(store), [0, 1, 0], "put out once");
            assert_eq!(
                turned(store, OTHER),
                [ticket],
                "evicting the revived single on alternate hands the turn to the arrival"
            );
        }
    }
}

pub(super) fn ranked_facts(
    name: &str,
    role: Role,
    model: &str,
    dp_size: u16,
    dp_rank: u16,
) -> WorkerFacts {
    let engine = format!("http://{name}:8000");
    let key = if dp_rank == 0 {
        engine.clone()
    } else {
        format!("{engine}@{dp_rank}")
    };
    WorkerFacts {
        key,
        engine,
        incarnation: 1,
        role,
        wire_modes: WireModes::HTTP,
        models: vec![model.to_owned()],
        dp_size,
        dp_rank,
        max_running: Some(4),
        ..WorkerFacts::default()
    }
}

fn ranked_bed(document: AppliedSpec) -> Bed {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store.apply(document).expect("above the unbound start");
    written_ready(
        &store,
        &objects,
        ranked_facts("h0", Role::Single, BOOKED, 2, 1),
    );
    written_ready(
        &store,
        &objects,
        ranked_facts("h1", Role::Single, BOOKED, 3, 2),
    );
    MemoryStore::set_term(&store, 1);
    (store, objects)
}

fn leased_with_tokens(bed: &Bed, id: u8, band: i32, tokens: u32) -> Lease {
    let mut frame = frame_of(id, None);
    let facts = frame.facts.as_mut().expect("the frame's facts");
    (facts.priority, facts.prompt_tokens) = (band, tokens);
    leased_frame(bed, frame)
}

fn send_at(bed: &Bed, hand: &Hand, lease: &Lease, target_index: u32) {
    let frame = proto::Dispatched {
        target_index,
        ..a_dispatched(lease.id.0)
    };
    lifecycle::dispatched(&bed.0, hand, &frame, Instant::now()).expect("the frame reads");
}

#[test]
fn a_single_fallback_dispatch_lists_against_its_dispatched_worker() {
    for (block_original, release_end) in [(true, false), (false, false), (false, true)] {
        let bed = ranked_bed(crossed_at_two(true));
        let (store, objects) = &bed;
        let hand = open(store, GATEWAY);
        let session = session_of(store, GATEWAY);

        let moved = leased(&bed, 1);
        let sides = store.sides(GATEWAY, moved.id).expect("lease on file");
        let (w0, r0) = sides.record.target_at(0).expect("first target");
        let (w1, r1) = sides.record.target_at(1).expect("fallback target");
        assert_ne!(w0, w1, "two distinct workers");
        assert_ne!(r1, 0, "fallback target carries a nonzero DP rank");
        assert_ne!(r0, r1, "distinct DP ranks");

        send_at(&bed, &hand, &moved, 1);
        pass(store);

        let label = format!("block_original={block_original}, release_end={release_end}");
        if block_original {
            stand(objects, store, w1, WorkerStatus::NotReady);
            pass(store);
            let blocker = leased_in(&bed, 2, -5);
            assert_eq!(blocker.booked, w0, "{label}: blocker fills original worker");
            send(&bed, &hand, &blocker);
            pass(store);

            let _ticket = ticket_of(&answered(&bed, arrival(3, None), OTHER, false));
            assert!(
                session.take_named().is_empty(),
                "{label}: arrival blocked on original w0 must not evict lease dispatched to w1"
            );
        } else {
            stand(objects, store, w0, WorkerStatus::NotReady);
            pass(store);

            let ticket = ticket_of(&answered(&bed, arrival(3, None), OTHER, false));
            assert_eq!(
                session.take_named(),
                [moved.id.0],
                "{label}: arrival blocked on fallback w1 must evict the dispatched lease"
            );
            if release_end {
                let abandoned = proto::Released {
                    reason: Reason::Abandoned.into(),
                    ..a_released(moved.id.0)
                };
                lifecycle::released(store, &hand, &abandoned).expect("the frame reads");
            } else {
                let ended = proto::Completed {
                    served: w1.0,
                    ..ended_with_no_byte(&moved)
                };
                completed(store, &hand, &ended).expect("the frame reads");
            }
            assert_eq!(counted_out(store), Some(1), "{label}: counted once");
            assert_eq!(tries(store), [0, 1, 0], "{label}: put out once");
            assert_eq!(
                turned(store, OTHER),
                [ticket],
                "{label}: ending the fallback lease frees (w1, dp_rank={r1}) for the waiting ticket"
            );
            let placed = answered(&bed, arrival(3, Some(ticket)), OTHER, false);
            let first = placed
                .pick()
                .and_then(|pick| pick.targets.first())
                .expect("woken ticket places");
            assert_eq!((first.id, first.dp_rank), (w1, r1), "{label}: placed on w1");
        }
    }
}

#[test]
fn a_single_fallback_dispatch_uses_fallback_token_credit_for_preemption() {
    for (moved_tokens, filler_tokens, expect_evict) in [(60, 60, true), (20, 100, false)] {
        let document = PolicySpec::preset("round_robin").expect("a preset of this build");
        let load_limit = serde_json::json!({
            "limit": 100,
            "metrics": [{ "name": "sent.tokens" }],
            "reopen_at_percent": 50,
        });
        let bed = ranked_bed(granting(
            document,
            serde_json::json!({ "single": [load_limit] }),
            true,
        ));
        let (store, objects) = &bed;
        let hand = open(store, GATEWAY);
        let session = session_of(store, GATEWAY);

        let moved = leased_with_tokens(&bed, 1, -100, moved_tokens);
        let sides = store.sides(GATEWAY, moved.id).expect("lease on file");
        let (w0, _) = sides.record.target_at(0).expect("first target");
        let (w1, _) = sides.record.target_at(1).expect("fallback target");
        assert_ne!(w0, w1);

        send_at(&bed, &hand, &moved, 1);
        stand(objects, store, w0, WorkerStatus::NotReady);
        pass(store);

        let filler = leased_with_tokens(&bed, 2, -5, filler_tokens);
        assert_eq!(filler.booked, w1, "filler joins fallback worker w1");
        send(&bed, &hand, &filler);
        pass(store);

        let mut arriving = arrival(3, None);
        arriving.facts.as_mut().expect("facts").prompt_tokens = 10;
        let ticket = ticket_of(&answered(&bed, arriving, OTHER, false));
        let named = session.take_named();
        if expect_evict {
            assert_eq!(
                named,
                [moved.id.0],
                "{moved_tokens}-token fallback lease on w1 drops w1 to 60 < 100"
            );
            let ended = proto::Completed {
                served: w1.0,
                ..ended_with_no_byte(&moved)
            };
            completed(store, &hand, &ended).expect("the frame reads");
            assert_eq!(counted_out(store), Some(1));
            assert_eq!(
                turned(store, OTHER),
                [ticket],
                "ending the evicted fallback lease frees its token credit and wakes the ticket"
            );
        } else {
            assert!(
                named.is_empty(),
                "{moved_tokens}-token fallback lease on w1 leaves 100 >= 100 and must not evict"
            );
        }
    }
}

#[test]
fn an_out_of_range_single_dispatch_ends_cleanly_without_perturbing_credit() {
    for release_end in [false, true] {
        let bed = ranked_bed(crossed_at_two(true));
        let (store, objects) = &bed;
        let hand = open(store, GATEWAY);
        let session = session_of(store, GATEWAY);

        let untaken = leased(&bed, 1);
        let sides = store.sides(GATEWAY, untaken.id).expect("lease on file");
        let (w0, _) = sides.record.target_at(0).expect("first target");
        let (w1, _) = sides.record.target_at(1).expect("second target");
        send_at(&bed, &hand, &untaken, 5);
        pass(store);

        stand(objects, store, w1, WorkerStatus::NotReady);
        pass(store);
        let blocker = leased_in(&bed, 2, -5);
        assert_eq!(blocker.booked, w0, "untaken dispatch left w0 free");
        send(&bed, &hand, &blocker);
        pass(store);

        let _ticket = ticket_of(&answered(&bed, arrival(3, None), OTHER, false));
        assert!(
            session.take_named().is_empty(),
            "release_end={release_end}: out-of-range dispatch holds no credit and is not evicted"
        );
        if release_end {
            let abandoned = proto::Released {
                reason: Reason::Abandoned.into(),
                ..a_released(untaken.id.0)
            };
            lifecycle::released(store, &hand, &abandoned).expect("the frame reads");
        } else {
            completed(store, &hand, &ended_with_no_byte(&untaken)).expect("the frame reads");
        }
        assert_eq!(counted_out(store), None);
        assert_eq!(tries(store), [0, 0, 0]);
        assert!(
            turned(store, OTHER).is_empty(),
            "release_end={release_end}: ending an out-of-range dispatch must not free w0's real credit"
        );
    }
}

#[test]
fn a_remembered_offer_pins_its_room_across_republication_and_sweep_so_late_dispatch_remains_preemptible(
) {
    use crate::tracking::lease::REMEMBERED_FOR;

    let bed = bed_of(crossed_at_two(true));
    let (store, objects) = &bed;
    let hand = open(store, GATEWAY);
    let session = session_of(store, GATEWAY);
    let retained = || {
        store.with_snapshot(|world| {
            world
                .spec()
                .engine()
                .admitted()
                .expect("an admission is on")
                .retained_rooms()
        })
    };
    let room_number = || {
        store.with_snapshot(|world| {
            world
                .spec()
                .engine()
                .admitted()
                .expect("an admission is on")
                .published_room(0, BOOKED)
                .map(|room| room.number())
        })
    };

    let revived = leased(&bed, 1);
    let original_room = room_number().expect("room created on lease");
    let sides = store.sides(GATEWAY, revived.id).expect("single on file");
    let primary = sides.record.target_at(0).expect("primary target").0;
    let alternate = sides.record.target_at(1).expect("alternate target").0;
    assert_ne!(primary, alternate, "pick names a distinct alternate worker");

    let after_ttl = sides.record.dispatch_deadline + Duration::from_secs(1);
    assert_eq!(store.expire(after_ttl).len(), 1, "single lease expires");

    stand(objects, store, alternate, WorkerStatus::NotReady);
    objects.publish_again();
    pass(store);
    assert_eq!(
        retained(),
        (1, 1, 1),
        "remembered offer must pin its room across membership republication and sweep"
    );
    assert_eq!(
        room_number(),
        Some(original_room),
        "original room must remain published while remembered offer exists"
    );

    let probe = leased(&bed, 2);
    assert_eq!(probe.booked, primary, "probe restaffs primary worker");
    send(&bed, &hand, &probe);
    completed(store, &hand, &a_completed(probe.id.0, probe.booked)).expect("probe completes");
    pass(store);
    assert_eq!(
        room_number(),
        Some(original_room),
        "restaffing must reuse the pinned room"
    );

    let late = a_dispatched(revived.id.0);
    lifecycle::dispatched(store, &hand, &late, after_ttl + Duration::from_secs(1))
        .expect("late dispatch reads");
    pass(store);
    assert_eq!(
        kept_outs(store),
        1,
        "revived lease must be listed after republication, sweep, and restaffing"
    );

    let ticket = ticket_of(&answered(&bed, arrival(3, None), OTHER, false));
    assert_eq!(
        session.take_named(),
        [revived.id.0],
        "revived lease must remain preemptible after republication, sweep, and restaffing"
    );
    completed(store, &hand, &ended_with_no_byte(&revived)).expect("cancellation reads");
    assert_eq!(counted_out(store), Some(1), "eviction counted");
    assert_eq!(tries(store), [0, 1, 0], "put out once");
    assert_eq!(
        turned(store, OTHER),
        [ticket],
        "evicting the revived lease hands the turn to the arrival"
    );

    let after_turn = Instant::now() + Duration::from_secs(10);
    store.with_snapshot(|world| world.applied().sweep(after_turn));

    let aged = leased(&bed, 4);
    let aged_sides = store.sides(GATEWAY, aged.id).expect("aged lease on file");
    let t_aged = aged_sides.record.dispatch_deadline + Duration::from_secs(1);
    assert_eq!(store.expire(t_aged).len(), 1, "second lease expires");
    objects.publish_again();
    pass(store);
    assert_eq!(
        retained(),
        (1, 1, 1),
        "second remembered offer keeps room pinned until forgotten"
    );

    assert!(store.expire(t_aged + REMEMBERED_FOR).is_empty());
    pass(store);
    assert_eq!(
        retained(),
        (0, 0, 0),
        "forgetting the remembered offer unpins the room for retirement"
    );
}

#[test]
fn a_burst_of_arrivals_names_the_next_victim_as_each_promoted_head_takes_a_handed_room() {
    burst_names_each_victim(crossed_at_two(true));
}

#[test]
fn a_burst_names_the_next_victim_for_a_promoted_head_past_its_starvation_threshold() {
    let queues = serde_json::json!([
        {
            "priority": -1, "size": 8, "timeout_ms": 1000, "can_preempt": true,
            "starvation_threshold_ms": 1,
        },
        { "priority": -11, "size": 8, "timeout_ms": 1000, "preemptible": "before_first_byte" },
    ]);
    let limit = serde_json::json!({ "limit": 1, "metrics": [{ "name": "sent.requests" }] });
    let document = PolicySpec::preset("round_robin").expect("a preset of this build");
    let limits = serde_json::json!({ "single": [limit] });
    burst_names_each_victim(queued_at(document, limits, queues, 1));
}

fn burst_names_each_victim(document: AppliedSpec) {
    let bed = bed_of(document);
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let session = session_of(store, GATEWAY);
    let sent = two_sent(&bed, &hand);

    let first = ticket_of(&answered(&bed, arrival(3, None), OTHER, false));
    let second = ticket_of(&answered(&bed, arrival(4, None), OTHER, false));
    assert_eq!(
        session.take_named(),
        [sent[1].id.0],
        "only the first arrival names a lease while the second waits behind it"
    );
    std::thread::sleep(Duration::from_millis(5));

    completed(store, &hand, &ended_with_no_byte(&sent[1])).expect("the frame reads");
    assert_eq!(
        turned(store, OTHER),
        [first],
        "first arrival gets its turn when the first victim ends"
    );
    assert_eq!(
        session.take_named(),
        [sent[0].id.0],
        "promoted second arrival names the remaining preemptible lease"
    );

    let placed_first = answered(&bed, arrival(3, Some(first)), OTHER, false);
    assert!(placed_first.pick().is_some(), "first turn taken up");

    completed(store, &hand, &ended_with_no_byte(&sent[0])).expect("the frame reads");
    assert_eq!(counted_out(store), Some(2));
    assert_eq!(tries(store), [0, 2, 0]);
    assert_eq!(
        turned(store, OTHER),
        [second],
        "second arrival gets its turn when the second victim ends"
    );
    let placed_second = answered(&bed, arrival(4, Some(second)), OTHER, false);
    assert!(placed_second.pick().is_some(), "second turn taken up");
    assert!(session.take_named().is_empty());
}

#[test]
fn controller_single_victim_preemption_reopens_below_ceiling_at_default_reopen() {
    let queues = serde_json::json!([
        { "priority": 100, "size": 8, "timeout_ms": 30_000, "can_preempt": true },
        { "priority": -100, "size": 8, "timeout_ms": 30_000, "preemptible": "before_first_byte" },
    ]);
    let limits = serde_json::json!({
        "single": [{ "limit": 60, "metrics": [{ "name": "sent.requests" }] }],
    });
    let document = PolicySpec::preset("round_robin").expect("a preset of this build");
    let bed = ranked_bed(queued_at(document, limits, queues, 1));
    let (store, objects) = &bed;
    let hand = open(store, GATEWAY);
    let session = session_of(store, GATEWAY);

    // Park one of the two workers so the single remaining worker hits 60/60.
    let first_lease = leased_in(&bed, 1, 100);
    let sides = store.sides(GATEWAY, first_lease.id).expect("lease on file");
    let (w0, _) = sides.record.target_at(0).expect("first target");
    let (w1, _) = sides.record.target_at(1).expect("fallback target");
    assert_ne!(w0, w1);
    send(&bed, &hand, &first_lease);
    stand(objects, store, w1, WorkerStatus::NotReady);
    pass(store);

    let mut fillers = vec![first_lease];
    for id in 2..=59_u8 {
        let lease = leased_in(&bed, id, 100);
        send(&bed, &hand, &lease);
        fillers.push(lease);
    }
    let victim = leased_in(&bed, 60, -100);
    send(&bed, &hand, &victim);
    pass(store);

    let mut high = frame_of(61, None);
    high.facts.as_mut().expect("facts").priority = 100;
    let high_ticket = ticket_of(&answered(&bed, high, GATEWAY, false));
    assert_eq!(
        session.take_named(),
        [victim.id.0],
        "controller must name the single victim at 60/60 despite default reopen_at_percent: 90"
    );

    completed(store, &hand, &ended_with_no_byte(&victim)).expect("the frame reads");
    assert_eq!(
        turned(store, GATEWAY),
        [high_ticket],
        "ending the evicted victim at 59/60 must reopen and turn the high-priority ticket"
    );
    let mut take_turn = frame_of(61, Some(high_ticket));
    take_turn.facts.as_mut().expect("facts").priority = 100;
    let placed_high = leased_frame(&bed, take_turn);
    send(&bed, &hand, &placed_high);
    pass(store);

    // Non-preempted completions from 60 -> 55 must stay closed under default reopen_at_percent: 90.
    let mut waiter_req = frame_of(62, None);
    waiter_req.facts.as_mut().expect("facts").priority = 100;
    let waiter_ticket = ticket_of(&answered(&bed, waiter_req, GATEWAY, false));
    for dropped in 1..=5 {
        let lease = fillers.pop().expect("filler lease");
        completed(store, &hand, &a_completed(lease.id.0, lease.booked)).expect("the frame reads");
        assert!(
            turned(store, GATEWAY).is_empty(),
            "non-preempted completion #{dropped} at {}/60 must honor reopen_at_percent: 90",
            60 - dropped
        );
    }
    let lease = fillers.pop().expect("6th filler lease");
    completed(store, &hand, &a_completed(lease.id.0, lease.booked)).expect("the frame reads");
    assert_eq!(
        turned(store, GATEWAY),
        [waiter_ticket],
        "6th non-preempted completion reaches 54/60 (90%) and turns waiter"
    );
    let mut take_waiter = frame_of(62, Some(waiter_ticket));
    take_waiter.facts.as_mut().expect("facts").priority = 100;
    let placed_waiter = leased_frame(&bed, take_waiter);
    send(&bed, &hand, &placed_waiter);
    fillers.push(placed_waiter);
    for id in 63..=66_u8 {
        let l = leased_in(&bed, id, 100);
        send(&bed, &hand, &l);
        fillers.push(l);
    }
    let hyst_victim = leased_in(&bed, 67, -100);
    send(&bed, &hand, &hyst_victim);
    pass(store);

    // One non-preempted completion drops 60 -> 59 (closed in hysteresis band): seeking must
    // reopen and turn the high-priority arrival WITHOUT naming hyst_victim.
    let drop_one = fillers.pop().expect("filler");
    completed(store, &hand, &a_completed(drop_one.id.0, drop_one.booked)).expect("the frame reads");
    let mut hyst_high = frame_of(69, None);
    hyst_high.facts.as_mut().expect("facts").priority = 100;
    let hyst_ticket = ticket_of(&answered(&bed, hyst_high, GATEWAY, false));
    assert!(
        session.take_named().is_empty(),
        "controller must not name hyst_victim when worker is already at 59/60 (< 60)"
    );
    assert_eq!(
        turned(store, GATEWAY),
        [hyst_ticket],
        "controller must reopen 59/60 worker without eviction and turn hyst_ticket"
    );
}

#[test]
fn a_late_single_dispatch_restores_a_repeat_ended_singles_preemption_offer() {
    let bed = bed_of(crossed_at_two(true));
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let session = session_of(store, GATEWAY);
    let lease = leased(&bed, 1);
    assert_eq!(kept_outs(store), 1, "offer kept after filing");
    let filler = leased_in(&bed, 2, -5);
    send(&bed, &hand, &filler);
    assert_eq!(
        kept_outs(store),
        1,
        "high-priority filler is not preemptible"
    );

    let sides = store.sides(GATEWAY, lease.id).expect("single on file");
    let at = sides.record.issued_at + Duration::from_secs(1);
    assert!(store.asked_again(GATEWAY, sides.record.request, at));
    assert_eq!(kept_outs(store), 0, "repeat drops offer");

    let late = a_dispatched(lease.id.0);
    lifecycle::dispatched(store, &hand, &late, at + Duration::from_secs(1))
        .expect("late single dispatch reads");
    pass(store);
    assert_eq!(kept_outs(store), 1, "revived single is listed");

    assert_eq!(
        store.remember(sides, [true, false], at + Duration::from_secs(1)),
        crate::store::Listed::OnFile
    );
    assert_eq!(kept_outs(store), 1, "Hello keeps live single listing");

    let ticket = ticket_of(&answered(&bed, arrival(3, None), OTHER, false));
    assert_eq!(session.take_named(), [lease.id.0]);
    completed(store, &hand, &ended_with_no_byte(&lease)).expect("cancellation reads");
    assert_eq!(counted_out(store), Some(1));
    assert_eq!(turned(store, OTHER), [ticket]);
    assert_eq!(kept_outs(store), 0);
}
