use super::*;

mod earlier;
mod kept;
mod put_out;

const TURNS: &str = "round_robin";

const RING: &str = "consistent_hashing";

type Bed = (Arc<MemoryStore>, Arc<Objects<Members>>);

fn pool_load_limits(capacity: u32) -> serde_json::Value {
    serde_json::json!({
        "prefill": [{ "limit": capacity, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [{ "limit": capacity, "metrics": [{ "name": "sent.requests" }] }],
    })
}

fn pair_bed(document: AppliedSpec) -> Bed {
    bed_of(document, (&["p0", "p1"], &["d0", "d1"]))
}

fn one_each_bed(document: AppliedSpec) -> Bed {
    bed_of(document, (&["p0"], &["d0"]))
}

fn bed_of(document: AppliedSpec, (prefills, decodes): (&[&str], &[&str])) -> Bed {
    let store = Arc::new(MemoryStore::new());
    let objects = holder(&store);
    store.apply(document).expect("above the unbound start");
    for name in prefills {
        side_member(&store, &objects, name, Role::Prefill, None);
    }
    for name in decodes {
        side_member(&store, &objects, name, Role::Decode, None);
    }
    MemoryStore::set_term(&store, 1);
    (store, objects)
}

fn held_pairs((prefill, decode): (&str, &str), capacity: u32) -> Bed {
    let mut document = PolicySpec::pair_presets(prefill, decode).expect("presets of this build");
    document.generation = 1;
    let catalog = StageRegistry::builtin();
    pair_bed(holding_with(document, pool_load_limits(capacity), catalog))
}

fn pair_frame(n: u8, later: bool) -> proto::DecideRequest {
    let mut frame = at_prefill(n, WireModes::NONE, None);
    frame.facts.as_mut().expect("the frame's facts").priority = -100;
    frame.decode_later = later;
    frame.holds_requests = true;
    frame
}

fn pair_answered((store, objects): &Bed, frame: proto::DecideRequest, older: bool) -> Decision {
    let mut request = Checked::new(frame).expect("a frame the record holds");
    if older {
        request.say_no_ticket();
    }
    let now = Instant::now();
    let mut taken = taken_at(&request, GATEWAY, (now, now), None);
    taken.term = TERM;
    let (mut frames, own) = (FrameBuffers::default(), Part::default());
    let loads = Arc::new(LoadSnapshot::default());
    let decided = store
        .deciding(|world| decide_pair(store, world, objects, &taken, &mut frames, &loads, &own));
    decided.expect("the engine decides").0
}

fn filed_frame_at(
    (store, objects): &Bed,
    frame: proto::DecideRequest,
    term: u64,
    at: Instant,
) -> Result<Option<(Lease, Option<Lease>)>, LeaseRefused> {
    let request = Checked::new(frame).expect("a frame the record holds");
    let taken = taken_at(&request, GATEWAY, (at, at), None);
    let (mut frames, own) = (FrameBuffers::default(), Part::default());
    let loads = Arc::new(LoadSnapshot::default());
    store.deciding(|world| {
        let decided = decide_pair(store, world, objects, &taken, &mut frames, &loads, &own);
        let (decision, booked) = decided.expect("the engine decides");
        issue_pair(store, world, objects, &taken, term, &decision, booked)
    })
}

fn filed_frame(
    bed: &Bed,
    frame: proto::DecideRequest,
    term: u64,
) -> Result<Option<(Lease, Option<Lease>)>, LeaseRefused> {
    filed_frame_at(bed, frame, term, Instant::now())
}

/// The first lease is the prefill's. The second is present only if the decode was issued.
fn filed_pair(
    bed: &Bed,
    (n, later): (u8, bool),
    term: u64,
) -> Result<Option<(Lease, Option<Lease>)>, LeaseRefused> {
    filed_frame(bed, pair_frame(n, later), term)
}

fn released_side(lease: &Lease, side: proto::Side) -> proto::Released {
    proto::Released {
        side: side.into(),
        ..a_released(lease.id.0)
    }
}

fn prefill_ended(lease: &Lease) -> proto::Completed {
    proto::Completed {
        side: proto::Side::Prefill.into(),
        ..a_completed(lease.id.0, lease.booked)
    }
}

#[test]
fn a_pair_books_its_prefill_to_its_dispatch_and_its_decode_to_its_issue() {
    let bed = held_pairs((TURNS, TURNS), 4);
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let now = Instant::now();
    let pair = |n: u8| {
        let filed = filed_pair(&bed, (n, false), 1).expect("the store files the leases");
        let (prefill, decode) = filed.expect("a pick");
        assert!(decode.is_some(), "the decode is issued with its prefill");
        prefill
    };
    let dispatched = |lease: &Lease, side: proto::Side| {
        let frame = sent(lease, side, 0);
        lifecycle::dispatched(store, &hand, &frame, now).expect("the frame reads");
    };

    let first = pair(1);
    assert_eq!(
        booked_on(store),
        (vec![1.0, 1.0], 1),
        "the prefill books, and the decode is a send"
    );
    dispatched(&first, proto::Side::Prefill);
    assert_eq!(
        booked_on(store),
        (vec![1.0, 1.0], 0),
        "the prefill is a send"
    );
    dispatched(&first, proto::Side::Decode);
    assert_eq!(
        booked_on(store),
        (vec![1.0, 1.0], 0),
        "the decode is read once"
    );

    let given_up = pair(2);
    assert_eq!(booked_on(store), (vec![2.0, 2.0], 1));
    lifecycle::released(store, &hand, &a_released(given_up.id.0)).expect("the frame reads");
    assert_eq!(booked_on(store), (vec![1.0, 2.0], 0), "given up whole");

    let ended = pair(3);
    assert_eq!(booked_on(store), (vec![2.0, 3.0], 1));
    completed(store, &hand, &prefill_ended(&ended)).expect("the frame reads");
    assert_eq!(booked_on(store), (vec![1.0, 3.0], 0), "an end leaves none");

    let unfiled = pair_answered(&bed, pair_frame(4, false), false);
    assert!(unfiled.pick().is_some(), "{unfiled:?}");
    assert_eq!(
        booked_on(store),
        (vec![2.0, 4.0], 1),
        "the decode books until its issue"
    );
}

#[test]
fn a_prefills_end_that_no_dispatch_came_ahead_of_takes_nothing_of_a_send_in_flight() {
    let bed = held_pairs((TURNS, TURNS), 4);
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let now = Instant::now();
    let pair = |n: u8| {
        let filed = filed_pair(&bed, (n, false), 1).expect("the store files the leases");
        let (prefill, decode) = filed.expect("a pick");
        let decode = decode.expect("the decode is issued with its prefill");
        (prefill, decode)
    };
    // Both prefills need a send in flight so the third pair must share a worker.
    let flying = [pair(1).0, pair(2).0];
    assert_ne!(flying[0].booked, flying[1].booked, "a send a prefill");
    for lease in &flying {
        let frame = sent(lease, proto::Side::Prefill, 0);
        lifecycle::dispatched(store, &hand, &frame, now).expect("the frame reads");
    }
    let (unsent, decode) = pair(3);
    assert_eq!(booked_on(store), (vec![3.0, 3.0], 1));
    completed(store, &hand, &prefill_ended(&unsent)).expect("the frame reads");
    store.with_snapshot(|world| world.applied().sweep(Instant::now()));
    assert_eq!(
        booked_on(store),
        (vec![2.0, 3.0], 0),
        "both prefills in flight count on"
    );
    let ended = proto::Completed {
        side: proto::Side::Decode.into(),
        ..a_completed(unsent.id.0, decode.booked)
    };
    completed(store, &hand, &ended).expect("the frame reads");
    store.with_snapshot(|world| world.applied().sweep(Instant::now()));
    assert_eq!(
        booked_on(store),
        (vec![2.0, 2.0], 0),
        "a decode counted at its issue ends with no dispatch"
    );
}

#[test]
fn a_later_decode_books_until_its_dispatch_its_decode_call_or_its_prefills_end() {
    let bed = held_pairs((TURNS, TURNS), 4);
    let (store, objects) = (&bed.0, &bed.1);
    let hand = open(store, GATEWAY);
    let now = Instant::now();
    let pair = |n: u8| {
        let filed = filed_pair(&bed, (n, true), 1).expect("the store files the lease");
        let (prefill, decode) = filed.expect("a pick");
        assert_eq!(decode, None, "the decode side stands chosen");
        prefill
    };
    let dispatched = |lease: &Lease, side: proto::Side| {
        let frame = sent(lease, side, 0);
        lifecycle::dispatched(store, &hand, &frame, now).expect("the frame reads");
    };

    let chosen = pair(1);
    assert_eq!(booked_on(store), (vec![1.0, 1.0], 1), "both parts book");
    dispatched(&chosen, proto::Side::Prefill);
    assert_eq!(
        booked_on(store),
        (vec![1.0, 1.0], 1),
        "the chosen decode books on"
    );
    dispatched(&chosen, proto::Side::Decode);
    assert_eq!(booked_on(store), (vec![1.0, 1.0], 0), "sent with no call");

    let asked = pair(2);
    dispatched(&asked, proto::Side::Prefill);
    assert_eq!(booked_on(store), (vec![2.0, 2.0], 1));
    let call = at_call(2, asked.id, WireModes::NONE, None);
    let (_, issued) = leased_call(store, objects, call, now);
    assert!(issued.is_some(), "the call issues the side");
    assert_eq!(
        booked_on(store),
        (vec![2.0, 2.0], 0),
        "the call's issue is the decode's send"
    );

    let ended = pair(3);
    dispatched(&ended, proto::Side::Prefill);
    assert_eq!(booked_on(store), (vec![3.0, 3.0], 1));
    completed(store, &hand, &prefill_ended(&ended)).expect("the frame reads");
    assert_eq!(
        booked_on(store),
        (vec![3.0, 2.0], 0),
        "the prefill's end takes the chosen decode's part"
    );

    let named = pair(4);
    assert_eq!(booked_on(store), (vec![4.0, 3.0], 1));
    let release = |side: proto::Side| {
        let frame = released_side(&named, side);
        lifecycle::released(store, &hand, &frame).expect("the frame reads");
    };
    release(proto::Side::Decode);
    assert_eq!(
        booked_on(store),
        (vec![4.0, 2.0], 1),
        "the prefills' part books on"
    );
    release(proto::Side::Prefill);
    assert_eq!(booked_on(store), (vec![3.0, 2.0], 0));
}

#[test]
fn a_pairs_prefill_released_behind_its_dispatch_ends_its_send() {
    let bed = held_pairs((TURNS, TURNS), 4);
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let now = Instant::now();
    let in_flight = |n: u8| {
        let filed = filed_pair(&bed, (n, false), 1).expect("the store files the leases");
        let (prefill, _) = filed.expect("a pick");
        for side in [proto::Side::Prefill, proto::Side::Decode] {
            let frame = sent(&prefill, side, 0);
            lifecycle::dispatched(store, &hand, &frame, now).expect("the frame reads");
        }
        prefill
    };
    let swept = || {
        store.with_snapshot(|world| world.applied().sweep(Instant::now()));
        booked_on(store)
    };
    let named = in_flight(1);
    in_flight(2);
    assert_eq!(swept(), (vec![2.0, 2.0], 0), "four sends in flight");

    let frame = released_side(&named, proto::Side::Prefill);
    lifecycle::released(store, &hand, &frame).expect("the frame reads");
    assert_eq!(swept(), (vec![1.0, 2.0], 0), "the named prefill's send");

    assert_eq!(store.drop_gateways(&[GATEWAY]), [2]);
    assert_eq!(swept(), (vec![0.0, 0.0], 0), "every send of the gateway");
}

#[test]
fn a_pairs_prefill_released_behind_a_dispatch_that_named_no_target_ends_no_send() {
    let bed = held_pairs((TURNS, TURNS), 4);
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let now = Instant::now();
    let swept = || {
        store.with_snapshot(|world| world.applied().sweep(Instant::now()));
        booked_on(store)
    };
    for n in 1..=2 {
        let filed = filed_pair(&bed, (n, false), 1).expect("the store files the leases");
        let (prefill, _) = filed.expect("a pick");
        for side in [proto::Side::Prefill, proto::Side::Decode] {
            let frame = sent(&prefill, side, 0);
            lifecycle::dispatched(store, &hand, &frame, now).expect("the frame reads");
        }
    }
    assert_eq!(swept(), (vec![2.0, 2.0], 0), "four sends in flight");

    let filed = filed_pair(&bed, (3, false), 1).expect("the store files the leases");
    let (unnamed, _) = filed.expect("a pick");
    let frame = sent(&unnamed, proto::Side::Prefill, 7);
    lifecycle::dispatched(store, &hand, &frame, now).expect("the frame reads");
    let on_file = MemoryStore::get(store, GATEWAY, unnamed.id).expect("on file");
    assert!(
        matches!(on_file.state, LeaseState::Dispatched { .. }),
        "{on_file:?}"
    );
    let stood = swept();
    assert_eq!(stood.0[..1], [2.0], "no count took its send: {stood:?}");

    let frame = released_side(&unnamed, proto::Side::Prefill);
    lifecycle::released(store, &hand, &frame).expect("the frame reads");
    assert_eq!(swept(), stood, "no send ended with it");
}

#[test]
fn a_pairs_prefills_end_behind_a_dispatch_that_named_no_target_ends_no_send() {
    let bed = held_pairs((TURNS, TURNS), 4);
    let store = &bed.0;
    let hand = open(store, GATEWAY);
    let now = Instant::now();
    let swept = || {
        store.with_snapshot(|world| world.applied().sweep(Instant::now()));
        booked_on(store)
    };
    for n in 1..=2 {
        let filed = filed_pair(&bed, (n, false), 1).expect("the store files the leases");
        let (prefill, _) = filed.expect("a pick");
        for side in [proto::Side::Prefill, proto::Side::Decode] {
            let frame = sent(&prefill, side, 0);
            lifecycle::dispatched(store, &hand, &frame, now).expect("the frame reads");
        }
    }
    assert_eq!(swept(), (vec![2.0, 2.0], 0), "four sends in flight");

    let filed = filed_pair(&bed, (3, false), 1).expect("the store files the leases");
    let (unnamed, _) = filed.expect("a pick");
    let frame = sent(&unnamed, proto::Side::Prefill, 7);
    lifecycle::dispatched(store, &hand, &frame, now).expect("the frame reads");
    let on_file = MemoryStore::get(store, GATEWAY, unnamed.id).expect("on file");
    assert!(
        matches!(on_file.state, LeaseState::Dispatched { .. }),
        "{on_file:?}"
    );
    let stood = swept();
    assert_eq!(stood.0[..1], [2.0], "no count took its send: {stood:?}");

    completed(store, &hand, &prefill_ended(&unnamed)).expect("the frame reads");
    assert_eq!(swept().0[..1], stood.0[..1], "no send ended with it");
}

#[test]
fn a_pair_that_is_filed_no_lease_ends_its_booking_on_both_pools() {
    let bed = held_pairs((TURNS, TURNS), 4);
    let refused = filed_pair(&bed, (1, true), 9);
    assert!(
        matches!(refused, Err(LeaseRefused::TermAhead { .. })),
        "{refused:?}"
    );
    assert_eq!(booked_on(&bed.0), (vec![0.0, 0.0], 0));
}

#[test]
fn a_waiting_ticket_has_its_turn_when_a_pair_filing_rolls_back_on_term_ahead() {
    let bed = held_pairs((TURNS, TURNS), 1);
    let (store, objects) = (&bed.0, &bed.1);
    let _first = filed_pair(&bed, (1, true), 1)
        .expect("files")
        .expect("first pair");
    let request = Checked::new(pair_frame(2, true)).expect("a frame the record holds");
    let now = Instant::now();
    let taken = taken_at(&request, GATEWAY, (now, now), None);
    let (mut frames, own) = (FrameBuffers::default(), Part::default());
    let loads = Arc::new(LoadSnapshot::default());
    let (refused, ticket) = store.deciding(|world| {
        let (decision, booked) =
            decide_pair(store, world, objects, &taken, &mut frames, &loads, &own)
                .expect("the engine decides");
        assert!(decision.pick().is_some(), "second pair fills both pools");
        let ticket = ticket_of(&pair_answered(&bed, pair_frame(3, true), false));
        assert!(
            super::put_out::turned(store, GATEWAY).is_empty(),
            "ticket waits while request 2 holds the booking"
        );
        let refused = issue_pair(store, world, objects, &taken, 9, &decision, booked);
        (refused, ticket)
    });
    assert!(
        matches!(refused, Err(LeaseRefused::TermAhead { .. })),
        "{refused:?}"
    );
    assert_eq!(booked_on(store), (vec![1.0, 1.0], 1));
    assert_eq!(
        super::put_out::turned(store, GATEWAY),
        [ticket],
        "waiting ticket receives its turn when TermAhead rolls back the pair booking"
    );
}

#[test]
fn a_held_pair_takes_a_ticket_under_its_term_on_each_road() {
    let roads = [
        ((TURNS, TURNS), None),
        ((TURNS, TURNS), Some(0)),
        ((RING, RING), Some(0)),
        ((TURNS, RING), Some(0)),
    ];
    for (sides, number) in roads {
        let bed = held_pairs(sides, 1);
        let road = format!("{sides:?}, naming {number:?}");
        for n in 1..=2 {
            let fits = pair_answered(&bed, pair_frame(n, false), false);
            assert!(fits.pick().is_some(), "{road}: two pairs fit: {fits:?}");
        }
        let asking = |ticket: Option<u64>, older: bool| {
            let mut frame = pair_frame(3, false);
            (frame.named_worker, frame.ticket) = (number, ticket);
            pair_answered(&bed, frame, older)
        };
        let ticket = ticket_of(&asking(None, false));
        assert_eq!(ticket >> LeaseId::MINTED_UNDER, TERM, "{road}");
        assert_eq!(ticket_of(&asking(Some(ticket), false)), ticket, "{road}");
        assert_eq!(booked_on(&bed.0).1, 2, "{road}: a held pair books none");

        let shed = Some((ShedReason::FlowLimit, ADMISSION));
        assert_eq!(shed_of(&asking(None, true)), shed, "{road}");
    }
}

#[test]
fn a_pair_that_would_wait_at_the_admissions_cap_is_shed() {
    let bed = held_pairs((TURNS, TURNS), 1);
    for n in 1..=2 {
        let fits = pair_answered(&bed, pair_frame(n, false), false);
        assert!(fits.pick().is_some(), "two pairs fit: {fits:?}");
    }
    let held = |n: u8| ticket_of(&pair_answered(&bed, pair_frame(n, false), false));
    let tickets: Vec<u64> = (3..=10).map(held).collect();
    assert_eq!(tickets[7], tickets[0] + 7, "eight wait");
    let over = pair_answered(&bed, pair_frame(11, false), false);
    let shed = Some((ShedReason::FlowLimit, ADMISSION));
    assert_eq!(shed_of(&over), shed, "the ninth is shed");
    let mut again = pair_frame(3, false);
    again.ticket = Some(tickets[0]);
    let stands = pair_answered(&bed, again, false);
    assert_eq!(ticket_of(&stands), tickets[0], "a ticket it holds stands");
}

#[test]
fn a_stage_that_unwinds_a_pairs_filing_leaves_its_booking_under_the_lease() {
    let first = filed_pair(&held_pairs((TURNS, TURNS), 4), (1, true), 1);
    let (first, _) = first.expect("the store files the lease").expect("a pick");

    let mut catalog = StageRegistry::builtin();
    let stage = || -> Box<dyn Picker> { Box::new(Unwinds) };
    catalog.picker("unwinds", stage).expect("a free name");
    let mut document = PolicySpec::pair_presets(TURNS, TURNS).expect("presets of this build");
    document.generation = 1;
    let prefills = document.profiles.get_mut("prefill");
    prefills.expect("the prefills' profile").pick = "unwinds".into();
    let bed = pair_bed(holding_with(document, pool_load_limits(4), catalog));
    let store = &bed.0;
    let hand = open(store, GATEWAY);

    let unwound = catch_unwind(AssertUnwindSafe(|| filed_pair(&bed, (1, true), 1)));
    assert!(unwound.is_err(), "the stage's call unwinds the filing");
    assert_eq!(
        booked_on(store),
        (vec![1.0, 1.0], 1),
        "under the lease on file"
    );
    lifecycle::released(store, &hand, &a_released(first.id.0)).expect("the frame reads");
    assert_eq!(booked_on(store), (vec![0.0, 0.0], 0), "both parts end");
}

#[test]
fn a_controller_pair_dispatch_and_decode_issue_convert_in_place_without_closing_the_worker() {
    let reopen_bed = || {
        let mut document = PolicySpec::pair_presets(TURNS, TURNS).expect("presets of this build");
        document.generation = 1;
        let load_limits = serde_json::json!({
            "prefill": [{
                "limit": 3,
                "reopen_at_percent": 50,
                "metrics": [{ "name": "sent.requests" }],
            }],
            "decode": [{
                "limit": 3,
                "reopen_at_percent": 50,
                "metrics": [{ "name": "sent.requests" }],
            }],
        });
        one_each_bed(holding_with(
            document,
            load_limits,
            StageRegistry::builtin(),
        ))
    };

    let bed = reopen_bed();
    let (store, hand, now) = (&bed.0, open(&bed.0, GATEWAY), Instant::now());
    let (first, _) = filed_pair(&bed, (1, true), 1).expect("files").expect("1/3");
    let _ = filed_pair(&bed, (2, true), 1).expect("files").expect("2/3");
    lifecycle::dispatched(store, &hand, &sent(&first, proto::Side::Prefill, 0), now)
        .expect("the frame reads");
    let third = pair_answered(&bed, pair_frame(3, true), false);
    assert!(
        third.pick().is_some(),
        "prefill dispatch converted in place without closing prefill worker: {third:?}"
    );

    let bed = reopen_bed();
    let _ = filed_pair(&bed, (1, true), 1).expect("files").expect("1/3");
    let _ = filed_pair(&bed, (2, false), 1)
        .expect("files")
        .expect("2/3 with immediate decode issue");
    let third = pair_answered(&bed, pair_frame(3, true), false);
    assert!(
        third.pick().is_some(),
        "issue_pair decode converted in place without closing decode worker: {third:?}"
    );

    let bed = reopen_bed();
    let (store, objects, hand, now) = (&bed.0, &bed.1, open(&bed.0, GATEWAY), Instant::now());
    let (first, _) = filed_pair(&bed, (1, true), 1).expect("files").expect("1/3");
    let _ = filed_pair(&bed, (2, true), 1).expect("files").expect("2/3");
    lifecycle::dispatched(store, &hand, &sent(&first, proto::Side::Prefill, 0), now)
        .expect("prefill dispatched before delayed decode");
    let call = at_call(1, first.id, WireModes::NONE, None);
    let (_, issued) = leased_call(store, objects, call, now);
    assert!(issued.is_some(), "delayed decode issues");
    let third = pair_answered(&bed, pair_frame(3, true), false);
    assert!(
        third.pick().is_some(),
        "issue_decode converted in place without closing decode worker: {third:?}"
    );
}

fn two_decodes_bed() -> &'static Bed {
    let mut document = PolicySpec::pair_presets(TURNS, TURNS).expect("presets");
    document.generation = 1;
    let limits = serde_json::json!({
        "prefill": [{ "limit": 8, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [
            { "limit": 2, "metrics": [{ "name": "sent.requests" }] },
            { "limit": 1000, "metrics": [{ "name": "sent.tokens" }] },
        ],
    });
    Box::leak(Box::new(one_each_bed(holding_with(
        document,
        limits,
        StageRegistry::builtin(),
    ))))
}

#[test]
fn a_ticket_filed_under_a_controllers_unbooked_pair_issue_late_mark_has_its_turn_behind_it() {
    let bed = two_decodes_bed();
    let (store, objects) = (&bed.0, &bed.1);
    let _first = filed_pair(bed, (1, true), 1)
        .expect("files")
        .expect("first pair");
    let ticket = late_mark(bed, 1, move || {
        match pair_answered(bed, pair_frame(3, true), false) {
            Decision::Queue(queue) => Some(queue.ticket),
            _ => None,
        }
    });
    let mut unheld = pair_frame(2, false);
    unheld.facts.as_mut().expect("facts").priority = 0;
    let request = Checked::new(unheld).expect("frame");
    let now = Instant::now();
    let taken = taken_at(&request, GATEWAY, (now, now), None);
    let (mut frames, own) = (FrameBuffers::default(), Part::default());
    let loads = Arc::new(LoadSnapshot::default());
    let pair = store
        .deciding(|world| {
            let (decision, booked) =
                decide_pair(store, world, objects, &taken, &mut frames, &loads, &own)
                    .expect("decides");
            issue_pair(store, world, objects, &taken, 1, &decision, booked)
        })
        .expect("files")
        .expect("unheld pair");
    assert!(pair.1.is_some(), "decode issued at filing");
    let ticket = ticket.take().expect("the mark stood: request 3 was held");
    assert_eq!(
        super::put_out::turned(store, GATEWAY),
        [ticket],
        "the ticket has its turn behind the controller pair filing"
    );
}

#[test]
fn a_ticket_filed_under_a_controllers_unbooked_decode_call_late_mark_has_its_turn_behind_it() {
    let bed = two_decodes_bed();
    let (store, objects) = (&bed.0, &bed.1);
    let hand = open(store, GATEWAY);
    let now = Instant::now();
    let _first = filed_pair(bed, (1, true), 1)
        .expect("files")
        .expect("first pair");
    let mut unheld = pair_frame(2, true);
    unheld.facts.as_mut().expect("facts").priority = 0;
    let request = Checked::new(unheld).expect("frame");
    let taken = taken_at(&request, GATEWAY, (now, now), None);
    let (mut frames, own) = (FrameBuffers::default(), Part::default());
    let loads = Arc::new(LoadSnapshot::default());
    let (prefill, decode) = store
        .deciding(|world| {
            let (decision, booked) =
                decide_pair(store, world, objects, &taken, &mut frames, &loads, &own)
                    .expect("decides");
            issue_pair(store, world, objects, &taken, 1, &decision, booked)
        })
        .expect("files")
        .expect("unheld pair");
    assert_eq!(decode, None, "decode deferred");
    let dispatched = sent(&prefill, proto::Side::Prefill, 0);
    lifecycle::dispatched(store, &hand, &dispatched, now).expect("prefill dispatched");

    let ticket = late_mark(bed, 1, move || {
        match pair_answered(bed, pair_frame(3, true), false) {
            Decision::Queue(queue) => Some(queue.ticket),
            _ => None,
        }
    });
    let call = at_call(2, prefill.id, WireModes::NONE, None);
    let (_, issued) = leased_call(store, objects, call, now);
    assert!(issued.is_some(), "decode call issues the decode");
    let ticket = ticket.take().expect("the mark stood: request 3 was held");
    assert_eq!(
        super::put_out::turned(store, GATEWAY),
        [ticket],
        "the ticket has its turn behind the controller decode call"
    );
}

#[test]
fn a_ticket_waiting_on_decodes_has_its_turn_when_a_controllers_decode_call_unbooks_its_chosen_decode(
) {
    let mut document = PolicySpec::pair_presets(TURNS, TURNS).expect("presets");
    document.generation = 1;
    let limits = serde_json::json!({
        "prefill": [{ "limit": 8, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }],
    });
    let bed = pair_bed(holding_with(document, limits, StageRegistry::builtin()));
    let (store, objects) = (&bed.0, &bed.1);
    let hand = open(store, GATEWAY);
    let now = Instant::now();
    let _first = filed_pair(&bed, (1, true), 1)
        .expect("files")
        .expect("first pair");
    let (second, _) = filed_pair(&bed, (2, true), 1)
        .expect("files")
        .expect("second pair");
    let dispatched = sent(&second, proto::Side::Prefill, 0);
    lifecycle::dispatched(store, &hand, &dispatched, now).expect("prefill dispatched");
    let ticket = ticket_of(&pair_answered(&bed, pair_frame(3, true), false));
    assert!(
        super::put_out::turned(store, GATEWAY).is_empty(),
        "ticket waits"
    );

    let chosen = store
        .held_pair(GATEWAY, second.id)
        .expect("held pair")
        .decode
        .expect("chosen decode")
        .0;
    store.gateway_veto(GATEWAY, chosen, Some(now + Duration::from_secs(60)));
    let call = at_call(2, second.id, WireModes::NONE, None);
    let (_, issued) = leased_call(store, objects, call, now);
    let (decode_lease, _) = issued.expect("decode call issues the other decode");
    assert_ne!(
        decode_lease.booked, chosen,
        "decode call picked the other worker"
    );
    assert_eq!(
        super::put_out::turned(store, GATEWAY),
        [ticket],
        "the ticket has its turn behind the controller decode call"
    );
}

#[test]
fn a_controller_pair_dispatch_and_delayed_decode_across_a_reload_convert_in_place() {
    let spec = |generation: u64| {
        let mut document = PolicySpec::pair_presets(TURNS, TURNS).expect("presets of this build");
        document.generation = generation;
        let load_limits = serde_json::json!({
            "prefill": [{
                "limit": 3,
                "reopen_at_percent": 50,
                "metrics": [{ "name": "sent.requests" }],
            }],
            "decode": [{
                "limit": 3,
                "reopen_at_percent": 50,
                "metrics": [{ "name": "sent.requests" }],
            }],
        });
        holding_with(document, load_limits, StageRegistry::builtin())
    };

    let bed = one_each_bed(spec(1));
    let (store, hand, now) = (&bed.0, open(&bed.0, GATEWAY), Instant::now());
    let (first, _) = filed_pair(&bed, (1, true), 1).expect("files").expect("1/3");
    store.apply(spec(2)).expect("applies gen 2");
    let _ = filed_pair(&bed, (2, true), 1).expect("files").expect("2/3");
    assert_eq!(booked_on(store), (vec![2.0, 2.0], 2));
    lifecycle::dispatched(store, &hand, &sent(&first, proto::Side::Prefill, 0), now)
        .expect("the frame reads");
    assert_eq!(booked_on(store).0[0], 2.0);
    let third = pair_answered(&bed, pair_frame(3, true), false);
    assert!(
        third.pick().is_some(),
        "cross-reload prefill dispatch converted in place without closing prefill worker: {third:?}"
    );

    let bed = one_each_bed(spec(1));
    let (store, objects, hand, now) = (&bed.0, &bed.1, open(&bed.0, GATEWAY), Instant::now());
    let (first, _) = filed_pair(&bed, (1, true), 1).expect("files").expect("1/3");
    lifecycle::dispatched(store, &hand, &sent(&first, proto::Side::Prefill, 0), now)
        .expect("prefill dispatched before reload");
    store.apply(spec(2)).expect("applies gen 2");
    let _ = filed_pair(&bed, (2, true), 1).expect("files").expect("2/3");
    assert_eq!(booked_on(store).0[1], 2.0);
    let call = at_call(1, first.id, WireModes::NONE, None);
    let (_, issued) = leased_call(store, objects, call, now);
    assert!(issued.is_some(), "cross-reload delayed decode issues");
    assert_eq!(booked_on(store).0[1], 2.0);
    let third = pair_answered(&bed, pair_frame(3, true), false);
    assert!(
        third.pick().is_some(),
        "cross-reload issue_decode converted in place without closing decode worker: {third:?}"
    );
}
