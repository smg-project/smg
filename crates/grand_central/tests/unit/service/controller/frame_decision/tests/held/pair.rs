//! The cases of a pair's frame that an admission holds. They cover the
//! pair's ticket, and the booking of its two parts from its decision to
//! the words the file tells of its lease. Each asks [`decide_pair`] as a
//! deciding thread asks it, and those that file a lease ask [`issue_pair`]
//! behind it.

use super::*;

mod kept;
mod put_out;

/// A preset whose profile takes turns: a side under it reads no number.
const TURNS: &str = "round_robin";

/// The preset whose profile is the plain hash ring: a side under it reads
/// the number a frame names its worker by.
const RING: &str = "consistent_hashing";

/// A store and the holder of its worker objects.
type Bed = (Arc<MemoryStore>, Arc<Objects<Members>>);

/// The cases' admission has one load limit per role, of `capacity` sends a
/// worker.
fn pool_load_limits(capacity: u32) -> serde_json::Value {
    serde_json::json!({
        "prefill": [{ "limit": capacity, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [{ "limit": capacity, "metrics": [{ "name": "sent.requests" }] }],
    })
}

/// A store under `document` that mints its leases under term 1, with two
/// prefills and two decodes of [`PAIRED`] that every gateway dials.
fn pair_bed(document: AppliedSpec) -> Bed {
    bed_of(document, (&["p0", "p1"], &["d0", "d1"]))
}

/// [`pair_bed`] with one prefill and one decode: under a load limit that
/// judges each worker by itself, that one worker's load is the role's.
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

/// [`pair_bed`] under the stock pair of the presets `sides` as generation
/// 1, whose admission holds every band under zero ([`holding_with`]) with
/// [`pool_load_limits`] of `capacity`: twice `capacity` pairs fit a pool.
fn held_pairs((prefill, decode): (&str, &str), capacity: u32) -> Bed {
    let mut document = PolicySpec::pair_presets(prefill, decode).expect("presets of this build");
    document.generation = 1;
    let catalog = StageRegistry::builtin();
    pair_bed(holding_with(document, pool_load_limits(capacity), catalog))
}

/// The frame of the pair `n` at its prefill in the band -100, which sends
/// its decode `later` where the case says so.
fn pair_frame(n: u8, later: bool) -> proto::DecideRequest {
    let mut frame = at_prefill(n, WireModes::NONE, None);
    frame.facts.as_mut().expect("the frame's facts").priority = -100;
    frame.decode_later = later;
    frame.holds_requests = true;
    frame
}

/// What the pair's `frame` is answered as [`GATEWAY`]'s under [`TERM`]:
/// `older` says that the frame's stream took it over a session that takes
/// no ticket.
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

/// The pair `n` decided and filed under `term`, as a deciding thread does
/// behind [`decide_pair`]: what [`issue_pair`] answers, the prefill
/// side's lease and the decode side's where it was issued.
fn filed_pair(
    (store, objects): &Bed,
    (n, later): (u8, bool),
    term: u64,
) -> Result<Option<(Lease, Option<Lease>)>, LeaseRefused> {
    let request = Checked::new(pair_frame(n, later)).expect("a frame the record holds");
    let now = Instant::now();
    let taken = taken_at(&request, GATEWAY, (now, now), None);
    let (mut frames, own) = (FrameBuffers::default(), Part::default());
    let loads = Arc::new(LoadSnapshot::default());
    store.deciding(|world| {
        let decided = decide_pair(store, world, objects, &taken, &mut frames, &loads, &own);
        let (decision, booked) = decided.expect("the engine decides");
        issue_pair(store, world, &taken, term, &decision, booked)
    })
}

/// A `Released` frame of `lease` that names `side`.
fn released_side(lease: &Lease, side: proto::Side) -> proto::Released {
    proto::Released {
        side: side.into(),
        ..a_released(lease.id.0)
    }
}

/// A `Completed` frame of the prefill side of `lease`.
fn prefill_ended(lease: &Lease) -> proto::Completed {
    proto::Completed {
        side: proto::Side::Prefill.into(),
        ..a_completed(lease.id.0, lease.booked)
    }
}

/// A pair that fits books its part on the load limits of both its roles, under
/// its lease from the filing on. The prefills' part books on to the
/// prefill's dispatch. A decode issued with its prefill is in the count of
/// sends from that issue. So the decodes' part ends behind it, at the
/// filing: the load limit reads the decode once.
///
/// A pair given up ends its prefills' part, and no word takes a counted
/// decode back. A prefill's end that no dispatch came ahead of leaves no
/// booking behind it. A pair that is decided and not yet filed books both
/// parts: no count holds its decode yet.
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

/// A prefill's end that no dispatch came ahead of ends no send: a count
/// takes a prefill at its dispatch, and this one never went. The
/// prefills in flight count on across the upkeep's pass. A decode
/// issued with its prefill was counted at that issue: its end takes it
/// out, with no dispatch ahead of it too.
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
    // The two prefills take turns: each holds a send, whichever the
    // third pair books.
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

/// A pair that sends its decode later books the decodes' part while the
/// decode stands chosen. The part ends where a count of sends takes the
/// decode: at the dispatch of the chosen decode, or at the decode call
/// that issues the side. A prefill that ends with its decode still chosen
/// takes the part with it. A release that names the chosen decode alone
/// ends the decodes' part, and the prefills' part books on.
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

/// A pair's prefill that is released behind its dispatch ends its send,
/// on the prefills' load limit alone: no completion will follow that release.
/// A gateway's `Released` frame that names the side says one, and so does
/// the controller's own word where the pair's gateway is let go. That word
/// ends the decode's send too, as the release of a decode that was issued
/// did before. Each load limit is read behind the engine's upkeep.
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

/// A pair's prefill that is released behind a dispatch which named no
/// target of its pick ends no send. The file marks that prefill
/// dispatched, and tells nothing of the dispatch: no count took the side's
/// send. So its release leaves the prefills' load limit with the sends of the
/// pairs in flight, on the prefill that holds one of them too.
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
    // A pair in flight on each prefill.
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

/// A pair's prefill that ends behind a dispatch which named no target
/// of its pick ends no send either. The file marks that prefill
/// dispatched, and tells nothing of the dispatch: no count took the
/// side's send, and the record keeps that word. So its completion
/// leaves the prefills' load limit with the sends of the pairs in
/// flight, on the prefill that holds one of them too.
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
    // A pair in flight on each prefill.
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

/// A pair's pick that is filed no lease books no part from there, on
/// either pool. The store refuses a lease under a term above its own, and
/// the booking the decision kept on both pools ends with the refusal.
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

/// A pair with no room on a pool is answered a queue ticket under its
/// term, and the same ticket while it waits. It is so on each road a
/// pair's frame is decided by. One road names no worker. Three name one:
/// under a binding that reads the number on neither side, on both sides,
/// and on the decode's side alone.
///
/// A pair that takes a ticket books no part. Over a session that takes no
/// ticket the pair is shed where it would be held, under the admission's
/// name.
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

/// The admission's cap bounds a pair's tickets as it bounds a single
/// request's. A pair that would wait where the admission holds its eight
/// tickets is shed, under the admission's name. A pair that states the
/// ticket it holds is answered that ticket still.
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

/// A stage's call that unwinds the filing of a held pair leaves the
/// pair's lease on file, with the booking under its number. The file
/// tells the lease to the booking ahead of its stages. The release of
/// that lease ends the booking on both pools, though the same stage
/// unwinds its telling too.
#[test]
fn a_stage_that_unwinds_a_pairs_filing_leaves_its_booking_under_the_lease() {
    // The number of the first lease a store files under term 1.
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
