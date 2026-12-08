//! The limits ahead of the hold: one charge a request on every road of an
//! admission that holds requests, a single request's and a pair's.

use std::{sync::Arc, time::Instant};

use serde_json::{json, Value};
use smg_worker::worker::WorkerStatus;

use super::{held, holding, hosted, in_order, pool, request, stated, stock, Asks, Open, Sides};
use crate::{
    document::spec::{Admission, BindingAdmission, DecodePick, PolicySpec},
    engine::{
        decision::{Decision, ShedReason},
        decision_engine::Request,
        in_process::{lists::PublishedList, Asker, InProcess, WorkerLists},
        view::{Phase, RequestFacts},
        DecisionEngine, PairLists, PlaceRequest, Ticket, Turn, Unplaced,
    },
    store::GatewayId,
    tracking::lease::{LeaseId, Side},
};

mod enforced;
mod estimated;
mod trued;

/// `document` as [`holding`] makes it, whose admission states one limit
/// by admission too, of an amount no case reaches.
fn limited(document: PolicySpec, number: u64, load_limits: Value, queue_size: u16) -> PolicySpec {
    let mut document = holding(document, number, load_limits, queue_size);
    let limits = json!([{ "by": "admission", "requests_per_minute": 1_000_000 }]);
    for admission in document.admissions.values_mut() {
        admission.rate_limits = serde_json::from_value(limits.clone()).expect("well-formed limits");
    }
    document
}

/// What the one limit of the admission `batch` charged under the document
/// `engine` runs: the requests it counted as passed.
fn charged(engine: &InProcess) -> u64 {
    let document = engine.in_force();
    let admitted = document.spec.engine().admitted();
    let mut passed = 0;
    admitted
        .expect("an admission is on")
        .limit_counts(|_, _, counts| passed += counts.results[0]);
    passed
}

/// A single request of a band its admission holds is charged once, ahead
/// of its hold, whatever the hold answers: where it books its part, where
/// it takes a ticket, and where it is shed at the cap, which keeps its
/// charge. A retry charges nothing. A request of a band the admission
/// does not hold is charged once, on the road of every other request. A
/// ticket's turn charges nothing: its request was charged when it took
/// the ticket.
#[tokio::test]
async fn a_single_request_is_charged_once_ahead_of_its_hold_whatever_the_hold_answers() {
    // Two workers of one send each: the load limit's ceiling is two.
    let load_limits = json!([{ "used": { "sent.requests": 1 }, "capacity_per_worker": 1 }]);
    let engine = hosted(&limited(stock("round_robin"), 1, load_limits, 1));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |priority: i32, attempt: u8, ticket: Option<Ticket>| {
        let request = request(
            priority,
            attempt,
            ticket,
            WorkerLists::Single(members.lent()),
        );
        engine.place(&request)
    };
    let fitted: Vec<_> = (0..2)
        .map(|_| place(-100, 0, None).expect("room"))
        .collect();
    assert_eq!(held(engine), (vec![2.0], 2));
    assert_eq!(charged(engine), 2, "a request that books its part");

    let waits = place(-100, 0, None).map(|_| ());
    let Err(Unplaced::Held(ticket)) = waits else {
        panic!("the load limit is full: {waits:?}");
    };
    assert_eq!(charged(engine), 3, "charged where it takes its ticket");

    let full = place(-100, 0, None).map(|_| ());
    assert!(
        matches!(
            full,
            Err(Unplaced::Shed {
                reason: ShedReason::FlowLimit,
                ..
            })
        ),
        "the admission holds one ticket: {full:?}"
    );
    assert_eq!(charged(engine), 4, "a request shed at the cap is charged");

    let again = place(-100, 1, None).expect("a retry passes the hold");
    assert_eq!(charged(engine), 4, "a retry charges nothing");
    let unheld = place(0, 0, None).expect("a band the admission does not hold");
    assert_eq!(charged(engine), 5, "once, as every other request");

    drop((fitted, again, unheld));
    engine.sweep(Instant::now());
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    let placed = place(-100, 0, Some(ticket)).expect("its turn came");
    assert_eq!(charged(engine), 5, "a ticket's turn charges nothing");
    drop(placed);
}

/// An ask that its host states as made again at one attempt passes the
/// hold's step: where the load limit is full it takes no ticket, books nothing,
/// and is neither charged nor counted. The word counts where the request
/// states no ticket: a request that hands its turned ticket back beside
/// the word is placed by its ticket, on the part its turn booked.
#[tokio::test]
async fn an_ask_made_again_passes_the_hold_and_a_ticket_beside_it_is_the_tickets() {
    // Two workers of one send each: the load limit's ceiling is two.
    let load_limits = json!([{ "used": { "sent.requests": 1 }, "capacity_per_worker": 1 }]);
    let engine = hosted(&limited(stock("round_robin"), 1, load_limits, 1));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |again: bool, ticket: Option<Ticket>| {
        let request = PlaceRequest {
            asked_again: again,
            ..request(-100, 0, ticket, WorkerLists::Single(members.lent()))
        };
        engine.place(&request)
    };
    let fitted: Vec<_> = (0..2).map(|_| place(false, None).expect("room")).collect();
    let waits = place(false, None).map(|_| ());
    let Err(Unplaced::Held(ticket)) = waits else {
        panic!("the load limit is full: {waits:?}");
    };
    assert_eq!((held(engine), charged(engine)), ((vec![2.0], 2), 3));

    let again = place(true, None).expect("an ask made again passes the step");
    assert_eq!(
        (held(engine), charged(engine)),
        ((vec![2.0], 2), 3),
        "nothing booked and nothing charged"
    );

    drop((fitted, again));
    engine.sweep(Instant::now());
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    let placed = place(true, Some(ticket)).expect("its turn came");
    assert_eq!(
        (held(engine), charged(engine)),
        ((vec![1.0], 1), 3),
        "the turn's part books on, and a turn charges nothing"
    );
    drop(placed);
    assert_eq!(held(engine), (vec![0.0], 0));
}

/// A pair of a band its admission holds is charged once, ahead of its
/// hold, whatever the hold answers, as a single request is: where it
/// books, where it takes a ticket, and where it is shed at the cap. A
/// retry charges nothing. A pair of a band the admission does not hold is
/// charged once, at the judge's call of every other pair. A ticket's turn
/// charges nothing.
#[tokio::test]
async fn a_pair_is_charged_once_ahead_of_its_hold_whatever_the_hold_answers() {
    // Two prefills of one send each, and two decodes of four: the
    // prefills' load limit holds two pairs.
    let load_limits = json!([
        { "pool": "prefill", "used": { "sent.requests": 1 }, "capacity_per_worker": 1 },
        { "pool": "decode", "used": { "sent.requests": 1 }, "capacity_per_worker": 4 },
    ]);
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let engine = hosted(&limited(presets, 1, load_limits, 1));
    let sides = Sides::two();
    let place = |priority: i32, attempt: u8, ticket: Option<Ticket>| {
        let request = PlaceRequest {
            priority,
            attempt,
            ticket,
            ..sides.request(false)
        };
        engine.place(&request)
    };
    let fitted: Vec<_> = (0..2)
        .map(|_| place(-100, 0, None).expect("room on both pools"))
        .collect();
    assert_eq!(charged(engine), 2, "a pair that books its part");

    let waits = place(-100, 0, None).map(|_| ());
    let Err(Unplaced::Held(ticket)) = waits else {
        panic!("the prefills' load limit is full: {waits:?}");
    };
    assert_eq!(charged(engine), 3, "charged where it takes its ticket");

    let full = place(-100, 0, None).map(|_| ());
    assert!(
        matches!(
            full,
            Err(Unplaced::Shed {
                reason: ShedReason::FlowLimit,
                ..
            })
        ),
        "the admission holds one ticket: {full:?}"
    );
    assert_eq!(charged(engine), 4, "a pair shed at the cap is charged");

    let again = place(-100, 1, None).expect("a retry passes the hold");
    assert_eq!(charged(engine), 4, "a retry charges nothing");
    let unheld = place(0, 0, None).expect("a band the admission does not hold");
    assert_eq!(charged(engine), 5, "once, as every other pair");

    drop((fitted, again, unheld));
    engine.sweep(Instant::now());
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    let placed = place(-100, 0, Some(ticket)).expect("its turn came");
    assert_eq!(charged(engine), 5, "a ticket's turn charges nothing");
    drop(placed);
}

/// A placing call that decides again asks its request's limits once, at
/// its first decision, under an admission that holds requests too. A
/// decision names four workers, and the call makes three.
#[test]
fn a_call_that_decides_again_under_a_hold_charges_its_request_once() {
    let load_limits = json!([{ "used": { "sent.requests": 1 }, "capacity_per_worker": 2 }]);
    let engine = in_order(limited(stock("random"), 1, load_limits, 8));
    let list = pool(14);
    for worker in &list[..8] {
        worker.set_status(WorkerStatus::NotReady);
    }
    let members = PublishedList::new(Arc::clone(&list));
    let request = request(-100, 0, None, WorkerLists::Single(members.lent()));
    let placement = engine.place(&request).expect("a placement");
    assert!(
        Arc::ptr_eq(&placement.worker, &list[8]),
        "the third decision's first target"
    );
    assert_eq!(charged(engine), 1, "three decisions of one call");
    drop(placement);
}

/// A pair's decode is charged nothing: the decode asked again is decided
/// behind the first decision its placement holds, and reaches no call of
/// the limits' step. So it is for a pair of a band the admission holds,
/// and for one of a band it does not.
#[test]
fn a_pairs_decode_asked_again_is_charged_nothing() {
    let load_limits = json!([
        { "pool": "prefill", "used": { "sent.requests": 1 }, "capacity_per_worker": 4 },
        { "pool": "decode", "used": { "sent.requests": 1 }, "capacity_per_worker": 4 },
    ]);
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let mut document = limited(presets, 1, load_limits, 8);
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    let engine = hosted(&document);
    let sides = Sides::two();
    for (priority, charges) in [(-100, 1), (0, 2)] {
        let request = PlaceRequest {
            priority,
            ..sides.request(true)
        };
        let mut asked = engine.place(&request).expect("room on both pools");
        assert_eq!(charged(engine), charges, "the pair, at its first decision");
        asked.sent(Side::Prefill);
        assert_eq!(asked.decode_again(&request), Ok(()));
        assert_eq!(charged(engine), charges, "its decode asked again");
        drop(asked);
    }
}

/// A pair is charged once by every call that decides it, whatever the
/// document holds: by the lists' own call ([`PairLists::decide`]) and by
/// the call that takes no lease, which pass no hold, as by the placing
/// call. Here the pair's binding names an admission of one rate limit and no
/// load limit, and a binding of another model names an admission that holds
/// every band under zero. So the document holds the pair's band, and no
/// admission holds the pair. Each of the three calls charges it once, in
/// the one call that it makes ahead of its decision.
#[test]
fn a_pair_is_charged_by_every_call_under_a_document_that_holds_its_band() {
    let load_limits = json!([
        { "pool": "prefill", "used": { "sent.requests": 1 }, "capacity_per_worker": 4 },
        { "pool": "decode", "used": { "sent.requests": 1 }, "capacity_per_worker": 4 },
    ]);
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let mut document = holding(presets, 1, load_limits, 8);
    // The admission that holds requests goes with a binding of another
    // model, and the pair's own binding names one of a limit alone.
    let mut elsewhere = document.bindings[0].clone();
    elsewhere.matcher.model = "elsewhere".into();
    document.bindings.insert(0, elsewhere);
    let limits = json!({
        "rate_limits": [{ "by": "admission", "requests_per_minute": 1_000_000 }],
    });
    let limits: Admission = serde_json::from_value(limits).expect("a well-formed admission");
    document.admissions.insert("rate_limits".to_owned(), limits);
    document.bindings[1].admission = Some(BindingAdmission::Named("rate_limits".to_owned()));
    let engine = hosted(&document);
    let sides = Sides::two();
    let lists = PairLists {
        prefill: sides.published[0].lent(),
        decode: sides.published[1].lent(),
        classes: &sides.classes,
        admission: &Open,
        prefill_places: None,
        decode_places: None,
        prefill_stalled: &[],
        prefill_held: &[],
        decode_stalled: &[],
        decode_held: &[],
    };
    let pair = || Request {
        facts: RequestFacts {
            priority: -100,
            phase: Phase::Prefill,
            ..stated().facts
        },
        ..stated()
    };
    let now = Instant::now();

    let decision = lists.decide(engine, None, now, &mut pair(), None);
    assert!(decision.pick().is_some(), "no pick: {decision:?}");
    assert_eq!(charged(engine), 1, "the lists' own call");

    let asks = Asks {
        members: WorkerLists::Pair(lists),
        ..Asks::of(pair(), None)
    };
    let unleased = engine.decide_without_lease(&asks, now);
    let (decision, _) = unleased.expect("a decision");
    assert!(decision.pick().is_some(), "no pick: {decision:?}");
    assert_eq!(charged(engine), 2, "the call that takes no lease");

    let placed = engine.place(&sides.request(false));
    let placed = placed.expect("room on both pools");
    assert_eq!(charged(engine), 3, "the placing call, ahead of its hold");
    drop(placed);
}

/// The decision of the pair of seed `seed` that a controller asks
/// `engine` for over `sides`: a pair of the held band, from a gateway
/// that holds requests and states no ticket. The entry that takes no
/// lease decides it, with the controller's word of the ask.
fn asked_by_a_controller(engine: &InProcess, sides: &Sides, seed: u64) -> Decision {
    asked_again_by_a_controller(engine, sides, seed, None)
}

/// [`asked_by_a_controller`] for a gateway that hands `ticket` back beside
/// its ask: the number of the ticket its pair holds, or none.
fn asked_again_by_a_controller(
    engine: &InProcess,
    sides: &Sides,
    seed: u64,
    ticket: Option<u64>,
) -> Decision {
    let asker = Asker {
        ticket,
        wait_left: None,
        minted_under: 3 << LeaseId::MINTED_UNDER,
        holds: true,
        gateway: GatewayId(7),
        body_tokens: 0,
    };
    let lists = PairLists {
        prefill: sides.published[0].lent(),
        decode: sides.published[1].lent(),
        classes: &sides.classes,
        admission: &Open,
        prefill_places: None,
        decode_places: None,
        prefill_stalled: &[],
        prefill_held: &[],
        decode_stalled: &[],
        decode_held: &[],
    };
    let mut request = stated();
    request.facts.priority = -100;
    request.facts.phase = Phase::Prefill;
    request.facts.seed = seed;
    let asks = Asks {
        members: WorkerLists::Pair(lists),
        ..Asks::of(request, None)
    };
    let document = engine.in_force();
    let front = engine.under(&document);
    let decided = front.decide_without_lease_beside(&asks, Some(&asker), Instant::now(), None);
    decided.expect("a decision").0
}

/// The decision of the single request of seed `seed` that a controller
/// asks `engine` for over `members`: a request of the held band, from a
/// gateway that holds requests and hands `ticket` back, where it holds
/// one. The entry that takes no lease decides it, with the controller's
/// word of the ask.
fn single_asked_by_a_controller(
    engine: &InProcess,
    members: &PublishedList,
    seed: u64,
    ticket: Option<u64>,
) -> Decision {
    single_asked_by(GatewayId(7), engine, members, seed, ticket)
}

/// [`single_asked_by_a_controller`] for a request of the gateway `gateway`.
fn single_asked_by(
    gateway: GatewayId,
    engine: &InProcess,
    members: &PublishedList,
    seed: u64,
    ticket: Option<u64>,
) -> Decision {
    let asker = Asker {
        ticket,
        wait_left: None,
        minted_under: 3 << LeaseId::MINTED_UNDER,
        holds: true,
        gateway,
        body_tokens: 0,
    };
    let mut request = stated();
    request.facts.priority = -100;
    request.facts.seed = seed;
    let asks = Asks {
        members: WorkerLists::Single(members.lent()),
        ..Asks::of(request, None)
    };
    let document = engine.in_force();
    let front = engine.under(&document);
    let decided = front.decide_without_lease_beside(&asks, Some(&asker), Instant::now(), None);
    decided.expect("a decision").0
}

/// A pair that a controller asks for is charged ahead of its hold, as the
/// placing call charges one: where it takes a ticket, where it is shed at
/// the cap, and where it books its part. The entry that takes no lease
/// judges the pair, and charges it, ahead of the step that the
/// controller's word of the ask opens.
#[test]
fn a_pair_a_controller_asks_for_is_charged_ahead_of_its_hold() {
    // Two prefills of one send each, and two decodes of four: the
    // prefills' load limit holds two pairs.
    let load_limits = json!([
        { "pool": "prefill", "used": { "sent.requests": 1 }, "capacity_per_worker": 1 },
        { "pool": "decode", "used": { "sent.requests": 1 }, "capacity_per_worker": 4 },
    ]);
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let engine = hosted(&limited(presets, 1, load_limits, 1));
    let sides = Sides::two();
    let ask = |seed: u64| asked_by_a_controller(engine, &sides, seed);
    let fitted: Vec<_> = (0..2)
        .map(|_| engine.place(&sides.request(false)))
        .collect();
    assert!(fitted.iter().all(Result::is_ok), "room on both pools");
    assert_eq!(charged(engine), 2, "the two pairs the placing call placed");

    let waits = ask(1);
    assert!(matches!(waits, Decision::Queue(_)), "a ticket: {waits:?}");
    assert_eq!(charged(engine), 3, "charged where it takes its ticket");
    let full = ask(2);
    assert!(matches!(full, Decision::Shed(_)), "at the cap: {full:?}");
    assert_eq!(charged(engine), 4, "a pair shed at the cap is charged");

    drop(fitted);
    engine.sweep(Instant::now());
    let passes = ask(3);
    assert!(passes.pick().is_some(), "room opened: {passes:?}");
    assert_eq!(charged(engine), 5, "a pair that books its part");
}
