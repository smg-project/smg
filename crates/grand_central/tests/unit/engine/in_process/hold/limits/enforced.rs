//! The limits in `enforce` ahead of the hold: a request over a budget is
//! refused before the hold is asked, on a single request's road and on a
//! pair's, and a ticket's turn is known by the file's own test.

use super::{
    super::{counted, validated},
    *,
};
use crate::engine::{
    decision::{Decision, Shed, ADMISSION_LIMIT},
    framework::admission::AdmissionResult,
};

/// `document` as [`holding`] makes it, whose admission states one limit by
/// admission too, in `enforce`, of `requests` a minute.
fn enforcing(
    document: PolicySpec,
    load_limits: Value,
    queue_size: u16,
    requests: u32,
) -> PolicySpec {
    let mut document = holding(document, 1, load_limits, queue_size);
    let limits = json!([
        { "by": "admission", "requests_per_minute": requests, "mode": "enforce" },
    ]);
    for admission in document.admissions.values_mut() {
        admission.rate_limits = serde_json::from_value(limits.clone()).expect("well-formed limits");
    }
    document
}

/// What the one limit of the one admission that is on counted under the
/// document `engine` runs: the requests it passed, and those it refused.
fn judged(engine: &InProcess) -> (u64, u64) {
    let document = engine.in_force();
    let admitted = document.spec.engine().admitted();
    let mut counts = (0, 0);
    admitted
        .expect("an admission is on")
        .limit_counts(|_, _, by| counts = (by.results[0], by.results[1]));
    counts
}

/// Whether `answer` is the shed of a limit: the reason of a flow limit
/// under the limits' name.
fn over_a_budget(answer: &Result<(), Unplaced>) -> bool {
    matches!(
        answer,
        Err(Unplaced::Shed {
            reason: ShedReason::FlowLimit,
            emptied_by: ADMISSION_LIMIT,
            ..
        })
    )
}

/// The budget comes ahead of the hold on a single request's road. A
/// request of a held band that a limit in `enforce` refuses takes no
/// ticket and books no part, where the hold would have held it: it is
/// shed under the limits' name. A request of a band the admission does
/// not hold is refused the same way.
#[test]
fn a_single_request_over_a_budget_takes_no_ticket_and_no_room() {
    // Two workers of one send each: the load limit's ceiling is two. The
    // budget is two requests a minute as well.
    let load_limits = json!([{ "used": { "sent.requests": 1 }, "capacity_per_worker": 1 }]);
    let engine = hosted(&enforcing(stock("round_robin"), load_limits, 4, 2));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |priority: i32| {
        let request = request(priority, 0, None, WorkerLists::Single(members.lent()));
        engine.place(&request)
    };
    let fitted: Vec<_> = (0..2).map(|_| place(-100).expect("room")).collect();
    assert_eq!(held(engine), (vec![2.0], 2));
    assert_eq!(judged(engine), (2, 0));

    // The load limit is full: a request with budget left would wait on a
    // ticket.
    let third = place(-100).map(|_| ());
    assert!(over_a_budget(&third), "{third:?}");
    assert_eq!(held(engine), (vec![2.0], 2), "no part booked");
    assert_eq!(counted(engine, AdmissionResult::Held), 0, "no ticket taken");
    assert_eq!(judged(engine), (2, 1));

    let unheld = place(0).map(|_| ());
    assert!(over_a_budget(&unheld), "{unheld:?}");
    assert_eq!(judged(engine), (2, 2), "a limit counts every band");
    drop(fitted);
}

/// The budget comes ahead of the hold on a pair's road as well. A pair of
/// a held band over the budget is answered at its entry, with the limits'
/// shed and no lease: it takes no ticket and books no part. A pair of a
/// band the admission does not hold is answered the same way.
#[test]
fn a_pair_over_a_budget_takes_no_ticket_and_no_room() {
    // Two prefills of one send each, and two decodes of four: the
    // prefills' load limit holds two pairs. The budget is two pairs a minute.
    let load_limits = json!([
        { "pool": "prefill", "used": { "sent.requests": 1 }, "capacity_per_worker": 1 },
        { "pool": "decode", "used": { "sent.requests": 1 }, "capacity_per_worker": 4 },
    ]);
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let engine = hosted(&enforcing(presets, load_limits, 4, 2));
    let sides = Sides::two();
    let place = |priority: i32| {
        let request = PlaceRequest {
            priority,
            ..sides.request(false)
        };
        engine.place(&request)
    };
    let fitted: Vec<_> = (0..2)
        .map(|_| place(-100).expect("room on both pools"))
        .collect();
    assert_eq!(judged(engine), (2, 0));
    let booked = held(engine);

    // The prefills' load limit is full: a pair with budget left would wait.
    let third = place(-100).map(|_| ());
    assert!(over_a_budget(&third), "{third:?}");
    assert_eq!(held(engine), booked, "no part booked");
    assert_eq!(counted(engine, AdmissionResult::Held), 0, "no ticket taken");
    assert_eq!(judged(engine), (2, 1));

    let unheld = place(0).map(|_| ());
    assert!(over_a_budget(&unheld), "{unheld:?}");
    assert_eq!(judged(engine), (2, 2), "a limit counts every band");
    drop(fitted);
}

/// Whether `decision` is the shed of a limit, as a host that asks a
/// decision by itself reads it.
fn shed_over_a_budget(decision: &Decision) -> bool {
    matches!(
        decision,
        Decision::Shed(Shed {
            reason: ShedReason::FlowLimit,
            emptied_by: ADMISSION_LIMIT,
            ..
        })
    )
}

/// A pair over a budget is shed by whichever call decides it. The lists'
/// own call and the call that takes no lease pass no hold: each charges a
/// pair once ahead of its decision, of a band the admission holds and of
/// one it does not, and answers the limits' shed in the place of that
/// decision once the budget is spent.
#[test]
fn a_pair_over_a_budget_is_shed_by_a_call_that_passes_no_hold() {
    let load_limits = json!([
        { "pool": "prefill", "used": { "sent.requests": 1 }, "capacity_per_worker": 4 },
        { "pool": "decode", "used": { "sent.requests": 1 }, "capacity_per_worker": 4 },
    ]);
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let engine = hosted(&enforcing(presets, load_limits, 4, 3));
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
    let of_band = |priority: i32| {
        let mut request = stated();
        request.facts.phase = Phase::Prefill;
        request.facts.priority = priority;
        request
    };
    // The lists' own call.
    let over_lists = |priority: i32| {
        let mut request = of_band(priority);
        lists.decide(engine, None, Instant::now(), &mut request, None)
    };
    let held_band = over_lists(-100);
    assert!(held_band.pick().is_some(), "{held_band:?}");
    assert_eq!(judged(engine), (1, 0), "a band the admission holds");
    let unheld = over_lists(0);
    assert!(unheld.pick().is_some(), "{unheld:?}");
    assert_eq!(judged(engine), (2, 0), "a band the admission does not hold");

    // The call that takes no lease, as a controller decides.
    let unleased = |priority: i32| {
        let asks = Asks {
            members: WorkerLists::Pair(lists),
            ..Asks::of(of_band(priority), None)
        };
        let decided = engine.decide_without_lease(&asks, Instant::now());
        decided.expect("an answer").0
    };
    let held_band = unleased(-100);
    assert!(held_band.pick().is_some(), "{held_band:?}");
    assert_eq!(judged(engine), (3, 0), "charged by that call as well");

    // The budget of three is spent: each call sheds the next pair.
    let refused = over_lists(-100);
    assert!(shed_over_a_budget(&refused), "{refused:?}");
    let refused = unleased(0);
    assert!(shed_over_a_budget(&refused), "{refused:?}");
    assert_eq!(judged(engine), (3, 2));
    assert_eq!(counted(engine, AdmissionResult::Held), 0, "no hold ran");
}

/// A ticket's turn is not judged again: its request was judged and charged
/// when it took the ticket, and it passes at the turn though the budget is
/// spent. A request that hands back a ticket whose turn has not come, or a
/// number the engine never issued, is the new arrival the hold takes it
/// for: it is judged, and refused over the budget.
#[tokio::test]
async fn a_tickets_turn_is_not_judged_again_and_any_other_ticket_is_a_new_arrival() {
    // Two workers of one send each: the load limit's ceiling is two. The
    // budget is three requests a minute.
    let load_limits = json!([{ "used": { "sent.requests": 1 }, "capacity_per_worker": 1 }]);
    let engine = hosted(&enforcing(stock("round_robin"), load_limits, 4, 3));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |ticket: Option<Ticket>| {
        let request = request(-100, 0, ticket, WorkerLists::Single(members.lent()));
        engine.place(&request)
    };
    let fitted: Vec<_> = (0..2).map(|_| place(None).expect("room")).collect();
    let waits = place(None).map(|_| ());
    let Err(Unplaced::Held(ticket)) = waits else {
        panic!("the load limit is full: {waits:?}");
    };
    assert_eq!(judged(engine), (3, 0), "charged where it took its ticket");

    // The budget is spent. Ahead of its turn the ticket is no turn.
    let early = place(Some(ticket)).map(|_| ());
    assert!(over_a_budget(&early), "{early:?}");
    let forged = Ticket {
        id: ticket.id + 1,
        ..ticket
    };
    let unknown = place(Some(forged)).map(|_| ());
    assert!(over_a_budget(&unknown), "{unknown:?}");
    assert_eq!(judged(engine), (3, 2));
    assert_eq!(
        counted(engine, AdmissionResult::Held),
        1,
        "one ticket in all"
    );

    drop(fitted);
    engine.sweep(Instant::now());
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    let placed = place(Some(ticket)).expect("its turn came");
    assert_eq!(judged(engine), (3, 2), "its turn is not judged again");
    drop(placed);
}

/// A ticket's turn is its request's own behind an apply that names the
/// admission otherwise: the file passes the request on its model and its
/// pools, and the limits' step reads the turn by that test. The request
/// was charged when it took the ticket, so the renamed admission's limit
/// charges it nothing, and a spent budget does not refuse it at its turn.
#[tokio::test]
async fn a_turn_behind_an_apply_that_renames_the_admission_is_charged_once() {
    // Two workers of one send each: the load limit's ceiling is two. The
    // budget is three requests a minute.
    let load_limits = json!([{ "used": { "sent.requests": 1 }, "capacity_per_worker": 1 }]);
    let engine = hosted(&enforcing(stock("round_robin"), load_limits.clone(), 4, 3));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |priority: i32, ticket: Option<Ticket>| {
        let request = request(priority, 0, ticket, WorkerLists::Single(members.lent()));
        engine.place(&request)
    };
    let fitted: Vec<_> = (0..2).map(|_| place(-100, None).expect("room")).collect();
    let waits = place(-100, None).map(|_| ());
    let Err(Unplaced::Held(ticket)) = waits else {
        panic!("the load limit is full: {waits:?}");
    };
    assert_eq!(judged(engine), (3, 0), "charged where it took its ticket");
    drop(fitted);
    engine.sweep(Instant::now());
    assert_eq!(engine.turn(ticket).await, Turn::Now);

    // The later spec names the admission otherwise, with a budget of one
    // request a minute, which a request of a band it does not hold spends.
    let mut next = enforcing(stock("round_robin"), load_limits, 4, 1);
    next.generation = 2;
    let admission = next.admissions.remove("batch").expect("the admission");
    next.admissions.insert("bulk".to_owned(), admission);
    next.bindings[0].admission = Some(BindingAdmission::Named("bulk".to_owned()));
    engine
        .apply(validated(&next))
        .expect("a number above the standing");
    let unheld = place(0, None).expect("a band the admission does not hold");
    assert_eq!(
        judged(engine),
        (1, 0),
        "the renamed admission's budget is spent"
    );

    let placed = place(-100, Some(ticket)).expect("its turn came, and no limit refuses it");
    assert_eq!(judged(engine), (1, 0), "its turn is charged nowhere again");
    drop((unheld, placed));
}

/// A pair that a controller asks for and a limit in `enforce` refuses
/// takes no ticket. The entry that takes no lease judges the pair ahead
/// of the step that the controller's word of the ask opens. It answers
/// the limits' shed in the place of that step, where the hold would have
/// held the pair: the refused pair charges no limit, and the hold counts
/// no second request.
#[test]
fn a_pair_a_controller_asks_for_over_a_budget_takes_no_ticket() {
    // Two prefills of one send each: the prefills' load limit holds two pairs.
    let load_limits = json!([
        { "pool": "prefill", "used": { "sent.requests": 1 }, "capacity_per_worker": 1 },
        { "pool": "decode", "used": { "sent.requests": 1 }, "capacity_per_worker": 4 },
    ]);
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let engine = hosted(&enforcing(presets, load_limits, 4, 3));
    let sides = Sides::two();
    let fitted: Vec<_> = (0..2)
        .map(|_| engine.place(&sides.request(false)))
        .collect();
    assert!(fitted.iter().all(Result::is_ok), "room on both pools");
    let waits = asked_by_a_controller(engine, &sides, 1);
    assert!(matches!(waits, Decision::Queue(_)), "a ticket: {waits:?}");
    assert_eq!(judged(engine), (3, 0), "the budget of three is spent");

    let refused = asked_by_a_controller(engine, &sides, 2);
    assert!(shed_over_a_budget(&refused), "{refused:?}");
    assert_eq!(judged(engine), (3, 1), "refused, and charged nothing");
    let held = counted(engine, AdmissionResult::Held);
    assert_eq!(held, 1, "the hold was asked of no second pair");
    drop(fitted);
}

/// A ticket that still waits when an apply names its admission otherwise
/// is turned by that apply, with nothing booked: no admission of its name
/// is left to hold it. That turn is its request's own as well. The request
/// was charged when it took the ticket, so the renamed admission's limit
/// charges it nothing, and a spent budget does not refuse it.
#[tokio::test]
async fn a_ticket_that_waits_through_an_apply_that_renames_the_admission_is_charged_once() {
    // Two workers of one send each: the load limit's ceiling is two. The
    // budget is three requests a minute.
    let load_limits = json!([{ "used": { "sent.requests": 1 }, "capacity_per_worker": 1 }]);
    let engine = hosted(&enforcing(stock("round_robin"), load_limits.clone(), 4, 3));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |priority: i32, ticket: Option<Ticket>| {
        let request = request(priority, 0, ticket, WorkerLists::Single(members.lent()));
        engine.place(&request)
    };
    let fitted: Vec<_> = (0..2).map(|_| place(-100, None).expect("room")).collect();
    let waits = place(-100, None).map(|_| ());
    let Err(Unplaced::Held(ticket)) = waits else {
        panic!("the load limit is full: {waits:?}");
    };
    assert_eq!(judged(engine), (3, 0), "charged where it took its ticket");

    // The load limit is still full and the ticket waits. The later spec names
    // the admission otherwise, with a budget of one request a minute, which
    // a request of a band it does not hold spends.
    let mut next = enforcing(stock("round_robin"), load_limits, 4, 1);
    next.generation = 2;
    let admission = next.admissions.remove("batch").expect("the admission");
    next.admissions.insert("bulk".to_owned(), admission);
    next.bindings[0].admission = Some(BindingAdmission::Named("bulk".to_owned()));
    engine
        .apply(validated(&next))
        .expect("a number above the standing");
    let turned = tokio::time::timeout(std::time::Duration::from_secs(5), engine.turn(ticket));
    assert_eq!(turned.await.ok(), Some(Turn::Now), "the apply turned it");
    let unheld = place(0, None).expect("a band the admission does not hold");
    assert_eq!(
        judged(engine),
        (1, 0),
        "the renamed admission's budget is spent"
    );

    let placed = place(-100, Some(ticket)).expect("its turn came, and no limit refuses it");
    assert_eq!(judged(engine), (1, 0), "its turn is charged nowhere again");
    drop((fitted, unheld, placed));
}

/// A pair that a controller asks for is charged once, where it takes its
/// ticket. Its gateway asks again with that ticket, while the ticket still
/// waits and at its turn. Neither ask charges a limit, and a budget that is
/// spent refuses neither: the limits' step reads the ticket that the
/// controller's word of the ask states, as the hold does.
#[test]
fn a_held_pair_a_controller_asks_for_again_with_its_ticket_is_charged_once() {
    // Two prefills of one send each: the prefills' load limit holds two pairs.
    // The budget is three requests a minute.
    let load_limits = json!([
        { "pool": "prefill", "used": { "sent.requests": 1 }, "capacity_per_worker": 1 },
        { "pool": "decode", "used": { "sent.requests": 1 }, "capacity_per_worker": 4 },
    ]);
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let engine = hosted(&enforcing(presets, load_limits, 4, 3));
    let sides = Sides::two();
    let fitted: Vec<_> = (0..2)
        .map(|_| engine.place(&sides.request(false)))
        .collect();
    assert!(fitted.iter().all(Result::is_ok), "room on both pools");
    let waits = asked_by_a_controller(engine, &sides, 1);
    let Decision::Queue(queue) = waits else {
        panic!("a ticket: {waits:?}");
    };
    assert_eq!(judged(engine), (3, 0), "the budget of three is spent");

    let ticket = Some(queue.ticket);
    let again = asked_again_by_a_controller(engine, &sides, 1, ticket);
    assert!(
        matches!(again, Decision::Queue(_)),
        "its ticket again: {again:?}"
    );
    assert_eq!(
        judged(engine),
        (3, 0),
        "a ticket that waits charges nothing"
    );

    drop(fitted);
    engine.sweep(Instant::now());
    let turned = asked_again_by_a_controller(engine, &sides, 1, ticket);
    assert!(
        turned.pick().is_some(),
        "its turn came, and no limit refuses it: {turned:?}"
    );
    assert_eq!(judged(engine), (3, 0), "its turn charges nothing");
}

/// A single request that a controller asks for is charged once too, where
/// it takes its ticket: the ask its gateway makes again with that ticket
/// charges no limit, while the ticket waits and at its turn, and a spent
/// budget refuses neither.
#[test]
fn a_held_request_a_controller_asks_for_again_with_its_ticket_is_charged_once() {
    // Two workers of one send each: the load limit's ceiling is two. The
    // budget is three requests a minute.
    let load_limits = json!([{ "used": { "sent.requests": 1 }, "capacity_per_worker": 1 }]);
    let engine = hosted(&enforcing(stock("round_robin"), load_limits, 4, 3));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let place = || {
        let request = request(-100, 0, None, WorkerLists::Single(members.lent()));
        engine.place(&request)
    };
    let fitted: Vec<_> = (0..2).map(|_| place().expect("room")).collect();
    let ask = |ticket: Option<u64>| single_asked_by_a_controller(engine, &members, 1, ticket);
    let waits = ask(None);
    let Decision::Queue(queue) = waits else {
        panic!("a ticket: {waits:?}");
    };
    assert_eq!(judged(engine), (3, 0), "the budget of three is spent");

    let again = ask(Some(queue.ticket));
    assert!(
        matches!(again, Decision::Queue(_)),
        "its ticket again: {again:?}"
    );
    assert_eq!(
        judged(engine),
        (3, 0),
        "a ticket that waits charges nothing"
    );

    drop(fitted);
    engine.sweep(Instant::now());
    let turned = ask(Some(queue.ticket));
    assert!(
        turned.pick().is_some(),
        "its turn came, and no limit refuses it: {turned:?}"
    );
    assert_eq!(judged(engine), (3, 0), "its turn charges nothing");
}

/// A ticket is its own gateway's alone at the limits' step. A second
/// gateway that states the first one's ticket beside a request of its own
/// is charged as a new arrival, while that ticket waits and behind its
/// turn, and is never passed on it. The ticket stands for the gateway that
/// took it: its ask at the turn is picked, and charged nothing.
#[test]
fn another_gateways_ticket_leaves_a_request_a_new_arrival_at_the_limits() {
    // Two workers of one send each: the load limit's ceiling is two. The
    // budget is six requests a minute, so a charge shows as one more
    // passed.
    let load_limits = json!([{ "used": { "sent.requests": 1 }, "capacity_per_worker": 1 }]);
    let engine = hosted(&enforcing(stock("round_robin"), load_limits, 4, 6));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let place = || {
        let request = request(-100, 0, None, WorkerLists::Single(members.lent()));
        engine.place(&request)
    };
    let fitted: Vec<_> = (0..2).map(|_| place().expect("room")).collect();
    let own = |ticket: Option<u64>| single_asked_by_a_controller(engine, &members, 1, ticket);
    let other = |ticket: Option<u64>| single_asked_by(GatewayId(8), engine, &members, 2, ticket);
    let waits = own(None);
    let Decision::Queue(queue) = waits else {
        panic!("a ticket: {waits:?}");
    };
    assert_eq!(judged(engine), (3, 0), "two placed, and one that waits");

    // The ticket waits: the other gateway's request is a new arrival.
    let stranger = other(Some(queue.ticket));
    assert_eq!(judged(engine), (4, 0), "charged as a new arrival");
    let Decision::Queue(behind) = stranger else {
        panic!("a ticket of its own: {stranger:?}");
    };
    assert_ne!(behind.ticket, queue.ticket, "a ticket of its own");

    drop(fitted);
    engine.sweep(Instant::now());
    // The ticket has turned: it is still not the other gateway's.
    let stranger = other(Some(queue.ticket));
    assert_eq!(judged(engine), (5, 0), "charged behind the turn too");
    assert!(stranger.pick().is_none(), "not passed on it: {stranger:?}");
    let turned = own(Some(queue.ticket));
    assert!(turned.pick().is_some(), "its own turn: {turned:?}");
    assert_eq!(judged(engine), (5, 0), "its own turn charges nothing");
}
