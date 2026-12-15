//! In `enforce`, an exhausted request budget refuses new singles and pairs before the hold,
//! even for bands outside the hold. A budget refusal consumes no further budget.
//!
//! Local placement treats an early or unknown ticket as a new arrival. A controller recognizes
//! the gateway's own ticket for the same model and pools at its turn, or while it waits under
//! the same admission. In either case the original charge covers the repeated ask.

use super::{
    super::{counted, validated},
    *,
};
use crate::engine::{
    decision::{Decision, Shed, ADMISSION_LIMIT},
    framework::admission::AdmissionResult,
};

/// `requests` is the per-admission budget per minute.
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

/// Assumes one active limit. Its counters give passes first, refusals second.
fn judged(engine: &InProcess) -> (u64, u64) {
    let document = engine.in_force();
    let admitted = document.spec.engine().admitted();
    let mut counts = (0, 0);
    admitted
        .expect("an admission is on")
        .limit_counts(|_, _, by| counts = (by.results[0], by.results[1]));
    counts
}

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

#[test]
fn a_single_request_over_a_budget_takes_no_ticket_and_no_room() {
    let load_limits =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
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

    // The load limit is full, so a held request with budget left would queue.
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

#[test]
fn a_pair_over_a_budget_takes_no_ticket_and_no_room() {
    let load_limits = json!({
        "prefill": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }],
    });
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

/// The lists' call and the call without a lease bypass the hold here. Both still check the budget.
#[test]
fn a_pair_over_a_budget_is_shed_by_a_call_that_passes_no_hold() {
    let load_limits = json!({
        "prefill": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }],
    });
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

    let refused = over_lists(-100);
    assert!(shed_over_a_budget(&refused), "{refused:?}");
    let refused = unleased(0);
    assert!(shed_over_a_budget(&refused), "{refused:?}");
    assert_eq!(judged(engine), (3, 2));
    assert_eq!(counted(engine, AdmissionResult::Held), 0, "no hold ran");
}

#[tokio::test]
async fn a_tickets_turn_is_not_judged_again_and_any_other_ticket_is_a_new_arrival() {
    let load_limits =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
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

/// Limits use the queue's model and pool checks to recognize the turn across an admission rename.
#[tokio::test]
async fn a_turn_behind_an_apply_that_renames_the_admission_is_charged_once() {
    let load_limits =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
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

    let mut next = enforcing(stock("round_robin"), load_limits, 4, 1);
    next.generation = 2;
    let admission = next.admissions.remove("batch").expect("the admission");
    next.admissions.insert("bulk".to_owned(), admission);
    next.bindings[0].admission = Some("bulk".to_owned());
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

#[test]
fn a_pair_a_controller_asks_for_over_a_budget_takes_no_ticket() {
    let load_limits = json!({
        "prefill": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }],
    });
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

/// With no admission under the old name, applying the spec turns the waiting ticket without
/// booking room. The original charge still covers its turn.
#[tokio::test]
async fn a_ticket_that_waits_through_an_apply_that_renames_the_admission_is_charged_once() {
    let load_limits =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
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

    let mut next = enforcing(stock("round_robin"), load_limits, 4, 1);
    next.generation = 2;
    let admission = next.admissions.remove("batch").expect("the admission");
    next.admissions.insert("bulk".to_owned(), admission);
    next.bindings[0].admission = Some("bulk".to_owned());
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

#[test]
fn a_held_pair_a_controller_asks_for_again_with_its_ticket_is_charged_once() {
    let load_limits = json!({
        "prefill": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }],
    });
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

#[test]
fn a_held_request_a_controller_asks_for_again_with_its_ticket_is_charged_once() {
    let load_limits =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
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

#[test]
fn another_gateways_ticket_leaves_a_request_a_new_arrival_at_the_limits() {
    // Leave enough budget for each new arrival to register as a pass.
    let load_limits =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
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

    let stranger = other(Some(queue.ticket));
    assert_eq!(judged(engine), (4, 0), "charged as a new arrival");
    let Decision::Queue(behind) = stranger else {
        panic!("a ticket of its own: {stranger:?}");
    };
    assert_ne!(behind.ticket, queue.ticket, "a ticket of its own");

    drop(fitted);
    engine.sweep(Instant::now());
    let stranger = other(Some(queue.ticket));
    assert_eq!(judged(engine), (5, 0), "charged behind the turn too");
    assert!(stranger.pick().is_none(), "not passed on it: {stranger:?}");
    let turned = own(Some(queue.ticket));
    assert!(turned.pick().is_some(), "its own turn: {turned:?}");
    assert_eq!(judged(engine), (5, 0), "its own turn charges nothing");
}
