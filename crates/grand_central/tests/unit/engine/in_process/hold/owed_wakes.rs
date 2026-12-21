//! Owed wakes behind pair decisions, decode calls, and unticketed bookings.

use std::{
    cell::{Cell, RefCell},
    future::Future,
    pin::pin,
    rc::Rc,
    sync::atomic::{AtomicUsize, Ordering},
    task::{Context, Poll, Waker},
};

use super::*;
use crate::{
    engine::{
        framework::admission::{
            booked::{
                tests::{at_the_crossing, at_the_rejudge, released},
                DECODES,
            },
            on_worker_load, Part,
        },
        in_process::tickets::Rooms,
        records::worker_id,
    },
    tracking::Placement,
};

fn two_decodes() -> (&'static InProcess, &'static Sides) {
    let load_limits = json!({
        "prefill": [{ "limit": 8, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [
            { "limit": 2, "metrics": [{ "name": "sent.requests" }] },
            { "limit": 1000, "metrics": [{ "name": "sent.tokens" }] },
        ],
    });
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let mut document = holding(presets, 1, load_limits, 8);
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    let sides: &'static Sides = Box::leak(Box::new(Sides::two()));
    sides.published[1].workers()[1].set_status(WorkerStatus::NotReady);
    (hosted(&document), sides)
}

fn late_mark_with(
    release: impl FnOnce() + 'static,
    arrives: impl FnOnce() -> Option<Ticket> + 'static,
) -> Rc<Cell<Option<Ticket>>> {
    let release = Rc::new(RefCell::new(Some(release)));
    at_the_crossing(move || {
        let release = Rc::clone(&release);
        at_the_crossing(move || {
            if let Some(release) = release.borrow_mut().take() {
                release();
            }
        });
    });
    let ticket = Rc::new(Cell::new(None));
    let filed = Rc::clone(&ticket);
    at_the_rejudge(move || filed.set(arrives()));
    ticket
}

fn late_mark(
    engine: &'static InProcess,
    pool: usize,
    arrives: impl FnOnce() -> Option<Ticket> + 'static,
) -> Rc<Cell<Option<Ticket>>> {
    late_mark_with(
        move || {
            let document = engine.in_force();
            released(
                document.spec.engine().admitted().expect("an admission"),
                pool,
            );
        },
        arrives,
    )
}

#[test]
fn a_ticket_filed_under_an_unheld_pairs_first_decision_late_mark_has_its_turn_behind_it() {
    let (engine, sides) = two_decodes();
    std::mem::forget(engine.place(&sides.request(true)).expect("room"));
    let held = move || match engine.place(&sides.request(true)) {
        Err(Unplaced::Held(ticket)) => Some(ticket),
        _ => None,
    };
    let ticket = late_mark(engine, 1, held);
    let unheld = request(0, 0, None, WorkerLists::Pair(sides.lists()));
    let pair = engine.place(&unheld).expect("unheld pair passes");
    let ticket = ticket.take().expect("the mark stood: no decode had room");
    assert_eq!(stood(engine).0[1], [1.0], "the second pair alone on decode");
    assert!(
        engine.tickets.turned_for(ticket.id, MODEL, FIRST | DECODES),
        "one request of two: the ticket has its turn behind the unheld pair decision"
    );
    let waited = PlaceRequest {
        ticket: Some(ticket),
        ..sides.request(true)
    };
    let third = engine.place(&waited).expect("its turn came");
    drop((pair, third));
}

#[test]
fn a_ticket_filed_under_a_step_go_pairs_first_decision_late_mark_has_its_turn_behind_it() {
    let (engine, sides) = two_decodes();
    std::mem::forget(engine.place(&sides.request(true)).expect("room"));
    let held = move || match engine.place(&sides.request(true)) {
        Err(Unplaced::Held(ticket)) => Some(ticket),
        _ => None,
    };
    let ticket = late_mark(engine, 1, held);
    // Held priority with attempt 1 enters `decided_holding` and takes `Step::Go`.
    let retry = request(-100, 1, None, WorkerLists::Pair(sides.lists()));
    let pair = engine.place(&retry).expect("retry pair passes");
    let ticket = ticket.take().expect("the mark stood: no decode had room");
    assert_eq!(stood(engine).0[1], [1.0], "the second pair alone on decode");
    assert!(
        engine.tickets.turned_for(ticket.id, MODEL, FIRST | DECODES),
        "one request of two: the ticket has its turn behind the Step::Go pair decision"
    );
    let waited = PlaceRequest {
        ticket: Some(ticket),
        ..sides.request(true)
    };
    let third = engine.place(&waited).expect("its turn came");
    drop((pair, third));
}

#[test]
fn a_ticket_filed_under_a_booked_pairs_first_decision_late_mark_has_its_turn_behind_it() {
    let (engine, sides) = two_decodes();
    std::mem::forget(engine.place(&sides.request(true)).expect("room"));
    let held = move || match engine.place(&sides.request(true)) {
        Err(Unplaced::Held(ticket)) => Some(ticket),
        _ => None,
    };
    let ticket = late_mark(engine, 1, held);
    let pair = engine.place(&sides.request(false)).expect("booked pair");
    let ticket = ticket.take().expect("the mark stood: no decode had room");
    assert_eq!(stood(engine).0[1], [1.0], "the second pair alone on decode");
    assert!(
        engine.tickets.turned_for(ticket.id, MODEL, FIRST | DECODES),
        "one request of two: the ticket has its turn behind the booked pair decision"
    );
    let waited = PlaceRequest {
        ticket: Some(ticket),
        ..sides.request(true)
    };
    let third = engine.place(&waited).expect("its turn came");
    drop((pair, third));
}

#[test]
fn a_ticket_filed_under_a_decode_calls_issue_late_mark_has_its_turn_behind_it() {
    let (engine, sides) = two_decodes();
    std::mem::forget(engine.place(&sides.request(true)).expect("room"));
    let unheld = PlaceRequest {
        decode_again: true,
        ..request(0, 0, None, WorkerLists::Pair(sides.lists()))
    };
    let mut pair = engine.place(&unheld).expect("unheld pair passes");
    pair.sent(Side::Prefill);
    let held = move || match engine.place(&sides.request(true)) {
        Err(Unplaced::Held(ticket)) => Some(ticket),
        _ => None,
    };
    let ticket = late_mark(engine, 1, held);
    pair.decode_again(&unheld).expect("decode call succeeds");
    let ticket = ticket.take().expect("the mark stood: no decode had room");
    assert_eq!(stood(engine).0[1], [1.0], "the decode call alone on decode");
    assert!(
        engine.tickets.turned_for(ticket.id, MODEL, FIRST | DECODES),
        "one request of two: the ticket has its turn behind the decode call"
    );
    let waited = PlaceRequest {
        ticket: Some(ticket),
        ..sides.request(true)
    };
    let third = engine.place(&waited).expect("its turn came");
    drop((pair, third));
}

#[test]
fn a_ticket_waiting_on_decodes_has_its_turn_when_a_decode_call_unbooks_its_chosen_decode() {
    let load_limits = json!({
        "prefill": [{ "limit": 8, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }],
    });
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let mut document = holding(presets, 1, load_limits, 8);
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    let engine = hosted(&document);
    let sides = Sides::two();
    let first = engine.place(&sides.request(true)).expect("first pair");
    let first_is_zero = stood(engine).0[1][0] == 1.0;
    let second_idx = usize::from(first_is_zero);
    let mut second = engine.place(&sides.request(true)).expect("second pair");
    second.sent(Side::Prefill);
    assert_eq!(stood(engine).0[1], [1.0, 1.0], "both decodes booked");
    let waits = engine.place(&sides.request(true)).map(|_| ());
    let Err(Unplaced::Held(ticket)) = waits else {
        panic!("both decodes full: {waits:?}");
    };
    assert!(
        !engine.tickets.turned_for(ticket.id, MODEL, FIRST | DECODES),
        "ticket waits for a decode"
    );
    let chosen = worker_id(sides.published[1].workers()[second_idx].as_ref());
    let tried = [chosen];
    let pick_other = PlaceRequest {
        tried: &tried,
        ..sides.request(true)
    };
    second
        .decode_again(&pick_other)
        .expect("decode call picks the other decode");
    let expected = if first_is_zero {
        vec![2.0, 0.0]
    } else {
        vec![0.0, 2.0]
    };
    assert_eq!(
        stood(engine).0[1],
        expected,
        "chosen decode unbooked to zero"
    );
    assert!(
        engine.tickets.turned_for(ticket.id, MODEL, FIRST | DECODES),
        "chosen decode reopened: the ticket has its turn behind the decode call"
    );
    let waited = PlaceRequest {
        ticket: Some(ticket),
        ..sides.request(true)
    };
    let third = engine.place(&waited).expect("its turn came");
    drop((first, second, third));
}

fn sent_requests_limits() -> Value {
    json!({
        "single": [
            { "limit": 2, "metrics": [{ "name": "sent.requests" }] },
            { "limit": 1000, "metrics": [{ "name": "sent.tokens" }] },
        ]
    })
}

fn single_sent_requests_fixture() -> (&'static InProcess, &'static PublishedList) {
    let engine = hosted(&holding(stock("round_robin"), 1, sent_requests_limits(), 8));
    let members: &'static PublishedList = Box::leak(Box::new(PublishedList::new(pool(1))));
    (engine, members)
}

fn end_first_under_late_mark(
    engine: &'static InProcess,
    model: &'static str,
    members: &'static PublishedList,
    mut first: Placement<'static>,
) -> (Rc<Cell<bool>>, Rc<Cell<Option<Ticket>>>) {
    let ended = Rc::new(Cell::new(false));
    let mark_ended = Rc::clone(&ended);
    let ticket = late_mark_with(
        move || {
            first.ended(
                Side::Single,
                Outcome {
                    side: Side::Single,
                    served: worker_id(first.worker.as_ref()),
                    status: 200,
                    class: TransportClass::Ok,
                    ttft_micros: 0,
                    duration_micros: 0,
                    tokens_in: 1,
                    tokens_out: 1,
                    tokens_cached: 0,
                },
            );
            mark_ended.set(true);
        },
        move || {
            let req = PlaceRequest {
                priority: -100,
                ..PlaceRequest::of(model, WorkerLists::Single(members.lent()))
            };
            match engine.place(&req) {
                Err(Unplaced::Held(t)) => Some(t),
                _ => None,
            }
        },
    );
    (ended, ticket)
}

fn assert_woke_and_placed(
    engine: &'static InProcess,
    model: &'static str,
    members: &'static PublishedList,
    ended: &Cell<bool>,
    ticket: &Cell<Option<Ticket>>,
    label: &str,
) -> Placement<'static> {
    let ticket = ticket
        .take()
        .expect("ticket must be filed while late sent.requests overload mark stands");
    assert!(ended.get(), "first send ended during crossing");
    assert_eq!(
        pin!(engine.turn(ticket)).poll(&mut Context::from_waker(Waker::noop())),
        Poll::Ready(Turn::Now),
        "{label} must wake the waiting ticket immediately as Turn::Now"
    );
    assert!(
        engine.tickets.turned_for(ticket.id, model, FIRST),
        "ticket must hold a turn immediately behind {label}"
    );
    let req = PlaceRequest {
        priority: -100,
        ticket: Some(ticket),
        ..PlaceRequest::of(model, WorkerLists::Single(members.lent()))
    };
    engine.place(&req).expect("woken ticket places")
}

#[tokio::test]
async fn unticketed_sent_requests_booking_end_wakes_ticket_filed_under_late_mark() {
    let (engine, members) = single_sent_requests_fixture();
    let ask = || engine.place(&request(-100, 0, None, WorkerLists::Single(members.lent())));

    let mut first = ask().expect("first single fits");
    first.sent(Side::Single);
    let (ended, ticket) = end_first_under_late_mark(engine, MODEL, members, first);

    let second = ask().expect("unticketed second single fits");
    let third = assert_woke_and_placed(
        engine,
        MODEL,
        members,
        &ended,
        &ticket,
        "unticketed Booking::end",
    );
    drop((second, third));
}

#[tokio::test]
async fn paid_unticketed_sent_requests_booking_end_wakes_ticket_filed_under_late_mark() {
    let (engine, members) = single_sent_requests_fixture();
    let gw = GatewayId(21);
    let term1 = 1 << LeaseId::MINTED_UNDER;
    let term3 = 3 << LeaseId::MINTED_UNDER;
    let now = Instant::now();

    let ask_host = || engine.place(&request(-100, 0, None, WorkerLists::Single(members.lent())));
    let ask_controller = |ticket: Option<u64>, term: u64| {
        let mut asks = Asks::of(stated(), Some(members));
        asks.request.facts.priority = -100;
        let asker = Asker {
            ticket,
            wait_left: None,
            minted_under: term,
            holds: true,
            gateway: gw,
            body_tokens: 0,
        };
        let in_force = engine.in_force();
        engine
            .under(&in_force)
            .for_ticket(ticket, gw)
            .decide_without_lease_beside(&asks, Some(&asker), now, None)
            .map(|(decision, _)| decision)
    };

    let mut first = ask_host().expect("first single fits");
    first.sent(Side::Single);
    let filler = ask_host().expect("second slot fills limit");
    let Decision::Queue(paid_ticket) = ask_controller(None, term1).expect("queues while full")
    else {
        panic!("expected queued paid ticket while worker is at limit");
    };
    drop(filler);
    let in_force = engine.in_force();
    assert!(engine.tickets.lead_taken(&*in_force, term3, now));
    drop(in_force);

    let (ended, ticket) = end_first_under_late_mark(engine, MODEL, members, first);

    let decision = ask_controller(Some(paid_ticket.ticket), term3).expect("paid arrival places");
    assert!(matches!(decision, Decision::Pick(_)), "{decision:?}");
    let third = assert_woke_and_placed(
        engine,
        MODEL,
        members,
        &ended,
        &ticket,
        "paid unticketed Booking::end_turn",
    );
    drop(third);
}

#[tokio::test]
async fn unticketed_sent_requests_booking_end_skips_unrelated_first_fit_workers_and_preserves_owes()
{
    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "rr": { "filter": ["healthy"], "pick": "round-robin" }
        },
        "admissions": {
            "send_count": {
                "load_limits": sent_requests_limits(),
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }]
                }
            },
            "mixed_ff": {
                "load_limits": {
                    "single": [{
                        "limit": 100,
                        "metrics": [
                            { "name": "sent.tokens", "multiplier": 1.0 },
                            { "name": "sent.in_flight", "multiplier": 25.0 }
                        ]
                    }]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{
                        "priority": -1,
                        "size": 8,
                        "timeout_ms": 5000,
                        "starvation_threshold_ms": 1000,
                        "order": "first-fit"
                    }]
                }
            }
        },
        "bindings": [
            { "match": { "model": "model-a" }, "profile": "rr", "admission": "send_count" },
            { "match": { "model": "model-b" }, "profile": "rr", "admission": "mixed_ff" }
        ]
    }))
    .expect("two-admission spec");
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load();
    let applied = AppliedSpec::validate_in(&spec, &catalog, &[]).expect("validates");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));

    let workers = pool(3);
    let members_a: &'static PublishedList =
        Box::leak(Box::new(PublishedList::new(Arc::from([Arc::clone(
            &workers[0],
        )]))));
    let members_b: &'static PublishedList = Box::leak(Box::new(PublishedList::new(Arc::from([
        Arc::clone(&workers[1]),
        Arc::clone(&workers[2]),
    ]))));
    let b_urls = [workers[1].url().to_owned(), workers[2].url().to_owned()];

    let place_a = || {
        engine.place(&PlaceRequest {
            priority: -100,
            ..PlaceRequest::of("model-a", WorkerLists::Single(members_a.lent()))
        })
    };
    let tokens40: Vec<u32> = (0..40).collect();
    let tokens60: Vec<u32> = (0..60).collect();
    let place_b = |tokens: &[u32]| {
        engine
            .place(&PlaceRequest {
                priority: -100,
                prompt: Prompt {
                    tokens: Some(tokens),
                    ..Prompt::NONE
                },
                ..PlaceRequest::of("model-b", WorkerLists::Single(members_b.lent()))
            })
            .map(Placement::kept)
    };

    let mut b0 = place_b(&tokens40).expect("b0 fits on worker 1");
    let g0 = b0.guard(None);
    let mut b1 = place_b(&tokens40).expect("b1 fits on worker 2");
    let g1 = b1.guard(None);
    let rx0 = place_b(&tokens40).expect("rx0 fills worker 1");
    let rx1 = place_b(&tokens40).expect("rx1 fills worker 2");
    let Err(Unplaced::Held(tb)) = place_b(&tokens60) else {
        panic!("60-token first-fit request must wait while both workers are full");
    };
    let mut turn_b = pin!(engine.turn(tb));
    let mut noop_cx = Context::from_waker(Waker::noop());
    assert!(turn_b.as_mut().poll(&mut noop_cx).is_pending());
    drop((rx0, rx1));
    assert!(
        turn_b.as_mut().poll(&mut noop_cx).is_pending(),
        "60-token first-fit waiter stays pending behind two partially free workers"
    );

    let b_reads = Arc::new(AtomicUsize::new(0));
    let b_reads_hook = Arc::clone(&b_reads);
    let _load_hook = on_worker_load(move |worker| {
        if b_urls.iter().any(|u| u == worker.url()) {
            b_reads_hook.fetch_add(1, Ordering::SeqCst);
        }
    });

    let mut first_a = place_a().expect("first model-a fits");
    first_a.sent(Side::Single);
    let (ended, ticket_a) = end_first_under_late_mark(engine, "model-a", members_a, first_a);

    b_reads.store(0, Ordering::SeqCst);
    let second_a = place_a().expect("unticketed second model-a fits");
    assert_eq!(
        b_reads.load(Ordering::SeqCst),
        0,
        "unticketed send-count Booking::end must not scan unrelated first-fit workers"
    );
    let third_a = assert_woke_and_placed(
        engine,
        "model-a",
        members_a,
        &ended,
        &ticket_a,
        "unticketed model-a Booking::end",
    );
    assert!(
        turn_b.as_mut().poll(&mut noop_cx).is_pending(),
        "unrelated first-fit waiter stays pending"
    );

    let doc = engine.in_force();
    let admitted = doc.spec.engine().admitted().expect("admitted");
    let room_b = Rooms::room(&*doc, "mixed_ff", "model-b", FIRST).expect("room_b");
    assert!(
        !admitted.takes_owed(),
        "model-a recheck must not leave shared Admitted::owes set"
    );
    drop((second_a, third_a));

    assert!(room_b.has_waiters(), "model-b waiter still stands");
    assert!(room_b.book(Part::default(), FIRST));
    room_b.unbook(FIRST);

    b_reads.store(0, Ordering::SeqCst);
    let fourth_a = place_a().expect("another unticketed model-a fits");
    assert_eq!(
        b_reads.load(Ordering::SeqCst),
        0,
        "unticketed Booking::end must not drain another room's owed wake or scan its workers"
    );
    assert!(
        admitted.takes_owed(),
        "pending shared Admitted::owes for another room must be preserved"
    );
    drop(fourth_a);

    let gw = GatewayId(22);
    let term1 = 1 << LeaseId::MINTED_UNDER;
    let term3 = 3 << LeaseId::MINTED_UNDER;
    let now = Instant::now();
    let ask_controller_a = |ticket: Option<u64>, term: u64| {
        let mut asks = Asks::of(stated(), Some(members_a));
        asks.request.facts.model = "model-a";
        asks.request.facts.priority = -100;
        let asker = Asker {
            ticket,
            wait_left: None,
            minted_under: term,
            holds: true,
            gateway: gw,
            body_tokens: 0,
        };
        let in_force = engine.in_force();
        engine
            .under(&in_force)
            .for_ticket(ticket, gw)
            .decide_without_lease_beside(&asks, Some(&asker), now, None)
            .map(|(decision, _)| decision)
    };
    let mut paid_first = place_a().expect("paid first model-a fits");
    paid_first.sent(Side::Single);
    let filler = place_a().expect("filler fills model-a limit");
    let Decision::Queue(paid_ticket) = ask_controller_a(None, term1).expect("queues while full")
    else {
        panic!("expected queued paid ticket on model-a");
    };
    drop(filler);
    assert!(engine.tickets.lead_taken(&*doc, term3, now));

    let rx0 = place_b(&tokens40).expect("rx0 refills worker 1 after lead_taken");
    let rx1 = place_b(&tokens40).expect("rx1 refills worker 2 after lead_taken");
    let Err(Unplaced::Held(tb2)) = place_b(&tokens60) else {
        panic!("60-token first-fit request must re-queue after lead_taken");
    };
    let mut turn_b2 = pin!(engine.turn(tb2));
    assert!(turn_b2.as_mut().poll(&mut noop_cx).is_pending());
    drop((rx0, rx1));
    assert!(turn_b2.as_mut().poll(&mut noop_cx).is_pending());
    assert!(
        room_b.has_waiters(),
        "model-b first-fit waiter must be live for paid unticketed check"
    );

    let (paid_ended, paid_ticket_a) =
        end_first_under_late_mark(engine, "model-a", members_a, paid_first);

    b_reads.store(0, Ordering::SeqCst);
    let decision = ask_controller_a(Some(paid_ticket.ticket), term3).expect("paid arrival places");
    assert!(matches!(decision, Decision::Pick(_)), "{decision:?}");
    assert_eq!(
        b_reads.load(Ordering::SeqCst),
        0,
        "paid unticketed Booking::end_turn must not scan unrelated first-fit workers"
    );
    let paid_third = assert_woke_and_placed(
        engine,
        "model-a",
        members_a,
        &paid_ended,
        &paid_ticket_a,
        "paid unticketed model-a Booking::end_turn",
    );
    assert!(
        !admitted.takes_owed(),
        "paid unticketed model-a recheck must not leave shared Admitted::owes set"
    );
    assert!(
        turn_b2.as_mut().poll(&mut noop_cx).is_pending(),
        "unrelated first-fit waiter stays pending across paid unticketed wake"
    );

    drop((paid_third, b0, b1, g0, g1, turn_b, turn_b2));
}
