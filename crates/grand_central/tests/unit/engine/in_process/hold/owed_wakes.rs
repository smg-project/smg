//! Owed wakes behind pair decisions, decode calls, unleased sends, and unticketed bookings.

use std::{
    cell::{Cell, RefCell},
    future::Future,
    pin::{pin, Pin},
    rc::Rc,
    sync::atomic::{AtomicBool, AtomicUsize, Ordering},
    task::{Context, Poll, Wake, Waker},
};

use smg_worker::identity::basic::WorkerLoadGuard;

use super::*;
use crate::{
    engine::{
        framework::admission::{
            at_the_unobservable_recheck,
            booked::{
                tests::{at_the_crossing, at_the_rejudge, released},
                DECODES,
            },
            on_worker_load, Part,
        },
        in_process::{
            hold::{step, Step},
            tickets::{tests::at_the_wake_one, Rooms},
        },
        records::worker_id,
    },
    tracking::{Placed, Placement},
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

fn end_first_under_late_mark_with(
    engine: &'static InProcess,
    model: &'static str,
    members: &'static PublishedList,
    mut first: Placement<'static>,
    after_file: impl FnOnce() + 'static,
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
            let filed = match engine.place(&req) {
                Err(Unplaced::Held(t)) => Some(t),
                _ => None,
            };
            after_file();
            filed
        },
    );
    (ended, ticket)
}

fn end_first_under_late_mark(
    engine: &'static InProcess,
    model: &'static str,
    members: &'static PublishedList,
    first: Placement<'static>,
) -> (Rc<Cell<bool>>, Rc<Cell<Option<Ticket>>>) {
    end_first_under_late_mark_with(engine, model, members, first, || {})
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
    let doc = engine.in_force();
    let admitted = doc.spec.engine().admitted().expect("admitted");
    assert!(
        !admitted.takes_owed(),
        "unticketed quiet recheck must not set shared Admitted::owes"
    );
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
    let doc = engine.in_force();
    let admitted = doc.spec.engine().admitted().expect("admitted");
    assert!(
        !admitted.takes_owed(),
        "paid unticketed quiet recheck must not set shared Admitted::owes"
    );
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
                            { "name": "candidate.in_flight", "multiplier": 25.0 }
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

    let doc = engine.in_force();
    let admitted = doc.spec.engine().admitted().expect("admitted");
    let room_b = Rooms::room(&*doc, "mixed_ff", "model-b", FIRST).expect("room_b");

    let mut first_a = place_a().expect("first model-a fits");
    first_a.sent(Side::Single);
    let room_b_hook = Arc::clone(&room_b);
    let (ended, ticket_a) =
        end_first_under_late_mark_with(engine, "model-a", members_a, first_a, move || {
            assert!(room_b_hook.has_waiters(), "model-b waiter still stands");
            assert!(room_b_hook.book(Part::default(), FIRST));
            room_b_hook.unbook(FIRST);
        });

    b_reads.store(0, Ordering::SeqCst);
    let second_a = place_a().expect("unticketed second model-a fits");
    assert_eq!(
        b_reads.load(Ordering::SeqCst),
        0,
        "unticketed send-count Booking::end must not scan unrelated first-fit workers"
    );
    assert!(
        admitted.takes_owed(),
        "pending shared Admitted::owes for another room must survive active unticketed wake"
    );
    assert!(
        !admitted.takes_owed(),
        "draining model-b's owed bit leaves shared Admitted::owes clear"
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
    drop((second_a, third_a));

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

    let room_b_paid = Arc::clone(&room_b);
    let (paid_ended, paid_ticket_a) =
        end_first_under_late_mark_with(engine, "model-a", members_a, paid_first, move || {
            assert!(room_b_paid.has_waiters(), "model-b waiter still stands");
            assert!(room_b_paid.book(Part::default(), FIRST));
            room_b_paid.unbook(FIRST);
        });

    b_reads.store(0, Ordering::SeqCst);
    let decision = ask_controller_a(Some(paid_ticket.ticket), term3).expect("paid arrival places");
    assert!(matches!(decision, Decision::Pick(_)), "{decision:?}");
    assert_eq!(
        b_reads.load(Ordering::SeqCst),
        0,
        "paid unticketed Booking::end_turn must not scan unrelated first-fit workers"
    );
    assert!(
        admitted.takes_owed(),
        "pending shared Admitted::owes for another room must survive active paid unticketed wake"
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
        turn_b2.as_mut().poll(&mut noop_cx).is_pending(),
        "unrelated first-fit waiter stays pending across paid unticketed wake"
    );

    drop((paid_third, b0, b1, g0, g1, turn_b, turn_b2));
}

fn queue_on_step(engine: &InProcess, pools: u8) -> Option<Ticket> {
    let doc = engine.in_force();
    let room = Rooms::room(&*doc, "batch", MODEL, pools).expect("admission room");
    let facts = RequestFacts {
        model: MODEL,
        priority: -100,
        ..RequestFacts::default()
    };
    let filed = match step(
        engine.under(&doc),
        &room,
        &facts,
        pools,
        None,
        None,
        Instant::now(),
        true,
    ) {
        Step::Answer(Decision::Queue(q)) => Some(Ticket {
            id: q.ticket,
            max_wait_micros: q.max_wait_micros,
        }),
        _ => None,
    };
    filed
}

fn end_first_under_late_mark_step(
    engine: &'static InProcess,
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
        move || queue_on_step(engine, FIRST),
    );
    (ended, ticket)
}

fn unobservable_in_flight_fixture() -> (
    &'static InProcess,
    Arc<dyn Worker>,
    Arc<dyn Worker>,
    &'static PublishedList,
    &'static PublishedList,
) {
    let limits = json!({
        "single": [
            { "limit": 2, "metrics": [{ "name": "sent.requests" }] },
            { "limit": 2, "metrics": [{ "name": "candidate.in_flight" }] },
        ]
    });
    let spec = holding(stock("round_robin"), 1, limits, 8);
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load();
    let applied = AppliedSpec::validate_in(&spec, &catalog, &[]).expect("validates");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));
    let raw = pool(2);
    let w0 = smg_worker::test_support::without_runtime_state(Arc::clone(&raw[0]));
    let w1 = smg_worker::test_support::without_runtime_state(Arc::clone(&raw[1]));
    let both: &'static PublishedList = Box::leak(Box::new(PublishedList::new(Arc::from([
        Arc::clone(&w0),
        Arc::clone(&w1),
    ]))));
    let only_w0: &'static PublishedList =
        Box::leak(Box::new(PublishedList::new(Arc::from([Arc::clone(&w0)]))));
    (engine, w0, w1, both, only_w0)
}

#[tokio::test]
async fn unticketed_sent_in_flight_booking_end_revalidates_only_reopened_unobservable_member() {
    let (engine, w0, w1, both, only_w0) = unobservable_in_flight_fixture();
    let w0_url = w0.url().to_owned();
    let w1_url = w1.url().to_owned();
    let place_on = |worker: &Arc<dyn Worker>| {
        let admits = |candidate: &dyn Worker| candidate.url() == worker.url();
        engine
            .place(&PlaceRequest {
                admits: Some(&admits),
                ..request(-100, 0, None, WorkerLists::Single(both.lent()))
            })
            .map(Placement::kept)
    };

    let mut w1_s1 = place_on(&w1).expect("w1 first fits");
    w1_s1.sent(Side::Single);
    let mut w1_s2 = place_on(&w1).expect("w1 second fills limit");
    w1_s2.sent(Side::Single);

    let w0_reads = Arc::new(AtomicUsize::new(0));
    let w1_reads = Arc::new(AtomicUsize::new(0));
    let saw_file_locked = Arc::new(AtomicBool::new(false));
    let w0_reads_hook = Arc::clone(&w0_reads);
    let w1_reads_hook = Arc::clone(&w1_reads);
    let locked_hook = Arc::clone(&saw_file_locked);
    let _load_hook = on_worker_load(move |worker| {
        if worker.url() == w0_url {
            w0_reads_hook.fetch_add(1, Ordering::SeqCst);
            if engine.tickets.file_locked() {
                locked_hook.store(true, Ordering::SeqCst);
            }
        } else if worker.url() == w1_url {
            w1_reads_hook.fetch_add(1, Ordering::SeqCst);
            if engine.tickets.file_locked() {
                locked_hook.store(true, Ordering::SeqCst);
            }
        }
    });

    let arm_wake_counters = || {
        let wake_entered = Arc::new(AtomicUsize::new(0));
        let full_scans = Arc::new(AtomicUsize::new(0));
        let entered_hook = Arc::clone(&wake_entered);
        let scans_hook = Arc::clone(&full_scans);
        let w0_zero = Arc::clone(&w0_reads);
        let w1_zero = Arc::clone(&w1_reads);
        let locked_zero = Arc::clone(&saw_file_locked);
        at_the_wake_one(move || {
            entered_hook.fetch_add(1, Ordering::SeqCst);
            w0_zero.store(0, Ordering::SeqCst);
            w1_zero.store(0, Ordering::SeqCst);
            locked_zero.store(false, Ordering::SeqCst);
            scans_hook.store(0, Ordering::SeqCst);
            let scans_inner = Arc::clone(&scans_hook);
            at_the_unobservable_recheck(move |_| {
                scans_inner.fetch_add(1, Ordering::SeqCst);
            });
        });
        (wake_entered, full_scans)
    };

    let mut first = place_on(&w0).expect("w0 first fits");
    first.sent(Side::Single);
    let (ended, ticket) = end_first_under_late_mark_step(engine, first);
    let (wake_entered, full_scans) = arm_wake_counters();

    let second = place_on(&w0).expect("unticketed second on w0 fits");
    assert_eq!(
        wake_entered.load(Ordering::SeqCst),
        1,
        "unticketed Booking::end must enter scoped wake"
    );
    assert_eq!(
        full_scans.load(Ordering::SeqCst),
        0,
        "unticketed Booking::end must not run a full-room unobservable refresh"
    );
    assert_eq!(
        w1_reads.load(Ordering::SeqCst),
        0,
        "unticketed Booking::end must not read unrelated unobservable workers in the same room"
    );
    assert!(
        w0_reads.load(Ordering::SeqCst) > 0,
        "unticketed Booking::end must revalidate the reopened unobservable member by key"
    );
    assert!(
        !saw_file_locked.load(Ordering::SeqCst),
        "unticketed Booking::end keyed worker reads must run with Tickets::file unlocked"
    );
    let doc = engine.in_force();
    let admitted = doc.spec.engine().admitted().expect("admitted");
    assert!(
        !admitted.takes_owed(),
        "key-based unobservable revalidation must not set shared Admitted::owes"
    );
    let third = assert_woke_and_placed(
        engine,
        MODEL,
        both,
        &ended,
        &ticket,
        "unticketed unobservable Booking::end",
    );
    drop((second, third));

    let gw = GatewayId(23);
    let term1 = 1 << LeaseId::MINTED_UNDER;
    let term3 = 3 << LeaseId::MINTED_UNDER;
    let now = Instant::now();
    let ask_controller = |ticket: Option<u64>, term: u64| {
        let mut asks = Asks::of(stated(), Some(only_w0));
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

    let mut paid_first = place_on(&w0).expect("paid first on w0 fits");
    paid_first.sent(Side::Single);
    let filler = place_on(&w0).expect("filler fills w0 limit");
    let Decision::Queue(paid_ticket) = ask_controller(None, term1).expect("queues while full")
    else {
        panic!("expected queued paid ticket while both workers are at limit");
    };
    drop(filler);
    assert!(engine.tickets.lead_taken(&*doc, term3, now));

    let (paid_ended, paid_ticket_a) = end_first_under_late_mark_step(engine, paid_first);
    let (paid_entered, paid_scans) = arm_wake_counters();

    let decision = ask_controller(Some(paid_ticket.ticket), term3).expect("paid arrival places");
    assert!(matches!(decision, Decision::Pick(_)), "{decision:?}");
    assert_eq!(
        paid_entered.load(Ordering::SeqCst),
        1,
        "paid unticketed Booking::end_turn must enter scoped wake"
    );
    assert_eq!(
        paid_scans.load(Ordering::SeqCst),
        0,
        "paid unticketed Booking::end_turn must not run a full-room unobservable refresh"
    );
    assert_eq!(
        w1_reads.load(Ordering::SeqCst),
        0,
        "paid unticketed Booking::end_turn must not read unrelated unobservable workers"
    );
    assert!(
        w0_reads.load(Ordering::SeqCst) > 0,
        "paid unticketed Booking::end_turn must revalidate the reopened unobservable member by key"
    );
    assert!(
        !saw_file_locked.load(Ordering::SeqCst),
        "paid unticketed Booking::end_turn keyed worker reads must run with Tickets::file unlocked"
    );
    assert!(
        !admitted.takes_owed(),
        "paid key-based unobservable revalidation must not set shared Admitted::owes"
    );
    let paid_third = assert_woke_and_placed(
        engine,
        MODEL,
        both,
        &paid_ended,
        &paid_ticket_a,
        "paid unticketed unobservable Booking::end_turn",
    );
    drop((paid_third, w1_s1, w1_s2));
}

#[tokio::test]
async fn unticketed_sent_in_flight_booking_end_blocks_stale_wake_when_reopened_member_refills() {
    let (engine, w0, w1, both, _) = unobservable_in_flight_fixture();
    let w0_url = w0.url().to_owned();
    let w1_url = w1.url().to_owned();
    let place_on = |worker: &Arc<dyn Worker>| {
        let admits = |candidate: &dyn Worker| candidate.url() == worker.url();
        engine
            .place(&PlaceRequest {
                admits: Some(&admits),
                ..request(-100, 0, None, WorkerLists::Single(both.lent()))
            })
            .map(Placement::kept)
    };

    let mut w1_s1 = place_on(&w1).expect("w1 first fits");
    w1_s1.sent(Side::Single);
    let mut w1_s2 = place_on(&w1).expect("w1 second fills limit");
    w1_s2.sent(Side::Single);

    let w1_reads = Arc::new(AtomicUsize::new(0));
    let saw_file_locked = Arc::new(AtomicBool::new(false));
    let w1_reads_hook = Arc::clone(&w1_reads);
    let locked_hook = Arc::clone(&saw_file_locked);
    let _load_hook = on_worker_load(move |worker| {
        if worker.url() == w1_url {
            w1_reads_hook.fetch_add(1, Ordering::SeqCst);
        }
        if (worker.url() == w0_url || worker.url() == w1_url) && engine.tickets.file_locked() {
            locked_hook.store(true, Ordering::SeqCst);
        }
    });

    let mut first = place_on(&w0).expect("w0 first fits");
    first.sent(Side::Single);
    let (ended, ticket) = end_first_under_late_mark_step(engine, first);

    let wake_entered = Arc::new(AtomicUsize::new(0));
    let full_scans = Arc::new(AtomicUsize::new(0));
    let g_race: Arc<parking_lot::Mutex<Option<WorkerLoadGuard>>> =
        Arc::new(parking_lot::Mutex::new(None));
    let entered_hook = Arc::clone(&wake_entered);
    let scans_hook = Arc::clone(&full_scans);
    let w1_zero = Arc::clone(&w1_reads);
    let locked_zero = Arc::clone(&saw_file_locked);
    let g_race_hook = Arc::clone(&g_race);
    let w0_hook = Arc::clone(&w0);
    at_the_wake_one(move || {
        entered_hook.fetch_add(1, Ordering::SeqCst);
        w1_zero.store(0, Ordering::SeqCst);
        locked_zero.store(false, Ordering::SeqCst);
        scans_hook.store(0, Ordering::SeqCst);
        let scans_inner = Arc::clone(&scans_hook);
        at_the_unobservable_recheck(move |_| {
            scans_inner.fetch_add(1, Ordering::SeqCst);
        });
        let guard = Placed::from(Arc::clone(&w0_hook)).guard(None);
        *g_race_hook.lock() = Some(guard);
    });

    let second = place_on(&w0).expect("unticketed second on w0 fits");
    assert!(ended.get(), "first send ended during crossing");
    assert_eq!(wake_entered.load(Ordering::SeqCst), 1);
    assert!(
        g_race.lock().is_some(),
        "classic guard must be acquired before scoped wake locks file"
    );
    assert_eq!(full_scans.load(Ordering::SeqCst), 0);
    assert_eq!(
        w1_reads.load(Ordering::SeqCst),
        0,
        "revalidating w0 must not read unrelated unobservable worker w1"
    );
    assert!(
        !saw_file_locked.load(Ordering::SeqCst),
        "key-based unobservable revalidation must release Tickets::file before reading workers"
    );

    let ticket = ticket
        .take()
        .expect("ticket must be filed while late overload mark stands");
    let mut turn = pin!(engine.turn(ticket));
    let mut noop_cx = Context::from_waker(Waker::noop());
    assert!(
        turn.as_mut().poll(&mut noop_cx).is_pending(),
        "key-based revalidation off the ticket lock must observe racing guard on w0 and hold ticket at 2/2"
    );

    drop(g_race.lock().take());
    engine.sweep(Instant::now());
    assert_eq!(turn.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));
    let third = engine
        .place(&request(
            -100,
            0,
            Some(ticket),
            WorkerLists::Single(both.lent()),
        ))
        .expect("ticket places once racing guard drops");
    drop((second, third, w1_s1, w1_s2));
}

#[tokio::test]
async fn unticketed_sent_in_flight_booking_end_excludes_unverified_unobservable_capacity_against_outstanding_turn(
) {
    let (engine, w0, w1, both, _) = unobservable_in_flight_fixture();
    let w0_url = w0.url().to_owned();
    let w1_url = w1.url().to_owned();
    let place_on = |worker: &Arc<dyn Worker>| {
        let admits = |candidate: &dyn Worker| candidate.url() == worker.url();
        engine
            .place(&PlaceRequest {
                admits: Some(&admits),
                ..request(-100, 0, None, WorkerLists::Single(both.lent()))
            })
            .map(Placement::kept)
    };

    let mut first = place_on(&w0).expect("w0 first fits");
    first.sent(Side::Single);
    let fill_w0 = place_on(&w0).expect("w0 temp fill");
    let fill_w1_a = place_on(&w1).expect("w1 temp fill a");
    let fill_w1_b = place_on(&w1).expect("w1 temp fill b");
    let Err(Unplaced::Held(t1)) =
        engine.place(&request(-100, 0, None, WorkerLists::Single(both.lent())))
    else {
        panic!("expected t1 to queue while both workers are at limit");
    };
    drop((fill_w1_a, fill_w1_b));
    let mut t1_turn = pin!(engine.turn(t1));
    let mut noop_cx = Context::from_waker(Waker::noop());
    assert_eq!(
        t1_turn.as_mut().poll(&mut noop_cx),
        Poll::Ready(Turn::Now),
        "t1 holds the single outstanding turn against w1"
    );
    drop(fill_w0);

    let w0_reads = Arc::new(AtomicUsize::new(0));
    let w1_reads = Arc::new(AtomicUsize::new(0));
    let saw_file_locked = Arc::new(AtomicBool::new(false));
    let w0_reads_hook = Arc::clone(&w0_reads);
    let w1_reads_hook = Arc::clone(&w1_reads);
    let locked_hook = Arc::clone(&saw_file_locked);
    let _load_hook = on_worker_load(move |worker| {
        if worker.url() == w0_url {
            w0_reads_hook.fetch_add(1, Ordering::SeqCst);
            if engine.tickets.file_locked() {
                locked_hook.store(true, Ordering::SeqCst);
            }
        } else if worker.url() == w1_url {
            w1_reads_hook.fetch_add(1, Ordering::SeqCst);
            if engine.tickets.file_locked() {
                locked_hook.store(true, Ordering::SeqCst);
            }
        }
    });

    let g_w0: Arc<parking_lot::Mutex<Option<WorkerLoadGuard>>> =
        Arc::new(parking_lot::Mutex::new(None));
    let g_w0_cross = Arc::clone(&g_w0);
    let w0_cross = Arc::clone(&w0);
    let ended = Rc::new(Cell::new(false));
    let mark_ended = Rc::clone(&ended);
    let t2_cell = late_mark_with(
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
            *g_w0_cross.lock() = Some(Placed::from(w0_cross).guard(None));
            mark_ended.set(true);
        },
        move || queue_on_step(engine, FIRST),
    );

    let wake_entered = Arc::new(AtomicUsize::new(0));
    let full_scans = Arc::new(AtomicUsize::new(0));
    let g_w1: Arc<parking_lot::Mutex<Vec<WorkerLoadGuard>>> =
        Arc::new(parking_lot::Mutex::new(Vec::new()));
    let entered_hook = Arc::clone(&wake_entered);
    let scans_hook = Arc::clone(&full_scans);
    let w0_zero = Arc::clone(&w0_reads);
    let w1_zero = Arc::clone(&w1_reads);
    let locked_zero = Arc::clone(&saw_file_locked);
    let g_w0_wake = Arc::clone(&g_w0);
    let g_w1_wake = Arc::clone(&g_w1);
    let w1_wake = Arc::clone(&w1);
    at_the_wake_one(move || {
        entered_hook.fetch_add(1, Ordering::SeqCst);
        w0_zero.store(0, Ordering::SeqCst);
        w1_zero.store(0, Ordering::SeqCst);
        locked_zero.store(false, Ordering::SeqCst);
        scans_hook.store(0, Ordering::SeqCst);
        let scans_inner = Arc::clone(&scans_hook);
        at_the_unobservable_recheck(move |_| {
            scans_inner.fetch_add(1, Ordering::SeqCst);
        });
        let mut guards = g_w1_wake.lock();
        guards.push(Placed::from(Arc::clone(&w1_wake)).guard(None));
        guards.push(Placed::from(Arc::clone(&w1_wake)).guard(None));
        drop(g_w0_wake.lock().take());
    });

    let second = place_on(&w0).expect("unticketed second on w0 fits");
    assert!(ended.get(), "first send ended during crossing");
    assert_eq!(wake_entered.load(Ordering::SeqCst), 1);
    assert_eq!(full_scans.load(Ordering::SeqCst), 0);
    assert_eq!(w1_reads.load(Ordering::SeqCst), 0);
    assert!(w0_reads.load(Ordering::SeqCst) > 0);
    assert!(!saw_file_locked.load(Ordering::SeqCst));

    let t2 = t2_cell
        .take()
        .expect("t2 must queue behind t1's outstanding turn");
    let mut t2_turn = pin!(engine.turn(t2));
    assert!(
        t2_turn.as_mut().poll(&mut noop_cx).is_pending(),
        "partial refresh of w0 must not grant a second FIFO turn for one available worker while t1 is outstanding"
    );

    engine.tickets.woken(&*engine.in_force(), Instant::now());
    assert!(
        t2_turn.as_mut().poll(&mut noop_cx).is_pending(),
        "non-refresh wake_owed must keep unverified unobservable capacity excluded until reconciliation"
    );
    assert_eq!(full_scans.load(Ordering::SeqCst), 0);
    assert_eq!(w1_reads.load(Ordering::SeqCst), 0);

    engine.sweep(Instant::now());
    assert!(
        t2_turn.as_mut().poll(&mut noop_cx).is_pending(),
        "off-path sweep debits full w1 and keeps t2 pending while only w0 is free"
    );

    drop(g_w1.lock().pop());
    engine.sweep(Instant::now());
    assert_eq!(
        t2_turn.as_mut().poll(&mut noop_cx),
        Poll::Ready(Turn::Now),
        "t2 wakes once a second worker genuinely opens"
    );
    let p1 = engine
        .place(&request(
            -100,
            0,
            Some(t1),
            WorkerLists::Single(both.lent()),
        ))
        .expect("t1 places");
    let p2 = engine
        .place(&request(
            -100,
            0,
            Some(t2),
            WorkerLists::Single(both.lent()),
        ))
        .expect("t2 places");
    drop((second, p1, p2, g_w1));
}

#[tokio::test]
async fn unticketed_pair_decode_only_reopen_revalidates_paired_unobservable_prefill() {
    let limits = json!({
        "prefill": [{ "limit": 3, "metrics": [{ "name": "candidate.in_flight" }] }],
        "decode": [
            { "limit": 2, "metrics": [{ "name": "sent.requests" }] },
            { "limit": 1000, "metrics": [{ "name": "sent.tokens" }] },
        ],
    });
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let mut spec = holding(presets, 1, limits, 8);
    spec.plans.pd_pair.decode = DecodePick::AfterPrefill;
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load();
    let applied = AppliedSpec::validate_in(&spec, &catalog, &[]).expect("validates");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));

    let p0 = smg_worker::test_support::without_runtime_state(
        side("prefill", WorkerType::Prefill, 1)[0].clone(),
    );
    let d0 = side("decode", WorkerType::Decode, 1)[0].clone();
    let p0_url = p0.url().to_owned();
    let sides: &'static Sides = Box::leak(Box::new(Sides {
        published: [
            PublishedList::new(Arc::from([Arc::clone(&p0)])),
            PublishedList::new(Arc::from([Arc::clone(&d0)])),
        ],
        classes: PartnerClasses::number(1, [&[0_u32][..], &[0][..]]),
    }));

    let mut first = engine
        .place(&sides.request(true))
        .expect("first pair fits")
        .kept();
    first.sent(Side::Decode);
    let first_slot = Rc::new(RefCell::new(Some(first)));
    let first_end = Rc::clone(&first_slot);

    let p0_reads = Arc::new(AtomicUsize::new(0));
    let saw_file_locked = Arc::new(AtomicBool::new(false));
    let p0_reads_hook = Arc::clone(&p0_reads);
    let locked_hook = Arc::clone(&saw_file_locked);
    let _load_hook = on_worker_load(move |worker| {
        if worker.url() == p0_url {
            p0_reads_hook.fetch_add(1, Ordering::SeqCst);
            if engine.tickets.file_locked() {
                locked_hook.store(true, Ordering::SeqCst);
            }
        }
    });

    let ended = Rc::new(Cell::new(false));
    let mark_ended = Rc::clone(&ended);
    let d0_served = worker_id(d0.as_ref());
    let ticket = late_mark_with(
        move || {
            if let Some(first) = first_end.borrow_mut().as_mut() {
                first.ended(
                    Side::Decode,
                    Outcome {
                        side: Side::Decode,
                        served: d0_served,
                        status: 200,
                        class: TransportClass::Ok,
                        ttft_micros: 0,
                        duration_micros: 0,
                        tokens_in: 1,
                        tokens_out: 1,
                        tokens_cached: 0,
                    },
                );
            }
            mark_ended.set(true);
        },
        move || queue_on_step(engine, FIRST | DECODES),
    );

    let wake_entered = Arc::new(AtomicUsize::new(0));
    let full_scans = Arc::new(AtomicUsize::new(0));
    let g_p0: Arc<parking_lot::Mutex<Option<WorkerLoadGuard>>> =
        Arc::new(parking_lot::Mutex::new(None));
    let entered_hook = Arc::clone(&wake_entered);
    let scans_hook = Arc::clone(&full_scans);
    let p0_zero = Arc::clone(&p0_reads);
    let locked_zero = Arc::clone(&saw_file_locked);
    let g_p0_hook = Arc::clone(&g_p0);
    let p0_hook = Arc::clone(&p0);
    at_the_wake_one(move || {
        entered_hook.fetch_add(1, Ordering::SeqCst);
        p0_zero.store(0, Ordering::SeqCst);
        locked_zero.store(false, Ordering::SeqCst);
        scans_hook.store(0, Ordering::SeqCst);
        let scans_inner = Arc::clone(&scans_hook);
        at_the_unobservable_recheck(move |_| {
            scans_inner.fetch_add(1, Ordering::SeqCst);
        });
        *g_p0_hook.lock() = Some(Placed::from(p0_hook).guard(None));
    });

    let second = engine
        .place(&sides.request(true))
        .expect("second pair fits");
    assert!(ended.get(), "first decode send ended during crossing");
    assert_eq!(wake_entered.load(Ordering::SeqCst), 1);
    assert_eq!(full_scans.load(Ordering::SeqCst), 0);

    let ticket = ticket
        .take()
        .expect("pair ticket must queue while decode late mark stands");
    let mut turn = pin!(engine.turn(ticket));
    let mut noop_cx = Context::from_waker(Waker::noop());
    assert!(
        turn.as_mut().poll(&mut noop_cx).is_pending(),
        "decode-only reopen must observe classic guard filling sole prefill and hold pair ticket at 3/3"
    );
    assert!(
        p0_reads.load(Ordering::SeqCst) > 0,
        "decode-only reopen must revalidate the paired prefill even when prefill stayed below limit"
    );
    assert!(
        !saw_file_locked.load(Ordering::SeqCst),
        "paired prefill revalidation must run with Tickets::file unlocked"
    );

    drop(g_p0.lock().take());
    engine.sweep(Instant::now());
    assert_eq!(turn.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));
    let third = engine
        .place(&PlaceRequest {
            ticket: Some(ticket),
            ..sides.request(true)
        })
        .expect("pair ticket places once prefill guard drops");
    drop((first_slot, second, third));
}

#[tokio::test]
async fn unticketed_pair_decode_reopen_defers_unverified_runtime_less_prefill_to_reconciliation() {
    let limits = json!({
        "prefill": [{ "limit": 3, "metrics": [{ "name": "candidate.in_flight" }] }],
        "decode": [
            { "limit": 2, "metrics": [{ "name": "sent.requests" }] },
            { "limit": 1000, "metrics": [{ "name": "sent.tokens" }] },
        ],
    });
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let mut spec = holding(presets, 1, limits, 8);
    spec.plans.pd_pair.decode = DecodePick::AfterPrefill;
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load();
    let applied = AppliedSpec::validate_in(&spec, &catalog, &[]).expect("validates");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));

    let p0 = smg_worker::test_support::without_runtime_state(
        side("prefill", WorkerType::Prefill, 1)[0].clone(),
    );
    let p1 = smg_worker::test_support::without_runtime_state(
        side("prefill_2", WorkerType::Prefill, 1)[0].clone(),
    );
    let d0 = side("decode", WorkerType::Decode, 1)[0].clone();
    let p0_url = p0.url().to_owned();
    let p1_url = p1.url().to_owned();
    let d0_url = d0.url().to_owned();
    let sides: &'static Sides = Box::leak(Box::new(Sides {
        published: [
            PublishedList::new(Arc::from([Arc::clone(&p0), Arc::clone(&p1)])),
            PublishedList::new(Arc::from([Arc::clone(&d0)])),
        ],
        classes: PartnerClasses::number(1, [&[0_u32][..], &[0][..]]),
    }));

    let pin_p0 = |w: &dyn Worker| w.url() == p0_url || w.url() == d0_url;
    let mut fill_p0 = engine
        .place(&PlaceRequest {
            admits: Some(&pin_p0),
            ..sides.request(true)
        })
        .expect("fill p0 fits")
        .kept();
    fill_p0.sent(Side::Decode);
    let fill_slot = Rc::new(RefCell::new(Some(fill_p0)));
    let fill_end = Rc::clone(&fill_slot);

    let p1_reads = Arc::new(AtomicUsize::new(0));
    let saw_file_locked = Arc::new(AtomicBool::new(false));
    let p1_reads_hook = Arc::clone(&p1_reads);
    let locked_hook = Arc::clone(&saw_file_locked);
    let p0_url_hook = p0_url.clone();
    let _load_hook = on_worker_load(move |worker| {
        if worker.url() == p1_url {
            p1_reads_hook.fetch_add(1, Ordering::SeqCst);
            if engine.tickets.file_locked() {
                locked_hook.store(true, Ordering::SeqCst);
            }
        } else if worker.url() == p0_url_hook && engine.tickets.file_locked() {
            locked_hook.store(true, Ordering::SeqCst);
        }
    });

    let ended = Rc::new(Cell::new(false));
    let mark_ended = Rc::clone(&ended);
    let d0_served = worker_id(d0.as_ref());
    let ticket = late_mark_with(
        move || {
            if let Some(fill) = fill_end.borrow_mut().as_mut() {
                fill.ended(
                    Side::Decode,
                    Outcome {
                        side: Side::Decode,
                        served: d0_served,
                        status: 200,
                        class: TransportClass::Ok,
                        ttft_micros: 0,
                        duration_micros: 0,
                        tokens_in: 1,
                        tokens_out: 1,
                        tokens_cached: 0,
                    },
                );
            }
            mark_ended.set(true);
        },
        move || queue_on_step(engine, FIRST | DECODES),
    );

    let wake_entered = Arc::new(AtomicUsize::new(0));
    let full_scans = Arc::new(AtomicUsize::new(0));
    let scan_saw_file_locked = Arc::new(AtomicBool::new(false));
    let g_p0: Arc<parking_lot::Mutex<Option<WorkerLoadGuard>>> =
        Arc::new(parking_lot::Mutex::new(None));
    let entered_hook = Arc::clone(&wake_entered);
    let scans_hook = Arc::clone(&full_scans);
    let scan_locked_hook = Arc::clone(&scan_saw_file_locked);
    let p1_zero = Arc::clone(&p1_reads);
    let locked_zero = Arc::clone(&saw_file_locked);
    let g_p0_hook = Arc::clone(&g_p0);
    let p0_hook = Arc::clone(&p0);
    at_the_wake_one(move || {
        entered_hook.fetch_add(1, Ordering::SeqCst);
        p1_zero.store(0, Ordering::SeqCst);
        locked_zero.store(false, Ordering::SeqCst);
        scans_hook.store(0, Ordering::SeqCst);
        scan_locked_hook.store(false, Ordering::SeqCst);
        let scans_inner = Arc::clone(&scans_hook);
        let scan_locked_inner = Arc::clone(&scan_locked_hook);
        at_the_unobservable_recheck(move |_| {
            scans_inner.fetch_add(1, Ordering::SeqCst);
            if engine.tickets.file_locked() {
                scan_locked_inner.store(true, Ordering::SeqCst);
            }
        });
        *g_p0_hook.lock() = Some(Placed::from(p0_hook).guard(None));
    });

    let first = engine
        .place(&PlaceRequest {
            admits: Some(&pin_p0),
            ..sides.request(true)
        })
        .expect("first pair on P0 + D0 fits");
    assert!(ended.get(), "fill_p0 decode send ended during crossing");
    assert_eq!(wake_entered.load(Ordering::SeqCst), 1);

    let ticket = ticket
        .take()
        .expect("pair ticket must queue while decode late mark stands");
    let mut turn = pin!(engine.turn(ticket));
    let mut noop_cx = Context::from_waker(Waker::noop());
    assert!(
        turn.as_mut().poll(&mut noop_cx).is_pending(),
        "keyed wake must defer unchecked runtime-less prefill P1 to reconciliation even at out == 0"
    );
    assert_eq!(
        full_scans.load(Ordering::SeqCst),
        0,
        "keyed wake must not run a full-room scan on unticketed Booking::end"
    );
    assert_eq!(
        p1_reads.load(Ordering::SeqCst),
        0,
        "keyed wake must not scan unrelated runtime-less prefill p1"
    );
    assert!(
        !scan_saw_file_locked.load(Ordering::SeqCst) && !saw_file_locked.load(Ordering::SeqCst),
        "keyed prefill revalidation must run with Tickets::file unlocked"
    );

    engine.sweep(Instant::now());
    assert_eq!(
        turn.as_mut().poll(&mut noop_cx),
        Poll::Ready(Turn::Now),
        "off-path reconciliation verifies P1 is open and wakes the deferred pair ticket"
    );

    let third = engine
        .place(&PlaceRequest {
            ticket: Some(ticket),
            ..sides.request(true)
        })
        .expect("pair ticket places on free runtime-less p1 + d0");
    drop((fill_slot, first, third, g_p0));
}

#[tokio::test]
async fn unticketed_pair_decode_only_reopen_preserves_observable_prefill_capacity_past_full_unobservable_prefills(
) {
    let limits = json!({
        "prefill": [{ "limit": 3, "metrics": [{ "name": "candidate.in_flight" }] }],
        "decode": [
            { "limit": 2, "metrics": [{ "name": "sent.requests" }] },
            { "limit": 1000, "metrics": [{ "name": "sent.tokens" }] },
        ],
    });
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let mut spec = holding(presets, 1, limits, 8);
    spec.plans.pd_pair.decode = DecodePick::AfterPrefill;
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load();
    let applied = AppliedSpec::validate_in(&spec, &catalog, &[]).expect("validates");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));

    let prefills = side("prefill", WorkerType::Prefill, 4);
    let p0 = smg_worker::test_support::without_runtime_state(prefills[0].clone());
    let p1 = smg_worker::test_support::without_runtime_state(prefills[1].clone());
    let p2 = prefills[2].clone();
    let p3 = prefills[3].clone();
    let decodes = side("decode", WorkerType::Decode, 2);
    let d0 = decodes[0].clone();
    let d1 = decodes[1].clone();
    let p0_url = p0.url().to_owned();
    let p1_url = p1.url().to_owned();
    let p2_url = p2.url().to_owned();
    let d0_url = d0.url().to_owned();
    let d1_url = d1.url().to_owned();
    let sides: &'static Sides = Box::leak(Box::new(Sides {
        published: [
            PublishedList::new(Arc::from([
                Arc::clone(&p0),
                Arc::clone(&p1),
                Arc::clone(&p2),
                Arc::clone(&p3),
            ])),
            PublishedList::new(Arc::from([Arc::clone(&d0), Arc::clone(&d1)])),
        ],
        classes: PartnerClasses::number(
            2,
            [&[0_u32, 1][..], &[0, 1][..], &[0, 1][..], &[0, 1][..]],
        ),
    }));

    let pin_p0_d0 = |w: &dyn Worker| w.url() == p0_url || w.url() == d0_url;
    let pin_p2_d0 = |w: &dyn Worker| w.url() == p2_url || w.url() == d0_url;
    let pin_p2_d1 = |w: &dyn Worker| w.url() == p2_url || w.url() == d1_url;

    let mut fill_p0 = engine
        .place(&PlaceRequest {
            admits: Some(&pin_p0_d0),
            ..sides.request(true)
        })
        .expect("fill p0 + d0 fits")
        .kept();
    fill_p0.sent(Side::Decode);

    let g_p1 = [
        Placed::from(Arc::clone(&p1)).guard(None),
        Placed::from(Arc::clone(&p1)).guard(None),
        Placed::from(Arc::clone(&p1)).guard(None),
    ];
    engine.sweep(Instant::now());

    let fill_d0 = engine
        .place(&PlaceRequest {
            admits: Some(&pin_p2_d0),
            ..sides.request(true)
        })
        .expect("fill d0 second slot");
    let fill_d1_a = engine
        .place(&PlaceRequest {
            admits: Some(&pin_p2_d1),
            ..sides.request(true)
        })
        .expect("fill d1 first slot");
    let fill_d1_b = engine
        .place(&PlaceRequest {
            admits: Some(&pin_p2_d1),
            ..sides.request(true)
        })
        .expect("fill d1 second slot");
    let Err(Unplaced::Held(t1)) = engine.place(&sides.request(true)) else {
        panic!("expected t1 to queue while both decodes are full");
    };
    drop((fill_d0, fill_d1_a, fill_d1_b));
    let mut t1_turn = pin!(engine.turn(t1));
    let mut noop_cx = Context::from_waker(Waker::noop());
    assert_eq!(
        t1_turn.as_mut().poll(&mut noop_cx),
        Poll::Ready(Turn::Now),
        "t1 holds one outstanding pair turn"
    );

    let fill_slot = Rc::new(RefCell::new(Some(fill_p0)));
    let fill_end = Rc::clone(&fill_slot);
    let p1_reads = Arc::new(AtomicUsize::new(0));
    let saw_file_locked = Arc::new(AtomicBool::new(false));
    let p1_reads_hook = Arc::clone(&p1_reads);
    let locked_hook = Arc::clone(&saw_file_locked);
    let p0_url_hook = p0_url.clone();
    let _load_hook = on_worker_load(move |worker| {
        if worker.url() == p1_url {
            p1_reads_hook.fetch_add(1, Ordering::SeqCst);
            if engine.tickets.file_locked() {
                locked_hook.store(true, Ordering::SeqCst);
            }
        } else if worker.url() == p0_url_hook && engine.tickets.file_locked() {
            locked_hook.store(true, Ordering::SeqCst);
        }
    });

    let ended = Rc::new(Cell::new(false));
    let mark_ended = Rc::clone(&ended);
    let d0_served = worker_id(d0.as_ref());
    let t2_cell = late_mark_with(
        move || {
            if let Some(fill) = fill_end.borrow_mut().as_mut() {
                fill.ended(
                    Side::Decode,
                    Outcome {
                        side: Side::Decode,
                        served: d0_served,
                        status: 200,
                        class: TransportClass::Ok,
                        ttft_micros: 0,
                        duration_micros: 0,
                        tokens_in: 1,
                        tokens_out: 1,
                        tokens_cached: 0,
                    },
                );
            }
            mark_ended.set(true);
        },
        move || queue_on_step(engine, FIRST | DECODES),
    );

    let wake_entered = Arc::new(AtomicUsize::new(0));
    let full_scans = Arc::new(AtomicUsize::new(0));
    let g_p0: Arc<parking_lot::Mutex<Option<WorkerLoadGuard>>> =
        Arc::new(parking_lot::Mutex::new(None));
    let entered_hook = Arc::clone(&wake_entered);
    let scans_hook = Arc::clone(&full_scans);
    let p1_zero = Arc::clone(&p1_reads);
    let locked_zero = Arc::clone(&saw_file_locked);
    let g_p0_hook = Arc::clone(&g_p0);
    let p0_hook = Arc::clone(&p0);
    at_the_wake_one(move || {
        entered_hook.fetch_add(1, Ordering::SeqCst);
        p1_zero.store(0, Ordering::SeqCst);
        locked_zero.store(false, Ordering::SeqCst);
        scans_hook.store(0, Ordering::SeqCst);
        let scans_inner = Arc::clone(&scans_hook);
        at_the_unobservable_recheck(move |_| {
            scans_inner.fetch_add(1, Ordering::SeqCst);
        });
        *g_p0_hook.lock() = Some(Placed::from(p0_hook).guard(None));
    });

    let first = engine
        .place(&PlaceRequest {
            admits: Some(&pin_p0_d0),
            ..sides.request(true)
        })
        .expect("first pair on p0 + d0 fits");
    assert!(ended.get(), "fill_p0 decode send ended during crossing");
    assert_eq!(wake_entered.load(Ordering::SeqCst), 1);
    assert_eq!(full_scans.load(Ordering::SeqCst), 0);
    assert_eq!(p1_reads.load(Ordering::SeqCst), 0);
    assert!(!saw_file_locked.load(Ordering::SeqCst));

    let t2 = t2_cell
        .take()
        .expect("t2 must queue while d0 late mark leaves decode free == turns_out");
    let mut t2_turn = pin!(engine.turn(t2));
    assert_eq!(
        t2_turn.as_mut().poll(&mut noop_cx),
        Poll::Ready(Turn::Now),
        "full unobservable prefills must not hide genuinely free observable prefills"
    );

    let placed_1 = engine
        .place(&PlaceRequest {
            ticket: Some(t1),
            ..sides.request(true)
        })
        .expect("t1 places on free observable prefill");
    let placed_2 = engine
        .place(&PlaceRequest {
            ticket: Some(t2),
            ..sides.request(true)
        })
        .expect("t2 places on second free observable prefill");
    drop((fill_slot, first, placed_1, placed_2, g_p0, g_p1));
}

#[tokio::test]
async fn unticketed_sent_in_flight_booking_end_preserves_deferred_seek_until_full_refresh() {
    let limits = json!({
        "single": [
            { "limit": 2, "metrics": [{ "name": "sent.requests" }] },
            { "limit": 2, "metrics": [{ "name": "candidate.in_flight" }] },
        ]
    });
    let spec = put_out::putting_out(holding(stock("round_robin"), 1, limits, 8));
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load();
    let applied = AppliedSpec::validate_in(&spec, &catalog, &[]).expect("validates");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));
    let raw = pool(2);
    let w0 = smg_worker::test_support::without_runtime_state(Arc::clone(&raw[0]));
    let w1 = smg_worker::test_support::without_runtime_state(Arc::clone(&raw[1]));
    let w0_url = w0.url().to_owned();
    let w1_url = w1.url().to_owned();
    let both: &'static PublishedList = Box::leak(Box::new(PublishedList::new(Arc::from([
        Arc::clone(&w0),
        Arc::clone(&w1),
    ]))));
    let place_on = |worker: &Arc<dyn Worker>, priority: i32| {
        let admits = |candidate: &dyn Worker| candidate.url() == worker.url();
        engine
            .place(&PlaceRequest {
                admits: Some(&admits),
                ..request(priority, 0, None, WorkerLists::Single(both.lent()))
            })
            .map(Placement::kept)
    };

    let mut first = place_on(&w0, -100).expect("w0 first fits");
    first.sent(Side::Single);
    let (vic_res, vic_preempted) = engine.preemptible(|| place_on(&w1, -100));
    let vic = vic_res.expect("victim places on w1");
    let vic_side = Box::new(vic.sides().0);
    let vic_guard = Placed::by_engine(Arc::clone(&w1), Some(vic_side), None).guard(None);
    let vic_preempted = vic_preempted.expect("victim is listed for preemption");
    let mut vic_wait = pin!(vic_preempted.preempted());
    let mut noop_cx = Context::from_waker(Waker::noop());
    assert!(vic_wait.as_mut().poll(&mut noop_cx).is_pending());

    let fill_w0 = place_on(&w0, -100).expect("w0 fill fits");
    let fill_w1 = place_on(&w1, -100).expect("w1 fill fits");
    let Err(Unplaced::Held(t1)) =
        engine.place(&request(-100, 0, None, WorkerLists::Single(both.lent())))
    else {
        panic!("expected t1 to queue while both workers are at limit");
    };
    drop(fill_w1);
    let mut t1_turn = pin!(engine.turn(t1));
    assert_eq!(
        t1_turn.as_mut().poll(&mut noop_cx),
        Poll::Ready(Turn::Now),
        "t1 holds the single outstanding turn against w1"
    );
    drop(fill_w0);

    let w1_reads = Arc::new(AtomicUsize::new(0));
    let saw_file_locked = Arc::new(AtomicBool::new(false));
    let w1_reads_hook = Arc::clone(&w1_reads);
    let locked_hook = Arc::clone(&saw_file_locked);
    let _load_hook = on_worker_load(move |worker| {
        if worker.url() == w1_url {
            w1_reads_hook.fetch_add(1, Ordering::SeqCst);
            if engine.tickets.file_locked() {
                locked_hook.store(true, Ordering::SeqCst);
            }
        } else if worker.url() == w0_url && engine.tickets.file_locked() {
            locked_hook.store(true, Ordering::SeqCst);
        }
    });

    let g_w0: Arc<parking_lot::Mutex<Option<WorkerLoadGuard>>> =
        Arc::new(parking_lot::Mutex::new(None));
    let g_w0_cross = Arc::clone(&g_w0);
    let w0_cross = Arc::clone(&w0);
    let ended = Rc::new(Cell::new(false));
    let mark_ended = Rc::clone(&ended);
    let high_cell = late_mark_with(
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
            *g_w0_cross.lock() = Some(Placed::from(w0_cross).guard(None));
            mark_ended.set(true);
        },
        move || {
            let doc = engine.in_force();
            let room = Rooms::room(&*doc, "batch", MODEL, FIRST).expect("admission room");
            assert!(
                room.begin_unbook_hold(),
                "unobservable room must enter unbook hold"
            );
            let facts = RequestFacts {
                model: MODEL,
                priority: -5,
                ..RequestFacts::default()
            };
            let filed = match step(
                engine.under(&doc),
                &room,
                &facts,
                FIRST,
                None,
                None,
                Instant::now(),
                true,
            ) {
                Step::Answer(Decision::Queue(q)) => Some(Ticket {
                    id: q.ticket,
                    max_wait_micros: q.max_wait_micros,
                }),
                _ => None,
            };
            room.end_unbook_hold();
            filed
        },
    );

    let wake_entered = Arc::new(AtomicUsize::new(0));
    let full_scans = Arc::new(AtomicUsize::new(0));
    let g_w1: Arc<parking_lot::Mutex<Option<WorkerLoadGuard>>> =
        Arc::new(parking_lot::Mutex::new(None));
    let entered_hook = Arc::clone(&wake_entered);
    let scans_hook = Arc::clone(&full_scans);
    let w1_zero = Arc::clone(&w1_reads);
    let locked_zero = Arc::clone(&saw_file_locked);
    let g_w0_wake = Arc::clone(&g_w0);
    let g_w1_wake = Arc::clone(&g_w1);
    let w1_wake = Arc::clone(&w1);
    at_the_wake_one(move || {
        entered_hook.fetch_add(1, Ordering::SeqCst);
        w1_zero.store(0, Ordering::SeqCst);
        locked_zero.store(false, Ordering::SeqCst);
        scans_hook.store(0, Ordering::SeqCst);
        let scans_inner = Arc::clone(&scans_hook);
        at_the_unobservable_recheck(move |_| {
            scans_inner.fetch_add(1, Ordering::SeqCst);
        });
        *g_w1_wake.lock() = Some(Placed::from(w1_wake).guard(None));
        drop(g_w0_wake.lock().take());
    });

    let second = place_on(&w0, -100).expect("unticketed second on w0 fits");
    assert!(ended.get(), "first send ended during crossing");
    assert_eq!(wake_entered.load(Ordering::SeqCst), 1);
    assert_eq!(full_scans.load(Ordering::SeqCst), 0);
    assert_eq!(w1_reads.load(Ordering::SeqCst), 0);
    assert!(!saw_file_locked.load(Ordering::SeqCst));

    let t_high = high_cell
        .take()
        .expect("high-band ticket must queue with deferred seek");
    let mut high_turn = pin!(engine.turn(t_high));
    assert!(
        high_turn.as_mut().poll(&mut noop_cx).is_pending(),
        "partial refresh must not grant a second turn while t1 is outstanding"
    );
    assert!(
        vic_wait.as_mut().poll(&mut noop_cx).is_pending(),
        "partial wake must preserve deferred seek rather than claiming against stale capacity"
    );

    engine.tickets.woken(&*engine.in_force(), Instant::now());
    assert!(
        vic_wait.as_mut().poll(&mut noop_cx).is_pending(),
        "non-refresh wake_owed must preserve deferred seek until full refresh"
    );

    engine.sweep(Instant::now());
    assert!(
        vic_wait.as_mut().poll(&mut noop_cx).is_ready(),
        "full refresh must resolve w1 and execute the preserved deferred eviction"
    );

    drop((vic_guard, g_w1, second));
    engine.give_up(t1, ReleaseReason::ClientGone);
    engine.give_up(t_high, ReleaseReason::ClientGone);
}

#[tokio::test]
async fn unticketed_pair_decode_only_reopen_holds_first_fifo_turn_when_unverified_prefill_is_full()
{
    let limits = json!({
        "prefill": [{ "limit": 3, "metrics": [{ "name": "candidate.in_flight" }] }],
        "decode": [
            { "limit": 2, "metrics": [{ "name": "sent.requests" }] },
            { "limit": 1000, "metrics": [{ "name": "sent.tokens" }] },
        ],
    });
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let mut spec = holding(presets, 1, limits, 8);
    spec.plans.pd_pair.decode = DecodePick::AfterPrefill;
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load();
    let applied = AppliedSpec::validate_in(&spec, &catalog, &[]).expect("validates");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));

    let p0 = smg_worker::test_support::without_runtime_state(
        side("prefill", WorkerType::Prefill, 1)[0].clone(),
    );
    let p1 = smg_worker::test_support::without_runtime_state(
        side("prefill_2", WorkerType::Prefill, 1)[0].clone(),
    );
    let d0 = side("decode", WorkerType::Decode, 1)[0].clone();
    let p0_url = p0.url().to_owned();
    let p1_url = p1.url().to_owned();
    let d0_url = d0.url().to_owned();
    let sides: &'static Sides = Box::leak(Box::new(Sides {
        published: [
            PublishedList::new(Arc::from([Arc::clone(&p0), Arc::clone(&p1)])),
            PublishedList::new(Arc::from([Arc::clone(&d0)])),
        ],
        classes: PartnerClasses::number(1, [&[0_u32][..], &[0][..]]),
    }));

    let pin_p0 = |w: &dyn Worker| w.url() == p0_url || w.url() == d0_url;
    let mut fill_p0 = engine
        .place(&PlaceRequest {
            admits: Some(&pin_p0),
            ..sides.request(true)
        })
        .expect("fill p0 fits")
        .kept();
    fill_p0.sent(Side::Decode);
    let fill_slot = Rc::new(RefCell::new(Some(fill_p0)));
    let fill_end = Rc::clone(&fill_slot);

    let p1_reads = Arc::new(AtomicUsize::new(0));
    let saw_file_locked = Arc::new(AtomicBool::new(false));
    let p1_reads_hook = Arc::clone(&p1_reads);
    let locked_hook = Arc::clone(&saw_file_locked);
    let p0_url_hook = p0_url.clone();
    let _load_hook = on_worker_load(move |worker| {
        if worker.url() == p1_url {
            p1_reads_hook.fetch_add(1, Ordering::SeqCst);
            if engine.tickets.file_locked() {
                locked_hook.store(true, Ordering::SeqCst);
            }
        } else if worker.url() == p0_url_hook && engine.tickets.file_locked() {
            locked_hook.store(true, Ordering::SeqCst);
        }
    });

    let ended = Rc::new(Cell::new(false));
    let mark_ended = Rc::clone(&ended);
    let d0_served = worker_id(d0.as_ref());
    let ticket = late_mark_with(
        move || {
            if let Some(fill) = fill_end.borrow_mut().as_mut() {
                fill.ended(
                    Side::Decode,
                    Outcome {
                        side: Side::Decode,
                        served: d0_served,
                        status: 200,
                        class: TransportClass::Ok,
                        ttft_micros: 0,
                        duration_micros: 0,
                        tokens_in: 1,
                        tokens_out: 1,
                        tokens_cached: 0,
                    },
                );
            }
            mark_ended.set(true);
        },
        move || queue_on_step(engine, FIRST | DECODES),
    );

    let wake_entered = Arc::new(AtomicUsize::new(0));
    let full_scans = Arc::new(AtomicUsize::new(0));
    let g_p0: Arc<parking_lot::Mutex<Option<WorkerLoadGuard>>> =
        Arc::new(parking_lot::Mutex::new(None));
    let g_p1: Arc<parking_lot::Mutex<Vec<WorkerLoadGuard>>> =
        Arc::new(parking_lot::Mutex::new(Vec::new()));
    let entered_hook = Arc::clone(&wake_entered);
    let scans_hook = Arc::clone(&full_scans);
    let p1_zero = Arc::clone(&p1_reads);
    let locked_zero = Arc::clone(&saw_file_locked);
    let g_p0_hook = Arc::clone(&g_p0);
    let g_p1_hook = Arc::clone(&g_p1);
    let p0_hook = Arc::clone(&p0);
    let p1_hook = Arc::clone(&p1);
    at_the_wake_one(move || {
        entered_hook.fetch_add(1, Ordering::SeqCst);
        p1_zero.store(0, Ordering::SeqCst);
        locked_zero.store(false, Ordering::SeqCst);
        scans_hook.store(0, Ordering::SeqCst);
        let scans_inner = Arc::clone(&scans_hook);
        at_the_unobservable_recheck(move |_| {
            scans_inner.fetch_add(1, Ordering::SeqCst);
        });
        *g_p0_hook.lock() = Some(Placed::from(p0_hook).guard(None));
        let mut guards = g_p1_hook.lock();
        for _ in 0..3 {
            guards.push(Placed::from(Arc::clone(&p1_hook)).guard(None));
        }
    });

    let first = engine
        .place(&PlaceRequest {
            admits: Some(&pin_p0),
            ..sides.request(true)
        })
        .expect("first pair on P0 + D0 fits");
    assert!(ended.get(), "fill_p0 decode send ended during crossing");
    assert_eq!(wake_entered.load(Ordering::SeqCst), 1);
    assert_eq!(full_scans.load(Ordering::SeqCst), 0);
    assert_eq!(p1_reads.load(Ordering::SeqCst), 0);
    assert!(!saw_file_locked.load(Ordering::SeqCst));

    let ticket = ticket
        .take()
        .expect("pair ticket must queue while decode late mark stands");
    let mut turn = pin!(engine.turn(ticket));
    let mut noop_cx = Context::from_waker(Waker::noop());
    assert!(
        turn.as_mut().poll(&mut noop_cx).is_pending(),
        "keyed wake must not grant first FIFO turn when unverified prefill P1 is also 3/3 full"
    );

    engine.tickets.woken(&*engine.in_force(), Instant::now());
    assert!(
        turn.as_mut().poll(&mut noop_cx).is_pending(),
        "non-refresh wake must keep first FIFO turn pending until reconciliation"
    );
    assert_eq!(full_scans.load(Ordering::SeqCst), 0);
    assert_eq!(p1_reads.load(Ordering::SeqCst), 0);

    engine.sweep(Instant::now());
    assert!(
        turn.as_mut().poll(&mut noop_cx).is_pending(),
        "full refresh debits P1 at 3/3 and keeps ticket pending while every prefill is full"
    );

    drop(g_p1.lock().pop());
    engine.sweep(Instant::now());
    assert_eq!(
        turn.as_mut().poll(&mut noop_cx),
        Poll::Ready(Turn::Now),
        "ticket wakes once P1 genuinely opens"
    );
    let third = engine
        .place(&PlaceRequest {
            ticket: Some(ticket),
            ..sides.request(true)
        })
        .expect("pair ticket places once P1 reopens");
    drop((fill_slot, first, third, g_p0, g_p1));
}

#[tokio::test]
async fn unticketed_sent_in_flight_booking_end_scopes_partial_reconciliation_and_skips_unrelated_rooms(
) {
    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "rr": { "filter": ["healthy"], "pick": "round-robin" }
        },
        "admissions": {
            "room_a": {
                "load_limits": {
                    "single": [
                        { "limit": 2, "metrics": [{ "name": "sent.requests" }] },
                        { "limit": 2, "metrics": [{ "name": "candidate.in_flight" }] }
                    ]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{ "priority": -1, "size": 8, "timeout_ms": 5000 }]
                }
            },
            "room_b": {
                "load_limits": {
                    "single": [
                        { "limit": 2, "metrics": [{ "name": "sent.requests" }] },
                        { "limit": 2, "metrics": [{ "name": "candidate.in_flight" }] }
                    ]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{ "priority": -1, "size": 8, "timeout_ms": 5000 }]
                }
            }
        },
        "bindings": [
            { "match": { "model": "model-a" }, "profile": "rr", "admission": "room_a" },
            { "match": { "model": "model-b" }, "profile": "rr", "admission": "room_b" }
        ]
    }))
    .expect("two-room unobservable spec");
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load();
    let applied = AppliedSpec::validate_in(&spec, &catalog, &[]).expect("validates");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));

    let raw = pool(4);
    let a0 = smg_worker::test_support::without_runtime_state(Arc::clone(&raw[0]));
    let a1 = smg_worker::test_support::without_runtime_state(Arc::clone(&raw[1]));
    let b0 = smg_worker::test_support::without_runtime_state(Arc::clone(&raw[2]));
    let b1 = smg_worker::test_support::without_runtime_state(Arc::clone(&raw[3]));
    let a1_url = a1.url().to_owned();
    let b_urls = [b0.url().to_owned(), b1.url().to_owned()];
    let members_a: &'static PublishedList = Box::leak(Box::new(PublishedList::new(Arc::from([
        Arc::clone(&a0),
        Arc::clone(&a1),
    ]))));
    let members_b: &'static PublishedList = Box::leak(Box::new(PublishedList::new(Arc::from([
        Arc::clone(&b0),
        Arc::clone(&b1),
    ]))));

    let place_on = |model: &'static str, list: &'static PublishedList, worker: &Arc<dyn Worker>| {
        let admits = |candidate: &dyn Worker| candidate.url() == worker.url();
        engine
            .place(&PlaceRequest {
                priority: -100,
                admits: Some(&admits),
                ..PlaceRequest::of(model, WorkerLists::Single(list.lent()))
            })
            .map(Placement::kept)
    };
    let queue_a_step = move || {
        let doc = engine.in_force();
        let room = Rooms::room(&*doc, "room_a", "model-a", FIRST).expect("room_a");
        let facts = RequestFacts {
            model: "model-a",
            priority: -100,
            ..RequestFacts::default()
        };
        let filed = match step(
            engine.under(&doc),
            &room,
            &facts,
            FIRST,
            None,
            None,
            Instant::now(),
            true,
        ) {
            Step::Answer(Decision::Queue(q)) => Some(Ticket {
                id: q.ticket,
                max_wait_micros: q.max_wait_micros,
            }),
            _ => None,
        };
        filed
    };

    // Unrelated room B: full with a waiting ticket `tb`.
    let b0_s1 = place_on("model-b", members_b, &b0).expect("b0_s1");
    let b0_s2 = place_on("model-b", members_b, &b0).expect("b0_s2");
    let b1_s1 = place_on("model-b", members_b, &b1).expect("b1_s1");
    let b1_s2 = place_on("model-b", members_b, &b1).expect("b1_s2");
    let Err(Unplaced::Held(tb)) = engine.place(&PlaceRequest {
        priority: -100,
        ..PlaceRequest::of("model-b", WorkerLists::Single(members_b.lent()))
    }) else {
        panic!("expected room_b ticket to wait");
    };
    let mut tb_turn = pin!(engine.turn(tb));
    let mut noop_cx = Context::from_waker(Waker::noop());
    assert!(tb_turn.as_mut().poll(&mut noop_cx).is_pending());

    let a1_reads = Arc::new(AtomicUsize::new(0));
    let b_reads = Arc::new(AtomicUsize::new(0));
    let a1_reads_hook = Arc::clone(&a1_reads);
    let b_reads_hook = Arc::clone(&b_reads);
    let _load_hook = on_worker_load(move |worker| {
        if worker.url() == a1_url {
            a1_reads_hook.fetch_add(1, Ordering::SeqCst);
        } else if b_urls.iter().any(|u| u == worker.url()) {
            b_reads_hook.fetch_add(1, Ordering::SeqCst);
        }
    });

    // Sub-case A: keyed wake serves the last waiter (nothing withheld).
    // Next arrival on room A must NOT call tickets.reported or scan unrelated room B.
    let a1_s1 = place_on("model-a", members_a, &a1).expect("a1_s1");
    let a1_s2 = place_on("model-a", members_a, &a1).expect("a1_s2");
    let mut first_a = place_on("model-a", members_a, &a0).expect("first_a");
    first_a.sent(Side::Single);
    let ended_a = Rc::new(Cell::new(false));
    let mark_ended_a = Rc::clone(&ended_a);
    let ta1_cell = late_mark_with(
        move || {
            first_a.ended(
                Side::Single,
                Outcome {
                    side: Side::Single,
                    served: worker_id(first_a.worker.as_ref()),
                    status: 200,
                    class: TransportClass::Ok,
                    ttft_micros: 0,
                    duration_micros: 0,
                    tokens_in: 1,
                    tokens_out: 1,
                    tokens_cached: 0,
                },
            );
            mark_ended_a.set(true);
        },
        queue_a_step,
    );
    let second_a = place_on("model-a", members_a, &a0).expect("second_a");
    assert!(ended_a.get());
    let ta1 = ta1_cell.take().expect("ta1 filed under late mark");
    let mut ta1_turn = pin!(engine.turn(ta1));
    assert_eq!(
        ta1_turn.as_mut().poll(&mut noop_cx),
        Poll::Ready(Turn::Now),
        "keyed wake serves the sole room_a waiter"
    );

    b_reads.store(0, Ordering::SeqCst);
    let wake_one_calls = Arc::new(AtomicUsize::new(0));
    let wake_one_hook = Arc::clone(&wake_one_calls);
    at_the_wake_one(move || {
        wake_one_hook.fetch_add(1, Ordering::SeqCst);
    });
    let Err(Unplaced::Held(ta_next)) = engine.place(&PlaceRequest {
        priority: -100,
        ..PlaceRequest::of("model-a", WorkerLists::Single(members_a.lent()))
    }) else {
        panic!("expected next arrival to queue behind ta1's outstanding turn");
    };
    assert_eq!(
        b_reads.load(Ordering::SeqCst),
        0,
        "clearing unobservable_partial after serving the last waiter must not scan unrelated room_b"
    );
    assert_eq!(
        wake_one_calls.load(Ordering::SeqCst),
        0,
        "clearing unobservable_partial when nothing was withheld must not trigger an extra wake"
    );
    engine.give_up(ta_next, ReleaseReason::ClientGone);
    let ta1_placed = engine
        .place(&PlaceRequest {
            priority: -100,
            ticket: Some(ta1),
            ..PlaceRequest::of("model-a", WorkerLists::Single(members_a.lent()))
        })
        .expect("ta1 places");
    drop((ta1_placed, second_a, a1_s1, a1_s2));

    // Sub-case B: keyed wake withholds a grant while a waiter remains.
    // Next arrival on room A reconciles only room A (1 scan, 0 reads of room B) and wakes ta_wait.
    let mut first_b = place_on("model-a", members_a, &a0).expect("first_b");
    first_b.sent(Side::Single);
    let fill_a0 = place_on("model-a", members_a, &a0).expect("fill_a0");
    let fill_a1_1 = place_on("model-a", members_a, &a1).expect("fill_a1_1");
    let fill_a1_2 = place_on("model-a", members_a, &a1).expect("fill_a1_2");
    let Err(Unplaced::Held(ta_out)) = engine.place(&PlaceRequest {
        priority: -100,
        ..PlaceRequest::of("model-a", WorkerLists::Single(members_a.lent()))
    }) else {
        panic!("expected ta_out to queue while room_a is full");
    };
    drop((fill_a1_1, fill_a1_2));
    let mut ta_out_turn = pin!(engine.turn(ta_out));
    assert_eq!(
        ta_out_turn.as_mut().poll(&mut noop_cx),
        Poll::Ready(Turn::Now),
        "ta_out holds one outstanding turn against free a1"
    );
    drop(fill_a0);

    let ended_b = Rc::new(Cell::new(false));
    let mark_ended_b = Rc::clone(&ended_b);
    let ta_wait_cell = late_mark_with(
        move || {
            first_b.ended(
                Side::Single,
                Outcome {
                    side: Side::Single,
                    served: worker_id(first_b.worker.as_ref()),
                    status: 200,
                    class: TransportClass::Ok,
                    ttft_micros: 0,
                    duration_micros: 0,
                    tokens_in: 1,
                    tokens_out: 1,
                    tokens_cached: 0,
                },
            );
            mark_ended_b.set(true);
        },
        queue_a_step,
    );
    let second_b = place_on("model-a", members_a, &a0).expect("second_b");
    assert!(ended_b.get());
    let ta_wait = ta_wait_cell.take().expect("ta_wait queued under late mark");
    let mut ta_wait_turn = pin!(engine.turn(ta_wait));
    assert!(
        ta_wait_turn.as_mut().poll(&mut noop_cx).is_pending(),
        "keyed wake withholds ta_wait while a1 is unverified and ta_out is outstanding"
    );

    b_reads.store(0, Ordering::SeqCst);
    let wake_entered = Arc::new(AtomicUsize::new(0));
    let a1_reads_after_wake_entry = Arc::clone(&a1_reads);
    let wake_entered_hook = Arc::clone(&wake_entered);
    at_the_wake_one(move || {
        wake_entered_hook.fetch_add(1, Ordering::SeqCst);
        a1_reads_after_wake_entry.store(0, Ordering::SeqCst);
    });
    let Err(Unplaced::Held(ta_arr)) = engine.place(&PlaceRequest {
        priority: -100,
        ..PlaceRequest::of("model-a", WorkerLists::Single(members_a.lent()))
    }) else {
        panic!("expected arrival to queue after ta_wait takes the second slot");
    };
    assert_eq!(
        ta_wait_turn.as_mut().poll(&mut noop_cx),
        Poll::Ready(Turn::Now),
        "next arrival must wake withheld room_a waiter via scoped single-order wake"
    );
    assert_eq!(
        wake_entered.load(Ordering::SeqCst),
        1,
        "flag-only reconciliation must wake room_a through scoped wake_one"
    );
    assert_eq!(
        a1_reads.load(Ordering::SeqCst),
        0,
        "scoped reconciliation wake must reuse the arrival's recheck instead of rescanning room_a"
    );
    assert_eq!(
        b_reads.load(Ordering::SeqCst),
        0,
        "flag-only reconciliation on room_a must not scan unrelated waiting room_b"
    );

    engine.give_up(ta_arr, ReleaseReason::ClientGone);
    engine.give_up(ta_wait, ReleaseReason::ClientGone);
    engine.give_up(ta_out, ReleaseReason::ClientGone);
    engine.give_up(tb, ReleaseReason::ClientGone);
    drop((second_b, b0_s1, b0_s2, b1_s1, b1_s2));
}

#[tokio::test]
async fn unticketed_sent_in_flight_booking_end_grants_fitting_sized_ticket_with_verified_unobservable_worker(
) {
    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "rr": { "filter": ["healthy"], "pick": "round-robin" }
        },
        "admissions": {
            "batch": {
                "load_limits": {
                    "single": [
                        { "limit": 2, "metrics": [{ "name": "sent.requests" }] },
                        { "limit": 2, "metrics": [{ "name": "candidate.in_flight" }] },
                        { "limit": 100, "metrics": [{ "name": "sent.tokens" }] }
                    ]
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
            { "match": { "model": MODEL }, "profile": "rr", "admission": "batch" }
        ]
    }))
    .expect("first-fit unobservable spec");
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load();
    let applied = AppliedSpec::validate_in(&spec, &catalog, &[]).expect("validates");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));

    let raw = pool(3);
    let u0 = smg_worker::test_support::without_runtime_state(Arc::clone(&raw[0]));
    let u1 = smg_worker::test_support::without_runtime_state(Arc::clone(&raw[1]));
    let o0 = Arc::clone(&raw[2]);
    let u0_url = u0.url().to_owned();
    let u1_url = u1.url().to_owned();
    let all: &'static PublishedList = Box::leak(Box::new(PublishedList::new(Arc::from([
        Arc::clone(&u0),
        Arc::clone(&u1),
        Arc::clone(&o0),
    ]))));
    let tokens10: Vec<u32> = (0..10).collect();
    let place_on = |worker: &Arc<dyn Worker>| {
        let admits = |candidate: &dyn Worker| candidate.url() == worker.url();
        engine
            .place(&PlaceRequest {
                priority: -100,
                admits: Some(&admits),
                prompt: Prompt {
                    tokens: Some(&tokens10),
                    ..Prompt::NONE
                },
                ..PlaceRequest::of(MODEL, WorkerLists::Single(all.lent()))
            })
            .map(Placement::kept)
    };

    // Full unobservable worker u1 (2/2), verified-to-be-free unobservable u0, free observable o0.
    let u1_a = place_on(&u1).expect("u1_a");
    let u1_b = place_on(&u1).expect("u1_b");
    let mut first = place_on(&u0).expect("first on u0");
    first.sent(Side::Single);
    let fill_u0 = place_on(&u0).expect("fill_u0");
    let fill_o0_a = place_on(&o0).expect("fill_o0_a");
    let fill_o0_b = place_on(&o0).expect("fill_o0_b");
    let Err(Unplaced::Held(t1)) = engine.place(&PlaceRequest {
        priority: -100,
        prompt: Prompt {
            tokens: Some(&tokens10),
            ..Prompt::NONE
        },
        ..PlaceRequest::of(MODEL, WorkerLists::Single(all.lent()))
    }) else {
        panic!("expected t1 to queue while all workers are full");
    };
    drop((fill_o0_a, fill_o0_b));
    let mut t1_turn = pin!(engine.turn(t1));
    let mut noop_cx = Context::from_waker(Waker::noop());
    assert_eq!(
        t1_turn.as_mut().poll(&mut noop_cx),
        Poll::Ready(Turn::Now),
        "t1 holds one outstanding turn against free observable o0"
    );
    drop(fill_u0);

    let u0_reads = Arc::new(AtomicUsize::new(0));
    let u1_reads = Arc::new(AtomicUsize::new(0));
    let o0_reads = Arc::new(AtomicUsize::new(0));
    let saw_file_locked = Arc::new(AtomicBool::new(false));
    let u0_reads_hook = Arc::clone(&u0_reads);
    let u1_reads_hook = Arc::clone(&u1_reads);
    let o0_reads_hook = Arc::clone(&o0_reads);
    let o0_url = o0.url().to_owned();
    let locked_hook = Arc::clone(&saw_file_locked);
    let _load_hook = on_worker_load(move |worker| {
        if worker.url() == u1_url {
            u1_reads_hook.fetch_add(1, Ordering::SeqCst);
        } else if worker.url() == o0_url {
            o0_reads_hook.fetch_add(1, Ordering::SeqCst);
        } else if worker.url() == u0_url {
            u0_reads_hook.fetch_add(1, Ordering::SeqCst);
        }
        if engine.tickets.file_locked() {
            locked_hook.store(true, Ordering::SeqCst);
        }
    });

    let ended = Rc::new(Cell::new(false));
    let mark_ended = Rc::clone(&ended);
    let t2_cell = late_mark_with(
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
                    tokens_in: 10,
                    tokens_out: 1,
                    tokens_cached: 0,
                },
            );
            mark_ended.set(true);
        },
        move || {
            let doc = engine.in_force();
            let room = Rooms::room(&*doc, "batch", MODEL, FIRST).expect("batch room");
            let facts = RequestFacts {
                model: MODEL,
                priority: -100,
                prompt_tokens: 10,
                ..RequestFacts::default()
            };
            let filed = match step(
                engine.under(&doc),
                &room,
                &facts,
                FIRST,
                None,
                None,
                Instant::now(),
                true,
            ) {
                Step::Answer(Decision::Queue(q)) => Some(Ticket {
                    id: q.ticket,
                    max_wait_micros: q.max_wait_micros,
                }),
                _ => None,
            };
            filed
        },
    );

    let wake_entered = Arc::new(AtomicUsize::new(0));
    let full_scans = Arc::new(AtomicUsize::new(0));
    let entered_hook = Arc::clone(&wake_entered);
    let scans_hook = Arc::clone(&full_scans);
    let u0_zero = Arc::clone(&u0_reads);
    let u1_zero = Arc::clone(&u1_reads);
    let o0_zero = Arc::clone(&o0_reads);
    let locked_zero = Arc::clone(&saw_file_locked);
    at_the_wake_one(move || {
        entered_hook.fetch_add(1, Ordering::SeqCst);
        u0_zero.store(0, Ordering::SeqCst);
        u1_zero.store(0, Ordering::SeqCst);
        o0_zero.store(0, Ordering::SeqCst);
        locked_zero.store(false, Ordering::SeqCst);
        scans_hook.store(0, Ordering::SeqCst);
        let scans_inner = Arc::clone(&scans_hook);
        at_the_unobservable_recheck(move |_| {
            scans_inner.fetch_add(1, Ordering::SeqCst);
        });
    });

    let second = place_on(&u0).expect("second unticketed pick on u0 fits");
    assert!(ended.get());
    assert_eq!(wake_entered.load(Ordering::SeqCst), 1);
    assert_eq!(full_scans.load(Ordering::SeqCst), 0);
    assert_eq!(u1_reads.load(Ordering::SeqCst), 0);
    assert_eq!(o0_reads.load(Ordering::SeqCst), 0);
    assert!(!saw_file_locked.load(Ordering::SeqCst));

    let t2 = t2_cell
        .take()
        .expect("sized ticket t2 queued under late mark");
    let mut t2_turn = pin!(engine.turn(t2));
    assert_eq!(
        t2_turn.as_mut().poll(&mut noop_cx),
        Poll::Ready(Turn::Now),
        "sized queue must preserve verified free unobservable worker u0 through fits"
    );

    let p1 = engine
        .place(&PlaceRequest {
            priority: -100,
            ticket: Some(t1),
            prompt: Prompt {
                tokens: Some(&tokens10),
                ..Prompt::NONE
            },
            ..PlaceRequest::of(MODEL, WorkerLists::Single(all.lent()))
        })
        .expect("t1 places");
    let p2 = engine
        .place(&PlaceRequest {
            priority: -100,
            ticket: Some(t2),
            prompt: Prompt {
                tokens: Some(&tokens10),
                ..Prompt::NONE
            },
            ..PlaceRequest::of(MODEL, WorkerLists::Single(all.lent()))
        })
        .expect("t2 places");
    drop((second, p1, p2, u1_a, u1_b));
}

#[tokio::test]
async fn unticketed_sent_in_flight_booking_end_runs_deferred_seek_for_sole_unobservable_member() {
    let limits = json!({
        "single": [
            { "limit": 2, "metrics": [{ "name": "sent.requests" }] },
            { "limit": 2, "metrics": [{ "name": "candidate.in_flight" }] },
        ]
    });
    let mut spec = holding(stock("round_robin"), 1, limits, 8);
    let queues = json!([
        { "priority": -1, "size": 8, "timeout_ms": 1000 },
        { "priority": -5, "size": 8, "timeout_ms": 1000, "can_preempt": true },
        { "priority": -11, "size": 8, "timeout_ms": 1000, "preemptible": "before_first_byte" }
    ]);
    spec.admissions
        .get_mut("batch")
        .expect("batch")
        .scheduler
        .as_mut()
        .expect("scheduler")
        .queues = serde_json::from_value(queues).expect("three-band queues");
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load();
    let applied = AppliedSpec::validate_in(&spec, &catalog, &[]).expect("validates");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));

    // One sole unobservable worker (w0) and one observable worker (o0) holding the victim.
    let raw = pool(2);
    let w0 = smg_worker::test_support::without_runtime_state(Arc::clone(&raw[0]));
    let o0 = Arc::clone(&raw[1]);
    let w0_url = w0.url().to_owned();
    let both: &'static PublishedList = Box::leak(Box::new(PublishedList::new(Arc::from([
        Arc::clone(&w0),
        Arc::clone(&o0),
    ]))));
    let place_on = |worker: &Arc<dyn Worker>, priority: i32| {
        let admits = |candidate: &dyn Worker| candidate.url() == worker.url();
        engine
            .place(&PlaceRequest {
                admits: Some(&admits),
                ..request(priority, 0, None, WorkerLists::Single(both.lent()))
            })
            .map(Placement::kept)
    };

    let (vic_res, vic_preempted) = engine.preemptible(|| place_on(&o0, -100));
    let vic = vic_res.expect("victim places on observable worker o0");
    let vic_side = Box::new(vic.sides().0);
    let vic_guard = Placed::by_engine(Arc::clone(&o0), Some(vic_side), None).guard(None);
    let vic_preempted = vic_preempted.expect("victim listed for preemption");
    let mut vic_wait = pin!(vic_preempted.preempted());
    let mut noop_cx = Context::from_waker(Waker::noop());
    assert!(vic_wait.as_mut().poll(&mut noop_cx).is_pending());
    let o0_fill = place_on(&o0, -100).expect("o0 fills to 2/2");

    let mut first = place_on(&w0, -100).expect("first fits on sole unobservable w0");
    first.sent(Side::Single);

    let saw_file_locked = Arc::new(AtomicBool::new(false));
    let locked_hook = Arc::clone(&saw_file_locked);
    let _load_hook = on_worker_load(move |worker| {
        if worker.url() == w0_url && engine.tickets.file_locked() {
            locked_hook.store(true, Ordering::SeqCst);
        }
    });

    let ended = Rc::new(Cell::new(false));
    let mark_ended = Rc::clone(&ended);
    let t_top_cell: Rc<Cell<Option<Ticket>>> = Rc::new(Cell::new(None));
    let t_top_store = Rc::clone(&t_top_cell);
    let t_def_cell = late_mark_with(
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
            let doc = engine.in_force();
            let room = Rooms::room(&*doc, "batch", MODEL, FIRST).expect("batch room");
            assert!(room.begin_unbook_hold());
            let file_at = |priority: i32| {
                let facts = RequestFacts {
                    model: MODEL,
                    priority,
                    ..RequestFacts::default()
                };
                match step(
                    engine.under(&doc),
                    &room,
                    &facts,
                    FIRST,
                    None,
                    None,
                    Instant::now(),
                    true,
                ) {
                    Step::Answer(Decision::Queue(q)) => Some(Ticket {
                        id: q.ticket,
                        max_wait_micros: q.max_wait_micros,
                    }),
                    _ => None,
                }
            };
            // File t_def first as order head so its seek transitions to Seek::Deferred,
            // then file higher-priority t_top ahead of it.
            let t_def = file_at(-5);
            let t_top = file_at(-1);
            room.end_unbook_hold();
            t_top_store.set(t_top);
            t_def
        },
    );

    let wake_entered = Arc::new(AtomicUsize::new(0));
    let full_scans = Arc::new(AtomicUsize::new(0));
    let entered_hook = Arc::clone(&wake_entered);
    let scans_hook = Arc::clone(&full_scans);
    let locked_zero = Arc::clone(&saw_file_locked);
    at_the_wake_one(move || {
        entered_hook.fetch_add(1, Ordering::SeqCst);
        locked_zero.store(false, Ordering::SeqCst);
        scans_hook.store(0, Ordering::SeqCst);
        let scans_inner = Arc::clone(&scans_hook);
        at_the_unobservable_recheck(move |_| {
            scans_inner.fetch_add(1, Ordering::SeqCst);
        });
    });

    let second = place_on(&w0, -100).expect("unticketed second on sole worker w0 fits");
    assert!(ended.get());
    assert_eq!(wake_entered.load(Ordering::SeqCst), 1);
    assert_eq!(full_scans.load(Ordering::SeqCst), 0);
    assert!(!saw_file_locked.load(Ordering::SeqCst));

    let t_top = t_top_cell.take().expect("higher-priority ticket filed");
    let t_def = t_def_cell.take().expect("deferred-seek ticket filed");
    let mut top_turn = pin!(engine.turn(t_top));
    let mut def_turn = pin!(engine.turn(t_def));
    assert_eq!(
        top_turn.as_mut().poll(&mut noop_cx),
        Poll::Ready(Turn::Now),
        "higher-priority ticket takes the sole unobservable worker's open slot"
    );
    assert!(
        def_turn.as_mut().poll(&mut noop_cx).is_pending(),
        "exposed deferred head waits for victim eviction"
    );
    assert!(
        vic_wait.as_mut().poll(&mut noop_cx).is_ready(),
        "keyed wake on sole unobservable member must run deferred_for and evict the victim"
    );

    drop((vic_guard, o0_fill, second));
    engine.give_up(t_top, ReleaseReason::ClientGone);
    engine.give_up(t_def, ReleaseReason::ClientGone);
}

#[tokio::test]
async fn concurrent_keyed_refresh_does_not_leak_unverified_credit_to_non_refresh_wake() {
    use crate::engine::framework::admission::booked::tests::{
        at_the_partial_read, reopened_for_test,
    };

    let (engine, w0, w1, both, _) = unobservable_in_flight_fixture();
    let place_on = |worker: &Arc<dyn Worker>| {
        let admits = |candidate: &dyn Worker| candidate.url() == worker.url();
        engine
            .place(&PlaceRequest {
                admits: Some(&admits),
                ..request(-100, 0, None, WorkerLists::Single(both.lent()))
            })
            .map(Placement::kept)
    };

    let w0_s1 = place_on(&w0).expect("w0_s1");
    let w0_s2 = place_on(&w0).expect("w0_s2");
    let w1_s1 = place_on(&w1).expect("w1_s1");
    let w1_s2 = place_on(&w1).expect("w1_s2");
    let Err(Unplaced::Held(t1)) =
        engine.place(&request(-100, 0, None, WorkerLists::Single(both.lent())))
    else {
        panic!("expected t1 to queue while both workers are full");
    };
    drop((w1_s1, w1_s2));
    let mut t1_turn = pin!(engine.turn(t1));
    let mut noop_cx = Context::from_waker(Waker::noop());
    assert_eq!(
        t1_turn.as_mut().poll(&mut noop_cx),
        Poll::Ready(Turn::Now),
        "t1 holds one outstanding turn against w1"
    );

    // Queue t2 while w0 is full and w1's single free slot is held by t1.
    let Err(Unplaced::Held(t2)) =
        engine.place(&request(-100, 0, None, WorkerLists::Single(both.lent())))
    else {
        panic!("expected t2 to queue behind t1");
    };
    let mut t2_turn = pin!(engine.turn(t2));
    assert!(t2_turn.as_mut().poll(&mut noop_cx).is_pending());

    // Classic guards fill w1 unobserved; classic guard holds w0 full until we release it.
    let g_w0 = Placed::from(Arc::clone(&w0)).guard(None);
    let g_w0_b = Placed::from(Arc::clone(&w0)).guard(None);
    drop((w0_s1, w0_s2));
    // Re-sync w0 as full under classic guards while w1 stays cached-free (0/2 -> filled by guards).
    engine.sweep(Instant::now());
    let g_w1 = [
        Placed::from(Arc::clone(&w1)).guard(None),
        Placed::from(Arc::clone(&w1)).guard(None),
    ];
    drop((g_w0, g_w0_b));

    let doc = engine.in_force();
    let admitted = Arc::clone(doc.spec.engine().admitted().expect("admitted"));
    let room = Rooms::room(&*doc, "batch", MODEL, FIRST).expect("batch room");
    let w0_key = worker_id(w0.as_ref());
    let hook_ran = Arc::new(AtomicBool::new(false));
    let hook_ran_flag = Arc::clone(&hook_ran);
    at_the_partial_read(move || {
        hook_ran_flag.store(true, Ordering::SeqCst);
        let _ = admitted.recheck_unobservable_member(&room, reopened_for_test(w0_key, 0));
    });

    engine.tickets.woken(&*doc, Instant::now());
    assert!(
        hook_ran.load(Ordering::SeqCst),
        "partial-read hook must fire"
    );
    assert!(
        t2_turn.as_mut().poll(&mut noop_cx).is_pending(),
        "concurrent keyed refresh setting partial flag before crediting w0 must not grant a second turn"
    );

    drop(g_w1);
    engine.give_up(t1, ReleaseReason::ClientGone);
    engine.give_up(t2, ReleaseReason::ClientGone);
}

#[tokio::test]
async fn unticketed_sent_in_flight_booking_end_records_skipped_deferred_seek_in_partial_room() {
    let limits = json!({
        "single": [
            { "limit": 2, "metrics": [{ "name": "sent.requests" }] },
            { "limit": 2, "metrics": [{ "name": "candidate.in_flight" }] },
        ]
    });
    let mut spec = holding(stock("round_robin"), 1, limits, 8);
    let queues = json!([
        { "priority": -1, "size": 8, "timeout_ms": 1000 },
        { "priority": -5, "size": 8, "timeout_ms": 1000, "can_preempt": true },
        { "priority": -11, "size": 8, "timeout_ms": 1000, "preemptible": "before_first_byte" }
    ]);
    spec.admissions
        .get_mut("batch")
        .expect("batch")
        .scheduler
        .as_mut()
        .expect("scheduler")
        .queues = serde_json::from_value(queues).expect("three-band queues");
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load();
    let applied = AppliedSpec::validate_in(&spec, &catalog, &[]).expect("validates");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));

    let raw = pool(3);
    let w0 = smg_worker::test_support::without_runtime_state(Arc::clone(&raw[0]));
    let w1 = smg_worker::test_support::without_runtime_state(Arc::clone(&raw[1]));
    let o0 = Arc::clone(&raw[2]);
    let w1_url = w1.url().to_owned();
    let all: &'static PublishedList = Box::leak(Box::new(PublishedList::new(Arc::from([
        Arc::clone(&w0),
        Arc::clone(&w1),
        Arc::clone(&o0),
    ]))));
    let place_on = |worker: &Arc<dyn Worker>, priority: i32| {
        let admits = |candidate: &dyn Worker| candidate.url() == worker.url();
        engine
            .place(&PlaceRequest {
                admits: Some(&admits),
                ..request(priority, 0, None, WorkerLists::Single(all.lent()))
            })
            .map(Placement::kept)
    };

    let (vic_res, vic_preempted) = engine.preemptible(|| place_on(&o0, -100));
    let vic = vic_res.expect("victim places on o0");
    let vic_side = Box::new(vic.sides().0);
    let vic_guard = Placed::by_engine(Arc::clone(&o0), Some(vic_side), None).guard(None);
    let vic_preempted = vic_preempted.expect("victim listed for preemption");
    let mut vic_wait = pin!(vic_preempted.preempted());
    let mut noop_cx = Context::from_waker(Waker::noop());
    assert!(vic_wait.as_mut().poll(&mut noop_cx).is_pending());
    let o0_fill = place_on(&o0, -100).expect("o0 fills to 2/2");
    let w1_a = place_on(&w1, -100).expect("w1_a");
    let w1_b = place_on(&w1, -100).expect("w1_b");

    let mut first = place_on(&w0, -100).expect("first fits on w0");
    first.sent(Side::Single);

    let w1_reads = Arc::new(AtomicUsize::new(0));
    let saw_file_locked = Arc::new(AtomicBool::new(false));
    let w1_reads_hook = Arc::clone(&w1_reads);
    let locked_hook = Arc::clone(&saw_file_locked);
    let _load_hook = on_worker_load(move |worker| {
        if worker.url() == w1_url {
            w1_reads_hook.fetch_add(1, Ordering::SeqCst);
        }
        if engine.tickets.file_locked() {
            locked_hook.store(true, Ordering::SeqCst);
        }
    });

    let ended = Rc::new(Cell::new(false));
    let mark_ended = Rc::clone(&ended);
    let t_top_cell: Rc<Cell<Option<Ticket>>> = Rc::new(Cell::new(None));
    let t_top_store = Rc::clone(&t_top_cell);
    let t_def_cell = late_mark_with(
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
            let doc = engine.in_force();
            let room = Rooms::room(&*doc, "batch", MODEL, FIRST).expect("batch room");
            assert!(room.begin_unbook_hold());
            let file_at = |priority: i32| {
                let facts = RequestFacts {
                    model: MODEL,
                    priority,
                    ..RequestFacts::default()
                };
                match step(
                    engine.under(&doc),
                    &room,
                    &facts,
                    FIRST,
                    None,
                    None,
                    Instant::now(),
                    true,
                ) {
                    Step::Answer(Decision::Queue(q)) => Some(Ticket {
                        id: q.ticket,
                        max_wait_micros: q.max_wait_micros,
                    }),
                    _ => None,
                }
            };
            let t_def = file_at(-5);
            let t_top = file_at(-1);
            assert!(room.end_unbook_hold_quiet());
            t_top_store.set(t_top);
            t_def
        },
    );

    let full_scans = Arc::new(AtomicUsize::new(0));
    let scans_hook = Arc::clone(&full_scans);
    let w1_zero = Arc::clone(&w1_reads);
    let locked_zero = Arc::clone(&saw_file_locked);
    at_the_wake_one(move || {
        w1_zero.store(0, Ordering::SeqCst);
        locked_zero.store(false, Ordering::SeqCst);
        scans_hook.store(0, Ordering::SeqCst);
        let scans_inner = Arc::clone(&scans_hook);
        at_the_unobservable_recheck(move |_| {
            scans_inner.fetch_add(1, Ordering::SeqCst);
        });
    });

    let second = place_on(&w0, -100).expect("unticketed second on w0 fits");
    assert!(ended.get());
    assert_eq!(full_scans.load(Ordering::SeqCst), 0);
    assert_eq!(w1_reads.load(Ordering::SeqCst), 0);
    assert!(!saw_file_locked.load(Ordering::SeqCst));

    let t_top = t_top_cell.take().expect("t_top filed");
    let t_def = t_def_cell.take().expect("t_def filed");
    let mut top_turn = pin!(engine.turn(t_top));
    let mut def_turn = pin!(engine.turn(t_def));
    assert_eq!(
        top_turn.as_mut().poll(&mut noop_cx),
        Poll::Ready(Turn::Now),
        "higher-priority ticket takes w0's sole open slot"
    );
    assert!(def_turn.as_mut().poll(&mut noop_cx).is_pending());
    assert!(
        vic_wait.as_mut().poll(&mut noop_cx).is_pending(),
        "partial room keeps deferred seek pending until reconciliation"
    );

    let Err(Unplaced::Held(t_arr)) =
        engine.place(&request(-100, 0, None, WorkerLists::Single(all.lent())))
    else {
        panic!("expected unchanged arrival to queue behind t_def");
    };
    assert!(
        vic_wait.as_mut().poll(&mut noop_cx).is_ready(),
        "unchanged arrival reconciling partial room must wake skipped deferred seek and evict victim"
    );

    drop((vic_guard, o0_fill, w1_a, w1_b, second));
    engine.give_up(t_arr, ReleaseReason::ClientGone);
    engine.give_up(t_top, ReleaseReason::ClientGone);
    engine.give_up(t_def, ReleaseReason::ClientGone);
}

#[tokio::test]
async fn partial_reconciliation_retains_verified_bound_across_torn_unobservable_scan() {
    fn ordered_unobservable_fixture() -> (
        &'static InProcess,
        Arc<dyn Worker>,
        Arc<dyn Worker>,
        &'static PublishedList,
    ) {
        let (engine, a, b, both, _) = unobservable_in_flight_fixture();
        let p = engine
            .place(&request(-100, 0, None, WorkerLists::Single(both.lent())))
            .expect("join workers");
        drop(p);
        let doc = engine.in_force();
        let admitted = doc.spec.engine().admitted().expect("admitted");
        let room = Rooms::room(&*doc, "batch", MODEL, FIRST).expect("batch room");
        let first_url: Arc<parking_lot::Mutex<Option<String>>> =
            Arc::new(parking_lot::Mutex::new(None));
        let first_hook = Arc::clone(&first_url);
        let _hook = on_worker_load(move |worker| {
            let mut slot = first_hook.lock();
            if slot.is_none() {
                *slot = Some(worker.url().to_owned());
            }
        });
        let _ = admitted.recheck_unobservable_in_flight(&room);
        let first = first_url.lock().clone().expect("scan visited a worker");
        if first == a.url() {
            (engine, a, b, both)
        } else {
            (engine, b, a, both)
        }
    }

    // Sub-case A: concurrent arrival's torn scan must not let Wake::Checked grant T2.
    {
        let (engine, w0, w1, both) = ordered_unobservable_fixture();
        let w0_url = w0.url().to_owned();
        let w1_url = w1.url().to_owned();
        let place_on = |worker: &Arc<dyn Worker>| {
            let admits = |candidate: &dyn Worker| candidate.url() == worker.url();
            engine
                .place(&PlaceRequest {
                    admits: Some(&admits),
                    ..request(-100, 0, None, WorkerLists::Single(both.lent()))
                })
                .map(Placement::kept)
        };

        let mut first = place_on(&w0).expect("w0 first");
        first.sent(Side::Single);
        let fill_w0 = place_on(&w0).expect("w0 temp fill");
        let fill_w1_a = place_on(&w1).expect("w1 temp fill a");
        let fill_w1_b = place_on(&w1).expect("w1 temp fill b");
        let Err(Unplaced::Held(t1)) =
            engine.place(&request(-100, 0, None, WorkerLists::Single(both.lent())))
        else {
            panic!("expected t1 to queue");
        };
        drop((fill_w1_a, fill_w1_b));
        let mut t1_turn = pin!(engine.turn(t1));
        let mut noop_cx = Context::from_waker(Waker::noop());
        assert_eq!(t1_turn.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));
        drop(fill_w0);

        let g_w0: Arc<parking_lot::Mutex<Option<WorkerLoadGuard>>> =
            Arc::new(parking_lot::Mutex::new(None));
        let g_w0_cross = Arc::clone(&g_w0);
        let w0_cross = Arc::clone(&w0);
        let ended = Rc::new(Cell::new(false));
        let mark_ended = Rc::clone(&ended);
        let t2_cell = late_mark_with(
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
                *g_w0_cross.lock() = Some(Placed::from(w0_cross).guard(None));
                mark_ended.set(true);
            },
            move || queue_on_step(engine, FIRST),
        );

        let g_w1: Arc<parking_lot::Mutex<Vec<WorkerLoadGuard>>> =
            Arc::new(parking_lot::Mutex::new(Vec::new()));
        let g_w0_wake = Arc::clone(&g_w0);
        let g_w1_wake = Arc::clone(&g_w1);
        let w1_wake = Arc::clone(&w1);
        at_the_wake_one(move || {
            let mut guards = g_w1_wake.lock();
            guards.push(Placed::from(Arc::clone(&w1_wake)).guard(None));
            guards.push(Placed::from(Arc::clone(&w1_wake)).guard(None));
            drop(g_w0_wake.lock().take());
        });

        let second = place_on(&w0).expect("unticketed second on w0");
        assert!(ended.get());
        let t2 = t2_cell.take().expect("t2 queued");
        let mut t2_turn = pin!(engine.turn(t2));
        assert!(t2_turn.as_mut().poll(&mut noop_cx).is_pending());

        let saw_w0 = Arc::new(AtomicBool::new(false));
        let flipped = Arc::new(AtomicBool::new(false));
        let g_w0_torn: Arc<parking_lot::Mutex<Option<WorkerLoadGuard>>> =
            Arc::new(parking_lot::Mutex::new(None));
        let saw_w0_hook = Arc::clone(&saw_w0);
        let flipped_hook = Arc::clone(&flipped);
        let g_w0_hook = Arc::clone(&g_w0_torn);
        let g_w1_hook = Arc::clone(&g_w1);
        let w0_hook = Arc::clone(&w0);
        let _torn_hook = on_worker_load(move |worker| {
            if worker.url() == w0_url {
                saw_w0_hook.store(true, Ordering::SeqCst);
            } else if worker.url() == w1_url
                && saw_w0_hook.load(Ordering::SeqCst)
                && !flipped_hook.swap(true, Ordering::SeqCst)
            {
                *g_w0_hook.lock() = Some(Placed::from(Arc::clone(&w0_hook)).guard(None));
                drop(g_w1_hook.lock().pop());
            }
        });

        let Err(Unplaced::Held(t_arr)) =
            engine.place(&request(-100, 0, None, WorkerLists::Single(both.lent())))
        else {
            panic!("expected arrival to queue behind t2");
        };
        drop(_torn_hook);
        assert!(flipped.load(Ordering::SeqCst), "torn-scan race must fire");
        assert!(
            t2_turn.as_mut().poll(&mut noop_cx).is_pending(),
            "Wake::Checked after a torn scan must not grant two FIFO turns for one available worker"
        );

        drop(g_w0_torn.lock().take());
        engine.sweep(Instant::now());
        assert_eq!(
            t2_turn.as_mut().poll(&mut noop_cx),
            Poll::Ready(Turn::Now),
            "consistent snapshot with both workers free must grant t2"
        );

        drop((second, g_w1));
        engine.give_up(t_arr, ReleaseReason::ClientGone);
        engine.give_up(t1, ReleaseReason::ClientGone);
        engine.give_up(t2, ReleaseReason::ClientGone);
    }
}

#[tokio::test]
async fn wake_one_raw_retry_retains_verified_bound_across_torn_unobservable_scan() {
    use crate::engine::framework::admission::booked::tests::at_the_set_step_once;

    let (engine, a, b, both, _) = unobservable_in_flight_fixture();
    let p = engine
        .place(&request(-100, 0, None, WorkerLists::Single(both.lent())))
        .expect("join workers");
    drop(p);
    let doc = engine.in_force();
    let admitted = doc.spec.engine().admitted().expect("admitted");
    let room = Rooms::room(&*doc, "batch", MODEL, FIRST).expect("batch room");
    let first_url: Arc<parking_lot::Mutex<Option<String>>> =
        Arc::new(parking_lot::Mutex::new(None));
    let first_hook = Arc::clone(&first_url);
    let _hook = on_worker_load(move |worker| {
        let mut slot = first_hook.lock();
        if slot.is_none() {
            *slot = Some(worker.url().to_owned());
        }
    });
    let _ = admitted.recheck_unobservable_in_flight(&room);
    drop(_hook);
    let first = first_url.lock().clone().expect("scan visited a worker");
    let (w0, w1) = if first == a.url() { (a, b) } else { (b, a) };

    // Concurrent torn scan finishing before wake_one's retry must not grant T2.
    {
        let w0_url = w0.url().to_owned();
        let w1_url = w1.url().to_owned();
        let place_on = |worker: &Arc<dyn Worker>| {
            let admits = |candidate: &dyn Worker| candidate.url() == worker.url();
            engine
                .place(&PlaceRequest {
                    admits: Some(&admits),
                    ..request(-100, 0, None, WorkerLists::Single(both.lent()))
                })
                .map(Placement::kept)
        };

        let mut first = place_on(&w0).expect("w0 first");
        first.sent(Side::Single);
        let fill_w0 = place_on(&w0).expect("w0 temp fill");
        let fill_w1_a = place_on(&w1).expect("w1 temp fill a");
        let fill_w1_b = place_on(&w1).expect("w1 temp fill b");
        let Err(Unplaced::Held(t1)) =
            engine.place(&request(-100, 0, None, WorkerLists::Single(both.lent())))
        else {
            panic!("expected t1 to queue");
        };
        drop((fill_w1_a, fill_w1_b));
        let mut t1_turn = pin!(engine.turn(t1));
        let mut noop_cx = Context::from_waker(Waker::noop());
        assert_eq!(t1_turn.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));
        drop(fill_w0);

        let g_w0: Arc<parking_lot::Mutex<Option<WorkerLoadGuard>>> =
            Arc::new(parking_lot::Mutex::new(None));
        let g_w0_cross = Arc::clone(&g_w0);
        let w0_cross = Arc::clone(&w0);
        let ended = Rc::new(Cell::new(false));
        let mark_ended = Rc::clone(&ended);
        let t2_cell = late_mark_with(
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
                *g_w0_cross.lock() = Some(Placed::from(w0_cross).guard(None));
                mark_ended.set(true);
            },
            move || queue_on_step(engine, FIRST),
        );

        let g_w1: Arc<parking_lot::Mutex<Vec<WorkerLoadGuard>>> =
            Arc::new(parking_lot::Mutex::new(Vec::new()));
        let g_w0_torn: Arc<parking_lot::Mutex<Option<WorkerLoadGuard>>> =
            Arc::new(parking_lot::Mutex::new(None));
        let flipped = Arc::new(AtomicBool::new(false));
        let g_w0_wake = Arc::clone(&g_w0);
        let g_w1_wake = Arc::clone(&g_w1);
        let g_w0_torn_wake = Arc::clone(&g_w0_torn);
        let flipped_wake = Arc::clone(&flipped);
        let w0_wake = Arc::clone(&w0);
        let w1_wake = Arc::clone(&w1);
        at_the_wake_one(move || {
            let mut guards = g_w1_wake.lock();
            guards.push(Placed::from(Arc::clone(&w1_wake)).guard(None));
            guards.push(Placed::from(Arc::clone(&w1_wake)).guard(None));
            drop(guards);
            drop(g_w0_wake.lock().take());

            let doc = engine.in_force();
            let admitted = Arc::clone(doc.spec.engine().admitted().expect("admitted"));
            let room = Rooms::room(&*doc, "batch", MODEL, FIRST).expect("batch room");
            let g_w0_bg = Arc::clone(&g_w0_torn_wake);
            let g_w1_bg = Arc::clone(&g_w1_wake);
            let flipped_bg = Arc::clone(&flipped_wake);
            let w0_bg = Arc::clone(&w0_wake);
            let w0_url_bg = w0_url.clone();
            let w1_url_bg = w1_url.clone();
            at_the_set_step_once(move || {
                std::thread::spawn(move || {
                    let saw_w0 = Arc::new(AtomicBool::new(false));
                    let saw_w0_hook = Arc::clone(&saw_w0);
                    let flipped_hook = Arc::clone(&flipped_bg);
                    let g_w0_hook = Arc::clone(&g_w0_bg);
                    let g_w1_hook = Arc::clone(&g_w1_bg);
                    let w0_hook = Arc::clone(&w0_bg);
                    let _hook = on_worker_load(move |worker| {
                        if worker.url() == w0_url_bg {
                            saw_w0_hook.store(true, Ordering::SeqCst);
                        } else if worker.url() == w1_url_bg
                            && saw_w0_hook.load(Ordering::SeqCst)
                            && !flipped_hook.swap(true, Ordering::SeqCst)
                        {
                            *g_w0_hook.lock() =
                                Some(Placed::from(Arc::clone(&w0_hook)).guard(None));
                            drop(g_w1_hook.lock().pop());
                        }
                    });
                    let _ = admitted.recheck_unobservable_in_flight(&room);
                    if !room.unobservable_partial() {
                        let _ = room.set_unobservable_withheld(false);
                    }
                })
                .join()
                .expect("concurrent torn scan thread");
            });
        });

        let second = place_on(&w0).expect("unticketed second on w0");
        assert!(ended.get());
        assert!(flipped.load(Ordering::SeqCst), "torn-scan race must fire");
        let t2 = t2_cell.take().expect("t2 queued");
        let mut t2_turn = pin!(engine.turn(t2));
        assert!(
            t2_turn.as_mut().poll(&mut noop_cx).is_pending(),
            "wake_one raw retry after a torn scan must not grant two FIFO turns for one worker"
        );

        drop(g_w0_torn.lock().take());
        engine.sweep(Instant::now());
        assert_eq!(t2_turn.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));

        drop((second, g_w1));
        engine.give_up(t1, ReleaseReason::ClientGone);
        engine.give_up(t2, ReleaseReason::ClientGone);
    }
}

#[tokio::test]
async fn tracked_release_wakes_first_fifo_waiter_via_keyed_wake_in_partial_room() {
    // Sub-case A: dropping `second` while keeping `g_race` alive wakes the first FIFO waiter.
    {
        let (engine, w0, w1, both, _) = unobservable_in_flight_fixture();
        let w1_url = w1.url().to_owned();
        let place_on = |worker: &Arc<dyn Worker>| {
            let admits = |candidate: &dyn Worker| candidate.url() == worker.url();
            engine
                .place(&PlaceRequest {
                    admits: Some(&admits),
                    ..request(-100, 0, None, WorkerLists::Single(both.lent()))
                })
                .map(Placement::kept)
        };

        let mut w1_s1 = place_on(&w1).expect("w1_s1");
        w1_s1.sent(Side::Single);
        let mut w1_s2 = place_on(&w1).expect("w1_s2");
        w1_s2.sent(Side::Single);

        let w1_reads = Arc::new(AtomicUsize::new(0));
        let saw_file_locked = Arc::new(AtomicBool::new(false));
        let w1_reads_hook = Arc::clone(&w1_reads);
        let locked_hook = Arc::clone(&saw_file_locked);
        let _load_hook = on_worker_load(move |worker| {
            if worker.url() == w1_url {
                w1_reads_hook.fetch_add(1, Ordering::SeqCst);
            }
            if engine.tickets.file_locked() {
                locked_hook.store(true, Ordering::SeqCst);
            }
        });

        let mut first = place_on(&w0).expect("w0 first");
        first.sent(Side::Single);
        let (ended, ticket) = end_first_under_late_mark_step(engine, first);

        let full_scans = Arc::new(AtomicUsize::new(0));
        let g_race: Arc<parking_lot::Mutex<Option<WorkerLoadGuard>>> =
            Arc::new(parking_lot::Mutex::new(None));
        let scans_hook = Arc::clone(&full_scans);
        let g_race_hook = Arc::clone(&g_race);
        let w0_hook = Arc::clone(&w0);
        at_the_wake_one(move || {
            let scans_inner = Arc::clone(&scans_hook);
            at_the_unobservable_recheck(move |_| {
                scans_inner.fetch_add(1, Ordering::SeqCst);
            });
            *g_race_hook.lock() = Some(Placed::from(Arc::clone(&w0_hook)).guard(None));
        });

        let second = place_on(&w0).expect("second on w0");
        assert!(ended.get());
        let ticket = ticket.take().expect("ticket filed");
        let mut turn = pin!(engine.turn(ticket));
        let mut noop_cx = Context::from_waker(Waker::noop());
        assert!(turn.as_mut().poll(&mut noop_cx).is_pending());

        w1_reads.store(0, Ordering::SeqCst);
        full_scans.store(0, Ordering::SeqCst);
        saw_file_locked.store(false, Ordering::SeqCst);
        drop(second);

        assert_eq!(
            turn.as_mut().poll(&mut noop_cx),
            Poll::Ready(Turn::Now),
            "tracked release on w0 must wake the first FIFO waiter immediately via keyed wake"
        );
        assert_eq!(full_scans.load(Ordering::SeqCst), 0);
        assert_eq!(w1_reads.load(Ordering::SeqCst), 0);
        assert!(!saw_file_locked.load(Ordering::SeqCst));

        let third = engine
            .place(&request(
                -100,
                0,
                Some(ticket),
                WorkerLists::Single(both.lent()),
            ))
            .expect("ticket places on w0");
        drop((g_race, third, w1_s1, w1_s2));
    }

    // Sub-case B: tracked release on w0 must NOT trust stale cached capacity on unverified w1.
    {
        let (engine, w0, w1, both, _) = unobservable_in_flight_fixture();
        let w1_url = w1.url().to_owned();
        let place_on = |worker: &Arc<dyn Worker>| {
            let admits = |candidate: &dyn Worker| candidate.url() == worker.url();
            engine
                .place(&PlaceRequest {
                    admits: Some(&admits),
                    ..request(-100, 0, None, WorkerLists::Single(both.lent()))
                })
                .map(Placement::kept)
        };

        let mut first = place_on(&w0).expect("w0 first");
        first.sent(Side::Single);
        let fill_w0 = place_on(&w0).expect("w0 temp fill");
        let fill_w1_a = place_on(&w1).expect("w1_a");
        let fill_w1_b = place_on(&w1).expect("w1_b");
        let Err(Unplaced::Held(t1)) =
            engine.place(&request(-100, 0, None, WorkerLists::Single(both.lent())))
        else {
            panic!("expected t1 to queue");
        };
        drop((fill_w1_a, fill_w1_b));
        let mut t1_turn = pin!(engine.turn(t1));
        let mut noop_cx = Context::from_waker(Waker::noop());
        assert_eq!(t1_turn.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));
        drop(fill_w0);

        let w1_reads = Arc::new(AtomicUsize::new(0));
        let saw_file_locked = Arc::new(AtomicBool::new(false));
        let w1_reads_hook = Arc::clone(&w1_reads);
        let locked_hook = Arc::clone(&saw_file_locked);
        let _load_hook = on_worker_load(move |worker| {
            if worker.url() == w1_url {
                w1_reads_hook.fetch_add(1, Ordering::SeqCst);
            }
            if engine.tickets.file_locked() {
                locked_hook.store(true, Ordering::SeqCst);
            }
        });

        let (ended, t2_cell) = end_first_under_late_mark_step(engine, first);
        let g_race: Arc<parking_lot::Mutex<Option<WorkerLoadGuard>>> =
            Arc::new(parking_lot::Mutex::new(None));
        let g_w1: Arc<parking_lot::Mutex<Vec<WorkerLoadGuard>>> =
            Arc::new(parking_lot::Mutex::new(Vec::new()));
        let g_race_hook = Arc::clone(&g_race);
        let g_w1_hook = Arc::clone(&g_w1);
        let w0_hook = Arc::clone(&w0);
        let w1_hook = Arc::clone(&w1);
        at_the_wake_one(move || {
            *g_race_hook.lock() = Some(Placed::from(Arc::clone(&w0_hook)).guard(None));
            let mut guards = g_w1_hook.lock();
            guards.push(Placed::from(Arc::clone(&w1_hook)).guard(None));
            guards.push(Placed::from(Arc::clone(&w1_hook)).guard(None));
        });

        let second = place_on(&w0).expect("second on w0");
        assert!(ended.get());
        let t2 = t2_cell.take().expect("t2 queued");
        let mut t2_turn = pin!(engine.turn(t2));
        assert!(t2_turn.as_mut().poll(&mut noop_cx).is_pending());

        w1_reads.store(0, Ordering::SeqCst);
        saw_file_locked.store(false, Ordering::SeqCst);
        drop(second);

        assert!(
            t2_turn.as_mut().poll(&mut noop_cx).is_pending(),
            "keyed release wake on w0 must keep unverified w1 excluded against t1's outstanding turn"
        );
        assert_eq!(w1_reads.load(Ordering::SeqCst), 0);
        assert!(!saw_file_locked.load(Ordering::SeqCst));

        drop(g_w1.lock().pop());
        engine.sweep(Instant::now());
        assert_eq!(t2_turn.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));

        drop((g_race, g_w1));
        engine.give_up(t1, ReleaseReason::ClientGone);
        engine.give_up(t2, ReleaseReason::ClientGone);
    }
}

#[tokio::test]
async fn non_refresh_wake_retries_after_concurrent_reconciliation_clears_partial() {
    use crate::engine::framework::admission::booked::tests::{
        at_the_partial_read, reopened_for_test,
    };

    let (engine, w0, w1, both, _) = unobservable_in_flight_fixture();
    let place_on = |worker: &Arc<dyn Worker>| {
        let admits = |candidate: &dyn Worker| candidate.url() == worker.url();
        engine
            .place(&PlaceRequest {
                admits: Some(&admits),
                ..request(-100, 0, None, WorkerLists::Single(both.lent()))
            })
            .map(Placement::kept)
    };

    let mut w1_s1 = place_on(&w1).expect("w1_s1");
    w1_s1.sent(Side::Single);
    let mut w1_s2 = place_on(&w1).expect("w1_s2");
    w1_s2.sent(Side::Single);
    let mut first = place_on(&w0).expect("w0 first");
    first.sent(Side::Single);

    let (ended, ticket) = end_first_under_late_mark_step(engine, first);
    let g_race: Arc<parking_lot::Mutex<Option<WorkerLoadGuard>>> =
        Arc::new(parking_lot::Mutex::new(None));
    let g_race_hook = Arc::clone(&g_race);
    let w0_hook = Arc::clone(&w0);
    at_the_wake_one(move || {
        *g_race_hook.lock() = Some(Placed::from(Arc::clone(&w0_hook)).guard(None));
    });

    let second = place_on(&w0).expect("second on w0");
    assert!(ended.get());
    let ticket = ticket.take().expect("ticket queued");
    let mut turn = pin!(engine.turn(ticket));
    let mut noop_cx = Context::from_waker(Waker::noop());
    assert!(turn.as_mut().poll(&mut noop_cx).is_pending());

    let doc = engine.in_force();
    let admitted = Arc::clone(doc.spec.engine().admitted().expect("admitted"));
    let room = Rooms::room(&*doc, "batch", MODEL, FIRST).expect("batch room");
    let w0_key = worker_id(w0.as_ref());

    // Drop g_race and credit w0 while keeping the room partial with withheld == false.
    drop(g_race.lock().take());
    let _ = admitted.recheck_unobservable_member(&room, reopened_for_test(w0_key, 0));
    assert!(room.unobservable_partial());
    assert!(!room.set_unobservable_withheld(false));

    let hook_ran = Arc::new(AtomicBool::new(false));
    let arrival_saw_withheld = Arc::new(AtomicBool::new(true));
    let hook_ran_flag = Arc::clone(&hook_ran);
    let arrival_withheld_flag = Arc::clone(&arrival_saw_withheld);
    let admitted_hook = Arc::clone(&admitted);
    let room_hook = Arc::clone(&room);
    at_the_partial_read(move || {
        hook_ran_flag.store(true, Ordering::SeqCst);
        let reopened = admitted_hook.recheck_unobservable_in_flight(&room_hook);
        assert!(!reopened, "neither cached mark changed");
        let withheld =
            !room_hook.unobservable_partial() && room_hook.set_unobservable_withheld(false);
        arrival_withheld_flag.store(withheld, Ordering::SeqCst);
    });

    engine.tickets.woken(&*doc, Instant::now());
    assert!(
        hook_ran.load(Ordering::SeqCst),
        "partial-read hook must fire"
    );
    assert!(
        !arrival_saw_withheld.load(Ordering::SeqCst),
        "concurrent arrival cleared partial while withheld was still false"
    );
    assert_eq!(
        turn.as_mut().poll(&mut noop_cx),
        Poll::Ready(Turn::Now),
        "non-refresh wake must retry after publishing withheld when reconciliation completed"
    );

    drop((second, w1_s1, w1_s2));
    engine.give_up(ticket, ReleaseReason::ClientGone);
}

#[tokio::test]
async fn keyed_wake_first_fit_checks_only_verified_member_without_scanning_observable_workers() {
    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "rr": { "filter": ["healthy"], "pick": "round-robin" }
        },
        "admissions": {
            "batch": {
                "load_limits": {
                    "single": [
                        { "limit": 2, "metrics": [{ "name": "sent.requests" }] },
                        { "limit": 2, "metrics": [{ "name": "candidate.in_flight" }] },
                        { "limit": 100, "metrics": [{ "name": "sent.tokens" }] }
                    ]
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
            { "match": { "model": MODEL }, "profile": "rr", "admission": "batch" }
        ]
    }))
    .expect("first-fit spec");
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load();
    let applied = AppliedSpec::validate_in(&spec, &catalog, &[]).expect("validates");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));

    let raw = pool(5);
    let u0 = smg_worker::test_support::without_runtime_state(Arc::clone(&raw[0]));
    let u1 = smg_worker::test_support::without_runtime_state(Arc::clone(&raw[1]));
    let o0 = Arc::clone(&raw[2]);
    let o1 = Arc::clone(&raw[3]);
    let o2 = Arc::clone(&raw[4]);
    let u0_url = u0.url().to_owned();
    let u1_url = u1.url().to_owned();
    let obs_urls = [
        o0.url().to_owned(),
        o1.url().to_owned(),
        o2.url().to_owned(),
    ];
    let all: &'static PublishedList = Box::leak(Box::new(PublishedList::new(Arc::from([
        Arc::clone(&u0),
        Arc::clone(&u1),
        Arc::clone(&o0),
        Arc::clone(&o1),
        Arc::clone(&o2),
    ]))));
    let tokens10: Vec<u32> = (0..10).collect();
    let tokens95: Vec<u32> = (0..95).collect();
    let place_on = |worker: &Arc<dyn Worker>, toks: &[u32]| {
        let admits = |candidate: &dyn Worker| candidate.url() == worker.url();
        engine
            .place(&PlaceRequest {
                priority: -100,
                admits: Some(&admits),
                prompt: Prompt {
                    tokens: Some(toks),
                    ..Prompt::NONE
                },
                ..PlaceRequest::of(MODEL, WorkerLists::Single(all.lent()))
            })
            .map(Placement::kept)
    };

    // u1 full (2/2); o0 has 100/100 tokens free, o1 and o2 have 90/100 tokens free.
    let u1_a = place_on(&u1, &tokens10).expect("u1_a");
    let u1_b = place_on(&u1, &tokens10).expect("u1_b");
    let mut first = place_on(&u0, &tokens10).expect("first on u0");
    first.sent(Side::Single);
    let fill_u0 = place_on(&u0, &tokens10).expect("fill_u0");
    let o1_keep = place_on(&o1, &tokens10).expect("o1_keep");
    let o2_keep = place_on(&o2, &tokens10).expect("o2_keep");
    let o0_tmp_a = place_on(&o0, &tokens10).expect("o0_tmp_a");
    let o0_tmp_b = place_on(&o0, &tokens10).expect("o0_tmp_b");
    let o1_tmp = place_on(&o1, &tokens10).expect("o1_tmp");
    let o2_tmp = place_on(&o2, &tokens10).expect("o2_tmp");

    let mut held_turns = Vec::new();
    for _ in 0..3 {
        let Err(Unplaced::Held(t)) = engine.place(&PlaceRequest {
            priority: -100,
            prompt: Prompt {
                tokens: Some(&tokens10),
                ..Prompt::NONE
            },
            ..PlaceRequest::of(MODEL, WorkerLists::Single(all.lent()))
        }) else {
            panic!("expected outstanding turn ticket to queue while all workers are full");
        };
        held_turns.push(t);
    }
    drop((o0_tmp_a, o0_tmp_b, o1_tmp, o2_tmp));
    let mut noop_cx = Context::from_waker(Waker::noop());
    for &t in &held_turns {
        let mut turn = pin!(engine.turn(t));
        assert_eq!(turn.as_mut().poll(&mut noop_cx), Poll::Ready(Turn::Now));
    }
    drop(fill_u0);

    let u0_reads = Arc::new(AtomicUsize::new(0));
    let u1_reads = Arc::new(AtomicUsize::new(0));
    let obs_reads = Arc::new(AtomicUsize::new(0));
    let saw_file_locked = Arc::new(AtomicBool::new(false));
    let u0_reads_hook = Arc::clone(&u0_reads);
    let u1_reads_hook = Arc::clone(&u1_reads);
    let obs_reads_hook = Arc::clone(&obs_reads);
    let locked_hook = Arc::clone(&saw_file_locked);
    let _load_hook = on_worker_load(move |worker| {
        if worker.url() == u0_url {
            u0_reads_hook.fetch_add(1, Ordering::SeqCst);
        } else if worker.url() == u1_url {
            u1_reads_hook.fetch_add(1, Ordering::SeqCst);
        } else if obs_urls.iter().any(|u| u == worker.url()) {
            obs_reads_hook.fetch_add(1, Ordering::SeqCst);
        }
        if engine.tickets.file_locked() {
            locked_hook.store(true, Ordering::SeqCst);
        }
    });

    let ended = Rc::new(Cell::new(false));
    let mark_ended = Rc::clone(&ended);
    let t_second_cell: Rc<Cell<Option<Ticket>>> = Rc::new(Cell::new(None));
    let t_second_store = Rc::clone(&t_second_cell);
    let t_head_cell = late_mark_with(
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
                    tokens_in: 10,
                    tokens_out: 1,
                    tokens_cached: 0,
                },
            );
            mark_ended.set(true);
        },
        move || {
            let doc = engine.in_force();
            let room = Rooms::room(&*doc, "batch", MODEL, FIRST).expect("batch room");
            let file95 = || {
                let facts = RequestFacts {
                    model: MODEL,
                    priority: -100,
                    prompt_tokens: 95,
                    ..RequestFacts::default()
                };
                match step(
                    engine.under(&doc),
                    &room,
                    &facts,
                    FIRST,
                    None,
                    None,
                    Instant::now(),
                    true,
                ) {
                    Step::Answer(Decision::Queue(q)) => Some(Ticket {
                        id: q.ticket,
                        max_wait_micros: q.max_wait_micros,
                    }),
                    _ => None,
                }
            };
            let head = file95();
            t_second_store.set(file95());
            head
        },
    );

    let full_scans = Arc::new(AtomicUsize::new(0));
    let scans_hook = Arc::clone(&full_scans);
    let u0_zero = Arc::clone(&u0_reads);
    let u1_zero = Arc::clone(&u1_reads);
    let obs_zero = Arc::clone(&obs_reads);
    let locked_zero = Arc::clone(&saw_file_locked);
    at_the_wake_one(move || {
        u0_zero.store(0, Ordering::SeqCst);
        u1_zero.store(0, Ordering::SeqCst);
        obs_zero.store(0, Ordering::SeqCst);
        locked_zero.store(false, Ordering::SeqCst);
        scans_hook.store(0, Ordering::SeqCst);
        let scans_inner = Arc::clone(&scans_hook);
        at_the_unobservable_recheck(move |_| {
            scans_inner.fetch_add(1, Ordering::SeqCst);
        });
    });

    // u0 now holds 10/100 tokens (90 remaining), so the 95-token head does not fit u0.
    let second = place_on(&u0, &tokens10).expect("second on u0");
    assert!(ended.get());
    assert_eq!(full_scans.load(Ordering::SeqCst), 0);
    assert_eq!(
        obs_reads.load(Ordering::SeqCst),
        0,
        "keyed first-fit wake must not scan observable workers under Tickets::file"
    );
    assert_eq!(u1_reads.load(Ordering::SeqCst), 0);
    assert!(
        !saw_file_locked.load(Ordering::SeqCst),
        "no worker.load() may run while Tickets::file is locked"
    );
    assert!(u0_reads.load(Ordering::SeqCst) > 0);

    let t_head = t_head_cell.take().expect("t_head queued");
    let t_second = t_second_cell.take().expect("t_second queued");
    let mut head_turn = pin!(engine.turn(t_head));
    assert!(
        head_turn.as_mut().poll(&mut noop_cx).is_pending(),
        "keyed wake defers unresolved 95-token sizing off the request path"
    );

    // Reconciliation resolves full sizing and wakes t_head against o0 (100/100 tokens free).
    let Err(Unplaced::Held(t_arr)) = engine.place(&PlaceRequest {
        priority: -100,
        prompt: Prompt {
            tokens: Some(&tokens95),
            ..Prompt::NONE
        },
        ..PlaceRequest::of(MODEL, WorkerLists::Single(all.lent()))
    }) else {
        panic!("expected arrival to queue behind t_second");
    };
    assert_eq!(
        head_turn.as_mut().poll(&mut noop_cx),
        Poll::Ready(Turn::Now),
        "reconciliation must wake deferred 95-token head on o0"
    );

    drop((second, o1_keep, o2_keep, u1_a, u1_b));
    for t in held_turns {
        engine.give_up(t, ReleaseReason::ClientGone);
    }
    engine.give_up(t_head, ReleaseReason::ClientGone);
    engine.give_up(t_second, ReleaseReason::ClientGone);
    engine.give_up(t_arr, ReleaseReason::ClientGone);
}

#[tokio::test]
async fn keyed_partial_wake_first_fit_rejects_verified_member_mid_restate() {
    use std::{sync::mpsc, time::Duration};

    use crate::engine::{
        framework::admission::{
            at_the_put_out_look,
            booked::tests::{at_the_partial_read, reopened_for_test},
        },
        in_process::tickets::Wake,
        Target,
    };

    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "rr": { "filter": ["healthy"], "pick": "round-robin" }
        },
        "admissions": {
            "batch": {
                "load_limits": {
                    "single": [
                        { "limit": 2, "metrics": [{ "name": "sent.requests" }] },
                        { "limit": 2, "metrics": [{ "name": "candidate.in_flight" }] },
                        { "limit": 1000, "metrics": [{ "name": "sent.tokens" }] }
                    ]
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
            },
            "gate": {
                "load_limits": {
                    "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{ "priority": -1, "size": 4, "timeout_ms": 5000 }]
                }
            }
        },
        "bindings": [
            { "match": { "model": MODEL }, "profile": "rr", "admission": "batch" },
            { "match": { "model": "gate-model" }, "profile": "rr", "admission": "gate" }
        ]
    }))
    .expect("first-fit spec");
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load();
    let applied = AppliedSpec::validate_in(&spec, &catalog, &[]).expect("validates");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));

    let raw = pool(3);
    let u0 = smg_worker::test_support::without_runtime_state(Arc::clone(&raw[0]));
    let u1 = smg_worker::test_support::without_runtime_state(Arc::clone(&raw[1]));
    let all: &'static PublishedList = Box::leak(Box::new(PublishedList::new(Arc::from([
        Arc::clone(&u0),
        Arc::clone(&u1),
    ]))));
    let gate_list: &'static PublishedList =
        Box::leak(Box::new(PublishedList::new(Arc::from([Arc::clone(
            &raw[2],
        )]))));
    let gate_fill = engine
        .place(&PlaceRequest {
            priority: -100,
            ..PlaceRequest::of("gate-model", WorkerLists::Single(gate_list.lent()))
        })
        .expect("fill gate worker")
        .kept();
    let Err(Unplaced::Held(t_gate)) = engine.place(&PlaceRequest {
        priority: -100,
        ..PlaceRequest::of("gate-model", WorkerLists::Single(gate_list.lent()))
    }) else {
        panic!("expected gate ticket to queue");
    };
    let tokens500: Vec<u32> = (0..500).collect();
    let tokens900: Vec<u32> = (0..900).collect();
    let place_on = |worker: &Arc<dyn Worker>, toks: Option<&[u32]>| {
        let admits = |candidate: &dyn Worker| candidate.url() == worker.url();
        engine
            .place(&PlaceRequest {
                priority: -100,
                admits: Some(&admits),
                prompt: Prompt {
                    tokens: toks,
                    ..Prompt::NONE
                },
                ..PlaceRequest::of(MODEL, WorkerLists::Single(all.lent()))
            })
            .map(Placement::kept)
    };

    // u1 is full (2/2); u0 holds a dispatched 900-token send (in `sent` and `on`, not yet restated).
    // `fill_u0` carries 0 tokens so u0 crosses only `sent.requests`/`sent.in_flight` and reopens
    // cleanly on drop without tripping `sent.tokens` hysteresis.
    let u1_a = place_on(&u1, None).expect("u1_a");
    let u1_b = place_on(&u1, None).expect("u1_b");
    let mut first = place_on(&u0, Some(&tokens900)).expect("first 900-token send on u0");
    first.sent(Side::Single);
    let fill_u0 = place_on(&u0, None).expect("fill u0 second slot");

    let Err(Unplaced::Held(t_500)) = engine.place(&PlaceRequest {
        priority: -100,
        prompt: Prompt {
            tokens: Some(&tokens500),
            ..Prompt::NONE
        },
        ..PlaceRequest::of(MODEL, WorkerLists::Single(all.lent()))
    }) else {
        panic!("expected 500-token first-fit ticket to queue while both workers are full");
    };
    drop(fill_u0);

    let mut turn_500 = pin!(engine.turn(t_500));
    let mut noop_cx = Context::from_waker(Waker::noop());
    assert!(
        turn_500.as_mut().poll(&mut noop_cx).is_pending(),
        "500-token ticket must not fit behind 900 tokens on u0"
    );

    let doc = engine.in_force();
    let admitted = Arc::clone(doc.spec.engine().admitted().expect("admitted"));
    let room = Rooms::room(&*doc, "batch", MODEL, FIRST).expect("batch room");
    let gate_room = Rooms::room(&*doc, "gate", "gate-model", FIRST).expect("gate room");
    let u0_id = worker_id(u0.as_ref());
    let _ = admitted.recheck_unobservable_member(&room, reopened_for_test(u0_id, 0));
    assert!(room.unobservable_partial());

    // Drive a keyed partial wake whose `wake_partial` -> `takes_verified` runs while u0's restate
    // has bumped `restating` to odd and drained its 900 dispatched tokens before publishing them.
    let wait = Duration::from_secs(5);
    let (in_recheck_tx, in_recheck_rx) = mpsc::channel();
    let (proceed_recheck_tx, proceed_recheck_rx) = mpsc::channel();
    let (holding_file_tx, holding_file_rx) = mpsc::channel();
    let (release_file_tx, release_file_rx) = mpsc::channel();

    let room_t1 = Arc::clone(&room);
    let t1 = std::thread::spawn(move || {
        let doc_t1 = engine.in_force();
        let paused = AtomicBool::new(false);
        let _hook = on_worker_load(move |_| {
            if !paused.swap(true, Ordering::SeqCst) {
                in_recheck_tx.send(()).expect("signal recheck entered");
                proceed_recheck_rx
                    .recv_timeout(wait)
                    .expect("proceed past recheck");
            }
        });
        engine.tickets.wake_one(
            (&room_t1, MODEL),
            Wake::Keyed(reopened_for_test(u0_id, 0)),
            &*doc_t1,
            Instant::now(),
        );
    });

    in_recheck_rx
        .recv_timeout(wait)
        .expect("t1 entered keyed recheck");

    let t2 = std::thread::spawn(move || {
        let doc_t2 = engine.in_force();
        at_the_partial_read(move || {
            holding_file_tx.send(()).expect("signal file locked");
            release_file_rx
                .recv_timeout(wait)
                .expect("release file lock");
        });
        engine.tickets.wake_one(
            (&gate_room, "gate-model"),
            Wake::Full,
            &*doc_t2,
            Instant::now(),
        );
    });

    holding_file_rx
        .recv_timeout(wait)
        .expect("t2 holds Tickets::file");
    proceed_recheck_tx
        .send(())
        .expect("let t1 release kept and wait on Tickets::file");

    let t1_cell = std::sync::Mutex::new(Some(t1));
    at_the_put_out_look(move || {
        release_file_tx
            .send(())
            .expect("release file lock while u0 is mid-restate");
        t1_cell
            .lock()
            .expect("t1 slot")
            .take()
            .expect("t1 handle")
            .join()
            .expect("keyed wake_one finished mid-restate");
    });

    let target = Target {
        id: u0_id,
        ..Target::default()
    };
    let (wake_all, keyed, faults) =
        admitted.restated_of_added_keyed(&target, &engine.clock, Instant::now());
    assert_eq!(faults, 0);
    t2.join().expect("woken thread finished");

    assert!(
        turn_500.as_mut().poll(&mut noop_cx).is_pending(),
        "keyed partial wake must not grant 500-token first-fit ticket over 1000-token limit mid-restate"
    );
    assert!(
        !wake_all,
        "mid-restate verified-fit deferral must not trigger a global wake obligation"
    );
    assert_eq!(
        keyed.len(),
        1,
        "mid-restate rejection in takes_verified must propagate a keyed retry"
    );
    assert_eq!(keyed[0].1, (u0_id, 0));

    // Once restate has settled on an even turn, file a 100-token ticket while bookings are
    // blocked so it cannot turn during filing, release the hold quietly, and verify it is
    // Pending before the keyed partial wake and Ready afterward.
    assert!(room.unobservable_partial());
    assert!(room.begin_unbook_hold());
    let facts_100 = RequestFacts {
        model: MODEL,
        priority: -100,
        prompt_tokens: 100,
        ..RequestFacts::default()
    };
    let Step::Answer(Decision::Queue(queued_100)) = step(
        engine.under(&doc),
        &room,
        &facts_100,
        FIRST,
        None,
        None,
        Instant::now(),
        true,
    ) else {
        panic!("expected 100-token ticket to queue behind t_500 while bookings are blocked");
    };
    let t_100 = Ticket {
        id: queued_100.ticket,
        max_wait_micros: queued_100.max_wait_micros,
    };
    assert!(room.end_unbook_hold_quiet());
    assert!(room.unobservable_partial());
    let mut turn_100 = pin!(engine.turn(t_100));
    assert!(
        turn_100.as_mut().poll(&mut noop_cx).is_pending(),
        "100-token ticket must remain Pending before the post-restate keyed wake"
    );
    engine.tickets.wake_one(
        (&room, MODEL),
        Wake::Keyed(reopened_for_test(u0_id, 0)),
        &*doc,
        Instant::now(),
    );
    assert_eq!(
        turn_100.as_mut().poll(&mut noop_cx),
        Poll::Ready(Turn::Now),
        "post-restate keyed partial wake must admit a fitting 100-token ticket"
    );
    assert!(
        turn_500.as_mut().poll(&mut noop_cx).is_pending(),
        "500-token ticket still exceeds u0's 1000-token limit"
    );

    drop((first, u1_a, u1_b, gate_fill));
    engine.give_up(t_500, ReleaseReason::ClientGone);
    engine.give_up(t_100, ReleaseReason::ClientGone);
    engine.give_up(t_gate, ReleaseReason::ClientGone);
}

#[tokio::test]
async fn pinned_rank_release_wakes_fifo_waiter_on_covering_wide_admission_room() {
    use crate::engine::framework::admission::booked::tests::reopened_for_test;

    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "rr": { "filter": ["healthy"], "pick": "round-robin" }
        },
        "admissions": {
            "wide_room": {
                "load_limits": {
                    "single": [
                        { "limit": 2, "metrics": [{ "name": "sent.requests" }] },
                        { "limit": 2, "metrics": [{ "name": "candidate.in_flight" }] }
                    ]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{ "priority": -1, "size": 8, "timeout_ms": 5000 }]
                }
            },
            "pinned_room": {
                "load_limits": {
                    "single": [
                        { "limit": 2, "metrics": [{ "name": "sent.requests" }] },
                        { "limit": 2, "metrics": [{ "name": "candidate.in_flight" }] }
                    ]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{ "priority": -1, "size": 8, "timeout_ms": 5000 }]
                }
            }
        },
        "bindings": [
            { "match": { "model": "wide-model" }, "profile": "rr", "admission": "wide_room" },
            { "match": { "model": "pinned-model" }, "profile": "rr", "admission": "pinned_room" }
        ]
    }))
    .expect("wide and pinned spec");
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load();
    let applied = AppliedSpec::validate_in(&spec, &catalog, &[]).expect("validates");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));

    let ranked = |addr: &str, rank: Option<usize>, ranks: Option<usize>| -> Arc<dyn Worker> {
        let mut spec = WorkerSpec::new(addr.to_owned());
        (spec.dp_rank, spec.dp_size) = (rank, ranks);
        let worker = <BasicWorkerBuilder>::from_spec(spec)
            .health_config(no_health_check())
            .build();
        worker.set_status(WorkerStatus::Ready);
        smg_worker::test_support::without_runtime_state(Arc::new(worker))
    };

    let wide_w0 = ranked("http://wide-dp:8000", None, Some(4));
    let wide_w1 = ranked("http://wide-other:8000", None, None);
    let pinned_r2 = ranked("http://wide-dp:8000", Some(2), None);
    let wide_id = worker_id(wide_w0.as_ref());
    assert_eq!(worker_id(pinned_r2.as_ref()), wide_id);

    let wide_url = wide_w0.url().to_owned();
    let other_url = wide_w1.url().to_owned();
    let wide_list: &'static PublishedList = Box::leak(Box::new(PublishedList::new(Arc::from([
        Arc::clone(&wide_w0),
        Arc::clone(&wide_w1),
    ]))));
    let pinned_list: &'static PublishedList =
        Box::leak(Box::new(PublishedList::new(Arc::from([Arc::clone(
            &pinned_r2,
        )]))));

    let place_on = |model: &'static str, list: &'static PublishedList, worker: &Arc<dyn Worker>| {
        let admits = |candidate: &dyn Worker| candidate.url() == worker.url();
        engine
            .place(&PlaceRequest {
                priority: -100,
                admits: Some(&admits),
                ..PlaceRequest::of(model, WorkerLists::Single(list.lent()))
            })
            .map(Placement::kept)
    };

    let mut w1_a = place_on("wide-model", wide_list, &wide_w1).expect("w1_a");
    w1_a.sent(Side::Single);
    let mut w1_b = place_on("wide-model", wide_list, &wide_w1).expect("w1_b");
    w1_b.sent(Side::Single);
    let mut wide_req = place_on("wide-model", wide_list, &wide_w0).expect("wide_req");
    wide_req.sent(Side::Single);

    // A send on pinned rank 2 shares `senders[(wide_id, 2)]` with the covering wide (wide_id, 0).
    let mut pinned_req = place_on("pinned-model", pinned_list, &pinned_r2).expect("pinned_req");
    pinned_req.sent(Side::Single);

    let Err(Unplaced::Held(t_wide)) = engine.place(&PlaceRequest {
        priority: -100,
        ..PlaceRequest::of("wide-model", WorkerLists::Single(wide_list.lent()))
    }) else {
        panic!("expected wide-room FIFO waiter to queue while wide_w0 and wide_w1 are full");
    };
    let mut turn = pin!(engine.turn(t_wide));
    let mut noop_cx = Context::from_waker(Waker::noop());
    assert!(turn.as_mut().poll(&mut noop_cx).is_pending());

    let doc = engine.in_force();
    let admitted = Arc::clone(doc.spec.engine().admitted().expect("admitted"));
    let wide_room = Rooms::room(&*doc, "wide_room", "wide-model", FIRST).expect("wide_room");
    let _ = admitted.recheck_unobservable_member(&wide_room, reopened_for_test(wide_id, 0));
    assert!(wide_room.unobservable_partial());

    let wide_w0_reads = Arc::new(AtomicUsize::new(0));
    let wide_w1_reads = Arc::new(AtomicUsize::new(0));
    let full_scans = Arc::new(AtomicUsize::new(0));
    let saw_file_locked = Arc::new(AtomicBool::new(false));
    let w0_reads_hook = Arc::clone(&wide_w0_reads);
    let w1_reads_hook = Arc::clone(&wide_w1_reads);
    let locked_hook = Arc::clone(&saw_file_locked);
    let _load_hook = on_worker_load(move |worker| {
        if worker.url() == wide_url {
            w0_reads_hook.fetch_add(1, Ordering::SeqCst);
        } else if worker.url() == other_url {
            w1_reads_hook.fetch_add(1, Ordering::SeqCst);
        }
        if engine.tickets.file_locked() {
            locked_hook.store(true, Ordering::SeqCst);
        }
    });
    let scans_hook = Arc::clone(&full_scans);
    at_the_unobservable_recheck(move |_| {
        scans_hook.fetch_add(1, Ordering::SeqCst);
    });

    // Out-of-span rank 4 must NOT match the wide `(wide_id, 0)` registration with `ranks = 4`.
    let _ = admitted.recheck_unobservable_member(&wide_room, reopened_for_test(wide_id, 4));
    assert_eq!(
        wide_w0_reads.load(Ordering::SeqCst),
        0,
        "out-of-span rank 4 must not resolve to wide (id, 0) covering 0..4"
    );

    // Ending the pinned rank-2 send must resolve covering `(wide_id, 0)` and wake `t_wide`.
    pinned_req.ended(
        Side::Single,
        Outcome {
            side: Side::Single,
            served: wide_id,
            status: 200,
            class: TransportClass::Ok,
            ttft_micros: 0,
            duration_micros: 0,
            tokens_in: 1,
            tokens_out: 1,
            tokens_cached: 0,
        },
    );

    assert_eq!(
        turn.as_mut().poll(&mut noop_cx),
        Poll::Ready(Turn::Now),
        "pinned rank-2 release must wake FIFO waiter on covering wide (id, 0) admission room"
    );
    assert_eq!(full_scans.load(Ordering::SeqCst), 0);
    assert_eq!(wide_w1_reads.load(Ordering::SeqCst), 0);
    assert!(wide_w0_reads.load(Ordering::SeqCst) > 0);
    assert!(!saw_file_locked.load(Ordering::SeqCst));

    drop((pinned_req, wide_req, w1_a, w1_b));
    engine.give_up(t_wide, ReleaseReason::ClientGone);
}

#[tokio::test]
async fn steadily_panicking_unobservable_member_does_not_pin_partial_room() {
    use crate::engine::framework::admission::booked::tests::reopened_for_test;

    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "rr": { "filter": ["healthy", "not-overloaded", "not-tried"], "pick": "round-robin" }
        },
        "admissions": {
            "batch": {
                "load_limits": {
                    "single": [
                        { "limit": 2, "metrics": [{ "name": "sent.requests" }] },
                        { "limit": 2, "metrics": [{ "name": "candidate.in_flight" }] }
                    ]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{ "priority": -1, "size": 8, "timeout_ms": 5000 }]
                }
            }
        },
        "bindings": [
            { "match": { "model": MODEL }, "profile": "rr", "admission": "batch" }
        ]
    }))
    .expect("three-worker unobservable spec");
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load();
    let applied = AppliedSpec::validate_in(&spec, &catalog, &[]).expect("validates");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));

    let raw = pool(3);
    let w0 = smg_worker::test_support::without_runtime_state(Arc::clone(&raw[0]));
    let w1 = smg_worker::test_support::without_runtime_state(Arc::clone(&raw[1]));
    let w2 = smg_worker::test_support::without_runtime_state(Arc::clone(&raw[2]));
    let w2_url = w2.url().to_owned();
    let all: &'static PublishedList = Box::leak(Box::new(PublishedList::new(Arc::from([
        Arc::clone(&w0),
        Arc::clone(&w1),
        Arc::clone(&w2),
    ]))));

    // Staff all three workers while healthy, then arm a steady panic on w2.
    let seed = engine
        .place(&request(-100, 0, None, WorkerLists::Single(all.lent())))
        .expect("seed placement");
    drop(seed);

    let panic_w2 = Arc::new(AtomicBool::new(false));
    let panic_flag = Arc::clone(&panic_w2);
    let panic_url = w2_url.clone();
    let _load_hook = on_worker_load(move |worker| {
        if worker.url() == panic_url && panic_flag.load(Ordering::SeqCst) {
            std::panic::panic_any("steady panic on w2 load");
        }
    });

    let doc = engine.in_force();
    let admitted = Arc::clone(doc.spec.engine().admitted().expect("admitted"));
    let room = Rooms::room(&*doc, "batch", MODEL, FIRST).expect("batch room");
    let w0_id = worker_id(w0.as_ref());

    let _ = admitted.recheck_unobservable_member(&room, reopened_for_test(w0_id, 0));
    assert!(room.unobservable_partial());

    panic_w2.store(true, Ordering::SeqCst);

    // Full recheck observes w2 fail-closed (`i64::MAX`) and w0+w1 steadily open: must clear partial.
    let _ = admitted.recheck_unobservable_in_flight(&room);
    assert!(
        !room.unobservable_partial(),
        "steadily panicking w2 (i64::MAX, fail-closed) must not pin unobservable_partial forever"
    );

    // Healthy siblings w0 and w1 must serve their full 4-slot capacity while w2 stays excluded.
    let mut kept = Vec::new();
    for i in 0..4 {
        let placed = engine
            .place(&request(-100, 0, None, WorkerLists::Single(all.lent())))
            .unwrap_or_else(|e| panic!("healthy placement {i} should succeed, got {e:?}"))
            .kept();
        assert_ne!(
            placed.worker.url(),
            w2_url,
            "panicking w2 must remain fail-closed"
        );
        kept.push(placed);
    }
    let Err(Unplaced::Held(t_fifth)) =
        engine.place(&request(-100, 0, None, WorkerLists::Single(all.lent())))
    else {
        panic!("5th placement must queue while healthy siblings are full and w2 is fail-closed");
    };
    drop(kept);
    engine.give_up(t_fifth, ReleaseReason::ClientGone);

    // Whole restate via sweep must also clear partial under steady w2 panic.
    let _ = admitted.recheck_unobservable_member(&room, reopened_for_test(w0_id, 0));
    assert!(room.unobservable_partial());
    engine.sweep(Instant::now());
    assert!(
        !room.unobservable_partial(),
        "sweep confirmation must also clear unobservable_partial with steady i64::MAX member"
    );
    let after_sweep = engine
        .place(&request(-100, 0, None, WorkerLists::Single(all.lent())))
        .expect("healthy sibling serves after sweep")
        .kept();
    assert_ne!(after_sweep.worker.url(), w2_url);
    drop(after_sweep);
}

#[tokio::test]
async fn takes_verified_retry_rereads_published_in_flight_across_restate() {
    use smg_worker::load::state::{one_rank_load_reqs_only, LoadSnapshot};

    use crate::engine::{
        framework::admission::booked::tests::{at_the_verified_read, reopened_for_test},
        in_process::tickets::Wake,
    };

    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "rr": { "filter": ["healthy"], "pick": "round-robin" }
        },
        "admissions": {
            "batch": {
                "load_limits": {
                    "single": [{
                        "limit": 10,
                        "metrics": [
                            { "name": "load.queued" },
                            { "name": "sent.tokens" },
                            { "name": "candidate.in_flight" }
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
            { "match": { "model": MODEL }, "profile": "rr", "admission": "batch" }
        ]
    }))
    .expect("first-fit combined queued+tokens+in_flight spec");
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load();
    let applied = AppliedSpec::validate_in(&spec, &catalog, &[]).expect("validates");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));

    let raw = pool(2);
    let u0 = smg_worker::test_support::without_runtime_state(Arc::clone(&raw[0]));
    let u1 = smg_worker::test_support::without_runtime_state(Arc::clone(&raw[1]));
    let u0_url = u0.url().to_owned();
    let u1_url = u1.url().to_owned();
    let all: &'static PublishedList = Box::leak(Box::new(PublishedList::new(Arc::from([
        Arc::clone(&u0),
        Arc::clone(&u1),
    ]))));

    let snapshot = |q0: i32, q1: i32| {
        LoadSnapshot::from_loads_for_test(vec![
            (u0_url.clone(), one_rank_load_reqs_only(q0, 0.0, 0.0)),
            (u1_url.clone(), one_rank_load_reqs_only(q1, 0.0, 0.0)),
        ])
    };

    // Join both unobservable workers; workers are uncounted before the first load report.
    let Err(Unplaced::Held(init_t)) = engine.place(&PlaceRequest {
        priority: -100,
        ..PlaceRequest::of(MODEL, WorkerLists::Single(all.lent()))
    }) else {
        panic!("expected initial request to queue before first report");
    };
    engine.give_up(init_t, ReleaseReason::ClientGone);

    // Generation 1: u0 has (queued = 8, in_flight = 0) and u1 is full (queued = 10).
    // A 2-token ticket costs 3 (sent.tokens = 2 + sent.in_flight = 1): 8 + 0 + 3 = 11 > 10.
    engine.reported(&snapshot(8, 10), Instant::now());

    let doc = engine.in_force();
    let admitted = Arc::clone(doc.spec.engine().admitted().expect("admitted"));
    let room = Rooms::room(&*doc, "batch", MODEL, FIRST).expect("batch room");
    let u0_id = worker_id(u0.as_ref());
    let _ = admitted.recheck_unobservable_member(&room, reopened_for_test(u0_id, 0));
    assert!(room.unobservable_partial());

    let file_tokens = |tokens: u32| -> Ticket {
        assert!(room.begin_unbook_hold());
        let facts = RequestFacts {
            model: MODEL,
            priority: -100,
            prompt_tokens: tokens,
            ..RequestFacts::default()
        };
        let Step::Answer(Decision::Queue(q)) = step(
            engine.under(&doc),
            &room,
            &facts,
            FIRST,
            None,
            None,
            Instant::now(),
            true,
        ) else {
            panic!("expected {tokens}-token ticket to queue while bookings are blocked");
        };
        assert!(room.end_unbook_hold_quiet());
        Ticket {
            id: q.ticket,
            max_wait_micros: q.max_wait_micros,
        }
    };

    let t_2 = file_tokens(2);
    let mut turn_2 = pin!(engine.turn(t_2));
    let mut noop_cx = Context::from_waker(Waker::noop());
    assert!(turn_2.as_mut().poll(&mut noop_cx).is_pending());

    // Mid-check, transition u0 from (queued = 8, in_flight = 0) to (queued = 7, in_flight = 1):
    // both consistent generations total 11 > 10, while mixing queued = 7 with stale in_flight = 0
    // would wrongly accept 7 + 0 + 3 = 10.
    let g_u0: Arc<parking_lot::Mutex<Option<WorkerLoadGuard>>> =
        Arc::new(parking_lot::Mutex::new(None));
    let g_u0_hook = Arc::clone(&g_u0);
    let u0_hook = Arc::clone(&u0);
    let admitted_hook = Arc::clone(&admitted);
    let loads_gen2 = snapshot(7, 10);
    let hook_ran = Arc::new(AtomicBool::new(false));
    let hook_ran_flag = Arc::clone(&hook_ran);
    at_the_verified_read(move || {
        hook_ran_flag.store(true, Ordering::SeqCst);
        *g_u0_hook.lock() = Some(Placed::from(u0_hook).guard(None));
        admitted_hook.reported(&loads_gen2, &engine.clock, Instant::now());
    });

    engine.tickets.wake_one(
        (&room, MODEL),
        Wake::Keyed(reopened_for_test(u0_id, 0)),
        &*doc,
        Instant::now(),
    );
    assert!(
        hook_ran.load(Ordering::SeqCst),
        "verified-read hook must fire"
    );
    assert!(
        turn_2.as_mut().poll(&mut noop_cx).is_pending(),
        "takes_verified retry must reread published last_unobservable_in_flight instead of mixing queued=7 with stale in_flight=0"
    );

    // Positive control: a 1-token ticket costs 2 (7 + 1 + 2 = 10 <= 10) and must fit after restate.
    let t_1 = file_tokens(1);
    let mut turn_1 = pin!(engine.turn(t_1));
    assert!(
        turn_1.as_mut().poll(&mut noop_cx).is_pending(),
        "1-token ticket must stay Pending before the keyed wake"
    );
    engine.tickets.wake_one(
        (&room, MODEL),
        Wake::Keyed(reopened_for_test(u0_id, 0)),
        &*doc,
        Instant::now(),
    );
    assert_eq!(
        turn_1.as_mut().poll(&mut noop_cx),
        Poll::Ready(Turn::Now),
        "1-token ticket (7 + 1 + 2 = 10) must fit on u0 after restate"
    );
    assert!(
        turn_2.as_mut().poll(&mut noop_cx).is_pending(),
        "2-token ticket (7 + 1 + 3 = 11) must still stay Pending"
    );

    drop(g_u0.lock().take());
    engine.give_up(t_2, ReleaseReason::ClientGone);
    engine.give_up(t_1, ReleaseReason::ClientGone);
}

#[tokio::test]
async fn verified_fit_mid_restate_deferral_retries_keyed_without_global_scan() {
    use std::{sync::mpsc, time::Duration};

    use crate::engine::{
        framework::admission::{
            at_the_put_out_look,
            booked::tests::{at_the_partial_read, reopened_for_test},
        },
        in_process::tickets::Wake,
    };

    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "rr": { "filter": ["healthy"], "pick": "round-robin" }
        },
        "admissions": {
            "batch": {
                "load_limits": {
                    "single": [
                        { "limit": 2, "metrics": [{ "name": "sent.requests" }] },
                        { "limit": 2, "metrics": [{ "name": "candidate.in_flight" }] },
                        { "limit": 1000, "metrics": [{ "name": "sent.tokens" }] }
                    ]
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
            },
            "other": {
                "load_limits": {
                    "single": [
                        { "limit": 2, "metrics": [{ "name": "sent.requests" }] },
                        { "limit": 2, "metrics": [{ "name": "candidate.in_flight" }] }
                    ]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{ "priority": -1, "size": 4, "timeout_ms": 5000 }]
                }
            },
            "gate": {
                "load_limits": {
                    "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{ "priority": -1, "size": 4, "timeout_ms": 5000 }]
                }
            }
        },
        "bindings": [
            { "match": { "model": MODEL }, "profile": "rr", "admission": "batch" },
            { "match": { "model": "other-model" }, "profile": "rr", "admission": "other" },
            { "match": { "model": "gate-model" }, "profile": "rr", "admission": "gate" }
        ]
    }))
    .expect("three-room spec");
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load();
    let applied = AppliedSpec::validate_in(&spec, &catalog, &[]).expect("validates");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));

    let raw = pool(5);
    let u0 = smg_worker::test_support::without_runtime_state(Arc::clone(&raw[0]));
    let u1 = smg_worker::test_support::without_runtime_state(Arc::clone(&raw[1]));
    let other_u0 = smg_worker::test_support::without_runtime_state(Arc::clone(&raw[2]));
    let other_u1 = smg_worker::test_support::without_runtime_state(Arc::clone(&raw[3]));
    let u1_url = u1.url().to_owned();
    let other_u0_url = other_u0.url().to_owned();
    let other_u1_url = other_u1.url().to_owned();

    let batch_list: &'static PublishedList = Box::leak(Box::new(PublishedList::new(Arc::from([
        Arc::clone(&u0),
        Arc::clone(&u1),
    ]))));
    let other_list: &'static PublishedList = Box::leak(Box::new(PublishedList::new(Arc::from([
        Arc::clone(&other_u0),
        Arc::clone(&other_u1),
    ]))));
    let gate_list: &'static PublishedList =
        Box::leak(Box::new(PublishedList::new(Arc::from([Arc::clone(
            &raw[4],
        )]))));

    // Fill unrelated waiting room "other" (with unobservable workers) and "gate".
    let gate_fill = engine
        .place(&PlaceRequest {
            priority: -100,
            ..PlaceRequest::of("gate-model", WorkerLists::Single(gate_list.lent()))
        })
        .expect("fill gate")
        .kept();
    let Err(Unplaced::Held(t_gate)) = engine.place(&PlaceRequest {
        priority: -100,
        ..PlaceRequest::of("gate-model", WorkerLists::Single(gate_list.lent()))
    }) else {
        panic!("expected gate ticket to queue");
    };
    let mut other_kept = Vec::new();
    for _ in 0..4 {
        other_kept.push(
            engine
                .place(&PlaceRequest {
                    priority: -100,
                    ..PlaceRequest::of("other-model", WorkerLists::Single(other_list.lent()))
                })
                .expect("fill other room")
                .kept(),
        );
    }
    let Err(Unplaced::Held(t_other)) = engine.place(&PlaceRequest {
        priority: -100,
        ..PlaceRequest::of("other-model", WorkerLists::Single(other_list.lent()))
    }) else {
        panic!("expected other-room ticket to queue");
    };

    let tokens500: Vec<u32> = (0..500).collect();
    let tokens900: Vec<u32> = (0..900).collect();
    let place_on = |worker: &Arc<dyn Worker>, toks: Option<&[u32]>| {
        let admits = |candidate: &dyn Worker| candidate.url() == worker.url();
        engine
            .place(&PlaceRequest {
                priority: -100,
                admits: Some(&admits),
                prompt: Prompt {
                    tokens: toks,
                    ..Prompt::NONE
                },
                ..PlaceRequest::of(MODEL, WorkerLists::Single(batch_list.lent()))
            })
            .map(Placement::kept)
    };

    let u1_a = place_on(&u1, None).expect("u1_a");
    let u1_b = place_on(&u1, None).expect("u1_b");
    let mut first = place_on(&u0, Some(&tokens900)).expect("900-token send on u0");
    first.sent(Side::Single);
    let fill_u0 = place_on(&u0, None).expect("fill u0 second slot");

    let Err(Unplaced::Held(t_500)) = engine.place(&PlaceRequest {
        priority: -100,
        prompt: Prompt {
            tokens: Some(&tokens500),
            ..Prompt::NONE
        },
        ..PlaceRequest::of(MODEL, WorkerLists::Single(batch_list.lent()))
    }) else {
        panic!("expected 500-token ticket to queue");
    };
    drop(fill_u0);

    let doc = engine.in_force();
    let admitted = Arc::clone(doc.spec.engine().admitted().expect("admitted"));
    let room = Rooms::room(&*doc, "batch", MODEL, FIRST).expect("batch room");
    let gate_room = Rooms::room(&*doc, "gate", "gate-model", FIRST).expect("gate room");
    let u0_id = worker_id(u0.as_ref());
    let _ = admitted.recheck_unobservable_member(&room, reopened_for_test(u0_id, 0));
    assert!(room.unobservable_partial());

    // Queue a fitting 100-token ticket while bookings are blocked so only the post-restate
    // keyed retry can grant it after the mid-restate deferral.
    assert!(room.begin_unbook_hold());
    let facts_100 = RequestFacts {
        model: MODEL,
        priority: -100,
        prompt_tokens: 100,
        ..RequestFacts::default()
    };
    let Step::Answer(Decision::Queue(q_100)) = step(
        engine.under(&doc),
        &room,
        &facts_100,
        FIRST,
        None,
        None,
        Instant::now(),
        true,
    ) else {
        panic!("expected 100-token ticket to queue while bookings are blocked");
    };
    let t_100 = Ticket {
        id: q_100.ticket,
        max_wait_micros: q_100.max_wait_micros,
    };
    assert!(room.end_unbook_hold_quiet());
    assert!(room.unobservable_partial());

    let mut turn_500 = pin!(engine.turn(t_500));
    let mut turn_100 = pin!(engine.turn(t_100));
    let mut noop_cx = Context::from_waker(Waker::noop());
    assert!(turn_500.as_mut().poll(&mut noop_cx).is_pending());
    assert!(turn_100.as_mut().poll(&mut noop_cx).is_pending());

    let wait = Duration::from_secs(5);
    let (in_recheck_tx, in_recheck_rx) = mpsc::channel();
    let (proceed_recheck_tx, proceed_recheck_rx) = mpsc::channel();
    let (holding_file_tx, holding_file_rx) = mpsc::channel();
    let (release_file_tx, release_file_rx) = mpsc::channel();

    let room_t1 = Arc::clone(&room);
    let t1 = std::thread::spawn(move || {
        let doc_t1 = engine.in_force();
        let paused = AtomicBool::new(false);
        let _hook = on_worker_load(move |_| {
            if !paused.swap(true, Ordering::SeqCst) {
                in_recheck_tx.send(()).expect("signal recheck entered");
                proceed_recheck_rx
                    .recv_timeout(wait)
                    .expect("proceed past recheck");
            }
        });
        engine.tickets.wake_one(
            (&room_t1, MODEL),
            Wake::Keyed(reopened_for_test(u0_id, 0)),
            &*doc_t1,
            Instant::now(),
        );
    });

    in_recheck_rx
        .recv_timeout(wait)
        .expect("t1 entered keyed recheck");

    let t2 = std::thread::spawn(move || {
        let doc_t2 = engine.in_force();
        at_the_partial_read(move || {
            holding_file_tx.send(()).expect("signal file locked");
            release_file_rx
                .recv_timeout(wait)
                .expect("release file lock");
        });
        engine.tickets.wake_one(
            (&gate_room, "gate-model"),
            Wake::Full,
            &*doc_t2,
            Instant::now(),
        );
    });

    holding_file_rx
        .recv_timeout(wait)
        .expect("t2 holds Tickets::file");
    proceed_recheck_tx
        .send(())
        .expect("let t1 wait on Tickets::file");

    let full_scans = Arc::new(AtomicUsize::new(0));
    let u1_reads = Arc::new(AtomicUsize::new(0));
    let other_u0_reads = Arc::new(AtomicUsize::new(0));
    let other_u1_reads = Arc::new(AtomicUsize::new(0));
    let saw_file_locked = Arc::new(AtomicBool::new(false));
    let scans_hook = Arc::clone(&full_scans);
    at_the_unobservable_recheck(move |_| {
        scans_hook.fetch_add(1, Ordering::SeqCst);
    });
    let u1_hook = Arc::clone(&u1_reads);
    let o0_hook = Arc::clone(&other_u0_reads);
    let o1_hook = Arc::clone(&other_u1_reads);
    let locked_hook = Arc::clone(&saw_file_locked);
    let _main_load_hook = on_worker_load(move |worker| {
        if worker.url() == u1_url {
            u1_hook.fetch_add(1, Ordering::SeqCst);
        } else if worker.url() == other_u0_url {
            o0_hook.fetch_add(1, Ordering::SeqCst);
        } else if worker.url() == other_u1_url {
            o1_hook.fetch_add(1, Ordering::SeqCst);
        }
        if engine.tickets.file_locked() {
            locked_hook.store(true, Ordering::SeqCst);
        }
    });

    let t1_cell = std::sync::Mutex::new(Some(t1));
    let locked_reset = Arc::clone(&saw_file_locked);
    let wake_one_entered = Arc::new(AtomicUsize::new(0));
    let wake_one_hook = Arc::clone(&wake_one_entered);
    at_the_put_out_look(move || {
        release_file_tx
            .send(())
            .expect("release file lock while u0 is mid-restate");
        t1_cell
            .lock()
            .expect("t1 slot")
            .take()
            .expect("t1 handle")
            .join()
            .expect("keyed wake_one finished mid-restate");
        // Both t2 (gate) and t1 have released Tickets::file; track only post-restate retry reads.
        locked_reset.store(false, Ordering::SeqCst);
        let wake_one_inner = Arc::clone(&wake_one_hook);
        at_the_wake_one(move || {
            wake_one_inner.fetch_add(1, Ordering::SeqCst);
        });
    });

    // Production guard-addition path: must service the deferred verified fit via a keyed retry
    // after releasing `kept`, without calling `tickets.reported` or scanning unrelated rooms.
    let _ = InProcess::in_flight_guard_added(engine, u0_id, 0, None);
    t2.join().expect("gate thread finished");

    assert_eq!(
        wake_one_entered.load(Ordering::SeqCst),
        1,
        "in_flight_guard_added must service the deferred verified fit via a single keyed wake_one"
    );

    assert_eq!(
        full_scans.load(Ordering::SeqCst),
        0,
        "mid-restate verified-fit deferral must not turn in_flight_guard_added into a global scan"
    );
    assert_eq!(
        other_u0_reads.load(Ordering::SeqCst),
        0,
        "unrelated waiting room other_u0 must not be read"
    );
    assert_eq!(
        other_u1_reads.load(Ordering::SeqCst),
        0,
        "unrelated waiting room other_u1 must not be read"
    );
    assert_eq!(
        u1_reads.load(Ordering::SeqCst),
        0,
        "unverified sibling u1 must not be read during keyed retry"
    );
    assert!(
        !saw_file_locked.load(Ordering::SeqCst),
        "keyed retry must read u0 load with Tickets::file unlocked"
    );
    assert!(
        turn_500.as_mut().poll(&mut noop_cx).is_pending(),
        "500-token ticket must not fit behind 900 tokens on u0"
    );
    assert_eq!(
        turn_100.as_mut().poll(&mut noop_cx),
        Poll::Ready(Turn::Now),
        "keyed retry after releasing kept must admit the fitting 100-token ticket"
    );

    drop((first, u1_a, u1_b, gate_fill, other_kept));
    engine.give_up(t_500, ReleaseReason::ClientGone);
    engine.give_up(t_100, ReleaseReason::ClientGone);
    engine.give_up(t_other, ReleaseReason::ClientGone);
    engine.give_up(t_gate, ReleaseReason::ClientGone);
}

#[tokio::test]
async fn pinned_rank_release_on_sole_wide_unobservable_member_preserves_keyed_first_fit_sizing() {
    use crate::engine::framework::admission::booked::tests::reopened_for_test;

    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "rr": { "filter": ["healthy"], "pick": "round-robin" }
        },
        "admissions": {
            "wide_room": {
                "load_limits": {
                    "single": [
                        { "limit": 2, "metrics": [{ "name": "sent.requests" }] },
                        { "limit": 2, "metrics": [{ "name": "candidate.in_flight" }] },
                        { "limit": 1000, "metrics": [{ "name": "sent.tokens" }] }
                    ]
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
            },
            "pinned_room": {
                "load_limits": {
                    "single": [
                        { "limit": 2, "metrics": [{ "name": "sent.requests" }] },
                        { "limit": 2, "metrics": [{ "name": "candidate.in_flight" }] }
                    ]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{ "priority": -1, "size": 8, "timeout_ms": 5000 }]
                }
            }
        },
        "bindings": [
            { "match": { "model": "wide-model" }, "profile": "rr", "admission": "wide_room" },
            { "match": { "model": "pinned-model" }, "profile": "rr", "admission": "pinned_room" }
        ]
    }))
    .expect("wide first-fit and pinned spec");
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load();
    let applied = AppliedSpec::validate_in(&spec, &catalog, &[]).expect("validates");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));

    let make_worker = |addr: &str,
                       rank: Option<usize>,
                       ranks: Option<usize>,
                       unobservable: bool|
     -> Arc<dyn Worker> {
        let mut spec = WorkerSpec::new(addr.to_owned());
        (spec.dp_rank, spec.dp_size) = (rank, ranks);
        let worker = <BasicWorkerBuilder>::from_spec(spec)
            .health_config(no_health_check())
            .build();
        worker.set_status(WorkerStatus::Ready);
        let arc: Arc<dyn Worker> = Arc::new(worker);
        if unobservable {
            smg_worker::test_support::without_runtime_state(arc)
        } else {
            arc
        }
    };

    // Sole unobservable wide member plus two observable siblings.
    let wide_u0 = make_worker("http://wide-dp-sized:8000", None, Some(4), true);
    let obs_0 = make_worker("http://obs-sized-0:8000", None, None, false);
    let obs_1 = make_worker("http://obs-sized-1:8000", None, None, false);
    let pinned_r2 = make_worker("http://wide-dp-sized:8000", Some(2), None, true);
    let wide_id = worker_id(wide_u0.as_ref());
    let obs0_id = worker_id(obs_0.as_ref());
    assert_eq!(worker_id(pinned_r2.as_ref()), wide_id);

    let wide_url = wide_u0.url().to_owned();
    let obs0_url = obs_0.url().to_owned();
    let obs1_url = obs_1.url().to_owned();
    let wide_list: &'static PublishedList = Box::leak(Box::new(PublishedList::new(Arc::from([
        Arc::clone(&wide_u0),
        Arc::clone(&obs_0),
        Arc::clone(&obs_1),
    ]))));
    let pinned_list: &'static PublishedList =
        Box::leak(Box::new(PublishedList::new(Arc::from([Arc::clone(
            &pinned_r2,
        )]))));

    let place_on = |model: &'static str,
                    list: &'static PublishedList,
                    worker: &Arc<dyn Worker>,
                    toks: Option<&[u32]>| {
        let admits = |candidate: &dyn Worker| candidate.url() == worker.url();
        engine
            .place(&PlaceRequest {
                priority: -100,
                admits: Some(&admits),
                prompt: Prompt {
                    tokens: toks,
                    ..Prompt::NONE
                },
                ..PlaceRequest::of(model, WorkerLists::Single(list.lent()))
            })
            .map(Placement::kept)
    };

    let tokens950: Vec<u32> = (0..950).collect();
    let tokens900: Vec<u32> = (0..900).collect();
    let tokens800: Vec<u32> = (0..800).collect();
    let tokens500: Vec<u32> = (0..500).collect();

    // obs_0 has 200 tokens left (fits 150, not 500); obs_1 has 50 tokens left; wide_u0 holds
    // 900 tokens plus pinned_r2 (2/2 full; after pinned_r2 ends, wide_u0 has 100 tokens left).
    let mut obs0_800 = place_on("wide-model", wide_list, &obs_0, Some(&tokens800)).expect("obs0");
    obs0_800.sent(Side::Single);
    let mut obs1_950 = place_on("wide-model", wide_list, &obs_1, Some(&tokens950)).expect("obs1");
    obs1_950.sent(Side::Single);
    let mut wide_900 = place_on("wide-model", wide_list, &wide_u0, Some(&tokens900)).expect("u0");
    wide_900.sent(Side::Single);
    let mut pinned_req =
        place_on("pinned-model", pinned_list, &pinned_r2, None).expect("pinned_req");
    pinned_req.sent(Side::Single);

    let doc = engine.in_force();
    let admitted = Arc::clone(doc.spec.engine().admitted().expect("admitted"));
    let wide_room = Rooms::room(&*doc, "wide_room", "wide-model", FIRST).expect("wide_room");

    let file_wide = |tokens: u32| -> Ticket {
        assert!(wide_room.begin_unbook_hold());
        let facts = RequestFacts {
            model: "wide-model",
            priority: -100,
            prompt_tokens: tokens,
            ..RequestFacts::default()
        };
        let Step::Answer(Decision::Queue(q)) = step(
            engine.under(&doc),
            &wide_room,
            &facts,
            FIRST,
            None,
            None,
            Instant::now(),
            true,
        ) else {
            panic!("expected {tokens}-token ticket to queue");
        };
        assert!(wide_room.end_unbook_hold_quiet());
        Ticket {
            id: q.ticket,
            max_wait_micros: q.max_wait_micros,
        }
    };

    let t_500 = file_wide(500);
    let t_150 = file_wide(150);
    let mut turn_500 = pin!(engine.turn(t_500));
    let mut turn_150 = pin!(engine.turn(t_150));
    let mut noop_cx = Context::from_waker(Waker::noop());
    assert!(turn_500.as_mut().poll(&mut noop_cx).is_pending());
    assert!(turn_150.as_mut().poll(&mut noop_cx).is_pending());

    // An observable-key miss leaves the room partial.
    let _ = admitted.recheck_unobservable_member(&wide_room, reopened_for_test(obs0_id, 0));
    assert!(wide_room.unobservable_partial());

    let wide_u0_reads = Arc::new(AtomicUsize::new(0));
    let obs0_reads = Arc::new(AtomicUsize::new(0));
    let obs1_reads = Arc::new(AtomicUsize::new(0));
    let saw_file_locked = Arc::new(AtomicBool::new(false));
    let u0_hook = Arc::clone(&wide_u0_reads);
    let o0_hook = Arc::clone(&obs0_reads);
    let o1_hook = Arc::clone(&obs1_reads);
    let locked_hook = Arc::clone(&saw_file_locked);
    let o0_url = obs0_url.clone();
    let o1_url = obs1_url.clone();
    let load_hook = on_worker_load(move |worker| {
        if worker.url() == wide_url {
            u0_hook.fetch_add(1, Ordering::SeqCst);
        } else if worker.url() == o0_url {
            o0_hook.fetch_add(1, Ordering::SeqCst);
        } else if worker.url() == o1_url {
            o1_hook.fetch_add(1, Ordering::SeqCst);
        }
        if engine.tickets.file_locked() {
            locked_hook.store(true, Ordering::SeqCst);
        }
    });

    // Ending the pinned rank-2 send matches sole unobservable wide_u0 via rank-0 fallback and
    // clears partial, but must preserve keyed sizing without scanning observable siblings under
    // Tickets::file.
    pinned_req.ended(
        Side::Single,
        Outcome {
            side: Side::Single,
            served: wide_id,
            status: 200,
            class: TransportClass::Ok,
            ttft_micros: 0,
            duration_micros: 0,
            tokens_in: 1,
            tokens_out: 1,
            tokens_cached: 0,
        },
    );

    assert!(
        !wide_room.unobservable_partial(),
        "sole unobservable member verification clears unobservable_partial"
    );
    assert!(
        wide_u0_reads.load(Ordering::SeqCst) > 0,
        "keyed wake must revalidate sole wide_u0"
    );
    assert_eq!(
        obs0_reads.load(Ordering::SeqCst),
        0,
        "keyed wake must not scan observable sibling obs_0 under Tickets::file"
    );
    assert_eq!(
        obs1_reads.load(Ordering::SeqCst),
        0,
        "keyed wake must not scan observable sibling obs_1 under Tickets::file"
    );
    assert!(
        !saw_file_locked.load(Ordering::SeqCst),
        "keyed wake must not read worker load while holding Tickets::file"
    );
    assert!(turn_500.as_mut().poll(&mut noop_cx).is_pending());
    assert!(
        turn_150.as_mut().poll(&mut noop_cx).is_pending(),
        "observable-only fit must defer to reconciliation rather than scanning obs_0 inline"
    );
    drop(load_hook);

    // Reconciliation on the next arrival consumes unobservable_withheld and wakes t_150 on obs_0.
    let Err(Unplaced::Held(t_arr)) = engine.place(&PlaceRequest {
        priority: -100,
        prompt: Prompt {
            tokens: Some(&tokens500),
            ..Prompt::NONE
        },
        ..PlaceRequest::of("wide-model", WorkerLists::Single(wide_list.lent()))
    }) else {
        panic!("expected 500-token arrival to queue");
    };
    assert_eq!(
        turn_150.as_mut().poll(&mut noop_cx),
        Poll::Ready(Turn::Now),
        "reconciliation must wake t_150 onto observable sibling obs_0"
    );
    assert!(turn_500.as_mut().poll(&mut noop_cx).is_pending());

    // Sub-case B: a ticket that fits wide_u0 (50 tokens behind 900) wakes immediately on a
    // pinned rank-2 release with zero scans of observable siblings.
    let mut pinned_req2 =
        place_on("pinned-model", pinned_list, &pinned_r2, None).expect("pinned_req2");
    pinned_req2.sent(Side::Single);
    let t_50 = file_wide(50);
    let mut turn_50 = pin!(engine.turn(t_50));
    assert!(turn_50.as_mut().poll(&mut noop_cx).is_pending());
    let _ = admitted.recheck_unobservable_member(&wide_room, reopened_for_test(obs0_id, 0));
    assert!(wide_room.unobservable_partial());

    obs0_reads.store(0, Ordering::SeqCst);
    obs1_reads.store(0, Ordering::SeqCst);
    saw_file_locked.store(false, Ordering::SeqCst);
    let o0_hook = Arc::clone(&obs0_reads);
    let o1_hook = Arc::clone(&obs1_reads);
    let locked_hook = Arc::clone(&saw_file_locked);
    let _load_hook2 = on_worker_load(move |worker| {
        if worker.url() == obs0_url {
            o0_hook.fetch_add(1, Ordering::SeqCst);
        } else if worker.url() == obs1_url {
            o1_hook.fetch_add(1, Ordering::SeqCst);
        }
        if engine.tickets.file_locked() {
            locked_hook.store(true, Ordering::SeqCst);
        }
    });
    pinned_req2.ended(
        Side::Single,
        Outcome {
            side: Side::Single,
            served: wide_id,
            status: 200,
            class: TransportClass::Ok,
            ttft_micros: 0,
            duration_micros: 0,
            tokens_in: 1,
            tokens_out: 1,
            tokens_cached: 0,
        },
    );
    assert_eq!(
        turn_50.as_mut().poll(&mut noop_cx),
        Poll::Ready(Turn::Now),
        "50-token ticket fitting wide_u0 must wake immediately on pinned rank-2 release"
    );
    assert_eq!(obs0_reads.load(Ordering::SeqCst), 0);
    assert_eq!(obs1_reads.load(Ordering::SeqCst), 0);
    assert!(!saw_file_locked.load(Ordering::SeqCst));

    drop((pinned_req, pinned_req2, wide_900, obs0_800, obs1_950));
    engine.give_up(t_500, ReleaseReason::ClientGone);
    engine.give_up(t_150, ReleaseReason::ClientGone);
    engine.give_up(t_arr, ReleaseReason::ClientGone);
    engine.give_up(t_50, ReleaseReason::ClientGone);
}

#[tokio::test]
async fn failed_sweep_routing_state_panic_preserves_partial_and_withheld_across_keyed_wake() {
    use std::sync::atomic::{AtomicU64, AtomicU8};

    use smg_worker::test_support::{panicking_reads, without_runtime_state, PANIC_ROUTING_STATE};

    use crate::engine::framework::admission::booked::tests::at_the_set_step_once;

    let limits = json!({
        "prefill": [{ "limit": 3, "metrics": [{ "name": "candidate.in_flight" }] }],
        "decode": [
            { "limit": 2, "metrics": [{ "name": "sent.requests" }] },
            { "limit": 1000, "metrics": [{ "name": "sent.tokens" }] },
        ],
    });
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let mut spec = holding(presets, 1, limits, 8);
    spec.plans.pd_pair.decode = DecodePick::AfterPrefill;
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load();
    let applied = AppliedSpec::validate_in(&spec, &catalog, &[]).expect("validates");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));

    let p1_panic = Arc::new(AtomicU8::new(0));
    let p0 = without_runtime_state(side("prefill", WorkerType::Prefill, 1)[0].clone());
    let p1 = panicking_reads(
        without_runtime_state(side("prefill_2", WorkerType::Prefill, 1)[0].clone()),
        Arc::clone(&p1_panic),
    );
    let d0 = side("decode", WorkerType::Decode, 1)[0].clone();
    let p0_url = p0.url().to_owned();
    let d0_url = d0.url().to_owned();
    let sides: &'static Sides = Box::leak(Box::new(Sides {
        published: [
            PublishedList::new(Arc::from([Arc::clone(&p0), Arc::clone(&p1)])),
            PublishedList::new(Arc::from([Arc::clone(&d0)])),
        ],
        classes: PartnerClasses::number(1, [&[0_u32][..], &[0][..]]),
    }));

    let pin_p0 = |w: &dyn Worker| w.url() == p0_url || w.url() == d0_url;
    let mut fill_p0 = engine
        .place(&PlaceRequest {
            admits: Some(&pin_p0),
            ..sides.request(true)
        })
        .expect("fill p0 fits")
        .kept();
    fill_p0.sent(Side::Decode);
    let fill_slot = Rc::new(RefCell::new(Some(fill_p0)));
    let fill_end = Rc::clone(&fill_slot);

    let ended = Rc::new(Cell::new(false));
    let mark_ended = Rc::clone(&ended);
    let d0_served = worker_id(d0.as_ref());
    let ticket = late_mark_with(
        move || {
            if let Some(fill) = fill_end.borrow_mut().as_mut() {
                fill.ended(
                    Side::Decode,
                    Outcome {
                        side: Side::Decode,
                        served: d0_served,
                        status: 200,
                        class: TransportClass::Ok,
                        ttft_micros: 0,
                        duration_micros: 0,
                        tokens_in: 1,
                        tokens_out: 1,
                        tokens_cached: 0,
                    },
                );
            }
            mark_ended.set(true);
        },
        move || queue_on_step(engine, FIRST | DECODES),
    );

    let g_p0: Arc<parking_lot::Mutex<Option<WorkerLoadGuard>>> =
        Arc::new(parking_lot::Mutex::new(None));
    let g_p1: Arc<parking_lot::Mutex<Vec<WorkerLoadGuard>>> =
        Arc::new(parking_lot::Mutex::new(Vec::new()));
    let swept_faults = Arc::new(AtomicU64::new(0));
    let g_p0_hook = Arc::clone(&g_p0);
    let g_p1_hook = Arc::clone(&g_p1);
    let p0_hook = Arc::clone(&p0);
    let p1_hook = Arc::clone(&p1);
    let p1_panic_hook = Arc::clone(&p1_panic);
    let faults_hook = Arc::clone(&swept_faults);
    at_the_wake_one(move || {
        *g_p0_hook.lock() = Some(Placed::from(p0_hook).guard(None));
        let mut guards = g_p1_hook.lock();
        for _ in 0..3 {
            guards.push(Placed::from(Arc::clone(&p1_hook)).guard(None));
        }
        drop(guards);
        p1_panic_hook.store(PANIC_ROUTING_STATE, Ordering::SeqCst);

        let faults_bg = Arc::clone(&faults_hook);
        at_the_set_step_once(move || {
            std::thread::spawn(move || {
                let doc = engine.in_force();
                let admitted = doc.spec.engine().admitted().expect("admitted");
                let (_deferred, faults) = admitted.swept(&engine.clock, Instant::now());
                faults_bg.store(faults, Ordering::SeqCst);
            })
            .join()
            .expect("concurrent failed sweep thread");
        });
    });

    let first = engine
        .place(&PlaceRequest {
            admits: Some(&pin_p0),
            ..sides.request(true)
        })
        .expect("first pair on P0 + D0 fits");
    assert!(ended.get(), "fill_p0 decode send ended during crossing");
    assert_eq!(
        swept_faults.load(Ordering::SeqCst),
        1,
        "concurrent admitted.swept must hit P1's routing_state() panic"
    );

    let doc = engine.in_force();
    let admitted = doc.spec.engine().admitted().expect("admitted");
    let room = Rooms::room(&*doc, "batch", MODEL, FIRST | DECODES).expect("batch room");
    let ticket = ticket
        .take()
        .expect("pair ticket must queue while decode late mark stands");
    let mut turn = pin!(engine.turn(ticket));
    let mut noop_cx = Context::from_waker(Waker::noop());
    assert!(
        turn.as_mut().poll(&mut noop_cx).is_pending(),
        "failed sweep with P1 routing_state() panic must debit P1 so wake_partial raw retry cannot grant a FIFO turn while P0 and P1 are both 3/3 full"
    );
    assert!(
        !room.unobservable_partial(),
        "debiting failed P1's own credit clears unobservable_partial without hiding siblings"
    );

    // A second failed sweep keeps P1 debited and turn pending without pinning partial.
    let (_deferred, second_faults) = admitted.swept(&engine.clock, Instant::now());
    assert_eq!(second_faults, 1);
    assert!(
        !room.unobservable_partial(),
        "repeated failed sweep does not pin unobservable_partial"
    );

    engine.tickets.woken(&*doc, Instant::now());
    assert!(
        turn.as_mut().poll(&mut noop_cx).is_pending(),
        "non-refresh wake must keep FIFO turn pending while P1 remains debited"
    );

    // Once P1 stops panicking, the admission sweep revalidates P1 at 3/3 (still full).
    p1_panic.store(0, Ordering::SeqCst);
    let (_deferred, faults) = admitted.swept(&engine.clock, Instant::now());
    assert_eq!(faults, 0);
    assert!(
        !room.unobservable_partial(),
        "admission sweep keeps unobservable_partial clear once P1's restate succeeds"
    );
    engine.sweep(Instant::now());
    assert!(
        turn.as_mut().poll(&mut noop_cx).is_pending(),
        "revalidated P1 at 3/3 keeps FIFO turn pending"
    );

    drop(g_p1.lock().pop());
    engine.sweep(Instant::now());
    assert_eq!(
        turn.as_mut().poll(&mut noop_cx),
        Poll::Ready(Turn::Now),
        "FIFO ticket wakes once P1 genuinely opens"
    );
    let placed = engine
        .place(&PlaceRequest {
            ticket: Some(ticket),
            ..sides.request(true)
        })
        .expect("pair ticket places once P1 opens");
    drop((fill_slot, first, placed, g_p0, g_p1));
}

#[tokio::test]
async fn failed_sweep_still_confirms_guard_filled_unobservable_before_granting_second_fifo_turn() {
    use std::sync::atomic::{AtomicU64, AtomicU8};

    use smg_worker::test_support::{panicking_reads, without_runtime_state, PANIC_ROUTING_STATE};

    use crate::engine::{
        framework::admission::{
            at_the_in_flight_read,
            booked::tests::{at_the_set_step_once, reopened_for_test},
        },
        in_process::tickets::Wake,
    };

    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "rr": { "filter": ["healthy"], "pick": "round-robin" }
        },
        "admissions": {
            "batch": {
                "load_limits": {
                    "single": [{
                        "limit": 1,
                        "metrics": [{ "name": "candidate.in_flight" }]
                    }]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{
                        "priority": -1,
                        "size": 8,
                        "timeout_ms": 5000,
                        "starvation_threshold_ms": 1000
                    }]
                }
            }
        },
        "bindings": [
            { "match": { "model": MODEL }, "profile": "rr", "admission": "batch" }
        ]
    }))
    .expect("FIFO single-pool in_flight spec");
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load();
    let applied = AppliedSpec::validate_in(&spec, &catalog, &[]).expect("validates");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));

    let raw = pool(3);
    let u1_panic = Arc::new(AtomicU8::new(0));
    let u0 = without_runtime_state(Arc::clone(&raw[0]));
    let u1 = panicking_reads(
        without_runtime_state(Arc::clone(&raw[1])),
        Arc::clone(&u1_panic),
    );
    let o2 = Arc::clone(&raw[2]);
    o2.set_status(WorkerStatus::NotReady);
    let u0_url = u0.url().to_owned();
    let u0_id = worker_id(u0.as_ref());
    let all: &'static PublishedList = Box::leak(Box::new(PublishedList::new(Arc::from([
        Arc::clone(&u0),
        Arc::clone(&u1),
        Arc::clone(&o2),
    ]))));

    // Join all three workers so U0 and U1 start open and O2 starts NOT_READY.
    let join = engine
        .place(&PlaceRequest {
            priority: -100,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(all.lent()))
        })
        .expect("initial placement joins all workers");
    drop(join);

    let doc = engine.in_force();
    let admitted = doc.spec.engine().admitted().expect("admitted");
    let room = Rooms::room(&*doc, "batch", MODEL, FIRST).expect("batch room");
    assert!(!room.unobservable_partial());

    // Fill U1 via classic guard so U1 is actually full (1/1) while still cached free.
    let g_u1 = Placed::from(Arc::clone(&u1)).guard(None);

    let queue_ticket = || -> Ticket {
        assert!(room.begin_unbook_hold());
        let facts = RequestFacts {
            model: MODEL,
            priority: -100,
            ..RequestFacts::default()
        };
        let Step::Answer(Decision::Queue(q)) = step(
            engine.under(&doc),
            &room,
            &facts,
            FIRST,
            None,
            None,
            Instant::now(),
            true,
        ) else {
            panic!("expected FIFO ticket to queue while bookings are blocked");
        };
        assert!(room.end_unbook_hold_quiet());
        Ticket {
            id: q.ticket,
            max_wait_micros: q.max_wait_micros,
        }
    };

    let t1 = queue_ticket();
    let t2 = queue_ticket();
    let mut turn1 = pin!(engine.turn(t1));
    let mut turn2 = pin!(engine.turn(t2));
    let mut noop_cx = Context::from_waker(Waker::noop());
    assert!(turn1.as_mut().poll(&mut noop_cx).is_pending());
    assert!(turn2.as_mut().poll(&mut noop_cx).is_pending());

    // Keyed wake on open U0 sets unobservable_partial and grants T1; T2 stays waiting.
    engine.tickets.wake_one(
        (&room, MODEL),
        Wake::Keyed(reopened_for_test(u0_id, 0)),
        &*doc,
        Instant::now(),
    );
    assert_eq!(
        turn1.as_mut().poll(&mut noop_cx),
        Poll::Ready(Turn::Now),
        "first keyed wake on open U0 grants T1"
    );
    assert!(
        turn2.as_mut().poll(&mut noop_cx).is_pending(),
        "T2 stays pending while T1 holds the one verified opening"
    );
    assert!(
        room.unobservable_partial(),
        "keyed wake with two unobservable members marks room partial"
    );

    // Arm U1's routing_state() panic and make observable sibling O2 ready. During the next keyed
    // wake's book_with, run a sweep that reads U0 free, fills U0 with a classic guard, sees O2
    // become ready, and fails on U1's routing_state() panic.
    u1_panic.store(PANIC_ROUTING_STATE, Ordering::SeqCst);
    o2.set_status(WorkerStatus::Ready);

    let g_u0: Arc<parking_lot::Mutex<Option<WorkerLoadGuard>>> =
        Arc::new(parking_lot::Mutex::new(None));
    let filled_u0 = Arc::new(AtomicBool::new(false));
    let swept_faults = Arc::new(AtomicU64::new(0));
    let g_u0_hook = Arc::clone(&g_u0);
    let u0_hook = Arc::clone(&u0);
    let u0_url_hook = u0_url.clone();
    let filled_hook = Arc::clone(&filled_u0);
    let faults_hook = Arc::clone(&swept_faults);
    at_the_set_step_once(move || {
        std::thread::spawn(move || {
            let g_u0_read = Arc::clone(&g_u0_hook);
            let u0_read = Arc::clone(&u0_hook);
            let filled_read = Arc::clone(&filled_hook);
            let _load_hook = on_worker_load(move |worker| {
                if worker.url() == u0_url_hook && !filled_read.swap(true, Ordering::SeqCst) {
                    let g_u0_fill = Arc::clone(&g_u0_read);
                    let u0_fill = Arc::clone(&u0_read);
                    at_the_in_flight_read(move || {
                        *g_u0_fill.lock() = Some(Placed::from(u0_fill).guard(None));
                    });
                }
            });
            let doc = engine.in_force();
            let admitted = doc.spec.engine().admitted().expect("admitted");
            let (_deferred, faults) = admitted.swept(&engine.clock, Instant::now());
            faults_hook.store(faults, Ordering::SeqCst);
        })
        .join()
        .expect("concurrent failed sweep thread");
    });

    engine.tickets.wake_one(
        (&room, MODEL),
        Wake::Keyed(reopened_for_test(u0_id, 0)),
        &*doc,
        Instant::now(),
    );
    assert!(
        filled_u0.load(Ordering::SeqCst),
        "sweep must read U0 free and fill it with a classic guard before confirmation"
    );
    assert_eq!(
        swept_faults.load(Ordering::SeqCst),
        1,
        "concurrent admitted.swept must hit U1's routing_state() panic"
    );
    assert!(
        turn2.as_mut().poll(&mut noop_cx).is_pending(),
        "failed sweep must still run confirm_unobservable so guard-filled U0 is not counted alongside O2 to grant T2"
    );
    assert!(
        room.unobservable_partial(),
        "torn first sweep must keep unobservable_partial set while guard-filled U0 changed during confirmation"
    );

    // Once U0 is already marked full and failing U1 is debited, a consistent second sweep clears
    // partial without pinning healthy siblings while keeping T2 pending on sole open O2.
    let (_deferred, second_faults) = admitted.swept(&engine.clock, Instant::now());
    assert_eq!(second_faults, 1);
    assert!(
        !room.unobservable_partial(),
        "consistent sweep with failing U1 debited clears unobservable_partial"
    );
    engine.tickets.woken(&*doc, Instant::now());
    assert!(
        turn2.as_mut().poll(&mut noop_cx).is_pending(),
        "T2 stays pending while U1 is debited and only O2 is open against T1"
    );

    u1_panic.store(0, Ordering::SeqCst);
    let (_deferred, clean_faults) = admitted.swept(&engine.clock, Instant::now());
    assert_eq!(clean_faults, 0);
    assert!(
        !room.unobservable_partial(),
        "admission sweep clears unobservable_partial once U1's restate succeeds"
    );
    engine.tickets.woken(&*doc, Instant::now());
    assert!(
        turn2.as_mut().poll(&mut noop_cx).is_pending(),
        "T2 stays pending while only O2 is open and T1 holds the one available turn"
    );

    drop(g_u0.lock().take());
    engine.sweep(Instant::now());
    assert_eq!(
        turn2.as_mut().poll(&mut noop_cx),
        Poll::Ready(Turn::Now),
        "T2 wakes once U0 genuinely reopens alongside O2"
    );

    let p1 = engine
        .place(&PlaceRequest {
            ticket: Some(t1),
            priority: -100,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(all.lent()))
        })
        .expect("T1 places on one open worker");
    let p2 = engine
        .place(&PlaceRequest {
            ticket: Some(t2),
            priority: -100,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(all.lent()))
        })
        .expect("T2 places on the second open worker");
    drop((p1, p2, g_u0, g_u1));
}

#[tokio::test]
async fn failed_sweep_confirmation_does_not_increase_capacity_of_failed_unobservable_member() {
    use std::sync::atomic::AtomicU8;

    use smg_worker::test_support::{panicking_reads, without_runtime_state, PANIC_ROUTING_STATE};

    use crate::engine::{
        framework::admission::booked::tests::reopened_for_test, in_process::tickets::Wake,
    };

    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "rr": { "filter": ["healthy"], "pick": "round-robin" }
        },
        "admissions": {
            "batch": {
                "load_limits": {
                    "single": [{
                        "limit": 10,
                        "metrics": [
                            { "name": "sent.tokens" },
                            { "name": "candidate.in_flight" }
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
            { "match": { "model": MODEL }, "profile": "rr", "admission": "batch" }
        ]
    }))
    .expect("first-fit tokens+in_flight spec");
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load();
    let applied = AppliedSpec::validate_in(&spec, &catalog, &[]).expect("validates");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));

    let raw = pool(2);
    let u0_panic = Arc::new(AtomicU8::new(0));
    let u0 = panicking_reads(
        without_runtime_state(Arc::clone(&raw[0])),
        Arc::clone(&u0_panic),
    );
    let u1 = without_runtime_state(Arc::clone(&raw[1]));
    let u0_id = worker_id(u0.as_ref());
    let all: &'static PublishedList = Box::leak(Box::new(PublishedList::new(Arc::from([
        Arc::clone(&u0),
        Arc::clone(&u1),
    ]))));

    // Join both unobservable workers, then hold one classic guard on each (1/10).
    let join = engine
        .place(&PlaceRequest {
            priority: -100,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(all.lent()))
        })
        .expect("initial placement joins both workers");
    drop(join);
    let g_u0 = Placed::from(Arc::clone(&u0)).guard(None);
    let g_u1 = Placed::from(Arc::clone(&u1)).guard(None);

    let doc = engine.in_force();
    let admitted = doc.spec.engine().admitted().expect("admitted");
    let room = Rooms::room(&*doc, "batch", MODEL, FIRST).expect("batch room");
    let (_deferred, init_faults) = admitted.swept(&engine.clock, Instant::now());
    assert_eq!(init_faults, 0);

    // Queue a 9-token first-fit ticket (cost = 9 tokens + 1 in_flight = 10); neither 1/10 worker fits it.
    assert!(room.begin_unbook_hold());
    let facts = RequestFacts {
        model: MODEL,
        priority: -100,
        prompt_tokens: 9,
        ..RequestFacts::default()
    };
    let Step::Answer(Decision::Queue(q)) = step(
        engine.under(&doc),
        &room,
        &facts,
        FIRST,
        None,
        None,
        Instant::now(),
        true,
    ) else {
        panic!("expected 9-token first-fit ticket to queue while both workers are at 1/10");
    };
    assert!(room.end_unbook_hold_quiet());
    let ticket = Ticket {
        id: q.ticket,
        max_wait_micros: q.max_wait_micros,
    };
    let mut turn = pin!(engine.turn(ticket));
    let mut noop_cx = Context::from_waker(Waker::noop());
    assert!(turn.as_mut().poll(&mut noop_cx).is_pending());

    // Verify U0 while Ready at 1/10; sets partial and captures a Verified handle for U0.
    let verified = admitted.recheck_unobservable_member(&room, reopened_for_test(u0_id, 0));
    assert!(room.unobservable_partial());
    let nine_tokens = Part {
        tokens: 9,
        uncached: 9,
        output: 0,
    };
    assert!(
        !room.fits_with(nine_tokens, FIRST, Some(&verified)),
        "Ready 1/10 U0 must not fit a 9-token ticket costing 10"
    );

    // Make U0 NotReady, drop its guard (live load drops to 0/10), and fail routing_state() during sweep.
    u0.set_status(WorkerStatus::NotReady);
    drop(g_u0);
    u0_panic.store(PANIC_ROUTING_STATE, Ordering::SeqCst);

    let (_deferred, faults) = admitted.swept(&engine.clock, Instant::now());
    assert_eq!(faults, 1, "sweep must hit U0's routing_state() panic");
    assert!(
        !room.unobservable_partial(),
        "debiting failed U0's own credit clears unobservable_partial without hiding healthy U1"
    );
    assert!(
        !room.fits_with(nine_tokens, FIRST, Some(&verified)),
        "failed-member confirmation must not publish 0 in_flight while U0's readiness read failed"
    );

    // Even a subsequent keyed wake on U0 while routing_state() still fails must not grant the ticket.
    engine.tickets.wake_one(
        (&room, MODEL),
        Wake::Keyed(reopened_for_test(u0_id, 0)),
        &*doc,
        Instant::now(),
    );
    assert!(
        turn.as_mut().poll(&mut noop_cx).is_pending(),
        "9-token first-fit ticket must stay pending on a worker that was never both Ready and 0/10"
    );

    // Capacity REDUCTION on a failed member must still apply: adding guards reduces available room.
    let g_u0_extra: Vec<_> = (0..10)
        .map(|_| Placed::from(Arc::clone(&u0)).guard(None))
        .collect();
    let (_deferred, reduce_faults) = admitted.swept(&engine.clock, Instant::now());
    assert_eq!(reduce_faults, 1);
    let one_token = Part {
        tokens: 1,
        uncached: 1,
        output: 0,
    };
    assert!(
        !room.fits_with(one_token, FIRST, Some(&verified)),
        "failed-member confirmation must still reduce capacity when live load rises to 10/10"
    );

    // Dropping the guards while readiness STILL fails must not clear the overload mark.
    drop(g_u0_extra);
    let (_deferred, still_failing) = admitted.swept(&engine.clock, Instant::now());
    assert_eq!(still_failing, 1);
    assert!(
        !room.fits_with(one_token, FIRST, Some(&verified)),
        "failed-member confirmation must not clear overload marks until readiness succeeds"
    );

    // Once U0 is Ready again and routing_state() succeeds, a clean sweep restores capacity and wakes the ticket.
    u0.set_status(WorkerStatus::Ready);
    u0_panic.store(0, Ordering::SeqCst);
    let (_deferred, clean_faults) = admitted.swept(&engine.clock, Instant::now());
    assert_eq!(clean_faults, 0);
    assert!(!room.unobservable_partial());
    engine.sweep(Instant::now());
    assert_eq!(
        turn.as_mut().poll(&mut noop_cx),
        Poll::Ready(Turn::Now),
        "9-token ticket wakes once U0 is Ready at 0/10 and readiness succeeds"
    );

    let tokens9 = [1_u32; 9];
    let placed = engine
        .place(&PlaceRequest {
            ticket: Some(ticket),
            priority: -100,
            prompt: Prompt {
                tokens: Some(&tokens9),
                ..Prompt::NONE
            },
            ..PlaceRequest::of(MODEL, WorkerLists::Single(all.lent()))
        })
        .expect("9-token ticket places on recovered Ready U0");
    drop((placed, g_u1));
}

#[tokio::test]
async fn failed_room_confirmation_credit_then_debit_does_not_grant_second_fifo_turn() {
    use std::sync::atomic::AtomicU8;

    use rustc_hash::FxHashMap;
    use smg_worker::test_support::{panicking_reads, without_runtime_state, PANIC_ROUTING_STATE};

    use crate::engine::{
        framework::admission::booked::tests::{pulse_unobservable_free, reopened_for_test},
        in_process::tickets::Wake,
        WorkerId,
    };

    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "rr": { "filter": ["healthy"], "pick": "round-robin" }
        },
        "admissions": {
            "batch": {
                "load_limits": {
                    "single": [{
                        "limit": 1,
                        "metrics": [{ "name": "candidate.in_flight" }]
                    }]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{
                        "priority": -1,
                        "size": 8,
                        "timeout_ms": 5000,
                        "starvation_threshold_ms": 1000
                    }]
                }
            }
        },
        "bindings": [
            { "match": { "model": MODEL }, "profile": "rr", "admission": "batch" }
        ]
    }))
    .expect("FIFO single-pool in_flight spec");
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load();
    let applied = AppliedSpec::validate_in(&spec, &catalog, &[]).expect("validates");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));

    // Pick roles according to FxHashMap iteration order so confirm_unobservable visits U2, U1, U0.
    let raw = pool(3);
    let mut order_map: FxHashMap<(WorkerId, u16), usize> = FxHashMap::default();
    for (idx, w) in raw.iter().enumerate() {
        order_map.insert((worker_id(w.as_ref()), 0), idx);
    }
    let visit_order: Vec<usize> = order_map.values().copied().collect();
    assert_eq!(visit_order.len(), 3);
    let (idx_u2, idx_u1, idx_u0) = (visit_order[0], visit_order[1], visit_order[2]);

    let u1_panic = Arc::new(AtomicU8::new(0));
    let mut wrapped: Vec<Arc<dyn Worker>> = raw
        .iter()
        .enumerate()
        .map(|(idx, w)| {
            let unobs = without_runtime_state(Arc::clone(w));
            if idx == idx_u1 {
                panicking_reads(unobs, Arc::clone(&u1_panic))
            } else {
                unobs
            }
        })
        .collect();
    let u0 = Arc::clone(&wrapped[idx_u0]);
    let u1 = Arc::clone(&wrapped[idx_u1]);
    let u2 = Arc::clone(&wrapped[idx_u2]);
    let u0_id = worker_id(u0.as_ref());
    let all: &'static PublishedList =
        Box::leak(Box::new(PublishedList::new(wrapped.drain(..).collect())));

    // Join all three unobservable workers.
    let join = engine
        .place(&PlaceRequest {
            priority: -100,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(all.lent()))
        })
        .expect("initial placement joins all three workers");
    drop(join);

    let doc = engine.in_force();
    let admitted = Arc::clone(doc.spec.engine().admitted().expect("admitted"));
    let room = Rooms::room(&*doc, "batch", MODEL, FIRST).expect("batch room");

    // Mark U2 full via sweep while U0 and U1 remain open (unobservable_free = 2, observable_free = 0).
    let g_u2 = Placed::from(Arc::clone(&u2)).guard(None);
    let (_deferred, faults) = admitted.swept(&engine.clock, Instant::now());
    assert_eq!(faults, 0);

    // Fill U1 unobserved so U1 is 1/1 full while still cached free.
    let g_u1 = Placed::from(Arc::clone(&u1)).guard(None);

    let queue_ticket = || -> Ticket {
        assert!(room.begin_unbook_hold());
        let facts = RequestFacts {
            model: MODEL,
            priority: -100,
            ..RequestFacts::default()
        };
        let Step::Answer(Decision::Queue(q)) = step(
            engine.under(&doc),
            &room,
            &facts,
            FIRST,
            None,
            None,
            Instant::now(),
            true,
        ) else {
            panic!("expected FIFO ticket to queue while bookings are blocked");
        };
        assert!(room.end_unbook_hold_quiet());
        Ticket {
            id: q.ticket,
            max_wait_micros: q.max_wait_micros,
        }
    };

    let t1 = queue_ticket();
    let t2 = queue_ticket();
    let mut turn1 = pin!(engine.turn(t1));
    let mut turn2 = pin!(engine.turn(t2));
    let mut noop_cx = Context::from_waker(Waker::noop());
    assert!(turn1.as_mut().poll(&mut noop_cx).is_pending());
    assert!(turn2.as_mut().poll(&mut noop_cx).is_pending());

    // Keyed wake on U0 sets partial and grants T1 (turns_out = 1); T2 waits.
    engine.tickets.wake_one(
        (&room, MODEL),
        Wake::Keyed(reopened_for_test(u0_id, 0)),
        &*doc,
        Instant::now(),
    );
    assert_eq!(
        turn1.as_mut().poll(&mut noop_cx),
        Poll::Ready(Turn::Now),
        "T1 holds the one verified opening on U0"
    );
    assert!(turn2.as_mut().poll(&mut noop_cx).is_pending());
    assert!(room.unobservable_partial());

    // Race concurrent candidate/book reads with Verified(U0) against credit-then-debit on U2/U1
    // while observable_free stays 0 and turns_out == 1. Any torn sample (unobs=2, free=3, unobs=2)
    // yields avail=2 > out=1 and grants a second FIFO turn for one opening.
    let stop = Arc::new(AtomicBool::new(false));
    let overcounted = Arc::new(AtomicBool::new(false));
    let mut readers = Vec::new();
    for _ in 0..4 {
        let stop_r = Arc::clone(&stop);
        let over_r = Arc::clone(&overcounted);
        let room_r = Arc::clone(&room);
        let admitted_r = Arc::clone(&admitted);
        readers.push(std::thread::spawn(move || {
            let v = admitted_r.recheck_unobservable_member(&room_r, reopened_for_test(u0_id, 0));
            while !stop_r.load(Ordering::Relaxed) {
                if room_r.candidate_with(Part::default(), Some(&v)) {
                    over_r.store(true, Ordering::SeqCst);
                    stop_r.store(true, Ordering::SeqCst);
                    break;
                }
            }
        }));
    }

    // Drive back-to-back credit-then-debit pulses (unobservable_free 2 -> 3 -> 2) with U0 open
    // and observable_free == 0, matching confirm_unobservable crediting U2 then debiting U1.
    for _ in 0..50_000 {
        if stop.load(Ordering::Relaxed) {
            break;
        }
        pulse_unobservable_free(&room);
    }
    stop.store(true, Ordering::SeqCst);
    for r in readers {
        r.join().expect("reader thread");
    }
    assert!(
        !overcounted.load(Ordering::SeqCst),
        "coherent free/unobservable snapshot must never sample (unobs=2, free=3, unobs=2) to grant a second FIFO turn"
    );

    // Also run the exact failed-room confirmation sequence: U1 readiness fails, fill U0 before
    // freeing U2, and confirm_unobservable credits U2 then debits U1 before checking U0.
    u1_panic.store(PANIC_ROUTING_STATE, Ordering::SeqCst);
    let g_u0 = Placed::from(Arc::clone(&u0)).guard(None);
    drop(g_u2);
    let (_deferred, failed_faults) = admitted.swept(&engine.clock, Instant::now());
    assert_eq!(failed_faults, 1);
    assert!(
        turn2.as_mut().poll(&mut noop_cx).is_pending(),
        "T2 stays pending when only U2 is open and T1 holds the one turn"
    );

    u1_panic.store(0, Ordering::SeqCst);
    drop((g_u0, g_u1));
    engine.give_up(t1, ReleaseReason::ClientGone);
    engine.give_up(t2, ReleaseReason::ClientGone);
}

#[tokio::test]
async fn failed_room_confirmation_without_waiters_does_not_trigger_global_scan_on_unrelated_list_first_use(
) {
    use std::sync::atomic::AtomicU8;

    use smg_worker::test_support::{panicking_reads, without_runtime_state, PANIC_ROUTING_STATE};

    use crate::engine::framework::admission::{
        at_the_in_flight_read, booked::tests::reopened_for_test,
    };

    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "rr": { "filter": ["healthy"], "pick": "round-robin" }
        },
        "admissions": {
            "batch": {
                "load_limits": {
                    "single": [{
                        "limit": 1,
                        "metrics": [{ "name": "candidate.in_flight" }]
                    }]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{
                        "priority": -1,
                        "size": 8,
                        "timeout_ms": 5000,
                        "starvation_threshold_ms": 1000
                    }]
                }
            }
        },
        "bindings": [
            { "match": { "model": "model-a" }, "profile": "rr", "admission": "batch" },
            { "match": { "model": "model-b" }, "profile": "rr", "admission": "batch" },
            { "match": { "model": "model-c" }, "profile": "rr", "admission": "batch" }
        ]
    }))
    .expect("three-model spec");
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load();
    let applied = AppliedSpec::validate_in(&spec, &catalog, &[]).expect("validates");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));

    // Room A ("model-a"): 4 unobservable workers, NO waiters.
    // U0 and U3 stay open (2 healthy openings after failing U1 is debited), U2 is full.
    let raw = pool(6);
    let u1_panic = Arc::new(AtomicU8::new(0));
    let u0 = without_runtime_state(Arc::clone(&raw[0]));
    let u1 = panicking_reads(
        without_runtime_state(Arc::clone(&raw[1])),
        Arc::clone(&u1_panic),
    );
    let u2 = without_runtime_state(Arc::clone(&raw[2]));
    let u3 = without_runtime_state(Arc::clone(&raw[5]));
    let u0_id = worker_id(u0.as_ref());
    let u2_url = u2.url().to_owned();
    let list_a: &'static PublishedList = Box::leak(Box::new(PublishedList::new(Arc::from([
        Arc::clone(&u0),
        Arc::clone(&u1),
        Arc::clone(&u2),
        Arc::clone(&u3),
    ]))));
    let join_a = engine
        .place(&PlaceRequest {
            priority: -100,
            ..PlaceRequest::of("model-a", WorkerLists::Single(list_a.lent()))
        })
        .expect("join room A");
    drop(join_a);

    let g_u2: Arc<parking_lot::Mutex<Option<WorkerLoadGuard>>> = Arc::new(parking_lot::Mutex::new(
        Some(Placed::from(Arc::clone(&u2)).guard(None)),
    ));
    let doc = engine.in_force();
    let admitted = doc.spec.engine().admitted().expect("admitted");
    let room_a = Rooms::room(&*doc, "batch", "model-a", FIRST).expect("room A");

    // Room B ("model-b"): unrelated waiting room with a full unobservable worker.
    let b0 = without_runtime_state(Arc::clone(&raw[3]));
    let list_b: &'static PublishedList =
        Box::leak(Box::new(PublishedList::new(Arc::from([Arc::clone(&b0)]))));
    let join_b = engine
        .place(&PlaceRequest {
            priority: -100,
            ..PlaceRequest::of("model-b", WorkerLists::Single(list_b.lent()))
        })
        .expect("join room B");
    drop(join_b);
    let g_b0 = Placed::from(Arc::clone(&b0)).guard(None);
    let (_deferred, faults_b) = admitted.swept(&engine.clock, Instant::now());
    assert_eq!(faults_b, 0);
    let Err(Unplaced::Held(t_b)) = engine.place(&PlaceRequest {
        priority: -100,
        ..PlaceRequest::of("model-b", WorkerLists::Single(list_b.lent()))
    }) else {
        panic!("expected model-b ticket to queue while b0 is full");
    };
    let room_b = Rooms::room(&*doc, "batch", "model-b", FIRST).expect("room B");
    assert!(room_b.has_waiters(), "Room B has a waiting ticket");

    // Mark Room A partial AFTER Room B's join/sweep (which would otherwise clear partial)
    // with NO waiters (has_waiters() == false) and two cached openings (U0 and U1).
    let _ = admitted.recheck_unobservable_member(&room_a, reopened_for_test(u0_id, 0));
    assert!(room_a.unobservable_partial());
    assert!(!room_a.has_waiters(), "Room A must have no waiters");

    // List C ("model-c"): unrelated fresh list (observable worker so its own arrival needs no
    // unobservable recheck), never placed before.
    let c0 = Arc::clone(&raw[4]);
    let list_c: &'static PublishedList =
        Box::leak(Box::new(PublishedList::new(Arc::from([Arc::clone(&c0)]))));

    // Arm U1's readiness failure and drop U2's guard right after U2's restate reads load == 1,
    // so U2 reopens during confirm_unobservable in Room A (which has no waiters).
    u1_panic.store(PANIC_ROUTING_STATE, Ordering::SeqCst);
    let dropped_u2 = Arc::new(AtomicBool::new(false));
    let global_scan_ran = Arc::new(AtomicBool::new(false));
    let g_u2_hook = Arc::clone(&g_u2);
    let dropped_hook = Arc::clone(&dropped_u2);
    let _load_hook = on_worker_load(move |worker| {
        if worker.url() == u2_url && !dropped_hook.swap(true, Ordering::SeqCst) {
            let g_u2_drop = Arc::clone(&g_u2_hook);
            at_the_in_flight_read(move || {
                drop(g_u2_drop.lock().take());
            });
        }
    });
    let scan_hook = Arc::clone(&global_scan_ran);
    at_the_unobservable_recheck(move |_| {
        scan_hook.store(true, Ordering::SeqCst);
    });

    // First use of unrelated List C runs staffed_into -> Admitted::restated(Update::Join).
    let placed_c = engine
        .place(&PlaceRequest {
            priority: -100,
            ..PlaceRequest::of("model-c", WorkerLists::Single(list_c.lent()))
        })
        .expect("first use of unrelated list C succeeds");
    drop(placed_c);

    assert!(
        dropped_u2.load(Ordering::SeqCst),
        "U2's guard must drop between restatement and confirmation"
    );
    assert!(
        !global_scan_ran.load(Ordering::SeqCst),
        "confirming a failed room without waiters must not propagate reopened to tickets.reported and scan unrelated waiting rooms"
    );

    // Clean up hook and verify Room B still wakes normally once b0 opens.
    drop(_load_hook);
    u1_panic.store(0, Ordering::SeqCst);
    drop(g_b0);
    let _ = admitted.recheck_unobservable_in_flight(&room_b);
    engine.give_up(t_b, ReleaseReason::ClientGone);
}

struct WakeProbe {
    engine: &'static InProcess,
    ticket: u64,
    wakes: AtomicUsize,
    unlocked: AtomicBool,
}

impl Wake for WakeProbe {
    fn wake(self: Arc<Self>) {
        self.wakes.fetch_add(1, Ordering::SeqCst);
        let document = self.engine.in_force();
        let kept_locked = document
            .spec
            .engine()
            .admitted()
            .is_some_and(|admitted| admitted.kept_locked());
        if self.engine.tickets.file_locked() || kept_locked {
            self.unlocked.store(false, Ordering::SeqCst);
            return;
        }
        let turned = self.engine.tickets.turned_for(self.ticket, MODEL, FIRST);
        let mut saw_limit = false;
        self.engine.admission_load_limits(|_| saw_limit = true);
        self.unlocked.store(turned && saw_limit, Ordering::SeqCst);
    }

    fn wake_by_ref(self: &Arc<Self>) {
        Arc::clone(self).wake();
    }
}

struct PanicWaker;

impl Wake for PanicWaker {
    fn wake(self: Arc<Self>) {
        panic!("waker fault");
    }

    fn wake_by_ref(self: &Arc<Self>) {
        panic!("waker fault");
    }
}

type TurnFut = Pin<Box<dyn Future<Output = Turn>>>;
type ParkedTurn = (Ticket, TurnFut, Arc<WakeProbe>);

fn beside_plain(load_limits: Value) -> (&'static InProcess, &'static PublishedList) {
    let mut document = holding(stock("round_robin"), 1, load_limits, 8);
    let mut plain = document.bindings[0].clone();
    plain.admission = None;
    "plain".clone_into(&mut plain.matcher.model);
    document.bindings.insert(0, plain);
    let members: &'static PublishedList = Box::leak(Box::new(PublishedList::new(pool(1))));
    (hosted(&document), members)
}

fn plain_request<'a>(members: &'a PublishedList, tokens: Option<&'a [u32]>) -> PlaceRequest<'a> {
    PlaceRequest {
        priority: -100,
        prompt: Prompt {
            tokens,
            ..Prompt::NONE
        },
        ..PlaceRequest::of("plain", WorkerLists::Single(members.lent()))
    }
}

fn admitted_request<'a>(
    members: &'a PublishedList,
    ticket: Option<Ticket>,
    tokens: Option<&'a [u32]>,
) -> PlaceRequest<'a> {
    PlaceRequest {
        prompt: Prompt {
            tokens,
            ..Prompt::NONE
        },
        ..request(-100, 0, ticket, WorkerLists::Single(members.lent()))
    }
}

fn park_with_probe(engine: &'static InProcess, ticket: Ticket) -> ParkedTurn {
    let probe = Arc::new(WakeProbe {
        engine,
        ticket: ticket.id,
        wakes: AtomicUsize::new(0),
        unlocked: AtomicBool::new(false),
    });
    let waker = Waker::from(Arc::clone(&probe));
    let mut cx = Context::from_waker(&waker);
    let mut turn: TurnFut = Box::pin(engine.turn(ticket));
    assert!(matches!(turn.as_mut().poll(&mut cx), Poll::Pending));
    (ticket, turn, probe)
}

fn drop_on_second_crossing(first: Placement<'static>) {
    let mut first = Some(first);
    at_the_crossing(move || {
        let mut drop_it = first.take();
        at_the_crossing(move || {
            drop(drop_it.take());
        });
    });
}

#[tokio::test]
async fn an_unleased_send_drains_owed_wake_under_sent_requests() {
    let load_limits = json!({
        "single": [
            { "limit": 2, "metrics": [{ "name": "sent.requests" }] },
            { "limit": 1000, "metrics": [{ "name": "sent.tokens" }] },
        ],
    });
    let (engine, members) = beside_plain(load_limits);
    assert!(!engine.reads_in_flight());
    let first = engine
        .place(&admitted_request(members, None, None))
        .expect("first admitted booking");
    let mut plain = engine
        .place(&plain_request(members, None))
        .expect("plain unleased placement");
    assert!(plain.owes_events());

    drop_on_second_crossing(first);
    let parked: Rc<Cell<Option<ParkedTurn>>> = Rc::new(Cell::new(None));
    let slot = Rc::clone(&parked);
    at_the_rejudge(move || {
        let Err(Unplaced::Held(ticket)) = engine.place(&admitted_request(members, None, None))
        else {
            panic!("late overload mark must hold the arrival");
        };
        slot.set(Some(park_with_probe(engine, ticket)));
    });

    plain.sent(Side::Single);

    assert!(!engine.reads_in_flight());
    let (ticket, mut turn, probe) = parked.take().expect("ticket was filed at rejudge");
    assert_eq!(
        probe.wakes.load(Ordering::SeqCst),
        1,
        "unleased send must wake the queued ticket once without a sweep"
    );
    assert!(
        probe.unlocked.load(Ordering::SeqCst),
        "waker must run outside Tickets::file and Admitted::kept"
    );
    assert_eq!(stood(engine).1, 1, "one turn granted before sweep");
    engine.sweep(Instant::now());
    assert_eq!(probe.wakes.load(Ordering::SeqCst), 1, "no double wake");
    assert_eq!(
        stood(engine).1,
        1,
        "sweep before redemption must not grant a duplicate turn"
    );

    let waker = Waker::from(Arc::clone(&probe));
    let mut cx = Context::from_waker(&waker);
    assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));

    let resumed = engine
        .place(&admitted_request(members, Some(ticket), None))
        .expect("ticket takes its turn");
    assert_eq!(stood(engine).1, 0, "redemption clears the granted turn");
    drop((plain, resumed));
}

#[tokio::test]
async fn an_unleased_placed_guard_and_end_drain_owed_wakes_under_sent_uncached_tokens() {
    let load_limits = json!({
        "single": [
            { "limit": 1000, "metrics": [{ "name": "sent.uncached_tokens" }] },
            { "limit": 100, "metrics": [{ "name": "sent.requests" }] },
        ],
    });
    let (engine, members) = beside_plain(load_limits);
    assert!(!engine.reads_in_flight());
    const TOKENS_600: [u32; 600] = [7_u32; 600];
    let tokens_500 = [5_u32; 500];
    let tokens_300 = [3_u32; 300];
    let first = engine
        .place(&admitted_request(members, None, Some(&TOKENS_600)))
        .expect("first admitted booking");
    let plain = engine
        .place(&plain_request(members, Some(&TOKENS_600)))
        .expect("plain unleased placement");
    let plain_placed = Placed::try_from(plain).expect("unleased single placed");

    drop_on_second_crossing(first);
    let parked: Rc<Cell<Option<ParkedTurn>>> = Rc::new(Cell::new(None));
    let slot = Rc::clone(&parked);
    at_the_rejudge(move || {
        let tokens_500 = [5_u32; 500];
        let Err(Unplaced::Held(ticket)) =
            engine.place(&admitted_request(members, None, Some(&tokens_500)))
        else {
            panic!("late uncached-token overload mark must hold the arrival");
        };
        slot.set(Some(park_with_probe(engine, ticket)));
    });

    let plain_guard = plain_placed.guard(None);

    assert!(!engine.reads_in_flight());
    let (ticket, mut turn, probe) = parked.take().expect("ticket was filed at rejudge");
    assert_eq!(
        probe.wakes.load(Ordering::SeqCst),
        1,
        "unleased Placed::guard must wake the queued ticket once without a sweep"
    );
    assert!(
        probe.unlocked.load(Ordering::SeqCst),
        "waker must run outside Tickets::file and Admitted::kept"
    );
    let waker = Waker::from(Arc::clone(&probe));
    let mut cx = Context::from_waker(&waker);
    assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));

    let mut admitted = engine
        .place(&admitted_request(members, Some(ticket), Some(&tokens_500)))
        .expect("woken ticket places");
    admitted.sent(Side::Single);

    let Err(Unplaced::Held(end_ticket)) =
        engine.place(&admitted_request(members, None, Some(&tokens_300)))
    else {
        panic!("600 plain + 500 admitted fills the 1000-token limit");
    };
    let (end_ticket, mut end_turn, end_probe) = park_with_probe(engine, end_ticket);
    assert_eq!(end_probe.wakes.load(Ordering::SeqCst), 0);

    drop(plain_guard);

    assert_eq!(
        end_probe.wakes.load(Ordering::SeqCst),
        1,
        "unleased send end must wake the queued ticket once without a sweep"
    );
    assert!(
        end_probe.unlocked.load(Ordering::SeqCst),
        "send-end waker must run outside Tickets::file and Admitted::kept"
    );
    let end_waker = Waker::from(Arc::clone(&end_probe));
    let mut end_cx = Context::from_waker(&end_waker);
    assert_eq!(end_turn.as_mut().poll(&mut end_cx), Poll::Ready(Turn::Now));
    let after_end = engine
        .place(&admitted_request(
            members,
            Some(end_ticket),
            Some(&tokens_300),
        ))
        .expect("ticket places after unleased end");
    drop((admitted, after_end));
}

#[tokio::test]
async fn an_unleased_send_and_end_catch_panicking_wakers() {
    let load_limits = json!({
        "single": [
            { "limit": 2, "metrics": [{ "name": "sent.requests" }] },
            { "limit": 1000, "metrics": [{ "name": "sent.tokens" }] },
        ],
    });
    let (engine, members) = beside_plain(load_limits);
    let first = engine
        .place(&admitted_request(members, None, None))
        .expect("first admitted booking");
    let mut plain = engine
        .place(&plain_request(members, None))
        .expect("plain unleased placement");

    drop_on_second_crossing(first);
    let parked: Rc<Cell<Option<(Ticket, TurnFut)>>> = Rc::new(Cell::new(None));
    let slot = Rc::clone(&parked);
    at_the_rejudge(move || {
        let Err(Unplaced::Held(ticket)) = engine.place(&admitted_request(members, None, None))
        else {
            panic!("late overload mark must hold the arrival");
        };
        let waker = Waker::from(Arc::new(PanicWaker));
        let mut cx = Context::from_waker(&waker);
        let mut turn: TurnFut = Box::pin(engine.turn(ticket));
        assert!(matches!(turn.as_mut().poll(&mut cx), Poll::Pending));
        slot.set(Some((ticket, turn)));
    });

    plain.sent(Side::Single);
    assert_eq!(engine.unheard(), 1, "panicking waker in sent is caught");
    let (ticket, mut turn) = parked.take().expect("ticket was filed");
    let mut noop = Context::from_waker(Waker::noop());
    assert_eq!(turn.as_mut().poll(&mut noop), Poll::Ready(Turn::Now));

    let mut second = engine
        .place(&admitted_request(members, Some(ticket), None))
        .expect("second admitted placement");
    second.sent(Side::Single);
    let Err(Unplaced::Held(end_ticket)) = engine.place(&admitted_request(members, None, None))
    else {
        panic!("two flying sends must hold the third arrival");
    };
    let waker = Waker::from(Arc::new(PanicWaker));
    let mut cx = Context::from_waker(&waker);
    let mut end_turn = Box::pin(engine.turn(end_ticket));
    assert!(matches!(end_turn.as_mut().poll(&mut cx), Poll::Pending));

    drop(plain);
    assert_eq!(
        engine.unheard(),
        2,
        "panicking waker in sent_ended drop is caught without unwinding"
    );
    assert_eq!(end_turn.as_mut().poll(&mut noop), Poll::Ready(Turn::Now));
    drop(second);
}

#[tokio::test]
async fn an_unleased_send_still_drains_owed_wake_after_a_later_admission_panics() {
    let batch_limits = json!({
        "single": [
            { "limit": 2, "metrics": [{ "name": "sent.requests" }] },
            { "limit": 1000, "metrics": [{ "name": "sent.tokens" }] },
        ],
    });
    let mut document = holding(stock("round_robin"), 1, batch_limits, 8);
    let other_admission: Admission = serde_json::from_value(json!({
        "load_limits": {
            "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }],
        },
        "scheduler": {
            "mode": "enforce",
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }],
        },
    }))
    .expect("other admission");
    document
        .admissions
        .insert("other".to_owned(), other_admission);
    let mut other_binding = document.bindings[0].clone();
    "other".clone_into(&mut other_binding.matcher.model);
    other_binding.admission = Some("other".to_owned());
    document.bindings.insert(0, other_binding);
    let mut plain = document.bindings[1].clone();
    plain.admission = None;
    "plain".clone_into(&mut plain.matcher.model);
    document.bindings.insert(0, plain);

    let engine = hosted(&document);
    let workers = pool(1);
    let members: &'static PublishedList =
        Box::leak(Box::new(PublishedList::new(Arc::clone(&workers))));
    let other_members = PublishedList::new(workers);
    let first = engine
        .place(&admitted_request(members, None, None))
        .expect("join shared worker into batch");
    let other_seed = PlaceRequest {
        priority: -100,
        ..PlaceRequest::of("other", WorkerLists::Single(other_members.lent()))
    };
    drop(
        engine
            .place(&other_seed)
            .expect("join shared worker into other"),
    );
    let mut plain = engine
        .place(&plain_request(members, None))
        .expect("plain unleased placement");

    let mut first = Some(first);
    at_the_crossing(move || {
        let mut drop_it = first.take();
        at_the_crossing(move || {
            drop(drop_it.take());
            at_the_crossing(|| panic!("second admission fault"));
        });
    });
    let parked: Rc<Cell<Option<ParkedTurn>>> = Rc::new(Cell::new(None));
    let slot = Rc::clone(&parked);
    at_the_rejudge(move || {
        let Err(Unplaced::Held(ticket)) = engine.place(&admitted_request(members, None, None))
        else {
            panic!("late overload mark must hold the arrival");
        };
        slot.set(Some(park_with_probe(engine, ticket)));
    });

    plain.sent(Side::Single);

    assert_eq!(engine.unheard(), 1, "second admission panic is caught");
    let (ticket, mut turn, probe) = parked.take().expect("ticket was filed at rejudge");
    assert_eq!(
        probe.wakes.load(Ordering::SeqCst),
        1,
        "owed wake from earlier admission still drains after panic"
    );
    assert!(probe.unlocked.load(Ordering::SeqCst));
    let waker = Waker::from(Arc::clone(&probe));
    let mut cx = Context::from_waker(&waker);
    assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
    drop(
        engine
            .place(&admitted_request(members, Some(ticket), None))
            .expect("places"),
    );
    drop((plain, other_members));
}

#[tokio::test]
async fn failed_readiness_reduce_only_clamps_published_request_room_without_increasing() {
    use std::sync::atomic::AtomicU8;

    use smg_worker::test_support::{panicking_reads, without_runtime_state, PANIC_ROUTING_STATE};

    use crate::engine::{records::WorkerVerdict, Role};

    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "rr": { "filter": ["healthy"], "pick": "round-robin" }
        },
        "admissions": {
            "batch": {
                "load_limits": {
                    "single": [{
                        "limit": 10,
                        "metrics": [
                            { "name": "candidate.in_flight" },
                            { "name": "request.prompt_tokens" }
                        ]
                    }]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{ "priority": -1, "size": 8, "timeout_ms": 5000 }]
                }
            }
        },
        "bindings": [
            { "match": { "model": MODEL }, "profile": "rr", "admission": "batch" }
        ]
    }))
    .expect("in_flight + prompt_tokens spec");
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load();
    let applied = AppliedSpec::validate_in(&spec, &catalog, &[]).expect("validates");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));

    let raw = pool(1);
    let u0_panic = Arc::new(AtomicU8::new(0));
    let u0 = panicking_reads(
        without_runtime_state(Arc::clone(&raw[0])),
        Arc::clone(&u0_panic),
    );
    let u0_id = worker_id(u0.as_ref());
    let all: &'static PublishedList =
        Box::leak(Box::new(PublishedList::new(Arc::from([Arc::clone(&u0)]))));

    let join = engine
        .place(&PlaceRequest {
            priority: -100,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(all.lent()))
        })
        .expect("join u0");
    drop(join);

    let doc = engine.in_force();
    let admitted = doc.spec.engine().admitted().expect("admitted");
    let room = Rooms::room(&*doc, "batch", MODEL, FIRST).expect("batch room");
    let (_deferred, init_faults) = admitted.swept(&engine.clock, Instant::now());
    assert_eq!(init_faults, 0);
    assert_eq!(
        admitted
            .verdicts(&room, None)
            .for_request(9, 0)
            .overloaded(Role::Single, (u0_id, 0)),
        Some(false),
        "9-token prompt fits at zero load under limit 10"
    );

    u0_panic.store(PANIC_ROUTING_STATE, Ordering::SeqCst);
    let (_deferred, faults) = admitted.swept(&engine.clock, Instant::now());
    assert_eq!(faults, 1);

    let g1 = Placed::from(Arc::clone(&u0)).guard(None);
    let g2 = Placed::from(Arc::clone(&u0)).guard(None);
    let _ = admitted.recheck_unobservable_in_flight(&room);
    assert_eq!(
        admitted
            .verdicts(&room, None)
            .for_request(9, 0)
            .overloaded(Role::Single, (u0_id, 0)),
        Some(true),
        "reduce-only recheck must clamp published room so 2 + 9 > 10 is rejected"
    );
    assert_eq!(
        admitted
            .verdicts(&room, None)
            .for_request(7, 0)
            .overloaded(Role::Single, (u0_id, 0)),
        Some(false),
        "7-token prompt still fits clamped room 8"
    );

    drop((g1, g2));
    let _ = admitted.recheck_unobservable_in_flight(&room);
    assert_eq!(
        admitted
            .verdicts(&room, None)
            .for_request(9, 0)
            .overloaded(Role::Single, (u0_id, 0)),
        Some(true),
        "published room must not increase while readiness read still fails"
    );

    u0_panic.store(0, Ordering::SeqCst);
    let (_deferred, recovered_faults) = admitted.swept(&engine.clock, Instant::now());
    assert_eq!(recovered_faults, 0);
    assert_eq!(
        admitted
            .verdicts(&room, None)
            .for_request(9, 0)
            .overloaded(Role::Single, (u0_id, 0)),
        Some(false),
        "clean restate restores full 10-token request room"
    );
}

#[tokio::test]
async fn steadily_failing_readiness_unobservable_member_does_not_pin_partial_room() {
    use std::sync::atomic::AtomicU8;

    use smg_worker::test_support::{panicking_reads, without_runtime_state, PANIC_ROUTING_STATE};

    use crate::engine::framework::admission::booked::tests::reopened_for_test;

    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "rr": { "filter": ["healthy"], "pick": "round-robin" }
        },
        "admissions": {
            "batch": {
                "load_limits": {
                    "single": [
                        { "limit": 2, "metrics": [{ "name": "sent.requests" }] },
                        { "limit": 2, "metrics": [{ "name": "candidate.in_flight" }] }
                    ]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{ "priority": -1, "size": 8, "timeout_ms": 5000 }]
                }
            }
        },
        "bindings": [
            { "match": { "model": MODEL }, "profile": "rr", "admission": "batch" }
        ]
    }))
    .expect("three-worker unobservable spec");
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load();
    let applied = AppliedSpec::validate_in(&spec, &catalog, &[]).expect("validates");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));

    let raw = pool(3);
    let w0 = without_runtime_state(Arc::clone(&raw[0]));
    let w1 = without_runtime_state(Arc::clone(&raw[1]));
    let w2_panic = Arc::new(AtomicU8::new(0));
    let w2 = panicking_reads(
        without_runtime_state(Arc::clone(&raw[2])),
        Arc::clone(&w2_panic),
    );
    let w2_url = w2.url().to_owned();
    let all: &'static PublishedList = Box::leak(Box::new(PublishedList::new(Arc::from([
        Arc::clone(&w0),
        Arc::clone(&w1),
        Arc::clone(&w2),
    ]))));
    let healthy_only: &'static PublishedList =
        Box::leak(Box::new(PublishedList::new(Arc::from([
            Arc::clone(&w0),
            Arc::clone(&w1),
        ]))));

    let seed = engine
        .place(&request(-100, 0, None, WorkerLists::Single(all.lent())))
        .expect("seed placement");
    drop(seed);

    let doc = engine.in_force();
    let admitted = Arc::clone(doc.spec.engine().admitted().expect("admitted"));
    let room = Rooms::room(&*doc, "batch", MODEL, FIRST).expect("batch room");
    let w0_id = worker_id(w0.as_ref());

    w2_panic.store(PANIC_ROUTING_STATE, Ordering::SeqCst);
    let (_deferred, faults) = admitted.swept(&engine.clock, Instant::now());
    assert_eq!(faults, 1);

    let _ = admitted.recheck_unobservable_member(&room, reopened_for_test(w0_id, 0));
    assert!(room.unobservable_partial());

    let _ = admitted.recheck_unobservable_in_flight(&room);
    assert!(
        !room.unobservable_partial(),
        "steadily failing readiness on w2 must not pin unobservable_partial forever"
    );

    let mut kept = Vec::new();
    for i in 0..4 {
        let placed = engine
            .place(&request(
                -100,
                0,
                None,
                WorkerLists::Single(healthy_only.lent()),
            ))
            .unwrap_or_else(|e| panic!("healthy placement {i} should succeed, got {e:?}"))
            .kept();
        assert_ne!(placed.worker.url(), w2_url);
        kept.push(placed);
    }
    let Err(Unplaced::Held(t_fifth)) = engine.place(&request(
        -100,
        0,
        None,
        WorkerLists::Single(healthy_only.lent()),
    )) else {
        panic!("5th placement must queue while healthy siblings are full and w2 is debited");
    };
    drop(kept);
    engine.give_up(t_fifth, ReleaseReason::ClientGone);

    let _ = admitted.recheck_unobservable_member(&room, reopened_for_test(w0_id, 0));
    assert!(room.unobservable_partial());
    engine.sweep(Instant::now());
    assert!(
        !room.unobservable_partial(),
        "sweep must also clear unobservable_partial while w2 readiness keeps failing"
    );
    let after_sweep = engine
        .place(&request(
            -100,
            0,
            None,
            WorkerLists::Single(healthy_only.lent()),
        ))
        .expect("healthy sibling serves arrivals after sweep");
    drop(after_sweep);
    w2_panic.store(0, Ordering::SeqCst);
}

#[tokio::test]
async fn request_room_keyed_sized_wake_checks_only_picked_member_without_scanning_siblings() {
    use smg_worker::load::state::{one_rank_load_reqs_only, LoadSnapshot};

    use crate::engine::{
        decision::Target,
        framework::admission::{at_the_room_step, booked::Key},
    };

    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "rr": { "filter": ["healthy", "not-overloaded"], "pick": "round-robin" }
        },
        "admissions": {
            "batch": {
                "load_limits": {
                    "single": [{
                        "limit": 1000,
                        "metrics": [
                            { "name": "load.running" },
                            { "name": "sent.tokens" },
                            { "name": "request.prompt_tokens" }
                        ]
                    }]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [
                        {
                            "priority": 0,
                            "size": 8,
                            "timeout_ms": 5000,
                            "order": "first-fit"
                        },
                        {
                            "priority": -1,
                            "size": 8,
                            "timeout_ms": 5000,
                            "limit_percent": 99,
                            "order": "first-fit"
                        }
                    ]
                }
            }
        },
        "bindings": [
            { "match": { "model": MODEL }, "profile": "rr", "admission": "batch" }
        ]
    }))
    .expect("first-fit load.running + sent.tokens + request.prompt_tokens spec");
    let catalog = StageRegistry::builtin().holding_requests();
    let applied = AppliedSpec::validate_in(&spec, &catalog, &[]).expect("validates");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));

    let workers = pool(2);
    let w0_url = workers[0].url().to_owned();
    let w1_url = workers[1].url().to_owned();
    let all: &'static PublishedList = Box::leak(Box::new(PublishedList::new(Arc::clone(&workers))));
    let only_w0: &'static PublishedList =
        Box::leak(Box::new(PublishedList::new(Arc::from([Arc::clone(
            &workers[0],
        )]))));
    let only_w1: &'static PublishedList =
        Box::leak(Box::new(PublishedList::new(Arc::from([Arc::clone(
            &workers[1],
        )]))));
    let snap = LoadSnapshot::from_loads_for_test(vec![
        (w0_url, one_rank_load_reqs_only(0, 0.0, 0.0)),
        (w1_url, one_rank_load_reqs_only(0, 0.0, 0.0)),
    ]);
    engine.reported(&snap, Instant::now());

    let tok_500: &'static [u32] = Box::leak(vec![1_u32; 500].into_boxed_slice());
    let tok_200: &'static [u32] = Box::leak(vec![1_u32; 200].into_boxed_slice());
    let tok_300: &'static [u32] = Box::leak(vec![1_u32; 300].into_boxed_slice());
    let tok_50: &'static [u32] = Box::leak(vec![1_u32; 50].into_boxed_slice());
    let prompt_req = |tokens: &'static [u32], list: &'static PublishedList| PlaceRequest {
        prompt: Prompt {
            tokens: Some(tokens),
            ..Prompt::NONE
        },
        priority: -100,
        ..PlaceRequest::of(MODEL, WorkerLists::Single(list.lent()))
    };

    // Staff all, only_w0, and only_w1 ahead of time: w1 has 800 room (200 sent), w0 has 500 sent.
    drop(
        engine
            .place(&PlaceRequest {
                priority: -100,
                ..PlaceRequest::of(MODEL, WorkerLists::Single(all.lent()))
            })
            .expect("seed all list"),
    );
    let mut keep_w1 = engine
        .place(&prompt_req(tok_200, only_w1))
        .expect("w1 200 fits")
        .kept();
    keep_w1.sent(Side::Single);

    let mut w0_a = engine
        .place(&prompt_req(tok_500, only_w0))
        .expect("w0 500 fits")
        .kept();
    w0_a.sent(Side::Single);

    let doc = engine.in_force();
    let admitted = doc.spec.engine().admitted().expect("admitted");
    let room = Rooms::room(&*doc, "batch", MODEL, FIRST).expect("batch room");
    let w0_id = worker_id(workers[0].as_ref());
    let w1_id = worker_id(workers[1].as_ref());

    // Temporarily fill both w0 (500+500) and w1 (200+800) to 1000/1000 so both tickets queue,
    // then quietly restore w0 to room 200 (500+300) and w1 to room 800 (200) without waking.
    let (kept_w0_full, _) = admitted.record(
        Key::Seed(997),
        &room,
        Part {
            tokens: 500,
            uncached: 0,
            output: 0,
        },
        FIRST,
        &Target {
            id: w0_id,
            ..Target::default()
        },
    );
    assert!(kept_w0_full);
    let (kept_w1, _) = admitted.record(
        Key::Seed(999),
        &room,
        Part {
            tokens: 800,
            uncached: 0,
            output: 0,
        },
        FIRST,
        &Target {
            id: w1_id,
            ..Target::default()
        },
    );
    assert!(kept_w1);
    let tok_600 = vec![1_u32; 600];
    let Err(Unplaced::Held(t_600)) = engine.place(&PlaceRequest {
        prompt: Prompt {
            tokens: Some(&tok_600),
            ..Prompt::NONE
        },
        priority: -100,
        ..PlaceRequest::of(MODEL, WorkerLists::Single(all.lent()))
    }) else {
        panic!("600-token first-fit request must queue while both w0 and w1 are at 1000/1000");
    };
    let Err(Unplaced::Held(t_300)) = engine.place(&PlaceRequest {
        prompt: Prompt {
            tokens: Some(tok_300),
            ..Prompt::NONE
        },
        priority: -100,
        ..PlaceRequest::of(MODEL, WorkerLists::Single(all.lent()))
    }) else {
        panic!("300-token first-fit request must queue while both w0 and w1 are at 1000/1000");
    };
    let _ = admitted.unbook_quiet(Key::Seed(997), FIRST);
    let (kept_w0, _) = admitted.record(
        Key::Seed(998),
        &room,
        Part {
            tokens: 300,
            uncached: 0,
            output: 0,
        },
        FIRST,
        &Target {
            id: w0_id,
            ..Target::default()
        },
    );
    assert!(kept_w0);
    let _ = admitted.unbook_quiet(Key::Seed(999), FIRST);

    let mut turn_600 = pin!(engine.turn(t_600));
    let mut turn_300 = pin!(engine.turn(t_300));
    let mut noop_cx = Context::from_waker(Waker::noop());
    assert!(turn_600.as_mut().poll(&mut noop_cx).is_pending());
    assert!(turn_300.as_mut().poll(&mut noop_cx).is_pending());

    let _ = admitted.takes_owed();
    let picked = Arc::new(AtomicBool::new(false));
    let picked_hook = Arc::clone(&picked);
    let pick_holder: Arc<parking_lot::Mutex<Option<Placement>>> =
        Arc::new(parking_lot::Mutex::new(None));
    let holder_hook = Arc::clone(&pick_holder);
    at_the_room_step(move || {
        // An unqueued-priority unticketed pick on w0 observes w0's room rise from 200 to 450.
        let p = engine
            .place(&PlaceRequest {
                prompt: Prompt {
                    tokens: Some(tok_50),
                    ..Prompt::NONE
                },
                priority: 0,
                ..PlaceRequest::of(MODEL, WorkerLists::Single(only_w0.lent()))
            })
            .expect("concurrent unticketed pick on w0 fits")
            .kept();
        *holder_hook.lock() = Some(p);
        picked_hook.store(true, Ordering::SeqCst);
    });
    let _ = admitted.unbook_quiet(Key::Seed(998), FIRST);

    assert!(picked.load(Ordering::SeqCst), "concurrent pick ran");
    assert!(
        turn_600.as_mut().poll(&mut noop_cx).is_pending(),
        "keyed sized wake on w0 must not scan sibling w1 to grant non-fitting 600-token head"
    );
    assert_eq!(
        turn_300.as_mut().poll(&mut noop_cx),
        Poll::Ready(Turn::Now),
        "keyed sized wake on w0 still grants fitting 300-token waiter in O(1)"
    );
    assert!(
        !admitted.takes_owed(),
        "quiet request-room pick must not leak shared owes"
    );

    // Next arrival does not scan sibling w1 synchronously; off-request deferred order
    // reconciliation wakes the 600-token head on w1.
    let probe = engine
        .place(&PlaceRequest {
            prompt: Prompt {
                tokens: Some(tok_50),
                ..Prompt::NONE
            },
            priority: 0,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(all.lent()))
        })
        .expect("next arrival places without scanning sibling w1 under Tickets::file");
    assert!(
        turn_600.as_mut().poll(&mut noop_cx).is_pending(),
        "next arrival leaves unresolved observable-only fit for off-request reconciliation"
    );
    drop(probe);
    engine.wake_tickets(Instant::now());
    assert_eq!(
        turn_600.as_mut().poll(&mut noop_cx),
        Poll::Ready(Turn::Now),
        "deferred 600-token fit on sibling w1 wakes on off-request reconciliation"
    );
    engine.give_up(t_300, ReleaseReason::ClientGone);
    engine.give_up(t_600, ReleaseReason::ClientGone);
    drop((pick_holder, keep_w1, w0_a));
}

#[tokio::test]
async fn panicking_waker_in_sent_tell_and_wake_does_not_steal_other_workers_release_wake() {
    use smg_worker::test_support::without_runtime_state;

    use crate::engine::{
        framework::admission::{booked::tests::reopened_for_test, Admitted},
        WorkerId,
    };

    struct ReopenBAndPanicWaker {
        guard_b1: parking_lot::Mutex<Option<WorkerLoadGuard>>,
        admitted: Arc<Admitted>,
        b1_id: WorkerId,
    }

    impl Wake for ReopenBAndPanicWaker {
        fn wake(self: Arc<Self>) {
            drop(self.guard_b1.lock().take());
            self.admitted.rejudge_in_flight((self.b1_id, 0));
            panic!("waker panic on room A");
        }
    }

    let batch_limits = json!({
        "single": [
            { "limit": 2, "metrics": [{ "name": "sent.requests" }] },
            { "limit": 1000, "metrics": [{ "name": "sent.tokens" }] },
        ],
    });
    let mut document = holding(stock("round_robin"), 1, batch_limits, 8);
    let partial_b: Admission = serde_json::from_value(json!({
        "load_limits": {
            "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }],
        },
        "scheduler": {
            "mode": "enforce",
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 8, "timeout_ms": 5000 }],
        },
    }))
    .expect("partial_b admission");
    document
        .admissions
        .insert("partial_b".to_owned(), partial_b);
    let mut b_binding = document.bindings[0].clone();
    "model-b".clone_into(&mut b_binding.matcher.model);
    b_binding.admission = Some("partial_b".to_owned());
    document.bindings.insert(0, b_binding);
    let mut plain_binding = document.bindings[1].clone();
    plain_binding.admission = None;
    "plain".clone_into(&mut plain_binding.matcher.model);
    document.bindings.insert(0, plain_binding);

    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]).expect("validates");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));
    let all_workers = pool(3);
    let members_a: &'static PublishedList =
        Box::leak(Box::new(PublishedList::new(Arc::from([Arc::clone(
            &all_workers[0],
        )]))));
    let b0 = without_runtime_state(Arc::clone(&all_workers[1]));
    let b1 = without_runtime_state(Arc::clone(&all_workers[2]));
    let b0_id = worker_id(b0.as_ref());
    let b1_id = worker_id(b1.as_ref());
    let members_b: &'static PublishedList = Box::leak(Box::new(PublishedList::new(Arc::from([
        Arc::clone(&b0),
        Arc::clone(&b1),
    ]))));

    // Staff partial Room B, fill both unobservable workers, queue FIFO waiter t_b, and mark partial.
    let seed_b = engine
        .place(&PlaceRequest {
            priority: -100,
            ..PlaceRequest::of("model-b", WorkerLists::Single(members_b.lent()))
        })
        .expect("seed room B");
    drop(seed_b);
    let g_b0 = Placed::from(Arc::clone(&b0)).guard(None);
    let g_b1 = Placed::from(Arc::clone(&b1)).guard(None);
    let Err(Unplaced::Held(t_b)) = engine.place(&PlaceRequest {
        priority: -100,
        ..PlaceRequest::of("model-b", WorkerLists::Single(members_b.lent()))
    }) else {
        panic!("room B must queue FIFO waiter while both b0 and b1 are at 1/1");
    };
    let mut turn_b = pin!(engine.turn(t_b));
    let mut noop = Context::from_waker(Waker::noop());
    assert!(turn_b.as_mut().poll(&mut noop).is_pending());

    let doc = engine.in_force();
    let admitted = Arc::clone(doc.spec.engine().admitted().expect("admitted"));
    let room_b = Rooms::room(&*doc, "partial_b", "model-b", FIRST).expect("room B");

    // Join Room A before marking Room B partial so Room A's join pass does not clear partial.
    let first = engine
        .place(&admitted_request(members_a, None, None))
        .expect("join worker into room A");
    let mut plain = engine
        .place(&plain_request(members_a, None))
        .expect("plain unleased placement");
    let _ = admitted.recheck_unobservable_member(&room_b, reopened_for_test(b0_id, 0));
    assert!(room_b.unobservable_partial());
    drop_on_second_crossing(first);

    let wake_a = Arc::new(ReopenBAndPanicWaker {
        guard_b1: parking_lot::Mutex::new(Some(g_b1)),
        admitted: Arc::clone(&admitted),
        b1_id,
    });
    let ticket_a_slot: Rc<Cell<Option<(Ticket, TurnFut)>>> = Rc::new(Cell::new(None));
    let slot = Rc::clone(&ticket_a_slot);
    let waker_for_hook = Waker::from(wake_a);
    at_the_rejudge(move || {
        let Err(Unplaced::Held(t_a)) = engine.place(&admitted_request(members_a, None, None))
        else {
            panic!("late mark on room A must hold t_a");
        };
        let mut turn_a = Box::pin(engine.turn(t_a));
        let mut cx = Context::from_waker(&waker_for_hook);
        assert!(turn_a.as_mut().poll(&mut cx).is_pending());
        slot.set(Some((t_a, turn_a)));
    });

    plain.sent(Side::Single);

    assert_eq!(
        engine.unheard(),
        1,
        "panicking waker in tell_and_wake must be caught once"
    );
    assert!(
        turn_b.as_mut().poll(&mut noop).is_pending(),
        "worker A's keyed wake cannot verify worker B1 in partial room B"
    );
    assert!(
        admitted.takes_owed(),
        "tell_and_wake must not retry takes_owed with worker A's key and steal worker B1's release wake"
    );

    // Worker B1's own keyed release wake now wakes t_b cleanly without waiting for reconciliation.
    engine
        .tickets
        .woken_on(&*doc, Instant::now(), Some((b1_id, 0)));
    assert_eq!(
        turn_b.as_mut().poll(&mut noop),
        Poll::Ready(Turn::Now),
        "worker B1's preserved release wake must wake room B's FIFO waiter"
    );

    if let Some((t_a, _)) = ticket_a_slot.take() {
        engine.give_up(t_a, ReleaseReason::ClientGone);
    }
    engine.give_up(t_b, ReleaseReason::ClientGone);
    drop((plain, g_b0));
}

#[tokio::test]
async fn failed_readiness_unobservable_member_recovery_via_added_guard_wakes_first_fit_waiter() {
    use std::sync::atomic::AtomicU8;

    use smg_worker::test_support::{panicking_reads, without_runtime_state, PANIC_ROUTING_STATE};

    use crate::engine::{decision::Target, framework::admission::booked::Key};

    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "rr": { "filter": ["healthy"], "pick": "round-robin" }
        },
        "admissions": {
            "batch": {
                "load_limits": {
                    "single": [{
                        "limit": 10,
                        "metrics": [
                            { "name": "sent.tokens" },
                            { "name": "candidate.in_flight" }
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
                        "order": "first-fit"
                    }]
                }
            }
        },
        "bindings": [
            { "match": { "model": "plain" }, "profile": "rr" },
            { "match": { "model": MODEL }, "profile": "rr", "admission": "batch" }
        ]
    }))
    .expect("first-fit sent.tokens + candidate.in_flight spec");
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load();
    let applied = AppliedSpec::validate_in(&spec, &catalog, &[]).expect("validates");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));

    let raw = pool(2);
    let w0_panic = Arc::new(AtomicU8::new(0));
    let w0 = panicking_reads(
        without_runtime_state(Arc::clone(&raw[0])),
        Arc::clone(&w0_panic),
    );
    let w1 = Arc::clone(&raw[1]);
    let all: &'static PublishedList = Box::leak(Box::new(PublishedList::new(Arc::from([
        Arc::clone(&w0),
        Arc::clone(&w1),
    ]))));
    let only_w0: &'static PublishedList =
        Box::leak(Box::new(PublishedList::new(Arc::from([Arc::clone(&w0)]))));
    let only_w1: &'static PublishedList =
        Box::leak(Box::new(PublishedList::new(Arc::from([Arc::clone(&w1)]))));

    drop(
        engine
            .place(&PlaceRequest {
                priority: -100,
                ..PlaceRequest::of(MODEL, WorkerLists::Single(all.lent()))
            })
            .expect("seed both workers into batch"),
    );

    let tok_9: &'static [u32] = Box::leak(vec![1_u32; 9].into_boxed_slice());
    let tok_5: &'static [u32] = Box::leak(vec![1_u32; 5].into_boxed_slice());
    let mut w1_fill = engine
        .place(&PlaceRequest {
            prompt: Prompt {
                tokens: Some(tok_9),
                ..Prompt::NONE
            },
            priority: -100,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(only_w1.lent()))
        })
        .expect("fill sibling w1 to 9/10")
        .kept();
    w1_fill.sent(Side::Single);

    let mut plain = engine
        .place(&PlaceRequest::of(
            "plain",
            WorkerLists::Single(only_w0.lent()),
        ))
        .expect("plain placement on w0")
        .kept();
    let g0_a = plain.guard(None);

    let doc = engine.in_force();
    let admitted = doc.spec.engine().admitted().expect("admitted");
    let room = Rooms::room(&*doc, "batch", MODEL, FIRST).expect("batch room");
    let w1_id = worker_id(w1.as_ref());
    w0_panic.store(PANIC_ROUTING_STATE, Ordering::SeqCst);
    let (_deferred, faults) = admitted.swept(&engine.clock, Instant::now());
    assert_eq!(faults, 1);

    let mut failed_ceiling = 0.0;
    admitted.uses(|u| {
        if u.admission == "batch" {
            failed_ceiling = u.ceiling;
        }
    });

    let (kept_top_off, _) = admitted.record(
        Key::Seed(99),
        &room,
        Part {
            tokens: 1,
            uncached: 0,
            output: 0,
        },
        FIRST,
        &Target {
            id: w1_id,
            ..Target::default()
        },
    );
    assert!(kept_top_off);
    let Err(Unplaced::Held(t_5)) = engine.place(&PlaceRequest {
        prompt: Prompt {
            tokens: Some(tok_5),
            ..Prompt::NONE
        },
        priority: -100,
        ..PlaceRequest::of(MODEL, WorkerLists::Single(all.lent()))
    }) else {
        panic!("5-token waiter must queue while w0 is NOT_READY and w1 is at 10/10");
    };
    let _ = admitted.unbook_quiet(Key::Seed(99), FIRST);
    let mut turn_5 = pin!(engine.turn(t_5));
    let mut noop = Context::from_waker(Waker::noop());
    assert!(turn_5.as_mut().poll(&mut noop).is_pending());

    w0_panic.store(0, Ordering::SeqCst);
    let g0_b = plain.guard(None);

    assert_eq!(
        turn_5.as_mut().poll(&mut noop),
        Poll::Ready(Turn::Now),
        "first-fit 5-token waiter must wake when failed w0 recovers at 2/10 via added-guard restate"
    );
    assert_eq!(
        failed_ceiling, 10.0,
        "mark_restate_failed must clear failed unobservable member parts from usage totals"
    );
    let mut recovered_ceiling = 0.0;
    admitted.uses(|u| {
        if u.admission == "batch" {
            recovered_ceiling = u.ceiling;
        }
    });
    assert_eq!(
        recovered_ceiling, 20.0,
        "recovered member restores full room ceiling in usage totals"
    );

    engine.give_up(t_5, ReleaseReason::ClientGone);
    drop((g0_b, g0_a, plain, w1_fill));
}

#[tokio::test]
async fn keyed_verified_wake_retries_rules_when_later_unbounded_in_flight_rule_panics() {
    use crate::engine::{
        decision::Target,
        framework::admission::booked::{tests::reopened_for_test, Key},
        in_process::tickets::Wake as TicketWake,
    };

    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "rr": { "filter": ["healthy"], "pick": "round-robin" }
        },
        "admissions": {
            "batch": {
                "load_limits": {
                    "single": [
                        {
                            "limit": 10,
                            "metrics": [
                                { "name": "sent.tokens" },
                                { "name": "candidate.in_flight" }
                            ]
                        },
                        {
                            "limit": "load.max_running",
                            "metrics": [{ "name": "candidate.in_flight" }]
                        }
                    ]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{
                        "priority": -1,
                        "size": 8,
                        "timeout_ms": 5000,
                        "order": "first-fit"
                    }]
                }
            }
        },
        "bindings": [
            { "match": { "model": MODEL }, "profile": "rr", "admission": "batch" }
        ]
    }))
    .expect("first-fit finite + unbounded max_running spec");
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load();
    let applied = AppliedSpec::validate_in(&spec, &catalog, &[]).expect("validates");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));

    let workers = pool(1);
    let w0_id = worker_id(workers[0].as_ref());
    let w0_url = workers[0].url().to_owned();
    let all: &'static PublishedList = Box::leak(Box::new(PublishedList::new(Arc::clone(&workers))));

    drop(
        engine
            .place(&PlaceRequest {
                priority: -100,
                ..PlaceRequest::of(MODEL, WorkerLists::Single(all.lent()))
            })
            .expect("seed observable worker"),
    );

    let doc = engine.in_force();
    let admitted = doc.spec.engine().admitted().expect("admitted");
    let room = Rooms::room(&*doc, "batch", MODEL, FIRST).expect("batch room");
    let (_deferred, init_faults) = admitted.swept(&engine.clock, Instant::now());
    assert_eq!(init_faults, 0);

    let (kept, _) = admitted.record(
        Key::Seed(1),
        &room,
        Part {
            tokens: 10,
            uncached: 0,
            output: 0,
        },
        FIRST,
        &Target {
            id: w0_id,
            ..Target::default()
        },
    );
    assert!(kept);

    let tok_5: &'static [u32] = Box::leak(vec![1_u32; 5].into_boxed_slice());
    let Err(Unplaced::Held(t_5)) = engine.place(&PlaceRequest {
        prompt: Prompt {
            tokens: Some(tok_5),
            ..Prompt::NONE
        },
        priority: -100,
        ..PlaceRequest::of(MODEL, WorkerLists::Single(all.lent()))
    }) else {
        panic!("5-token waiter must queue while w0 is at 10/10");
    };
    let mut turn_5 = pin!(engine.turn(t_5));
    let mut noop = Context::from_waker(Waker::noop());
    assert!(turn_5.as_mut().poll(&mut noop).is_pending());

    let _ = admitted.unbook_quiet(Key::Seed(1), FIRST);
    assert!(turn_5.as_mut().poll(&mut noop).is_pending());

    let armed = Arc::new(AtomicBool::new(false));
    let load_calls = Arc::new(AtomicUsize::new(0));
    let armed_hook = Arc::clone(&armed);
    let calls_hook = Arc::clone(&load_calls);
    let _load_hook = on_worker_load(move |worker| {
        if worker.url() == w0_url
            && armed_hook.load(Ordering::SeqCst)
            && calls_hook.fetch_add(1, Ordering::SeqCst) >= 1
        {
            std::panic::panic_any("load panic on unbounded max_running rule");
        }
    });

    armed.store(true, Ordering::SeqCst);
    engine.tickets.wake_one(
        (&room, MODEL),
        TicketWake::Keyed(reopened_for_test(w0_id, 0)),
        &*doc,
        Instant::now(),
    );

    assert_eq!(
        load_calls.load(Ordering::SeqCst),
        2,
        "rule 0 read once, rule 1 panicked on second read, retry used latched load_panicked"
    );
    assert!(
        turn_5.as_mut().poll(&mut noop).is_pending(),
        "takes_verified must retry all rules and deny ticket when later unbounded rule latches load_panicked"
    );

    armed.store(false, Ordering::SeqCst);
    engine.sweep(Instant::now());
    assert_eq!(
        turn_5.as_mut().poll(&mut noop),
        Poll::Ready(Turn::Now),
        "clean sweep clears load_panicked and wakes the deferred ticket"
    );
    engine.give_up(t_5, ReleaseReason::ClientGone);
}

#[tokio::test]
async fn observable_only_keyed_miss_does_not_steal_other_rooms_owes_or_scan_unrelated_unobservable_workers(
) {
    use smg_worker::test_support::without_runtime_state;

    use crate::engine::{
        decision::Target,
        framework::admission::booked::{tests::reopened_for_test, Key},
        in_process::tickets::Wake as TicketWake,
    };

    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "rr": { "filter": ["healthy"], "pick": "round-robin" }
        },
        "admissions": {
            "obs_ff": {
                "load_limits": {
                    "single": [{
                        "limit": 10,
                        "metrics": [{ "name": "sent.tokens" }]
                    }]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{
                        "priority": -1,
                        "size": 8,
                        "timeout_ms": 5000,
                        "order": "first-fit"
                    }]
                }
            },
            "unobs_b": {
                "load_limits": {
                    "single": [{
                        "limit": 1,
                        "metrics": [{ "name": "candidate.in_flight" }]
                    }]
                },
                "scheduler": {
                    "mode": "enforce",
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{ "priority": -1, "size": 8, "timeout_ms": 5000 }]
                }
            }
        },
        "bindings": [
            { "match": { "model": MODEL }, "profile": "rr", "admission": "obs_ff" },
            { "match": { "model": "model-b" }, "profile": "rr", "admission": "unobs_b" }
        ]
    }))
    .expect("observable first-fit + unrelated unobservable room spec");
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load();
    let applied = AppliedSpec::validate_in(&spec, &catalog, &[]).expect("validates");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));

    let raw = pool(3);
    let a0 = Arc::clone(&raw[0]);
    let a1 = Arc::clone(&raw[1]);
    let b0 = without_runtime_state(Arc::clone(&raw[2]));
    let a0_id = worker_id(a0.as_ref());
    let a1_id = worker_id(a1.as_ref());
    let b0_id = worker_id(b0.as_ref());
    let b0_url = b0.url().to_owned();
    let members_a: &'static PublishedList = Box::leak(Box::new(PublishedList::new(Arc::from([
        Arc::clone(&a0),
        Arc::clone(&a1),
    ]))));
    let members_b: &'static PublishedList =
        Box::leak(Box::new(PublishedList::new(Arc::from([Arc::clone(&b0)]))));

    drop(
        engine
            .place(&PlaceRequest {
                priority: -100,
                ..PlaceRequest::of(MODEL, WorkerLists::Single(members_a.lent()))
            })
            .expect("seed room A"),
    );
    drop(
        engine
            .place(&PlaceRequest {
                priority: -100,
                ..PlaceRequest::of("model-b", WorkerLists::Single(members_b.lent()))
            })
            .expect("seed room B"),
    );

    let b0_reads = Arc::new(AtomicUsize::new(0));
    let b0_reads_hook = Arc::clone(&b0_reads);
    let _load_hook = on_worker_load(move |worker| {
        if worker.url() == b0_url {
            b0_reads_hook.fetch_add(1, Ordering::SeqCst);
        }
    });

    let g_b0 = Placed::from(Arc::clone(&b0)).guard(None);
    let Err(Unplaced::Held(t_b)) = engine.place(&PlaceRequest {
        priority: -100,
        ..PlaceRequest::of("model-b", WorkerLists::Single(members_b.lent()))
    }) else {
        panic!("room B must queue FIFO waiter while b0 is at 1/1");
    };
    let mut turn_b = pin!(engine.turn(t_b));
    let mut noop = Context::from_waker(Waker::noop());
    assert!(turn_b.as_mut().poll(&mut noop).is_pending());

    let doc = engine.in_force();
    let admitted = doc.spec.engine().admitted().expect("admitted");
    let room_a = Rooms::room(&*doc, "obs_ff", MODEL, FIRST).expect("room A");

    let (kept_a0, _) = admitted.record(
        Key::Seed(1),
        &room_a,
        Part {
            tokens: 8,
            uncached: 0,
            output: 0,
        },
        FIRST,
        &Target {
            id: a0_id,
            ..Target::default()
        },
    );
    assert!(kept_a0);
    let (kept_a0_top, _) = admitted.record(
        Key::Seed(3),
        &room_a,
        Part {
            tokens: 2,
            uncached: 0,
            output: 0,
        },
        FIRST,
        &Target {
            id: a0_id,
            ..Target::default()
        },
    );
    assert!(kept_a0_top);
    let (kept_a1, _) = admitted.record(
        Key::Seed(2),
        &room_a,
        Part {
            tokens: 10,
            uncached: 0,
            output: 0,
        },
        FIRST,
        &Target {
            id: a1_id,
            ..Target::default()
        },
    );
    assert!(kept_a1);

    let tok_5: &'static [u32] = Box::leak(vec![1_u32; 5].into_boxed_slice());
    let Err(Unplaced::Held(t_a)) = engine.place(&PlaceRequest {
        prompt: Prompt {
            tokens: Some(tok_5),
            ..Prompt::NONE
        },
        priority: -100,
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members_a.lent()))
    }) else {
        panic!("5-token waiter must queue while both a0 and a1 are at 10/10");
    };
    let mut turn_a = pin!(engine.turn(t_a));
    assert!(turn_a.as_mut().poll(&mut noop).is_pending());

    let _ = admitted.unbook_quiet(Key::Seed(3), FIRST);
    let _ = admitted.unbook_quiet(Key::Seed(2), FIRST);
    engine.tickets.wake_one(
        (&room_a, MODEL),
        TicketWake::Keyed(reopened_for_test(a0_id, 0)),
        &*doc,
        Instant::now(),
    );
    assert!(
        !room_a.has_unobservable_recheck(),
        "room A has only observable members"
    );
    assert!(
        !room_a.needs_unobservable_recheck(),
        "observable-only keyed miss defers via Told::defer_order instead of setting unobservable_withheld"
    );
    assert!(turn_a.as_mut().poll(&mut noop).is_pending());

    let _ = admitted.takes_owed();
    drop(g_b0);
    admitted.rejudge_in_flight((b0_id, 0));
    b0_reads.store(0, Ordering::SeqCst);

    let probe = engine.place(&PlaceRequest {
        prompt: Prompt {
            tokens: Some(tok_5),
            ..Prompt::NONE
        },
        priority: 0,
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members_a.lent()))
    });

    assert_eq!(
        b0_reads.load(Ordering::SeqCst),
        0,
        "observable-only arrival must not trigger a global scan over unrelated unobservable room B"
    );
    assert!(
        turn_b.as_mut().poll(&mut noop).is_pending(),
        "room A arrival must not wake unrelated room B"
    );
    assert!(
        turn_a.as_mut().poll(&mut noop).is_pending(),
        "room A arrival must leave unresolved first-fit head to off-request reconciliation"
    );

    engine.wake_tickets(Instant::now());
    assert_eq!(
        b0_reads.load(Ordering::SeqCst),
        0,
        "off-request deferred order wake must not scan unrelated unobservable room B"
    );
    assert!(
        turn_b.as_mut().poll(&mut noop).is_pending(),
        "off-request deferred order wake for room A must not wake unrelated room B"
    );
    assert!(
        admitted.takes_owed(),
        "room A reconciliation must not steal room B's pending shared owes"
    );
    assert_eq!(
        turn_a.as_mut().poll(&mut noop),
        Poll::Ready(Turn::Now),
        "room A's own deferred first-fit waiter wakes via off-request wake_deferred_orders"
    );
    assert!(!room_a.needs_unobservable_recheck());

    engine.tickets.woken(&*doc, Instant::now());
    assert_eq!(
        turn_b.as_mut().poll(&mut noop),
        Poll::Ready(Turn::Now),
        "room B wakes cleanly once its preserved release wake runs"
    );

    match probe {
        Ok(p) => drop(p),
        Err(Unplaced::Held(t_probe)) => engine.give_up(t_probe, ReleaseReason::ClientGone),
        Err(other) => panic!("unexpected probe result: {other:?}"),
    }
    engine.give_up(t_a, ReleaseReason::ClientGone);
    engine.give_up(t_b, ReleaseReason::ClientGone);
    let _ = admitted.unbook_quiet(Key::Seed(1), FIRST);
}

/// One `first-fit` queue below priority 0 over a `sent.tokens` and `candidate.in_flight` limit.
fn first_fit_in_flight_engine(limit: u32) -> &'static InProcess {
    let spec: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "rr": { "filter": ["healthy"], "pick": "round-robin" }
        },
        "admissions": {
            "batch": {
                "load_limits": {
                    "single": [{
                        "limit": limit,
                        "metrics": [
                            { "name": "sent.tokens" },
                            { "name": "candidate.in_flight" }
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
                        "order": "first-fit"
                    }]
                }
            }
        },
        "bindings": [
            { "match": { "model": MODEL }, "profile": "rr", "admission": "batch" }
        ]
    }))
    .expect("a first-fit spec");
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .counting_worker_load();
    let applied = AppliedSpec::validate_in(&spec, &catalog, &[]).expect("validates");
    Box::leak(Box::new(InProcess::new(applied)))
}

/// Wakes a mixed first-fit order, by its observable member's key or in full, while that member's
/// `load()` panics once with a payload whose destructor gives a second ticket up and so takes
/// `Tickets::file`.
fn load_panic_payload_gives_a_ticket_up(keyed: bool) {
    use std::{sync::mpsc, thread, time::Duration};

    use smg_worker::test_support::without_runtime_state;

    use crate::engine::{
        decision::Target,
        framework::admission::booked::{tests::reopened_for_test, Key},
        in_process::tickets::Wake as TicketWake,
    };

    struct GiveUpOnDrop {
        engine: &'static InProcess,
        ticket: Ticket,
        dropped: Arc<AtomicBool>,
        saw_locked: Arc<AtomicBool>,
    }

    impl Drop for GiveUpOnDrop {
        fn drop(&mut self) {
            let locked = self.engine.tickets.file_locked();
            self.saw_locked.store(locked, Ordering::SeqCst);
            self.engine.give_up(self.ticket, ReleaseReason::ClientGone);
            self.dropped.store(true, Ordering::SeqCst);
        }
    }

    let engine = first_fit_in_flight_engine(10);
    let raw = pool(2);
    let w0 = Arc::clone(&raw[0]);
    let w1 = without_runtime_state(Arc::clone(&raw[1]));
    let (w0_id, w1_id) = (worker_id(w0.as_ref()), worker_id(w1.as_ref()));
    let w0_url = w0.url().to_owned();
    let all: &'static PublishedList = Box::leak(Box::new(PublishedList::new(Arc::from([w0, w1]))));
    let ask = |tokens: Option<&'static [u32]>| {
        engine.place(&PlaceRequest {
            prompt: Prompt {
                tokens,
                ..Prompt::NONE
            },
            priority: -100,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(all.lent()))
        })
    };
    drop(ask(None).expect("the first ask staffs the room"));

    let doc = engine.in_force();
    let admitted = doc.spec.engine().admitted().expect("admitted");
    let room = Rooms::room(&*doc, "batch", MODEL, FIRST).expect("batch room");
    let (_deferred, faults) = admitted.swept(&engine.clock, Instant::now());
    assert_eq!(faults, 0);
    for (seed, id) in [(1, w0_id), (2, w1_id)] {
        let part = Part {
            tokens: 10,
            uncached: 0,
            output: 0,
        };
        let on = Target {
            id,
            ..Target::default()
        };
        assert!(admitted.record(Key::Seed(seed), &room, part, FIRST, &on).0);
    }
    let Err(Unplaced::Held(t_5)) = ask(Some(&[1; 5])) else {
        panic!("the first waiter files while both workers are full");
    };
    let Err(Unplaced::Held(t_other)) = ask(Some(&[1; 5])) else {
        panic!("the second waiter files while both workers are full");
    };
    let _ = admitted.unbook_quiet(Key::Seed(1), FIRST);

    let dropped = Arc::new(AtomicBool::new(false));
    let saw_locked = Arc::new(AtomicBool::new(false));
    let (dropped_at, locked_at) = (Arc::clone(&dropped), Arc::clone(&saw_locked));
    let woken = Arc::clone(&room);
    let (done_tx, done_rx) = mpsc::channel();
    let waker = thread::spawn(move || {
        let armed = AtomicBool::new(true);
        let _hook = on_worker_load(move |worker| {
            if worker.url() == w0_url && armed.swap(false, Ordering::SeqCst) {
                std::panic::panic_any(GiveUpOnDrop {
                    engine,
                    ticket: t_other,
                    dropped: Arc::clone(&dropped_at),
                    saw_locked: Arc::clone(&locked_at),
                });
            }
        });
        let wake = if keyed {
            TicketWake::Keyed(reopened_for_test(w0_id, 0))
        } else {
            TicketWake::Full
        };
        let now = Instant::now();
        engine
            .tickets
            .wake_one((&woken, MODEL), wake, &*engine.in_force(), now);
        let _ = done_tx.send(());
    });

    assert!(
        done_rx.recv_timeout(Duration::from_secs(10)).is_ok(),
        "the wake deadlocked on Tickets::file while it dropped the load() panic payload"
    );
    waker.join().expect("the wake returned");
    assert!(
        dropped.load(Ordering::SeqCst),
        "the wake read w0's load, and the payload's destructor gave its ticket up"
    );
    assert!(
        !saw_locked.load(Ordering::SeqCst),
        "the payload's destructor runs with Tickets::file released"
    );
    let waiting: u32 = engine.tickets.waiting().iter().map(|held| held.1).sum();
    assert_eq!(waiting, 1, "the destructor's give_up took its ticket off");
    let mut turn_5 = pin!(engine.turn(t_5));
    let mut noop = Context::from_waker(Waker::noop());
    assert!(
        turn_5.as_mut().poll(&mut noop).is_pending(),
        "a worker whose load() panicked reads as full"
    );

    engine.sweep(Instant::now());
    assert_eq!(
        turn_5.as_mut().poll(&mut noop),
        Poll::Ready(Turn::Now),
        "a clean sweep reads w0 again and wakes the waiter"
    );
    engine.give_up(t_5, ReleaseReason::ClientGone);
    let _ = admitted.unbook_quiet(Key::Seed(2), FIRST);
}

#[tokio::test]
async fn keyed_sizing_wake_drops_a_load_panic_payload_with_the_file_released() {
    load_panic_payload_gives_a_ticket_up(true);
}

#[tokio::test]
async fn full_sizing_wake_drops_a_load_panic_payload_with_the_file_released() {
    load_panic_payload_gives_a_ticket_up(false);
}

#[tokio::test]
async fn observable_only_keyed_sizing_miss_is_sized_off_request_not_by_the_next_placement() {
    use crate::engine::{
        decision::Target,
        framework::admission::booked::{tests::reopened_for_test, Key},
        in_process::tickets::Wake as TicketWake,
    };

    let engine = first_fit_in_flight_engine(1000);
    let workers = pool(3);
    let ids: Vec<_> = workers.iter().map(|w| worker_id(w.as_ref())).collect();
    let all: &'static PublishedList = Box::leak(Box::new(PublishedList::new(workers)));
    let ask = |tokens: Option<&'static [u32]>, priority: i32| {
        engine.place(&PlaceRequest {
            prompt: Prompt {
                tokens,
                ..Prompt::NONE
            },
            priority,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(all.lent()))
        })
    };
    drop(ask(None, -100).expect("the first ask staffs the room"));

    let doc = engine.in_force();
    let admitted = doc.spec.engine().admitted().expect("admitted");
    let room = Rooms::room(&*doc, "batch", MODEL, FIRST).expect("batch room");
    let (_deferred, faults) = admitted.swept(&engine.clock, Instant::now());
    assert_eq!(faults, 0);

    // Every worker keeps 550 tokens, so none has room for 600; 450 more fill each one while
    // the two waiters file.
    let book = |seed: u64, id, tokens: u32| {
        let part = Part {
            tokens,
            uncached: 0,
            output: 0,
        };
        let on = Target {
            id,
            ..Target::default()
        };
        assert!(admitted.record(Key::Seed(seed), &room, part, FIRST, &on).0);
    };
    for (at, &id) in (0_u64..).zip(&ids) {
        book(10 + at, id, 550);
        book(20 + at, id, 450);
    }
    let Err(Unplaced::Held(t_600)) = ask(Some(&[1; 600]), -100) else {
        panic!("the 600-token waiter files while every worker is full");
    };
    let Err(Unplaced::Held(t_300)) = ask(Some(&[1; 300]), -100) else {
        panic!("the 300-token waiter files while every worker is full");
    };
    let mut turn_600 = pin!(engine.turn(t_600));
    let mut turn_300 = pin!(engine.turn(t_300));
    let mut noop = Context::from_waker(Waker::noop());
    assert!(turn_600.as_mut().poll(&mut noop).is_pending());
    assert!(turn_300.as_mut().poll(&mut noop).is_pending());
    for at in 0..3 {
        let _ = admitted.unbook_quiet(Key::Seed(20 + at), FIRST);
    }

    let order_wake = engine.ticket_wake();
    let mut order_notified = pin!(order_wake.notified());
    assert!(order_notified.as_mut().poll(&mut noop).is_pending());
    engine.tickets.wake_one(
        (&room, MODEL),
        TicketWake::Keyed(reopened_for_test(ids[0], 0)),
        &*doc,
        Instant::now(),
    );
    assert_eq!(
        turn_300.as_mut().poll(&mut noop),
        Poll::Ready(Turn::Now),
        "the keyed wake sizes the 300-token waiter on w0"
    );
    assert!(turn_600.as_mut().poll(&mut noop).is_pending());

    let locked_reads = Arc::new(AtomicUsize::new(0));
    let reads = Arc::clone(&locked_reads);
    let _load_hook = on_worker_load(move |_| {
        if engine.tickets.file_locked() {
            reads.fetch_add(1, Ordering::SeqCst);
        }
    });
    let order_wakes = Arc::new(AtomicUsize::new(0));
    let wakes = Arc::clone(&order_wakes);
    at_the_wake_one(move || {
        wakes.fetch_add(1, Ordering::SeqCst);
    });
    let next =
        ask(Some(&[1; 50]), 0).expect("a request above the queue places while a worker has room");
    assert_eq!(
        locked_reads.load(Ordering::SeqCst),
        0,
        "the next placement sizes no member under Tickets::file"
    );
    assert_eq!(
        order_wakes.load(Ordering::SeqCst),
        0,
        "the next placement runs no wake of the order"
    );
    assert!(
        !room.needs_unobservable_recheck(),
        "a keyed miss beside observable members alone leaves no recheck to an arrival"
    );
    assert_eq!(
        order_notified.as_mut().poll(&mut noop),
        Poll::Ready(()),
        "the keyed miss schedules the order's off-request wake"
    );
    assert!(turn_600.as_mut().poll(&mut noop).is_pending());

    // w1 gains room for the head with no wake of its own: the deferred order wake alone sizes it.
    let _ = admitted.unbook_quiet(Key::Seed(11), FIRST);
    engine.wake_tickets(Instant::now());
    assert_eq!(
        turn_600.as_mut().poll(&mut noop),
        Poll::Ready(Turn::Now),
        "the off-request order wake sizes the head on the other members"
    );

    drop(next);
    engine.give_up(t_300, ReleaseReason::ClientGone);
    engine.give_up(t_600, ReleaseReason::ClientGone);
    for seed in [10, 12] {
        let _ = admitted.unbook_quiet(Key::Seed(seed), FIRST);
    }
}
