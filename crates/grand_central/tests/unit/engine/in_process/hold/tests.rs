//! Under `enforce`, a held priority can pass while a worker has room. The selected worker
//! carries the booking until the send counts or the request is released. With workers but
//! no room, a ticket can hold the request until room opens.

use std::{sync::Arc, time::Instant};

use serde_json::{json, Value};
use smg_worker::{
    identity::{
        basic::{Worker, WorkerLoadGuard},
        builder::BasicWorkerBuilder,
    },
    test_support::{no_health_check, ready_worker},
    worker::{WorkerSpec, WorkerStatus, WorkerType},
};

use crate::{
    document::spec::{Admission, AppliedSpec, DecodePick, FilterSpec, Override, PolicySpec},
    engine::{
        decision::{Decision, ShedReason, Targets, ADMISSION, ADMISSION_CLOSED},
        decision_engine::{DecisionRefused, HeldDecision, HeldDecode},
        framework::{
            admission::{
                booked::{
                    tests::{booked, on_workers, room},
                    Key,
                },
                edges::tests::logged,
                AdmissionResult, FIRST,
            },
            Picker, TieBand,
        },
        in_process::{
            lists::PublishedList,
            single::tests::{decided, request as stated, Asks},
            task::tests::{url, MODEL},
            tickets::UNANSWERED,
            Asker, InProcess, WorkerLists,
        },
        view::{Candidate, Phase, RequestFacts},
        DecisionEngine, PairAdmission, PairLists, PartnerClasses, PlaceRequest, Prompt, Ticket,
        Turn, Unplaced,
    },
    stages::{pickers::push_drawn, registry::StageRegistry, Lifecycle},
    store::GatewayId,
    tracking::lease::{
        Dispatch, EventSet, Lease, LeaseId, Outcome, ReleaseReason, Said, Side, TransportClass,
    },
};

mod bands;
mod decision_guard_owed_wakes;
mod decode_call;
mod dispatched;
mod each_worker;
mod earlier_leases;
mod epd_staffing;
mod in_flight;
mod in_flight_pair;
mod limits;
mod order;
mod owed_wakes;
mod pushed;
mod put_out;
mod put_out_frees;
mod refusal_block;
mod signals;
mod sized;
mod smallest_first;

/// The first binding enforces `batch` for all negative priorities.
fn holding(
    mut document: PolicySpec,
    number: u64,
    load_limits: Value,
    queue_size: u16,
) -> PolicySpec {
    let written = json!({
        "load_limits": load_limits,
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": queue_size, "timeout_ms": 1000 }],
        },
    });
    let admission: Admission = serde_json::from_value(written).expect("a well-formed admission");
    document.generation = number;
    document.admissions.insert("batch".to_owned(), admission);
    document.bindings[0].admission = Some("batch".to_owned());
    document
}

fn queued(mut document: PolicySpec, queues: Value) -> PolicySpec {
    let batch = document.admissions.get_mut("batch").expect("the admission");
    let scheduler = batch.scheduler.as_mut().expect("a scheduler");
    scheduler.size = scheduler.queues[0].size;
    scheduler.queues = serde_json::from_value(queues).expect("the queues");
    document
}

fn stock(name: &str) -> PolicySpec {
    PolicySpec::preset(name).expect("a built-in preset")
}

fn validated(document: &PolicySpec) -> AppliedSpec {
    let catalog = StageRegistry::builtin().holding_requests();
    let applied = AppliedSpec::validate_in(document, &catalog, &[]);
    applied.expect("the document validates")
}

fn hosted(document: &PolicySpec) -> &'static InProcess {
    Box::leak(Box::new(InProcess::new(validated(document))))
}

fn logging(mut document: PolicySpec, number: u64, load_limits: Value, share: f64) -> PolicySpec {
    let written = json!({
        "share": share,
        "load_limits": load_limits,
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }],
        },
    });
    let admission: Admission = serde_json::from_value(written).expect("a well-formed admission");
    document.generation = number;
    document.admissions.insert("batch".to_owned(), admission);
    document.bindings[0].admission = Some("batch".to_owned());
    document
}

fn log_hosted(document: &PolicySpec) -> &'static InProcess {
    let catalog = StageRegistry::builtin().holding_requests();
    let applied = AppliedSpec::validate_in(document, &catalog, &[]);
    let applied = applied.expect("the document validates");
    Box::leak(Box::new(InProcess::new(applied)))
}

fn pool(workers: usize) -> Arc<[Arc<dyn Worker>]> {
    let urls = (0..workers).map(url);
    urls.map(|url| ready_worker(&url, MODEL)).collect()
}

fn counted(engine: &InProcess, result: AdmissionResult) -> u64 {
    let mut count = 0;
    engine.admission_counts(|row| {
        if row.admission == "batch" && row.band == Some(-100) && row.result == result {
            count = row.count;
        }
    });
    count
}

fn held(engine: &InProcess) -> (Vec<f64>, usize) {
    let mut used = Vec::new();
    engine.admission_load_limits(|load_limit| used.push(load_limit.used));
    let document = engine.in_force();
    let admitted = document.spec.engine().admitted();
    (used, booked(admitted.expect("an admission is on")))
}

fn stood(engine: &InProcess) -> (Vec<Vec<f64>>, u32) {
    let document = engine.in_force();
    let admitted = document.spec.engine().admitted();
    on_workers(admitted.expect("an admission is on"))
}

fn request(
    priority: i32,
    attempt: u8,
    ticket: Option<Ticket>,
    lists: WorkerLists<'_>,
) -> PlaceRequest<'_> {
    PlaceRequest {
        priority,
        attempt,
        ticket,
        ..PlaceRequest::of(MODEL, lists)
    }
}

#[test]
fn a_request_that_passes_books_its_part_until_its_send_or_its_release() {
    let load_limits =
        json!({ "single": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }] });
    let engine = hosted(&holding(stock("round_robin"), 1, load_limits, 8));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |priority: i32, attempt: u8| {
        let request = request(priority, attempt, None, WorkerLists::Single(members.lent()));
        engine.place(&request).expect("a placement")
    };
    let mut first = place(-100, 0);
    let second = place(-100, 0);
    assert_eq!(counted(engine, AdmissionResult::Passed), 2);
    assert_eq!(
        held(engine),
        (vec![2.0], 2),
        "each part is in the load limit ahead of its send"
    );
    assert_eq!(
        stood(engine),
        (vec![vec![1.0, 1.0]], 0),
        "each on the worker its call picked, and no turn is out behind a placing call"
    );
    first.sent(Side::Single);
    assert_eq!(held(engine), (vec![2.0], 1), "a send is read once");
    assert_eq!(stood(engine).0, [[1.0, 1.0]], "the send moves no load");
    drop(second);
    assert_eq!(held(engine), (vec![1.0], 0), "given up ahead of its send");
    assert_eq!(stood(engine).0, [[0.0, 1.0]], "its worker holds it no more");
    let unheld = [place(0, 0), place(100, 0), place(-100, 1)];
    assert_eq!(held(engine), (vec![1.0], 0), "no part of theirs is booked");
    assert_eq!(counted(engine, AdmissionResult::Passed), 2);
    drop((first, unheld));
    assert_eq!(held(engine), (vec![1.0], 0));
}

#[test]
fn an_unbooked_requests_words_count_its_send_and_end_no_booking() {
    let load_limits =
        json!({ "single": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }] });
    let engine = hosted(&holding(stock("round_robin"), 1, load_limits, 8));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |priority: i32| {
        let request = request(priority, 0, None, WorkerLists::Single(members.lent()));
        engine.place(&request).expect("a placement")
    };
    let booked = place(-100);
    let mut unheld = place(0);
    assert_eq!(held(engine), (vec![1.0], 1), "no part of the second's");
    unheld.sent(Side::Single);
    assert_eq!(held(engine), (vec![2.0], 1), "its send, and the part");
    drop(unheld);
    assert_eq!(held(engine), (vec![2.0], 1), "its end moves no booking");
    drop(booked);
    assert_eq!(held(engine), (vec![1.0], 0), "the send stays counted");
}

#[test]
fn an_admission_at_a_share_under_one_books_a_pass_to_its_send() {
    let load_limits =
        json!({ "single": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }] });
    let engine = log_hosted(&logging(stock("round_robin"), 1, load_limits, 0.5));
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let place = || {
        let request = request(-100, 0, None, WorkerLists::Single(members.lent()));
        engine.place(&request)
    };
    let [mut first, second, third, last] = [
        place().expect("1"),
        place().expect("2"),
        place().expect("3"),
        place().expect("4"),
    ];
    assert!(matches!(place(), Err(Unplaced::Held(_))));
    assert!(matches!(place(), Err(Unplaced::Held(_))));
    assert_eq!(
        counted(engine, AdmissionResult::Passed),
        4,
        "one a worker: its half of each"
    );
    assert_eq!(counted(engine, AdmissionResult::Held), 2);
    assert_eq!(
        held(engine),
        (vec![4.0], 4),
        "each pass is on its worker ahead of its send, and no other request"
    );
    assert_eq!(stood(engine), (vec![vec![1.0; 4]], 0));
    first.sent(Side::Single);
    assert_eq!(held(engine), (vec![4.0], 3), "a send is read once");
    drop(second);
    assert_eq!(held(engine), (vec![3.0], 2), "given up ahead of its send");
    drop((first, third, last));
    assert_eq!(held(engine), (vec![1.0], 0), "the one send");
}

/// A missing key's `entry` would reserve space even when unbooking from a never-used map.
#[test]
fn an_end_that_finds_no_booking_allocates_nothing() {
    let load_limits =
        json!({ "single": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }] });
    let engine = hosted(&holding(stock("round_robin"), 1, load_limits, 8));
    let document = engine.in_force();
    let admitted = document.spec.engine().admitted();
    let admitted = admitted.expect("an admission is on");
    assert_eq!(room(admitted), 0, "no booking was kept yet");
    admitted.unbook(Key::Lease(7), FIRST);
    admitted.unbook(Key::Seed(7), FIRST);
    assert_eq!(room(admitted), 0, "an end that finds no record");
    assert_eq!(booked(admitted), 0);
}

#[test]
fn a_request_its_rule_keeps_from_the_profile_books_until_its_send_or_its_release() {
    let load_limits =
        json!({ "single": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }] });
    let mut document = holding(stock("round_robin"), 1, load_limits, 8);
    document.view.headers = vec!["x-talk".to_owned()];
    document.view.routing_key =
        Some(serde_json::from_str(r#"{"sources":[{"header":"x-talk"}]}"#).expect("a routing key"));
    let rule = serde_json::from_str(r#"{"rule_placed":"untold"}"#);
    document.set_rule(0, Some(rule.expect("a sessions rule")));
    let engine = hosted(&document);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let talks = [("x-talk", "talk-1")];
    let place = || {
        let request = PlaceRequest {
            headers: &talks,
            ..request(-100, 0, None, WorkerLists::Single(members.lent()))
        };
        engine.place(&request).expect("a placement")
    };
    let own_count_holds = || {
        let document = engine.in_force();
        let admitted = document.spec.engine().admitted();
        admitted.expect("an admission is on").untold_holds()
    };
    let mut first = place();
    first.sent(Side::Single);
    assert_eq!(held(engine), (vec![1.0], 0));
    assert!(!own_count_holds(), "a send its stages hear of");
    let mut kept = place();
    let other = place();
    for placement in [&kept, &other] {
        assert!(Arc::ptr_eq(&placement.worker, &first.worker), "the pin");
    }
    assert_eq!(
        held(engine),
        (vec![3.0], 2),
        "each part is in the load limit ahead of its send"
    );
    assert_eq!(
        stood(engine).0,
        [[0.0, 3.0]],
        "the pin's worker holds the three, and the other worker none"
    );
    kept.sent(Side::Single);
    assert!(own_count_holds(), "the admissions' own count took the send");
    assert_eq!(held(engine), (vec![3.0], 1), "a send is read once");
    drop(other);
    assert_eq!(held(engine), (vec![2.0], 0), "given up ahead of its send");
    drop((first, kept));
    assert_eq!(held(engine), (vec![2.0], 0));
}

#[tokio::test]
async fn a_request_with_no_room_waits_on_a_ticket_until_room_opens() {
    let load_limits =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
    let engine = hosted(&holding(stock("round_robin"), 1, load_limits, 1));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |ticket: Option<Ticket>| {
        let request = request(-100, 0, ticket, WorkerLists::Single(members.lent()));
        engine.place(&request)
    };
    let fitted: Vec<_> = (0..2).map(|_| place(None).expect("room")).collect();
    assert_eq!(held(engine), (vec![2.0], 2));
    assert_eq!(stood(engine).0, [[1.0, 1.0]], "each worker at its limit");
    let waits = place(None).map(|_| ());
    let Err(Unplaced::Held(ticket)) = waits else {
        panic!("no worker has room: {waits:?}");
    };
    assert_eq!(counted(engine, AdmissionResult::Held), 1);
    let full = place(None).map(|_| ());
    assert!(
        matches!(
            full,
            Err(Unplaced::Shed {
                reason: ShedReason::FlowLimit,
                emptied_by: ADMISSION,
                retry_after_secs: 1..=2,
                ..
            })
        ),
        "the admission holds one ticket: {full:?}"
    );
    assert_eq!(counted(engine, AdmissionResult::Full), 1);
    assert_eq!(held(engine), (vec![2.0], 2), "neither booked a part");

    drop(fitted);
    assert_eq!(held(engine), (vec![0.0], 0));
    engine.sweep(Instant::now());
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    assert_eq!(
        (held(engine), stood(engine).1),
        ((vec![0.0], 0), 1),
        "the turn is out, and no worker holds its part yet"
    );
    let placed = place(Some(ticket)).expect("its turn came");
    assert_eq!(
        counted(engine, AdmissionResult::Passed),
        2,
        "a turn is the ticket's: it is not counted again"
    );
    assert_eq!(
        (held(engine), stood(engine).1),
        ((vec![1.0], 1), 0),
        "the pick ends the turn and puts the part on its worker"
    );
    drop(placed);
    assert_eq!(held(engine), (vec![0.0], 0));
}

#[tokio::test]
async fn a_pass_under_a_ticket_not_on_file_is_counted_as_a_new_arrivals() {
    let load_limits =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
    let engine = hosted(&holding(stock("round_robin"), 1, load_limits, 1));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |ticket: Option<Ticket>| {
        let request = request(-100, 0, ticket, WorkerLists::Single(members.lent()));
        engine.place(&request)
    };
    let never = Ticket {
        id: 77,
        max_wait_micros: 1,
    };
    let first = place(Some(never)).expect("room, and a new arrival");
    assert_eq!(counted(engine, AdmissionResult::Passed), 1);
    let second = place(None).expect("room");
    let waits = place(None).map(|_| ());
    let Err(Unplaced::Held(ticket)) = waits else {
        panic!("no worker has room: {waits:?}");
    };
    assert_eq!(counted(engine, AdmissionResult::Passed), 2);

    drop((first, second));
    engine.sweep(Instant::now());
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    let turned = place(Some(ticket)).expect("its turn came");
    let passed = counted(engine, AdmissionResult::Passed);
    assert_eq!(passed, 2, "a turn is the ticket's");
    let again = place(Some(ticket)).expect("room, and a new arrival");
    assert_eq!(counted(engine, AdmissionResult::Passed), 3);
    drop((turned, again));
}

#[test]
fn no_answer_is_counted_to_a_request_on_a_ticket_its_host_minted_itself() {
    let load_limits =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
    let document = holding(stock("round_robin"), 1, load_limits, 1);
    let engine = hosted(&document);
    let members = PublishedList::new(pool(2));
    let minted = LeaseId::OWN | UNANSWERED | 1;
    let ticket = Ticket {
        id: minted,
        max_wait_micros: 1_000_000,
    };
    let place = |ticket: Option<Ticket>| {
        let request = request(-100, 0, ticket, WorkerLists::Single(members.lent()));
        engine.place(&request)
    };
    let counts = |engine: &InProcess| {
        use AdmissionResult::{Closed, Full, Held, Passed};
        [Passed, Held, Full, Closed].map(|result| counted(engine, result))
    };
    let first = place(Some(ticket)).expect("room");
    assert_eq!(held(engine), (vec![1.0], 1), "judged, and booked");
    let second = place(None).expect("room");
    assert_eq!(counts(engine), [1, 0, 0, 0], "the one with no ticket");
    let waits = place(Some(ticket)).map(|_| ());
    assert!(matches!(waits, Err(Unplaced::Held(_))), "{waits:?}");
    let full = place(Some(ticket)).map(|_| ());
    assert!(matches!(full, Err(Unplaced::Shed { .. })), "{full:?}");
    engine.close_admission();
    let closed = place(Some(ticket)).map(|_| ());
    assert!(matches!(closed, Err(Unplaced::Shed { .. })), "{closed:?}");
    assert_eq!(counts(engine), [1, 0, 0, 0], "no answer to it is counted");
    drop((first, second));

    let served = hosted(&document);
    let asker = Asker {
        ticket: Some(minted),
        wait_left: None,
        minted_under: 3 << LeaseId::MINTED_UNDER,
        holds: true,
        gateway: GatewayId(7),
        body_tokens: 0,
    };
    let mut asks = Asks::of(stated(), Some(&members));
    asks.request.facts.priority = -100;
    let in_force = served.in_force();
    let front = served.under(&in_force);
    let decided = front.decide_without_lease_beside(&asks, Some(&asker), Instant::now(), None);
    let decision = decided.expect("a decision").0;
    assert!(decision.pick().is_some(), "room: {decision:?}");
    assert_eq!(counts(served), [1, 0, 0, 0], "a new arrival's pass");
}

#[tokio::test]
async fn the_close_ends_a_ticket_and_declines_what_would_wait() {
    let load_limits =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
    let engine = hosted(&holding(stock("round_robin"), 1, load_limits, 8));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let place = || {
        let request = request(-100, 0, None, WorkerLists::Single(members.lent()));
        engine.place(&request)
    };
    let fitted: Vec<_> = (0..2).map(|_| place().expect("room")).collect();
    let waits = place().map(|_| ());
    let Err(Unplaced::Held(ticket)) = waits else {
        panic!("no worker has room: {waits:?}");
    };
    engine.close_admission();
    let ended = engine.turn(ticket).await;
    assert!(
        matches!(
            ended,
            Turn::Closed {
                retry_after_secs: 1..=2
            }
        ),
        "{ended:?}"
    );
    let declined = place().map(|_| ());
    assert!(
        matches!(
            declined,
            Err(Unplaced::Shed {
                reason: ShedReason::PolicyDeclined,
                emptied_by: ADMISSION_CLOSED,
                retry_after_secs: 1..=2,
                ..
            })
        ),
        "behind the close: {declined:?}"
    );
    assert_eq!(counted(engine, AdmissionResult::Closed), 1);
    drop(fitted);
    engine.sweep(Instant::now());
    let fits = place().expect("a request that fits passes behind the close");
    assert_eq!(held(engine), (vec![1.0], 1));
    drop(fits);
}

#[test]
fn a_controllers_ask_states_its_ticket_its_term_and_whether_its_gateway_holds() {
    let load_limits =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
    let engine = hosted(&holding(stock("round_robin"), 1, load_limits, 8));
    let members = PublishedList::new(pool(2));
    let term = 3 << LeaseId::MINTED_UNDER;
    let ask = |seed: u64, ticket: Option<u64>, holds: bool| {
        let asker = Asker {
            ticket,
            wait_left: None,
            minted_under: term,
            holds,
            gateway: GatewayId(7),
            body_tokens: 0,
        };
        let mut asks = Asks::of(stated(), Some(&members));
        asks.request.facts.priority = -100;
        asks.request.facts.seed = seed;
        let document = engine.in_force();
        let front = engine.under(&document);
        let decided = front.decide_without_lease_beside(&asks, Some(&asker), Instant::now(), None);
        decided.expect("a decision").0
    };
    let fitted: Vec<_> = (0..2)
        .map(|_| {
            let request = request(-100, 0, None, WorkerLists::Single(members.lent()));
            engine.place(&request).expect("room")
        })
        .collect();

    let waits = ask(1, None, true);
    let Decision::Queue(queue) = &waits else {
        panic!("no worker has room: {waits:?}");
    };
    let ticket = queue.ticket;
    assert_eq!(
        ticket >> LeaseId::MINTED_UNDER,
        term >> LeaseId::MINTED_UNDER,
        "the term over the file's count"
    );
    let again = ask(1, Some(ticket), true);
    let Decision::Queue(queue) = &again else {
        panic!("the ticket still waits: {again:?}");
    };
    assert_eq!(queue.ticket, ticket, "the same ticket");
    assert!(queue.max_wait_micros <= 1_000_000);
    assert_eq!(counted(engine, AdmissionResult::Held), 1);

    let unheld = ask(2, None, false);
    let Decision::Shed(shed) = &unheld else {
        panic!("its gateway holds no request: {unheld:?}");
    };
    assert_eq!(
        (shed.reason, shed.emptied_by),
        (ShedReason::FlowLimit, ADMISSION)
    );
    assert!((1..=2).contains(&shed.retry_after_secs));
    assert_eq!(counted(engine, AdmissionResult::Full), 1);
    assert_eq!(counted(engine, AdmissionResult::Held), 1);

    drop(fitted);
    engine.sweep(Instant::now());
    assert_eq!(
        (held(engine).0, stood(engine).1),
        (vec![0.0], 1),
        "the ticket's turn is out, and holds no part"
    );
    let turned = ask(1, Some(ticket), true);
    assert!(turned.pick().is_some(), "its turn came: {turned:?}");
    assert_eq!(
        counted(engine, AdmissionResult::Passed),
        2,
        "the two placed: a turn is not counted again"
    );
}

#[test]
fn a_new_leader_counts_the_hold_of_an_older_leaders_ticket() {
    let load_limits =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
    let engine = hosted(&holding(stock("round_robin"), 1, load_limits, 8));
    let members = PublishedList::new(pool(2));
    let term = 3 << LeaseId::MINTED_UNDER;
    let older = (2 << LeaseId::MINTED_UNDER) | 5;
    let ask = || {
        let asker = Asker {
            ticket: Some(older),
            wait_left: None,
            minted_under: term,
            holds: true,
            gateway: GatewayId(7),
            body_tokens: 0,
        };
        let mut asks = Asks::of(stated(), Some(&members));
        asks.request.facts.priority = -100;
        asks.request.facts.seed = 1;
        let document = engine.in_force();
        let front = engine.under(&document);
        let decided = front.decide_without_lease_beside(&asks, Some(&asker), Instant::now(), None);
        decided.expect("a decision").0
    };
    let fitted: Vec<_> = (0..2)
        .map(|_| {
            let request = request(-100, 0, None, WorkerLists::Single(members.lent()));
            engine.place(&request).expect("room")
        })
        .collect();

    let waits = ask();
    let Decision::Queue(queue) = &waits else {
        panic!("no worker has room: {waits:?}");
    };
    assert_eq!(queue.ticket, older, "the number an older leader minted");
    let filed = counted(engine, AdmissionResult::Held);
    assert_eq!(filed, 1, "filed here, so counted here");
    let again = ask();
    let Decision::Queue(queue) = &again else {
        panic!("the ticket still waits: {again:?}");
    };
    assert_eq!(queue.ticket, older, "the same ticket");
    let once = counted(engine, AdmissionResult::Held);
    assert_eq!(once, 1, "a ticket that waits on is counted once");
    drop(fitted);
}

#[derive(Debug)]
struct Open;

impl PairAdmission for Open {
    fn has_capacity(&self, _: usize) -> bool {
        true
    }

    fn has_room(&self, _: usize) -> bool {
        true
    }
}

fn side(name: &str, worker_type: WorkerType, count: usize) -> Arc<[Arc<dyn Worker>]> {
    let ready = |at: usize| -> Arc<dyn Worker> {
        let spec = WorkerSpec {
            worker_type,
            ..WorkerSpec::new(format!("grpc://{name}-{at}:9000"))
        };
        let worker = <BasicWorkerBuilder>::from_spec(spec)
            .health_config(no_health_check())
            .build();
        worker.set_status(WorkerStatus::Ready);
        Arc::new(worker)
    };
    (0..count).map(ready).collect()
}

struct Sides {
    published: [PublishedList; 2],
    classes: PartnerClasses,
}

impl Sides {
    fn two() -> Self {
        let prefills = side("prefill", WorkerType::Prefill, 2);
        let decodes = side("decode", WorkerType::Decode, 2);
        Self {
            published: [prefills, decodes].map(PublishedList::new),
            classes: PartnerClasses::number(2, [&[0_u32, 1][..], &[0, 1][..]]),
        }
    }

    /// The unready prefill is neither counted nor picked here. This avoids a holder profile's
    /// draw among prefills holding equally little of the prompt.
    fn one_prefill() -> Self {
        let sides = Self::two();
        sides.published[0].workers()[1].set_status(WorkerStatus::NotReady);
        sides
    }

    fn lists(&self) -> PairLists<'_> {
        PairLists {
            prefill: self.published[0].lent(),
            decode: self.published[1].lent(),
            classes: &self.classes,
            admission: &Open,
            prefill_places: None,
            decode_places: None,
            prefill_stalled: &[],
            prefill_held: &[],
            decode_stalled: &[],
            decode_held: &[],
        }
    }

    fn request(&self, later: bool) -> PlaceRequest<'_> {
        PlaceRequest {
            decode_again: later,
            ..request(-100, 0, None, WorkerLists::Pair(self.lists()))
        }
    }
}

#[test]
fn a_pair_books_its_prefill_to_its_send_and_its_decode_to_its_issue() {
    let load_limits = json!({
        "prefill": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }],
    });
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let engine = hosted(&holding(presets, 1, load_limits, 8));
    let sides = Sides::two();
    let place = || engine.place(&sides.request(false));
    let mut first = place().expect("room on both pools");
    assert_eq!(
        held(engine),
        (vec![1.0, 1.0], 1),
        "the prefill books, and the decode is a send"
    );
    first.sent(Side::Prefill);
    assert_eq!(held(engine), (vec![1.0, 1.0], 0), "the prefill is a send");
    first.sent(Side::Decode);
    assert_eq!(held(engine), (vec![1.0, 1.0], 0), "the decode is read once");

    let second = place().expect("room on both pools");
    assert_eq!(held(engine), (vec![2.0, 2.0], 1));
    drop(second);
    assert_eq!(held(engine), (vec![1.0, 2.0], 0), "given up whole");

    let fitted: Vec<_> = (0..3).map(|_| place().expect("room")).collect();
    assert_eq!(held(engine), (vec![4.0, 5.0], 3));
    let (mut loads, turns) = stood(engine);
    loads[1].sort_by(f64::total_cmp);
    assert_eq!(
        (loads, turns),
        (vec![vec![2.0, 2.0], vec![2.0, 3.0]], 0),
        "each part on the workers its call picked"
    );
    let waits = place().map(|_| ());
    assert!(
        matches!(waits, Err(Unplaced::Held(_))),
        "no prefill has room: {waits:?}"
    );
    assert_eq!(counted(engine, AdmissionResult::Passed), 5);
    assert_eq!(counted(engine, AdmissionResult::Held), 1);
    assert_eq!(held(engine), (vec![4.0, 5.0], 3), "a held pair books none");
    drop((first, fitted));
}

#[test]
fn a_pair_at_a_share_under_one_books_to_its_send() {
    let load_limits = json!({
        "prefill": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [{ "limit": 8, "metrics": [{ "name": "sent.requests" }] }],
    });
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let engine = log_hosted(&logging(presets, 1, load_limits, 0.5));
    let sides = Sides::two();
    let place = || engine.place(&sides.request(false));
    let mut first = place().expect("a placement");
    assert_eq!(counted(engine, AdmissionResult::Passed), 1, "judged once");
    assert_eq!(
        held(engine),
        (vec![1.0, 1.0], 1),
        "the prefill books, and the decode is a send"
    );
    first.sent(Side::Prefill);
    assert_eq!(held(engine), (vec![1.0, 1.0], 0), "the prefill is a send");

    let fitted: Vec<_> = (0..3).map(|_| place().expect("a placement")).collect();
    assert_eq!(held(engine), (vec![4.0, 4.0], 3));
    assert_eq!(stood(engine).0, [[2.0, 2.0], [2.0, 2.0]]);
    assert!(matches!(place(), Err(Unplaced::Held(_))));
    assert_eq!(counted(engine, AdmissionResult::Passed), 4);
    assert_eq!(counted(engine, AdmissionResult::Held), 1);
    assert_eq!(held(engine), (vec![4.0, 4.0], 3), "held pair books none");
    drop((first, fitted));
}

#[test]
fn a_later_decode_books_until_its_send_its_decode_call_or_its_prefills_end() {
    let load_limits = json!({
        "prefill": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }],
    });
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let mut document = holding(presets, 1, load_limits, 8);
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    let engine = hosted(&document);
    let sides = Sides::two();
    let request = sides.request(true);

    let mut chosen = engine.place(&request).expect("room on both pools");
    assert!(chosen.decode_chosen(), "the decode is decided later");
    assert_eq!(held(engine), (vec![1.0, 1.0], 1), "both parts book");
    chosen.sent(Side::Prefill);
    assert_eq!(
        held(engine),
        (vec![1.0, 1.0], 1),
        "the chosen decode books on"
    );
    chosen.sent(Side::Decode);
    assert_eq!(held(engine), (vec![1.0, 1.0], 0), "sent with no call");

    let mut asked = engine.place(&request).expect("room on both pools");
    asked.sent(Side::Prefill);
    assert_eq!(held(engine), (vec![2.0, 2.0], 1));
    assert_eq!(asked.decode_again(&request), Ok(()));
    assert_eq!(
        held(engine),
        (vec![2.0, 2.0], 0),
        "the call's issue is the decode's send"
    );

    let mut ended = engine.place(&request).expect("room on both pools");
    ended.sent(Side::Prefill);
    assert_eq!(held(engine), (vec![3.0, 3.0], 1));
    drop(ended);
    assert_eq!(
        held(engine),
        (vec![3.0, 2.0], 0),
        "the prefill's end takes the chosen decode's part"
    );
    drop((chosen, asked));
}

#[test]
fn a_kept_decode_that_a_call_issues_books_on_to_its_send() {
    let load_limits = json!({
        "prefill": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }],
    });
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let mut document = holding(presets, 1, load_limits, 8);
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    document.view.headers = vec!["x-talk".to_owned()];
    document.view.routing_key =
        Some(serde_json::from_str(r#"{"sources":[{"header":"x-talk"}]}"#).expect("a routing key"));
    let rule = serde_json::from_str(r#"{"rule_placed":"untold"}"#);
    document.set_rule(0, Some(rule.expect("a sessions rule")));
    let engine = hosted(&document);
    let sides = Sides::two();
    let talks = [("x-talk", "talk-1")];
    let request = PlaceRequest {
        headers: &talks,
        ..sides.request(true)
    };
    let own_count_holds = || {
        let document = engine.in_force();
        let admitted = document.spec.engine().admitted();
        admitted.expect("an admission is on").untold_holds()
    };

    let mut first = engine.place(&request).expect("room on both pools");
    first.sent(Side::Prefill);
    assert_eq!(first.decode_again(&request), Ok(()));
    first.sent(Side::Decode);
    assert_eq!(held(engine), (vec![1.0, 1.0], 0));
    assert!(!own_count_holds(), "sends their stages hear of");

    let mut kept = engine.place(&request).expect("room on both pools");
    kept.sent(Side::Prefill);
    assert_eq!(held(engine), (vec![2.0, 2.0], 1), "the decode books on");
    assert_eq!(kept.decode_again(&request), Ok(()));
    assert_eq!(
        held(engine),
        (vec![2.0, 2.0], 1),
        "no count took the decode at its call"
    );
    let end = Outcome {
        side: Side::Prefill,
        served: kept.id(),
        status: 200,
        class: TransportClass::Ok,
        ttft_micros: 0,
        tokens_in: 0,
        tokens_out: 0,
        duration_micros: 0,
        tokens_cached: 0,
    };
    kept.ended(Side::Prefill, end);
    assert_eq!(
        held(engine),
        (vec![2.0, 2.0], 1),
        "the part stands past its prefill's end"
    );
    kept.sent(Side::Decode);
    assert_eq!(held(engine), (vec![2.0, 2.0], 0), "its send is read once");

    let mut given_up = engine.place(&request).expect("room on both pools");
    given_up.sent(Side::Prefill);
    assert_eq!(given_up.decode_again(&request), Ok(()));
    let end = Outcome {
        served: given_up.id(),
        ..end
    };
    given_up.ended(Side::Prefill, end);
    assert_eq!(
        held(engine),
        (vec![3.0, 3.0], 1),
        "the part stands past its prefill's end"
    );
    drop(given_up);
    assert_eq!(
        held(engine),
        (vec![3.0, 2.0], 0),
        "the side's release ends the part"
    );
    drop((first, kept));
}

#[test]
fn a_kept_decode_issued_with_its_prefill_books_on_past_its_prefills_end() {
    let load_limits = json!({
        "prefill": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }],
    });
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let mut document = holding(presets, 1, load_limits, 8);
    document.view.headers = vec!["x-talk".to_owned()];
    document.view.routing_key =
        Some(serde_json::from_str(r#"{"sources":[{"header":"x-talk"}]}"#).expect("a routing key"));
    let rule = serde_json::from_str(r#"{"rule_placed":"untold"}"#);
    document.set_rule(0, Some(rule.expect("a sessions rule")));
    let engine = hosted(&document);
    let sides = Sides::two();
    let talks = [("x-talk", "talk-1")];
    let request = PlaceRequest {
        headers: &talks,
        ..sides.request(false)
    };

    let mut first = engine.place(&request).expect("room on both pools");
    first.sent(Side::Prefill);
    first.sent(Side::Decode);
    assert_eq!(held(engine), (vec![1.0, 1.0], 0));

    let mut kept = engine.place(&request).expect("room on both pools");
    assert_eq!(held(engine), (vec![2.0, 2.0], 1), "both parts book");
    kept.sent(Side::Prefill);
    let end = Outcome {
        side: Side::Prefill,
        served: kept.id(),
        status: 200,
        class: TransportClass::Ok,
        ttft_micros: 0,
        tokens_in: 0,
        tokens_out: 0,
        duration_micros: 0,
        tokens_cached: 0,
    };
    kept.ended(Side::Prefill, end);
    assert_eq!(
        held(engine),
        (vec![2.0, 2.0], 1),
        "the decodes' part stands past its prefill's end"
    );
    kept.sent(Side::Decode);
    assert_eq!(held(engine), (vec![2.0, 2.0], 0), "its send is read once");

    let mut given_up = engine.place(&request).expect("room on both pools");
    given_up.sent(Side::Prefill);
    let end = Outcome {
        served: given_up.id(),
        ..end
    };
    given_up.ended(Side::Prefill, end);
    assert_eq!(held(engine), (vec![3.0, 3.0], 1));
    drop(given_up);
    assert_eq!(
        held(engine),
        (vec![3.0, 2.0], 0),
        "the side's release ends the part"
    );
    drop((first, kept));
}

#[test]
fn a_kept_side_books_on_to_its_send_under_count_only_at_a_share_under_one() {
    let load_limits = json!({
        "prefill": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }],
    });
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let mut document = logging(presets, 1, load_limits, 0.5);
    document.view.headers = vec!["x-talk".to_owned()];
    document.view.routing_key =
        Some(serde_json::from_str(r#"{"sources":[{"header":"x-talk"}]}"#).expect("a routing key"));
    let rule = serde_json::from_str(r#"{"rule_placed":"untold"}"#);
    document.set_rule(0, Some(rule.expect("a sessions rule")));
    let engine = log_hosted(&document);
    let sides = Sides::two();
    let talks = [("x-talk", "talk-1")];
    let request = PlaceRequest {
        headers: &talks,
        ..sides.request(false)
    };
    let own_count_holds = || {
        let document = engine.in_force();
        let admitted = document.spec.engine().admitted();
        admitted.expect("an admission is on").untold_holds()
    };

    let mut first = engine.place(&request).expect("a placement");
    first.sent(Side::Prefill);
    first.sent(Side::Decode);
    assert_eq!(held(engine), (vec![1.0, 1.0], 0));
    assert!(!own_count_holds(), "sends their stages hear of");

    let mut kept = engine.place(&request).expect("a placement");
    assert_eq!(counted(engine, AdmissionResult::Passed), 2);
    assert_eq!(held(engine), (vec![2.0, 2.0], 1), "both parts book");
    kept.sent(Side::Prefill);
    let end = Outcome {
        side: Side::Prefill,
        served: kept.id(),
        status: 200,
        class: TransportClass::Ok,
        ttft_micros: 0,
        tokens_in: 0,
        tokens_out: 0,
        duration_micros: 0,
        tokens_cached: 0,
    };
    kept.ended(Side::Prefill, end);
    assert_eq!(
        held(engine),
        (vec![2.0, 2.0], 1),
        "the decodes' part stands past its prefill's end"
    );
    kept.sent(Side::Decode);
    assert!(own_count_holds(), "the admissions' own count took the send");
    assert_eq!(held(engine), (vec![2.0, 2.0], 0), "its send is read once");
    assert_eq!(counted(engine, AdmissionResult::WouldHold), 0);
    drop((first, kept));
}

#[derive(Debug)]
struct InOrder;

impl Lifecycle for InOrder {}

impl Picker for InOrder {
    fn name(&self) -> &'static str {
        "in-order"
    }

    fn pick(
        &self,
        _: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        _: &[f32],
        _: TieBand,
        out: &mut Targets,
    ) {
        push_drawn(candidates, kept, out);
    }
}

fn in_order(document: PolicySpec) -> &'static InProcess {
    Box::leak(Box::new(InProcess::new(in_order_spec(document))))
}

fn in_order_spec(mut document: PolicySpec) -> AppliedSpec {
    let healthy = FilterSpec::Name("healthy".to_owned());
    for profile in document.profiles.values_mut() {
        profile.pick = "in-order".into();
        profile.filter.retain(|filter| *filter != healthy);
    }
    let mut catalog = StageRegistry::builtin().holding_requests();
    let added = catalog.picker("in-order", || Box::new(InOrder));
    added.expect("a free name");
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    applied.expect("the document validates")
}

#[test]
fn a_call_that_decides_again_is_asked_once_and_keeps_no_booking_of_a_pick_it_gave_up() {
    let load_limits =
        json!({ "single": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }] });
    let engine = in_order(holding(stock("random"), 1, load_limits, 8));
    let list = pool(14);
    for worker in &list[..8] {
        worker.set_status(WorkerStatus::NotReady);
    }
    let members = PublishedList::new(Arc::clone(&list));
    let request = request(-100, 0, None, WorkerLists::Single(members.lent()));
    let mut placement = engine.place(&request).expect("a placement");
    assert!(
        Arc::ptr_eq(&placement.worker, &list[8]),
        "the third decision's first target"
    );
    assert_eq!(counted(engine, AdmissionResult::Passed), 1);
    assert_eq!(held(engine).1, 0, "the pick given up ended its booking");
    placement.sent(Side::Single);
    assert_eq!(held(engine).1, 0);
    drop(placement);

    for worker in &list[8..12] {
        worker.set_status(WorkerStatus::NotReady);
    }
    assert_eq!(engine.place(&request).err(), Some(Unplaced::NoWorkers));
    assert_eq!(counted(engine, AdmissionResult::Passed), 2);
    assert_eq!(held(engine).1, 0, "three decisions given up book nothing");
}

#[derive(Debug)]
struct Panics;

impl Lifecycle for Panics {}

impl Picker for Panics {
    fn name(&self) -> &'static str {
        "panics"
    }

    fn pick(
        &self,
        _: &RequestFacts<'_>,
        _: &[Candidate],
        _: &[u32],
        _: &[f32],
        _: TieBand,
        _: &mut Targets,
    ) {
        panic!("this picker panics");
    }
}

fn panicking(mut document: PolicySpec) -> &'static InProcess {
    for profile in document.profiles.values_mut() {
        profile.pick = "panics".into();
    }
    let mut catalog = StageRegistry::builtin().holding_requests();
    let added = catalog.picker("panics", || Box::new(Panics));
    added.expect("a free name");
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    Box::leak(Box::new(InProcess::new(
        applied.expect("the document validates"),
    )))
}

#[test]
fn a_decision_that_panics_leaves_no_part_booked() {
    let faulted = Some(Unplaced::Refused(DecisionRefused::Faulted));
    let load_limits =
        json!({ "single": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }] });
    let engine = panicking(holding(stock("round_robin"), 1, load_limits, 8));
    let members = PublishedList::new(pool(2));
    for _ in 0..6 {
        let request = request(-100, 0, None, WorkerLists::Single(members.lent()));
        assert_eq!(engine.place(&request).err(), faulted);
    }
    assert_eq!(counted(engine, AdmissionResult::Passed), 6);
    assert_eq!((held(engine), stood(engine).1), ((vec![0.0], 0), 0));

    let load_limits = json!({
        "prefill": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }],
    });
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let engine = panicking(holding(presets, 2, load_limits, 8));
    let sides = Sides::two();
    for _ in 0..6 {
        assert_eq!(engine.place(&sides.request(false)).err(), faulted);
    }
    assert_eq!(counted(engine, AdmissionResult::Passed), 6);
    assert_eq!(held(engine), (vec![0.0, 0.0], 0));
}

#[test]
fn a_document_that_holds_requests_issues_no_decode_side_in_line() {
    let load_limits =
        json!({ "single": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }] });
    let holds = |number: u64| {
        validated(&holding(
            stock("round_robin"),
            number,
            load_limits.clone(),
            8,
        ))
    };
    let plain = |number: u64| {
        let mut document = stock("round_robin");
        document.generation = number;
        validated(&document)
    };
    let told = |engine: &InProcess| engine.document.load_full().tells_in_line();
    let words = |engine: &InProcess| engine.document.load_full().tells_own();
    let last = u64::MAX;

    let engine = InProcess::new(holds(0));
    assert_eq!(told(&engine), 1, "the number above its own");
    assert_eq!(words(&engine), 0, "its leases' words by its own number");
    engine.apply(holds(1)).expect("a number above the standing");
    assert_eq!(told(&engine), 2);
    assert_eq!(words(&engine), 1);
    engine.apply(plain(7)).expect("a number above the standing");
    assert_eq!(told(&engine), 7, "a document that holds nothing: its own");
    assert_eq!(words(&engine), 7);
    engine.apply(holds(last)).expect("the last number");
    assert_eq!(told(&engine), 6, "between two documents in a row");
    assert_eq!(words(&engine), last);

    let engine = InProcess::new(holds(last));
    assert_eq!(told(&engine), last - 1, "under the first document's");

    let engine = InProcess::new(holds(last - 1));
    assert_eq!(told(&engine), last);
    engine.apply(holds(last)).expect("the last number");
    assert_eq!(told(&engine), last - 2);
}

#[test]
fn a_document_that_may_put_a_request_out_tells_no_lease_in_line() {
    let load_limits =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
    let holds = |number: u64| holding(stock("round_robin"), number, load_limits.clone(), 4);
    let words = |engine: &InProcess| engine.document.load_full().tells_own();
    let engine = InProcess::new(validated(&holds(1)));
    assert_eq!(words(&engine), 1, "no queue states the right");
    let next = validated(&put_out::putting_out(holds(2)));
    engine.apply(next).expect("a number above the standing");
    assert_eq!(words(&engine), 3, "the number above its own");
    engine
        .apply(validated(&holds(5)))
        .expect("a number above the standing");
    assert_eq!(words(&engine), 5);
}

#[test]
fn a_lease_of_the_next_document_is_told_by_the_document_in_force() {
    let load_limits =
        json!({ "single": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }] });
    let engine = hosted(&holding(stock("round_robin"), 1, load_limits.clone(), 8));
    let kept = engine.document.load_full();
    let next = validated(&holding(stock("round_robin"), 2, load_limits, 8));
    engine.apply(next).expect("a number above the standing");

    let members = PublishedList::new(pool(2));
    let mut asks = Asks::of(stated(), Some(&members));
    asks.request.facts.priority = -100;
    let outcome = decided(engine, &asks);
    assert_eq!(held(engine), (vec![1.0], 1), "the request books its part");
    let lease = outcome.lease.expect("a lease").lease;
    assert_eq!(lease.generation, 2, "the next document issued it");
    let pick = outcome.decision.pick().expect("a pick");
    let target = *pick.targets.first().expect("a target");
    let lent = HeldDecision {
        decision: &outcome.decision,
        lease: &lease,
        index: 0,
        target: &target,
        decode: HeldDecode {
            session: lease.session,
            tokens: lease.tokens,
            chars: lease.chars,
            bytes: lease.bytes,
            chosen: false,
        },
    };
    let dispatch = Dispatch {
        target_index: 0,
        side: Side::Single,
        since_decision_micros: 0,
    };
    engine.told_older(&kept, &lent, Said::Dispatched(dispatch, Instant::now()));
    assert_eq!(
        held(engine),
        (vec![1.0], 0),
        "the send ends the part, and the load limit reads it once"
    );
}

#[test]
fn a_request_that_names_its_profile_is_held_by_its_bindings_admission() {
    let load_limits =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
    let mut document = stock("round_robin");
    let other = document.profiles["round_robin"].clone();
    document.profiles.insert("other".to_owned(), other);
    document.bindings[0].profile_override = Override::Allowed;
    let document = holding(document, 1, load_limits, 8);
    let catalog = StageRegistry::builtin()
        .holding_requests()
        .naming_profiles();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    let applied = applied.expect("the document validates");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));
    let document = engine.in_force();
    let other = document
        .named(0, b"other")
        .expect("the binding takes a name");
    let (other, _) = other.expect("the binding says the word");
    let other = other.expect("the name has a document of its own");
    assert_eq!(document.tells_in_line(), 2, "the number above its own");
    assert_eq!(other.tells_in_line(), 2);
    let members = PublishedList::new(pool(2));
    let asked = || request(-100, 0, None, WorkerLists::Single(members.lent()));

    let own = engine.place(&asked()).expect("room");
    let named = engine.place_overriding(&asked(), b"other");
    let mut named = named.expect("room");
    assert_eq!(
        held(engine),
        (vec![2.0], 2),
        "both book on the one load limit"
    );
    let waits = engine.place_overriding(&asked(), b"other").map(|_| ());
    assert!(
        matches!(waits, Err(Unplaced::Held(_))),
        "no worker has room, whichever profile a request names: {waits:?}"
    );
    named.sent(Side::Single);
    assert_eq!(held(engine), (vec![2.0], 1), "its send is read once");
    drop(own);
    assert_eq!(held(engine), (vec![1.0], 0));
    drop(named);
}

#[test]
fn a_request_at_a_pool_with_no_worker_passes_with_nothing_booked() {
    let load_limits =
        || json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
    let engines = [
        hosted(&holding(stock("round_robin"), 1, load_limits(), 8)),
        log_hosted(&logging(stock("round_robin"), 1, load_limits(), 0.5)),
        log_hosted(&logging(stock("round_robin"), 1, load_limits(), 1.0)),
    ];
    for engine in engines {
        let members = PublishedList::new(pool(0));
        let request = request(-100, 0, None, WorkerLists::Single(members.lent()));
        let answer = engine.place(&request).map(|_| ());
        assert!(
            matches!(
                answer,
                Err(Unplaced::Shed {
                    reason: ShedReason::NoEndpoints,
                    ..
                })
            ),
            "shed with no endpoint: {answer:?}"
        );
        assert_eq!(counted(engine, AdmissionResult::Passed), 1);
        assert_eq!(counted(engine, AdmissionResult::Held), 0);
        assert_eq!(counted(engine, AdmissionResult::WouldHold), 0);
        assert_eq!(held(engine), (vec![0.0], 0), "nothing is booked");
    }
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "the caller read the load limits' word")]
fn the_step_holds_its_callers_word_to_the_load_limits_own() {
    let load_limits =
        json!({ "single": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }] });
    let engine = log_hosted(&logging(stock("round_robin"), 1, load_limits, 1.0));
    let document = engine.in_force();
    let admitted = document.spec.engine().admitted();
    let load_limits = admitted.expect("an admission is on").load_limits(0, MODEL);
    let load_limits = load_limits.expect("the admission's load limits for the model");
    let facts = RequestFacts {
        model: MODEL,
        priority: -100,
        ..RequestFacts::default()
    };
    let own = engine.under(&document);
    let now = Instant::now();
    drop(super::step(
        own,
        &load_limits,
        &facts,
        FIRST,
        None,
        None,
        now,
        false,
    ));
}

/// When the new spec keeps the admission, tickets retain their order. Its limits count no
/// workers until a request asks for the model's list. One unbooked turn prompts that lookup.
#[tokio::test]
async fn a_ticket_that_waits_across_a_pushed_spec_has_a_list_asked() {
    let load_limits =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
    let engine = hosted(&holding(stock("round_robin"), 1, load_limits.clone(), 8));
    let members = PublishedList::new(pool(1));
    let place = |ticket: Option<Ticket>| {
        let request = request(-100, 0, ticket, WorkerLists::Single(members.lent()));
        engine.place(&request)
    };
    let fitted = place(None).expect("room");
    let waits = |answer: Result<_, Unplaced>| match answer.map(|_| ()) {
        Err(Unplaced::Held(ticket)) => ticket,
        other => panic!("no worker has room: {other:?}"),
    };
    let (first, second) = (waits(place(None)), waits(place(None)));

    let next = validated(&holding(stock("round_robin"), 2, load_limits, 8));
    engine.apply(next).expect("a number above the standing");
    engine.sweep(Instant::now());
    assert_eq!(
        engine.turn(first).await,
        Turn::Now,
        "one ticket's turn has the list asked"
    );
    let placed = place(Some(first)).expect("its turn came");
    assert_eq!(counted(engine, AdmissionResult::Held), 2);
    engine.sweep(Instant::now());
    assert_eq!(held(engine).1, 0, "the turn booked nothing");
    drop((fitted, placed));
    engine.sweep(Instant::now());
    assert_eq!(
        engine.turn(second).await,
        Turn::Now,
        "by the later load limits"
    );
}

/// Dropping a split decode while still chosen sends no decode event. Its booking ends with
/// the prefill's completion or, for an unsent prefill, release.
#[test]
fn a_chosen_decode_its_host_gives_up_by_name_leaves_with_its_prefill() {
    let load_limits = json!({
        "prefill": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }],
    });
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let mut document = holding(presets, 1, load_limits, 8);
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    let engine = hosted(&document);
    let sides: &'static Sides = Box::leak(Box::new(Sides::two()));
    let request = sides.request(true);

    let (mut prefill, decode) = engine.place(&request).expect("room").sides();
    prefill.sent();
    assert_eq!(held(engine), (vec![1.0, 1.0], 1), "the chosen decode books");
    drop(decode.expect("a pair's second side"));
    drop(prefill);
    assert_eq!(
        held(engine),
        (vec![1.0, 0.0], 0),
        "the prefill's end takes the part of the decode given up"
    );

    let (prefill, decode) = engine.place(&request).expect("room").sides();
    assert_eq!(held(engine), (vec![2.0, 1.0], 1));
    drop(decode.expect("a pair's second side"));
    drop(prefill);
    assert_eq!(
        held(engine),
        (vec![1.0, 0.0], 0),
        "and so does the release of a prefill that never went"
    );
}

#[test]
fn a_kept_decode_issued_with_its_prefill_books_on_past_its_prefills_release() {
    let load_limits = json!({
        "prefill": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }],
    });
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let mut document = holding(presets, 1, load_limits, 8);
    document.view.headers = vec!["x-talk".to_owned()];
    document.view.routing_key =
        Some(serde_json::from_str(r#"{"sources":[{"header":"x-talk"}]}"#).expect("a routing key"));
    let rule = serde_json::from_str(r#"{"rule_placed":"untold"}"#);
    document.set_rule(0, Some(rule.expect("a sessions rule")));
    let engine = hosted(&document);
    let sides: &'static Sides = Box::leak(Box::new(Sides::two()));
    let talks: &'static [(&str, &str); 1] = &[("x-talk", "talk-1")];
    let request = PlaceRequest {
        headers: talks,
        ..sides.request(false)
    };

    let mut first = engine.place(&request).expect("room on both pools");
    first.sent(Side::Prefill);
    first.sent(Side::Decode);
    assert_eq!(held(engine), (vec![1.0, 1.0], 0));

    let (prefill, decode) = engine.place(&request).expect("room").sides();
    let mut decode = decode.expect("a pair's second side");
    assert_eq!(held(engine), (vec![2.0, 2.0], 1), "both parts book");
    drop(prefill);
    assert_eq!(
        held(engine),
        (vec![1.0, 2.0], 1),
        "the decodes' part stands past its prefill's release"
    );
    decode.sent();
    assert_eq!(held(engine), (vec![1.0, 2.0], 0), "its send is read once");
    drop((first, decode));
}

#[derive(Debug)]
struct PanicsAtAnEnd;

impl Lifecycle for PanicsAtAnEnd {
    fn hears(&self) -> EventSet {
        EventSet::LEASE
    }

    fn on_completed(&self, _: &Lease, _: &Outcome) {
        panic!("this stage panics at a completion");
    }

    fn on_released(&self, _: &Lease, _: ReleaseReason) {
        panic!("this stage panics at a release");
    }
}

impl Picker for PanicsAtAnEnd {
    fn name(&self) -> &'static str {
        "panics-at-an-end"
    }

    fn pick(
        &self,
        _: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        _: &[f32],
        _: TieBand,
        out: &mut Targets,
    ) {
        push_drawn(candidates, kept, out);
    }
}

fn panicking_at_an_end(mut document: PolicySpec) -> &'static InProcess {
    for profile in document.profiles.values_mut() {
        profile.pick = "panics-at-an-end".into();
    }
    let mut catalog = StageRegistry::builtin().holding_requests();
    let added = catalog.picker("panics-at-an-end", || Box::new(PanicsAtAnEnd));
    added.expect("a free name");
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    Box::leak(Box::new(InProcess::new(
        applied.expect("the document validates"),
    )))
}

#[test]
fn a_stage_that_panics_at_a_leases_end_leaves_no_part_booked() {
    let load_limits =
        json!({ "single": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }] });
    let engine = panicking_at_an_end(holding(stock("round_robin"), 1, load_limits, 8));
    let members = PublishedList::new(pool(2));
    let request = request(-100, 0, None, WorkerLists::Single(members.lent()));
    let single = engine.place(&request).expect("room");
    assert_eq!(held(engine), (vec![1.0], 1));
    drop(single);
    assert_eq!(held(engine), (vec![0.0], 0), "a single given up");

    let load_limits = json!({
        "prefill": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }],
    });
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let mut document = holding(presets, 2, load_limits, 8);
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    let engine = panicking_at_an_end(document);
    let sides = Sides::two();
    let request = sides.request(true);
    let whole = engine.place(&request).expect("room on both pools");
    assert_eq!(held(engine), (vec![1.0, 1.0], 1));
    drop(whole);
    assert_eq!(held(engine), (vec![0.0, 0.0], 0), "a pair given up whole");

    let mut ended = engine.place(&request).expect("room on both pools");
    ended.sent(Side::Prefill);
    assert_eq!(held(engine), (vec![1.0, 1.0], 1), "the decode books on");
    drop(ended);
    assert_eq!(
        held(engine),
        (vec![1.0, 0.0], 0),
        "the prefill's end took the chosen decode's part"
    );
}

#[test]
fn a_close_is_said_under_an_admission_and_is_silent_with_none() {
    let load_limits =
        json!({ "single": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }] });
    let engine = hosted(&holding(stock("round_robin"), 1, load_limits, 8));
    let said = logged(|| engine.close_admission());
    assert_eq!(said.lines().count(), 1, "{said}");
    for word in ["INFO", "the admission step closed", "refused=0"] {
        assert!(said.contains(word), "{word}: {said}");
    }
    let engine = hosted(&stock("round_robin"));
    assert_eq!(logged(|| engine.close_admission()), "");
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_deferred_drop_panic_in_join_or_sweep_still_delivers_ticket_wakes() {
    use std::sync::atomic::{AtomicBool, Ordering::SeqCst};

    use smg_worker::identity::basic::RequestCompletionSink;

    #[derive(Debug)]
    struct DropsLoudly {
        armed: Arc<AtomicBool>,
        fired: Arc<AtomicBool>,
    }

    impl RequestCompletionSink for DropsLoudly {
        fn request_completed(&self, _worker: &dyn Worker) {}
    }

    impl Drop for DropsLoudly {
        fn drop(&mut self) {
            if self.armed.load(SeqCst) {
                self.fired.store(true, SeqCst);
                panic!("worker drop");
            }
        }
    }

    let arm = |w: &Arc<dyn Worker>| {
        let armed = Arc::new(AtomicBool::new(false));
        let fired = Arc::new(AtomicBool::new(false));
        w.set_completion_sink(Some(Arc::new(DropsLoudly {
            armed: Arc::clone(&armed),
            fired: Arc::clone(&fired),
        })));
        (armed, fired)
    };

    let load_limits =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
    let now = || tokio::time::Instant::now().into_std();

    // Join path: a new list rebinds a panicking worker while a fresher report clears an overload mark -> reopened=true.
    {
        use smg_worker::load::state::{one_rank_load_reqs_only, LoadSnapshot};

        let queued_limits = json!({
            "single": [{
                "limit": 5,
                "metrics": [{ "name": "load.queued" }, { "name": "sent.requests" }],
            }],
        });
        let engine = hosted(&holding(stock("round_robin"), 1, queued_limits, 8));
        let spare = ready_worker("http://wake-join-spare:8000", MODEL);
        let outgoing = ready_worker("http://wake-join-drop:8000", MODEL);
        outgoing.set_status(WorkerStatus::NotReady);
        let (armed, fired) = arm(&outgoing);

        let snap = |queued: i32| {
            LoadSnapshot::from_loads_for_test(vec![(
                spare.url().to_owned(),
                one_rank_load_reqs_only(queued, 0.0, 0.0),
            )])
        };
        engine.admitted_loads(&snap(6), now());

        let list1 = PublishedList::new(Arc::from([Arc::clone(&spare), Arc::clone(&outgoing)]));
        let req1 = request(-100, 0, None, WorkerLists::Single(list1.lent()));
        let Err(Unplaced::Held(ticket)) = engine.place(&req1) else {
            panic!(
                "request must wait while spare is overloaded (queued=6) and outgoing is not ready"
            );
        };

        drop(list1);
        assert_eq!(Arc::strong_count(&outgoing), 2);
        drop(outgoing);
        armed.store(true, SeqCst);

        // Pass a fresher snapshot (queued=0) with the joining request so `restated` clears spare's overload mark.
        tokio::time::advance(std::time::Duration::from_millis(1)).await;
        let replacement = ready_worker("http://wake-join-drop:8000", MODEL);
        let list2 = PublishedList::new(Arc::from([Arc::clone(&spare), replacement]));
        let mut req2 = stated();
        req2.facts.priority = -100;
        let mut ask2 = Asks::of(req2, Some(&list2));
        ask2.loads = Some(snap(0));
        assert!(
            matches!(engine.decide_at(&ask2, now), Err(DecisionRefused::Faulted)),
            "deferred drop panic still reaches the engine's catch"
        );
        armed.store(false, SeqCst);
        assert!(fired.load(SeqCst));

        tokio::select! {
            biased;
            turn = engine.turn(ticket) => assert_eq!(turn, Turn::Now),
            () = tokio::task::yield_now() => panic!("join drop panic lost the ticket wake"),
        }
    }

    // Sweep path: upkeep restores a standing ready worker and drops the not-ready panicking one.
    {
        let engine = hosted(&holding(stock("round_robin"), 1, load_limits, 8));
        let busy = ready_worker("http://wake-sweep-busy:8000", MODEL);
        let standing = ready_worker("http://wake-sweep-drop:8000", MODEL);
        let outgoing = ready_worker("http://wake-sweep-drop:8000", MODEL);
        outgoing.set_status(WorkerStatus::NotReady);
        let (armed, fired) = arm(&outgoing);

        let list_standing =
            PublishedList::new(Arc::from([Arc::clone(&busy), Arc::clone(&standing)]));
        let seed = request(-100, 0, None, WorkerLists::Single(list_standing.lent()));
        drop(engine.place(&seed).expect("seed standing list"));

        let list_out = PublishedList::new(Arc::from([Arc::clone(&busy), Arc::clone(&outgoing)]));
        let req = request(-100, 0, None, WorkerLists::Single(list_out.lent()));
        let _placed = engine.place(&req).expect("busy has room");
        let Err(Unplaced::Held(ticket)) = engine.place(&req) else {
            panic!("second request must wait while busy is full and outgoing is not ready");
        };

        drop(list_out);
        assert_eq!(Arc::strong_count(&outgoing), 2);
        drop(outgoing);
        armed.store(true, SeqCst);

        engine.upkeep(now() + std::time::Duration::from_secs(1));
        armed.store(false, SeqCst);
        assert!(fired.load(SeqCst));
        assert_eq!(engine.upkeep_faults(), 1);

        tokio::select! {
            biased;
            turn = engine.turn(ticket) => assert_eq!(turn, Turn::Now),
            () = tokio::task::yield_now() => panic!("sweep drop panic skipped tickets.sweep wake"),
        }
        drop(list_standing);
    }
}

#[tokio::test]
async fn retired_empty_published_list_over_shared_slice_keeps_one_turn_limit() {
    use std::{
        future::Future,
        pin::pin,
        task::{Context, Poll, Waker},
    };

    let load_limits =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
    let engine = hosted(&holding(stock("round_robin"), 1, load_limits, 8));
    let empty: Arc<[Arc<dyn Worker>]> = Arc::from([]);
    let weak_empty = Arc::weak_count(&empty);
    {
        let retired = PublishedList::new(Arc::clone(&empty));
        let req = request(-100, 0, None, WorkerLists::Single(retired.lent()));
        let res = engine.place(&req).map(|_| ());
        assert!(
            matches!(
                res,
                Err(Unplaced::Shed {
                    reason: ShedReason::NoEndpoints,
                    ..
                })
            ),
            "empty list should shed with NoEndpoints: {res:?}"
        );
        assert_eq!(Arc::weak_count(&empty), weak_empty + 1);
    }

    let (kept_first, t1, t2) = {
        let workers: Arc<[Arc<dyn Worker>]> =
            Arc::from([ready_worker("http://empty-one-turn:8000", MODEL)]);
        let full = PublishedList::new(workers);
        let req = request(-100, 0, None, WorkerLists::Single(full.lent()));
        let first = engine.place(&req).expect("first pick").kept();
        let Err(Unplaced::Held(t1)) = engine.place(&req) else {
            panic!("second request must wait");
        };
        let Err(Unplaced::Held(t2)) = engine.place(&req) else {
            panic!("third request must wait");
        };
        (first, t1, t2)
    };

    engine.upkeep(Instant::now());

    let mut cx = Context::from_waker(Waker::noop());
    let first_poll = pin!(engine.turn(t1)).poll(&mut cx);
    let second_poll = pin!(engine.turn(t2)).poll(&mut cx);
    assert_eq!(
        first_poll,
        Poll::Ready(Turn::Now),
        "first queued ticket gets the single unlisted turn"
    );
    assert_eq!(
        second_poll,
        Poll::Pending,
        "retired empty publication must not make the pool unstaffed and bypass the one-turn limit"
    );
    assert_eq!(
        Arc::weak_count(&empty),
        weak_empty,
        "retired empty publication must prune even while its shared empty slice stays alive"
    );
    engine.give_up(t2, ReleaseReason::ClientGone);
    drop(kept_first);
}

#[tokio::test]
async fn unsent_booking_survives_publication_expiry_sweep_and_rejoin() {
    use std::{
        future::Future,
        pin::pin,
        sync::atomic::Ordering::SeqCst,
        task::{Context, Poll, Waker},
    };

    let load_limits =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
    let engine = hosted(&holding(stock("round_robin"), 1, load_limits, 8));
    let workers: Arc<[Arc<dyn Worker>]> =
        Arc::from([ready_worker("http://rejoin-booking:8000", MODEL)]);
    let weak_before = Arc::weak_count(&workers);

    let kept_first = {
        let first_pub = PublishedList::new(Arc::clone(&workers));
        let req = request(-100, 0, None, WorkerLists::Single(first_pub.lent()));
        engine.place(&req).expect("first pick").kept()
    };
    engine.upkeep(Instant::now());
    assert_eq!(Arc::weak_count(&workers), weak_before);

    let second_pub = PublishedList::new(Arc::clone(&workers));
    let req2 = request(-100, 0, None, WorkerLists::Single(second_pub.lent()));
    let Err(Unplaced::Held(ticket)) = engine.place(&req2) else {
        panic!("second pick must wait while first unsent booking is still held across rejoin");
    };

    let (woke, waker) = in_flight::recording_waker();
    let mut cx = Context::from_waker(&waker);
    let mut turn = pin!(engine.turn(ticket));
    assert_eq!(turn.as_mut().poll(&mut cx), Poll::Pending);
    assert!(!woke.0.load(SeqCst));

    drop(kept_first);
    assert!(
        woke.0.load(SeqCst),
        "releasing the revived booking must wake the waiting ticket"
    );
    assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
    let mut second_placed = engine
        .place(&request(
            -100,
            0,
            Some(ticket),
            WorkerLists::Single(second_pub.lent()),
        ))
        .expect("second pick succeeds after first releases")
        .kept();
    drop(second_pub);

    engine.upkeep(Instant::now());
    let third_pub = PublishedList::new(Arc::clone(&workers));
    let req3 = request(-100, 0, None, WorkerLists::Single(third_pub.lent()));
    let Err(Unplaced::Held(ticket3)) = engine.place(&req3) else {
        panic!("third pick must wait while second unsent booking is held across rejoin");
    };
    second_placed.sent(Side::Single);
    engine.upkeep(Instant::now());
    let mut noop_cx = Context::from_waker(Waker::noop());
    assert_eq!(
        pin!(engine.turn(ticket3)).poll(&mut noop_cx),
        Poll::Pending,
        "converting the revived booking to a send keeps the worker at limit"
    );
    engine.give_up(ticket3, ReleaseReason::ClientGone);
    drop((second_placed, third_pub));

    // Limit 2: 1 unsent booking survives rejoin without leaking into a distinct registration.
    let two_limits =
        json!({ "single": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }] });
    let engine2 = hosted(&holding(stock("round_robin"), 1, two_limits, 8));
    let w_a: Arc<[Arc<dyn Worker>]> = Arc::from([ready_worker("http://rejoin-two:8000", MODEL)]);
    let kept_a = {
        let p = PublishedList::new(Arc::clone(&w_a));
        let req = request(-100, 0, None, WorkerLists::Single(p.lent()));
        engine2.place(&req).expect("first of two").kept()
    };
    engine2.upkeep(Instant::now());
    assert_eq!(held(engine2), (vec![0.0], 1));

    let p_a2 = PublishedList::new(Arc::clone(&w_a));
    let req_a2 = request(-100, 0, None, WorkerLists::Single(p_a2.lent()));
    let kept_a2 = engine2.place(&req_a2).expect("second of two fits").kept();
    let Err(Unplaced::Held(t_a3)) = engine2.place(&req_a2) else {
        panic!("third pick must wait: preserved booking plus new pick fills limit 2");
    };
    engine2.give_up(t_a3, ReleaseReason::ClientGone);
    drop((kept_a2, p_a2));
    engine2.upkeep(Instant::now());

    // Distinct worker registration at the same URL must not inherit `w_a`'s unsent booking.
    let w_b: Arc<[Arc<dyn Worker>]> = Arc::from([ready_worker("http://rejoin-two:8000", MODEL)]);
    let p_b = PublishedList::new(Arc::clone(&w_b));
    let req_b = request(-100, 0, None, WorkerLists::Single(p_b.lent()));
    let b1 = engine2.place(&req_b).expect("fresh registration slot 1");
    let b2 = engine2.place(&req_b).expect("fresh registration slot 2");
    assert!(matches!(engine2.place(&req_b), Err(Unplaced::Held(_))));
    drop((b1, b2));
    drop((p_b, kept_a));

    // `candidate.in_flight = 1`: unsent unit and live load observer reattach on rejoin.
    let in_flight_limits =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }] });
    let engine_if =
        in_flight::counting_hosted(&holding(stock("round_robin"), 1, in_flight_limits, 8));
    let w_if: Arc<[Arc<dyn Worker>]> = Arc::from([ready_worker("http://rejoin-if:8000", MODEL)]);
    let mut kept_if = {
        let p = PublishedList::new(Arc::clone(&w_if));
        let req = request(-100, 0, None, WorkerLists::Single(p.lent()));
        engine_if.place(&req).expect("first in_flight pick").kept()
    };
    engine_if.upkeep(Instant::now());

    let p_if2 = PublishedList::new(Arc::clone(&w_if));
    let req_if2 = request(-100, 0, None, WorkerLists::Single(p_if2.lent()));
    let Err(Unplaced::Held(t_if)) = engine_if.place(&req_if2) else {
        panic!("second in_flight pick must wait while unsent booking is held across rejoin");
    };
    let raw_guard = WorkerLoadGuard::with_key(Arc::clone(&w_if[0]), None);
    let guard = kept_if.guard(None);
    kept_if.sent(Side::Single);
    let (woke_if, waker_if) = in_flight::recording_waker();
    let mut cx_if = Context::from_waker(&waker_if);
    let mut turn_if = pin!(engine_if.turn(t_if));
    assert_eq!(turn_if.as_mut().poll(&mut cx_if), Poll::Pending);
    assert!(!woke_if.0.load(SeqCst));
    drop(guard);
    assert_eq!(turn_if.as_mut().poll(&mut cx_if), Poll::Pending);
    assert!(!woke_if.0.load(SeqCst));
    drop(raw_guard);
    assert!(
        woke_if.0.load(SeqCst),
        "observer reattached on rejoin must wake waiting ticket when raw load guard drops"
    );
    assert_eq!(
        turn_if.as_mut().poll(&mut cx_if),
        Poll::Ready(Turn::Now),
        "observer reattached on rejoin must wake waiting ticket when guard drops"
    );
    drop((kept_if, p_if2));
}

#[tokio::test]
async fn rebind_to_surviving_registration_preserves_outgoing_unsent_booking() {
    use std::{
        future::Future,
        pin::pin,
        sync::atomic::Ordering::SeqCst,
        task::{Context, Poll},
    };

    let load_limits =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
    let engine = hosted(&holding(stock("round_robin"), 1, load_limits, 8));
    let url = "http://rebind-surviving:8000";
    let w_b: Arc<[Arc<dyn Worker>]> = Arc::from([ready_worker(url, MODEL)]);
    let w_a: Arc<[Arc<dyn Worker>]> = Arc::from([ready_worker(url, MODEL)]);

    let list_b = PublishedList::new(Arc::clone(&w_b));
    let req_b = request(-100, 0, None, WorkerLists::Single(list_b.lent()));
    drop(engine.place(&req_b).expect("seed B"));

    let kept_a = {
        let pub_a = PublishedList::new(Arc::clone(&w_a));
        let req_a = request(-100, 0, None, WorkerLists::Single(pub_a.lent()));
        engine.place(&req_a).expect("book A").kept()
    };
    engine.upkeep(Instant::now());

    let pub_a2 = PublishedList::new(Arc::clone(&w_a));
    let req_a2 = request(-100, 0, None, WorkerLists::Single(pub_a2.lent()));
    let Err(Unplaced::Held(ticket)) = engine.place(&req_a2) else {
        panic!("second pick on republished A must wait while A's unsent booking is held");
    };

    let (woke, waker) = in_flight::recording_waker();
    let mut cx = Context::from_waker(&waker);
    let mut turn = pin!(engine.turn(ticket));
    assert_eq!(turn.as_mut().poll(&mut cx), Poll::Pending);
    assert!(!woke.0.load(SeqCst));

    drop(kept_a);
    assert!(woke.0.load(SeqCst));
    assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
    let _placed = engine
        .place(&request(
            -100,
            0,
            Some(ticket),
            WorkerLists::Single(pub_a2.lent()),
        ))
        .expect("second pick succeeds once A's booking drops");
    drop((list_b, pub_a2));
}

#[tokio::test]
async fn revival_preserves_reopen_threshold_across_publication_expiry() {
    use std::{
        future::Future,
        pin::pin,
        sync::atomic::Ordering::SeqCst,
        task::{Context, Poll},
    };

    let load_limits = json!({
        "single": [{
            "limit": 4,
            "reopen_at_percent": 50,
            "metrics": [{ "name": "sent.requests" }],
        }]
    });
    let engine = hosted(&holding(stock("round_robin"), 1, load_limits, 8));
    let workers: Arc<[Arc<dyn Worker>]> =
        Arc::from([ready_worker("http://reopen-revive:8000", MODEL)]);

    let (b1, b2, b3) = {
        let pub1 = PublishedList::new(Arc::clone(&workers));
        let req = request(-100, 0, None, WorkerLists::Single(pub1.lent()));
        let b1 = engine.place(&req).expect("slot 1").kept();
        let b2 = engine.place(&req).expect("slot 2").kept();
        let b3 = engine.place(&req).expect("slot 3").kept();
        let b4 = engine.place(&req).expect("slot 4").kept();
        drop(b4);
        (b1, b2, b3)
    };
    engine.upkeep(Instant::now());

    let pub2 = PublishedList::new(Arc::clone(&workers));
    let req2 = request(-100, 0, None, WorkerLists::Single(pub2.lent()));
    let Err(Unplaced::Held(ticket)) = engine.place(&req2) else {
        panic!("revived worker at 3/4 with reopen_at_percent 50 must stay closed until <= 2");
    };

    let (woke, waker) = in_flight::recording_waker();
    let mut cx = Context::from_waker(&waker);
    let mut turn = pin!(engine.turn(ticket));
    assert_eq!(turn.as_mut().poll(&mut cx), Poll::Pending);
    assert!(!woke.0.load(SeqCst));

    drop(b3);
    assert!(woke.0.load(SeqCst));
    assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
    let _placed = engine
        .place(&request(
            -100,
            0,
            Some(ticket),
            WorkerLists::Single(pub2.lent()),
        ))
        .expect("worker reopens once bookings drop to 2");
    drop((b1, b2, pub2));
}

#[tokio::test]
async fn relisting_after_other_model_join_expires_publication_wakes_unsized_fifo_waiter() {
    use std::{
        future::Future,
        pin::pin,
        sync::atomic::Ordering::SeqCst,
        task::{Context, Poll},
    };

    let load_limits =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }] });
    let engine = in_flight::counting_hosted(&holding(stock("round_robin"), 1, load_limits, 8));
    let workers_a: Arc<[Arc<dyn Worker>]> =
        Arc::from([ready_worker("http://relist-wake-a:8000", MODEL)]);
    let workers_b: Arc<[Arc<dyn Worker>]> =
        Arc::from([ready_worker("http://relist-wake-b:8000", "model-b")]);
    let weak_before = Arc::weak_count(&workers_a);

    let raw_guard = WorkerLoadGuard::with_key(Arc::clone(&workers_a[0]), None);
    let ticket = {
        let pub_a = PublishedList::new(Arc::clone(&workers_a));
        let req_a = request(-100, 0, None, WorkerLists::Single(pub_a.lent()));
        let Err(Unplaced::Held(ticket)) = engine.place(&req_a) else {
            panic!("first request must queue while raw load guard fills candidate.in_flight = 1");
        };
        ticket
    };

    let (woke, waker) = in_flight::recording_waker();
    let mut cx = Context::from_waker(&waker);
    let mut turn = pin!(engine.turn(ticket));
    assert_eq!(turn.as_mut().poll(&mut cx), Poll::Pending);
    assert!(!woke.0.load(SeqCst));

    let pub_b = PublishedList::new(Arc::clone(&workers_b));
    let req_b = PlaceRequest {
        priority: -100,
        ..PlaceRequest::of("model-b", WorkerLists::Single(pub_b.lent()))
    };
    drop(engine.place(&req_b).expect("model-b placement"));
    assert_eq!(
        Arc::weak_count(&workers_a),
        weak_before,
        "other model join must prune expired publication and drop its observer"
    );

    drop(raw_guard);
    assert!(!woke.0.load(SeqCst));

    let pub_a2 = PublishedList::new(Arc::clone(&workers_a));
    let req_a2 = request(-100, 0, None, WorkerLists::Single(pub_a2.lent()));
    let Err(Unplaced::Held(ticket2)) = engine.place(&req_a2) else {
        panic!("second request must queue behind the earlier FIFO waiter");
    };
    assert!(
        woke.0.load(SeqCst),
        "relisting with available capacity must wake the waiting unsized FIFO ticket"
    );
    assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
    let _placed = engine
        .place(&request(
            -100,
            0,
            Some(ticket),
            WorkerLists::Single(pub_a2.lent()),
        ))
        .expect("woken FIFO waiter places");
    engine.give_up(ticket2, ReleaseReason::ClientGone);
    drop((pub_b, pub_a2));
}

#[tokio::test]
async fn relisting_both_sides_of_pd_pair_grants_one_turn_for_one_available_pair() {
    use std::{
        future::Future,
        pin::pin,
        sync::atomic::Ordering::SeqCst,
        task::{Context, Poll},
    };

    let load_limits = json!({
        "prefill": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }],
    });
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let engine = hosted(&holding(presets, 1, load_limits, 8));
    let one_pair = |prefill_name, decode_name| Sides {
        published: [
            side(prefill_name, WorkerType::Prefill, 1),
            side(decode_name, WorkerType::Decode, 1),
        ]
        .map(PublishedList::new),
        classes: PartnerClasses::number(1, [&[0_u32][..]]),
    };

    let (kept_first, t1, t2) = {
        let sides1 = one_pair("pd-relist-p1", "pd-relist-d1");
        let kept_first = engine
            .place(&sides1.request(false))
            .expect("first pair fills sent.requests = 1 per side")
            .kept();
        let Err(Unplaced::Held(t1)) = engine.place(&sides1.request(false)) else {
            panic!("first waiter must queue behind full pair");
        };
        let Err(Unplaced::Held(t2)) = engine.place(&sides1.request(false)) else {
            panic!("second waiter must queue behind first waiter");
        };
        (kept_first, t1, t2)
    };

    let (woke1, waker1) = in_flight::recording_waker();
    let mut cx1 = Context::from_waker(&waker1);
    let mut turn1 = pin!(engine.turn(t1));
    assert_eq!(turn1.as_mut().poll(&mut cx1), Poll::Pending);
    assert!(!woke1.0.load(SeqCst));

    let (woke2, waker2) = in_flight::recording_waker();
    let mut cx2 = Context::from_waker(&waker2);
    let mut turn2 = pin!(engine.turn(t2));
    assert_eq!(turn2.as_mut().poll(&mut cx2), Poll::Pending);
    assert!(!woke2.0.load(SeqCst));

    let sides2 = one_pair("pd-relist-p2", "pd-relist-d2");
    let Err(Unplaced::Held(t3)) = engine.place(&sides2.request(false)) else {
        panic!("incoming request must queue behind earlier FIFO waiters");
    };

    assert!(
        woke1.0.load(SeqCst),
        "relisting a fresh idle pair must wake the first waiter"
    );
    assert_eq!(turn1.as_mut().poll(&mut cx1), Poll::Ready(Turn::Now));
    assert!(
        !woke2.0.load(SeqCst),
        "only one turn may be granted for one available pair"
    );
    assert_eq!(
        turn2.as_mut().poll(&mut cx2),
        Poll::Pending,
        "second waiter must stay Pending when only one pair is available"
    );

    let placed1 = engine
        .place(&request(
            -100,
            0,
            Some(t1),
            WorkerLists::Pair(sides2.lists()),
        ))
        .expect("first woken ticket places on the fresh pair")
        .kept();
    assert!(!woke2.0.load(SeqCst));
    assert_eq!(turn2.as_mut().poll(&mut cx2), Poll::Pending);

    drop(placed1);
    assert!(
        woke2.0.load(SeqCst),
        "dropping the placed pair must synchronously wake the second waiter"
    );
    assert_eq!(turn2.as_mut().poll(&mut cx2), Poll::Ready(Turn::Now));

    engine.give_up(t2, ReleaseReason::ClientGone);
    engine.give_up(t3, ReleaseReason::ClientGone);
    drop((kept_first, sides2));
}

#[tokio::test]
async fn encoder_relist_wakes_head_before_no_item_and_empty_key_arrival_judges_full_fifo() {
    use std::{
        future::Future,
        pin::pin,
        sync::atomic::Ordering::SeqCst,
        task::{Context, Poll},
    };

    use crate::{
        engine::{EncodeItems, EncodeLists, EncoderFacts},
        store::EncodeHandoff,
    };

    const ENC_FACTS: [EncoderFacts; 1] = [EncoderFacts {
        class: 1,
        handoff: EncodeHandoff::Rendezvous,
        references: false,
    }];
    const PREFILL_CLASSES: [u32; 2] = [1, 1];
    fn epd_req<'a>(
        p: &'a PublishedList,
        d: &'a PublishedList,
        e: &'a PublishedList,
        classes: &'a PartnerClasses,
        encode: Option<EncodeItems<'static>>,
    ) -> PlaceRequest<'a> {
        let lists = EncodeLists {
            pair: PairLists {
                prefill: p.lent(),
                decode: d.lent(),
                classes,
                admission: &Open,
                prefill_places: None,
                decode_places: None,
                prefill_stalled: &[],
                prefill_held: &[],
                decode_stalled: &[],
                decode_held: &[],
            },
            encoders: e.lent(),
            encoders_places: None,
            encoders_stalled: &[],
            encoders_held: &[],
            facts: &ENC_FACTS,
            prefill_classes: &PREFILL_CLASSES,
            prepared_input: false,
        };
        PlaceRequest {
            encode,
            ..request(-100, 0, None, WorkerLists::Encode(lists))
        }
    }

    let classes = PartnerClasses::number(1, [&[0_u32][..], &[0_u32][..]]);
    for (label, arrival_encode) in [
        ("place/encode no-item", None),
        ("encode/decision empty keys", Some(EncodeItems::default())),
    ] {
        let load_limits = json!({
            "prefill": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }],
            "decode": [{ "limit": 10, "metrics": [{ "name": "sent.requests" }] }],
            "encode": [{ "limit": 4, "metrics": [{ "name": "load.queued" }] }],
        });
        let presets = PolicySpec::epd_presets("round_robin", "round_robin", "round_robin")
            .expect("epd presets");
        let engine = hosted(&holding(presets, 1, load_limits, 1));

        let p0 = ready_worker("http://enc-relist-p0:8000", MODEL);
        let p1 = ready_worker("http://enc-relist-p1:8000", MODEL);
        p1.set_status(WorkerStatus::NotReady);
        let d0 = ready_worker("http://enc-relist-d0:8000", MODEL);
        let e0 = ready_worker("http://enc-relist-e0:8000", MODEL);

        let p_list = PublishedList::new(Arc::from([Arc::clone(&p0), Arc::clone(&p1)]));
        let d_list = PublishedList::new(Arc::from([Arc::clone(&d0)]));
        let e_list1 = PublishedList::new(Arc::from([Arc::clone(&e0)]));

        let kept1 = engine
            .place(&epd_req(&p_list, &d_list, &e_list1, &classes, None))
            .expect("first placement fills prefill")
            .kept();
        let Err(Unplaced::Held(t1)) =
            engine.place(&epd_req(&p_list, &d_list, &e_list1, &classes, None))
        else {
            panic!("{label}: second request must fill size-one FIFO");
        };

        let (woke1, waker1) = in_flight::recording_waker();
        let mut cx1 = Context::from_waker(&waker1);
        let mut turn1 = pin!(engine.turn(t1));
        assert_eq!(turn1.as_mut().poll(&mut cx1), Poll::Pending);
        assert!(!woke1.0.load(SeqCst));

        p1.set_status(WorkerStatus::Ready);
        let e_list2 = PublishedList::new(Arc::from([Arc::clone(&e0)]));
        let arrival = engine.place(&epd_req(
            &p_list,
            &d_list,
            &e_list2,
            &classes,
            arrival_encode,
        ));
        let Err(Unplaced::Held(t2)) = arrival else {
            panic!(
                "{label}: encoder relist must wake FIFO head before arrival judges queue, got {arrival:?}"
            );
        };
        assert!(
            woke1.0.load(SeqCst),
            "{label}: waiting head must have woken before arrival queued"
        );
        assert_eq!(turn1.as_mut().poll(&mut cx1), Poll::Ready(Turn::Now));

        engine.give_up(t1, ReleaseReason::ClientGone);
        engine.give_up(t2, ReleaseReason::ClientGone);
        drop((kept1, p_list, d_list, e_list1, e_list2));
    }
}

#[tokio::test]
async fn deferred_encoder_drop_panic_does_not_orphan_ticket_on_empty_encode_keys() {
    use std::{
        future::Future,
        pin::pin,
        sync::atomic::{AtomicBool, Ordering::SeqCst},
        task::{Context, Poll},
    };

    use smg_worker::identity::basic::RequestCompletionSink;

    use crate::{
        engine::{EncodeItems, EncodeLists, EncoderFacts},
        store::EncodeHandoff,
    };

    #[derive(Debug)]
    struct DropsLoudly {
        armed: Arc<AtomicBool>,
        fired: Arc<AtomicBool>,
    }

    impl RequestCompletionSink for DropsLoudly {
        fn request_completed(&self, _worker: &dyn Worker) {}
    }

    impl Drop for DropsLoudly {
        fn drop(&mut self) {
            if self.armed.load(SeqCst) {
                self.fired.store(true, SeqCst);
                panic!("encoder drop");
            }
        }
    }

    const ENC_FACTS: [EncoderFacts; 1] = [EncoderFacts {
        class: 1,
        handoff: EncodeHandoff::Rendezvous,
        references: false,
    }];
    const PREFILL_CLASSES: [u32; 1] = [1];
    fn epd_req<'a>(
        p: &'a PublishedList,
        d: &'a PublishedList,
        e: &'a PublishedList,
        classes: &'a PartnerClasses,
        encode: Option<EncodeItems<'static>>,
    ) -> PlaceRequest<'a> {
        let lists = EncodeLists {
            pair: PairLists {
                prefill: p.lent(),
                decode: d.lent(),
                classes,
                admission: &Open,
                prefill_places: None,
                decode_places: None,
                prefill_stalled: &[],
                prefill_held: &[],
                decode_stalled: &[],
                decode_held: &[],
            },
            encoders: e.lent(),
            encoders_places: None,
            encoders_stalled: &[],
            encoders_held: &[],
            facts: &ENC_FACTS,
            prefill_classes: &PREFILL_CLASSES,
            prepared_input: false,
        };
        PlaceRequest {
            encode,
            ..request(-100, 0, None, WorkerLists::Encode(lists))
        }
    }

    let classes = PartnerClasses::number(1, [&[0_u32][..]]);
    for (label, arrival_encode) in [
        ("encode/decision empty keys", Some(EncodeItems::default())),
        ("place/encode no-item", None),
    ] {
        let load_limits = json!({
            "prefill": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }],
            "decode": [{ "limit": 10, "metrics": [{ "name": "sent.requests" }] }],
            "encode": [{ "limit": 4, "metrics": [{ "name": "load.queued" }] }],
        });
        let presets = PolicySpec::epd_presets("round_robin", "round_robin", "round_robin")
            .expect("epd presets");
        let engine = hosted(&holding(presets, 1, load_limits, 1));

        let p0 = ready_worker("http://enc-drop-p0:8000", MODEL);
        let d0 = ready_worker("http://enc-drop-d0:8000", MODEL);
        let enc_url = "http://enc-drop-e0:8000";
        let e0 = ready_worker(enc_url, MODEL);
        let armed = Arc::new(AtomicBool::new(false));
        let fired = Arc::new(AtomicBool::new(false));
        e0.set_completion_sink(Some(Arc::new(DropsLoudly {
            armed: Arc::clone(&armed),
            fired: Arc::clone(&fired),
        })));

        let p_list = PublishedList::new(Arc::from([Arc::clone(&p0)]));
        let d_list = PublishedList::new(Arc::from([Arc::clone(&d0)]));
        let e_list1 = PublishedList::new(Arc::from([Arc::clone(&e0)]));

        let kept1 = engine
            .place(&epd_req(&p_list, &d_list, &e_list1, &classes, None))
            .expect("first placement fills prefill")
            .kept();
        drop(e_list1);
        assert_eq!(Arc::strong_count(&e0), 2);
        drop(e0);
        armed.store(true, SeqCst);

        let e1 = ready_worker(enc_url, MODEL);
        let e_list2 = PublishedList::new(Arc::from([e1]));
        let faulted = engine.place(&epd_req(
            &p_list,
            &d_list,
            &e_list2,
            &classes,
            arrival_encode,
        ));
        assert!(
            matches!(faulted, Err(Unplaced::Refused(DecisionRefused::Faulted))),
            "{label}: encoder drop panic must fault before filing a ticket, got {faulted:?}"
        );
        armed.store(false, SeqCst);
        assert!(
            fired.load(SeqCst),
            "{label}: encoder destructor must have fired"
        );

        let real = engine.place(&epd_req(&p_list, &d_list, &e_list2, &classes, None));
        let Err(Unplaced::Held(t_real)) = real else {
            panic!("{label}: size-one FIFO must remain empty (no orphan ticket), got {real:?}");
        };
        let (woke, waker) = in_flight::recording_waker();
        let mut cx = Context::from_waker(&waker);
        let mut turn = pin!(engine.turn(t_real));
        assert_eq!(turn.as_mut().poll(&mut cx), Poll::Pending);
        assert!(!woke.0.load(SeqCst));

        drop(kept1);
        assert!(
            woke.0.load(SeqCst),
            "{label}: releasing prefill must wake the real waiter, not an orphan ticket"
        );
        assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));

        engine.give_up(t_real, ReleaseReason::ClientGone);
        drop((p_list, d_list, e_list2));
    }
}

#[tokio::test]
async fn later_pool_join_panic_still_delivers_earlier_pool_capacity_wake() {
    use std::{
        future::Future,
        pin::pin,
        sync::atomic::{AtomicBool, Ordering::SeqCst},
        task::{Context, Poll},
    };

    use crate::{
        engine::{
            framework::admission::at_the_rebind, EncodeItems, EncodeLists, EncoderFacts, Identity,
        },
        store::EncodeHandoff,
    };

    const KEYS: [Identity<'static>; 1] = [Identity::hashed(1)];
    const ENC_FACTS: [EncoderFacts; 1] = [EncoderFacts {
        class: 1,
        handoff: EncodeHandoff::Rendezvous,
        references: false,
    }];
    const PREFILL_CLASSES: [u32; 1] = [1];
    fn epd_req<'a>(
        p: &'a PublishedList,
        d: &'a PublishedList,
        e: &'a PublishedList,
        classes: &'a PartnerClasses,
    ) -> PlaceRequest<'a> {
        let item = EncodeItems {
            keys: &KEYS,
            ..EncodeItems::default()
        };
        let lists = EncodeLists {
            pair: PairLists {
                prefill: p.lent(),
                decode: d.lent(),
                classes,
                admission: &Open,
                prefill_places: None,
                decode_places: None,
                prefill_stalled: &[],
                prefill_held: &[],
                decode_stalled: &[],
                decode_held: &[],
            },
            encoders: e.lent(),
            encoders_places: None,
            encoders_stalled: &[],
            encoders_held: &[],
            facts: &ENC_FACTS,
            prefill_classes: &PREFILL_CLASSES,
            prepared_input: false,
        };
        PlaceRequest {
            encode: Some(item),
            ..request(-100, 0, None, WorkerLists::Encode(lists))
        }
    }

    let classes = PartnerClasses::number(1, [&[0_u32][..]]);
    let load_limits = json!({
        "prefill": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [{ "limit": 10, "metrics": [{ "name": "sent.requests" }] }],
        "encode": [{ "limit": 4, "metrics": [{ "name": "load.queued" }] }],
    });
    let presets =
        PolicySpec::epd_presets("round_robin", "round_robin", "round_robin").expect("epd presets");
    let engine = hosted(&holding(presets, 1, load_limits, 8));

    let p0 = ready_worker("http://pool-panic-p0:8000", MODEL);
    let d0 = ready_worker("http://pool-panic-d0:8000", MODEL);
    let enc_url = "http://pool-panic-e0:8000";
    let e0 = ready_worker(enc_url, MODEL);
    let p_list1 = PublishedList::new(Arc::from([Arc::clone(&p0)]));
    let d_list = PublishedList::new(Arc::from([Arc::clone(&d0)]));
    let e_list1 = PublishedList::new(Arc::from([Arc::clone(&e0)]));

    let kept1 = engine
        .place(&epd_req(&p_list1, &d_list, &e_list1, &classes))
        .expect("first placement fills prefill")
        .kept();
    let Err(Unplaced::Held(t1)) = engine.place(&epd_req(&p_list1, &d_list, &e_list1, &classes))
    else {
        panic!("second request must queue behind full prefill");
    };

    let (woke1, waker1) = in_flight::recording_waker();
    let mut cx1 = Context::from_waker(&waker1);
    let mut turn1 = pin!(engine.turn(t1));
    assert_eq!(turn1.as_mut().poll(&mut cx1), Poll::Pending);
    assert!(!woke1.0.load(SeqCst));

    drop(p_list1);
    let p1 = ready_worker("http://pool-panic-p1:8000", MODEL);
    let p_list2 = PublishedList::new(Arc::from([Arc::clone(&p1)]));
    let e1 = ready_worker(enc_url, MODEL);
    let e_list2 = PublishedList::new(Arc::from([e1]));

    let panicked = Arc::new(AtomicBool::new(false));
    let panicked_cb = Arc::clone(&panicked);
    let _hook = at_the_rebind(move |_| {
        panicked_cb.store(true, SeqCst);
        panic!("simulated encoder metadata panic");
    });

    let faulted = engine.place(&epd_req(&p_list2, &d_list, &e_list2, &classes));
    assert!(
        matches!(faulted, Err(Unplaced::Refused(DecisionRefused::Faulted))),
        "encoder join panic must return Faulted, got {faulted:?}"
    );
    assert!(
        panicked.load(SeqCst),
        "encoder rebind hook must have panicked"
    );

    assert!(
        woke1.0.load(SeqCst),
        "earlier pool reopening must still wake FIFO waiter immediately on later pool panic"
    );
    assert_eq!(turn1.as_mut().poll(&mut cx1), Poll::Ready(Turn::Now));

    let placed1 = engine
        .place(&PlaceRequest {
            ticket: Some(t1),
            ..epd_req(&p_list2, &d_list, &e_list1, &classes)
        })
        .expect("woken waiter places on the idle replacement prefill")
        .kept();
    drop((kept1, placed1, p_list2, d_list, e_list1, e_list2));

    // Also verify warm pool 0 + cold pool 1 reopening + panicking cold pool 2.
    let decode_limits = json!({
        "prefill": [{ "limit": 10, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }],
        "encode": [{ "limit": 4, "metrics": [{ "name": "load.queued" }] }],
    });
    let presets2 =
        PolicySpec::epd_presets("round_robin", "round_robin", "round_robin").expect("epd presets");
    let engine2 = hosted(&holding(presets2, 1, decode_limits, 8));
    let p_warm = PublishedList::new(Arc::from([ready_worker(
        "http://pool-panic-warm-p:8000",
        MODEL,
    )]));
    let d_list1 = PublishedList::new(Arc::from([ready_worker(
        "http://pool-panic-d1:8000",
        MODEL,
    )]));
    let enc_url2 = "http://pool-panic-e1:8000";
    let e_warm = PublishedList::new(Arc::from([ready_worker(enc_url2, MODEL)]));
    let kept2 = engine2
        .place(&epd_req(&p_warm, &d_list1, &e_warm, &classes))
        .expect("first placement fills decode")
        .kept();
    let Err(Unplaced::Held(t2)) = engine2.place(&epd_req(&p_warm, &d_list1, &e_warm, &classes))
    else {
        panic!("second request must queue behind full decode");
    };
    let (woke2, waker2) = in_flight::recording_waker();
    let mut cx2 = Context::from_waker(&waker2);
    let mut turn2 = pin!(engine2.turn(t2));
    assert_eq!(turn2.as_mut().poll(&mut cx2), Poll::Pending);
    drop(d_list1);
    let d_list2 = PublishedList::new(Arc::from([ready_worker(
        "http://pool-panic-d2:8000",
        MODEL,
    )]));
    let e_panic = PublishedList::new(Arc::from([ready_worker(enc_url2, MODEL)]));
    let _hook2 = at_the_rebind(move |_| panic!("simulated encoder panic after cold decode"));
    let faulted2 = engine2.place(&epd_req(&p_warm, &d_list2, &e_panic, &classes));
    assert!(matches!(
        faulted2,
        Err(Unplaced::Refused(DecisionRefused::Faulted))
    ));
    assert!(
        woke2.0.load(SeqCst),
        "cold decode reopening behind warm prefill must still wake FIFO waiter on encoder panic"
    );
    assert_eq!(turn2.as_mut().poll(&mut cx2), Poll::Ready(Turn::Now));
    engine2.give_up(t2, ReleaseReason::ClientGone);
    drop((kept2, p_warm, d_list2, e_warm, e_panic));
}

#[tokio::test]
async fn persistently_panicking_automatic_rebind_does_not_block_other_model_join_or_ticket_sweep() {
    use std::{
        future::Future,
        pin::pin,
        sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst},
        task::{Context, Poll},
        time::Duration,
    };

    use crate::engine::framework::admission::on_join_runtime_state;

    let mut doc = stock("round_robin");
    doc.generation = 1;
    let adm_a: Admission = serde_json::from_value(json!({
        "load_limits": { "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }] },
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 4, "timeout_ms": 100 }],
        },
    }))
    .expect("adm_a");
    let adm_c: Admission = serde_json::from_value(json!({
        "load_limits": { "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] },
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 4, "timeout_ms": 100 }],
        },
    }))
    .expect("adm_c");
    doc.admissions.insert("adm_a".to_owned(), adm_a);
    doc.admissions.insert("adm_c".to_owned(), adm_c);
    doc.bindings[0].matcher.model = MODEL.to_owned();
    doc.bindings[0].admission = Some("adm_a".to_owned());
    let mut binding_c = doc.bindings[0].clone();
    binding_c.matcher.model = "model-c".to_owned();
    binding_c.admission = Some("adm_c".to_owned());
    doc.bindings.push(binding_c);
    let engine = in_flight::counting_hosted(&doc);

    let url_ab = "http://rebind-iso-ab:8000";
    let w_b = ready_worker(url_ab, MODEL);
    let list_b = PublishedList::new(Arc::from([Arc::clone(&w_b)]));
    drop(
        engine
            .place(&request(-100, 0, None, WorkerLists::Single(list_b.lent())))
            .expect("register B"),
    );

    let w_a = ready_worker(url_ab, MODEL);
    let list_a = PublishedList::new(Arc::from([w_a]));
    drop(
        engine
            .place(&request(-100, 0, None, WorkerLists::Single(list_a.lent())))
            .expect("bind A at same URL and rank"),
    );
    drop(list_a);

    let w_b_addr = (&*w_b as *const dyn Worker as *const ()).addr();
    let panic_on = Arc::new(AtomicBool::new(true));
    let panics = Arc::new(AtomicUsize::new(0));
    let panic_on_cb = Arc::clone(&panic_on);
    let panics_cb = Arc::clone(&panics);
    let _hook = on_join_runtime_state(move |worker| {
        let addr = (worker as *const dyn Worker as *const ()).addr();
        if addr == w_b_addr && panic_on_cb.load(SeqCst) {
            panics_cb.fetch_add(1, SeqCst);
            panic!("simulated persistent runtime_state panic on B");
        }
    });

    let w_c = ready_worker("http://rebind-iso-c:8000", "model-c");
    let w_c2 = ready_worker("http://rebind-iso-c2:8000", "model-c");
    w_c2.set_status(WorkerStatus::NotReady);
    let list_c = PublishedList::new(Arc::from([w_c, Arc::clone(&w_c2)]));
    let req_c = PlaceRequest {
        priority: -100,
        ..PlaceRequest::of("model-c", WorkerLists::Single(list_c.lent()))
    };

    let (kept_c, log_output) = {
        let mut kept_c = None;
        let out = logged(|| {
            let placed_c = engine
                .place(&req_c)
                .expect("unrelated model join must succeed despite failing automatic rebind")
                .kept();
            assert_eq!(
                panics.load(SeqCst),
                1,
                "first failing automatic rebind caught"
            );
            assert_eq!(
                engine.upkeep_faults(),
                1,
                "first isolated automatic rebind failure must count one upkeep fault"
            );
            assert_eq!(
                engine.faults(),
                0,
                "isolated automatic rebind failure must not count as a decision fault"
            );

            let Err(Unplaced::Held(t_c)) = engine.place(&req_c) else {
                panic!("sync_senders must publish model-c so second request queues behind sent.requests = 1");
            };
            let (woke_c, waker_c) = in_flight::recording_waker();
            let mut cx_c = Context::from_waker(&waker_c);
            let mut turn_c = pin!(engine.turn(t_c));
            assert_eq!(turn_c.as_mut().poll(&mut cx_c), Poll::Pending);
            assert!(!woke_c.0.load(SeqCst));

            w_c2.set_status(WorkerStatus::Ready);
            assert!(!woke_c.0.load(SeqCst));
            engine.upkeep(Instant::now() + Duration::from_secs(1));
            assert_eq!(
                panics.load(SeqCst),
                2,
                "failed key must be preserved and retried on upkeep sweep"
            );
            assert_eq!(
                engine.upkeep_faults(),
                2,
                "each isolated automatic rebind failure must count an upkeep fault"
            );
            assert!(
                woke_c.0.load(SeqCst),
                "upkeep must still reach tickets.sweep and wake waiting ticket"
            );
            assert_eq!(turn_c.as_mut().poll(&mut cx_c), Poll::Ready(Turn::Now));
            engine.give_up(t_c, ReleaseReason::ClientGone);
            kept_c = Some(placed_c);
        });
        (kept_c, out)
    };

    let warns = log_output
        .lines()
        .filter(|line| line.contains("automatic rebind panicked"))
        .count();
    assert_eq!(
        warns, 1,
        "repeated automatic rebind panics must warn once per episode: {log_output}"
    );

    panic_on.store(false, SeqCst);
    engine.upkeep(Instant::now() + Duration::from_secs(6));
    assert_eq!(
        engine.upkeep_faults(),
        2,
        "recovered rebind must not add an upkeep fault"
    );
    let raw_guard = WorkerLoadGuard::with_key(Arc::clone(&w_b), None);
    let Err(Unplaced::Held(t_b)) =
        engine.place(&request(-100, 0, None, WorkerLists::Single(list_b.lent())))
    else {
        panic!("after B stops panicking, retry must rebind B and attach its in_flight observer");
    };
    let (woke_b, waker_b) = in_flight::recording_waker();
    let mut cx_b = Context::from_waker(&waker_b);
    let mut turn_b = pin!(engine.turn(t_b));
    assert_eq!(turn_b.as_mut().poll(&mut cx_b), Poll::Pending);
    assert!(!woke_b.0.load(SeqCst));

    drop(raw_guard);
    assert!(
        woke_b.0.load(SeqCst),
        "dropping B's raw load guard must synchronously wake the waiter via B's rebound observer"
    );
    assert_eq!(turn_b.as_mut().poll(&mut cx_b), Poll::Ready(Turn::Now));

    engine.give_up(t_b, ReleaseReason::ClientGone);
    drop((kept_c, list_b, list_c));
}

#[tokio::test]
async fn failed_automatic_rebind_preserves_parked_unsent_booking_across_survivor_drop() {
    use std::{
        future::Future,
        pin::pin,
        sync::atomic::{AtomicBool, Ordering::SeqCst},
        task::{Context, Poll},
        time::Duration,
    };

    use crate::engine::framework::admission::at_the_rebind;

    let load_limits = json!({
        "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }],
    });
    let engine = hosted(&holding(stock("round_robin"), 1, load_limits, 4));
    let url_ab = "http://rebind-park-preserve:8000";

    // Case 1: B's rebind panics during sweep, then B's last slice drops and sweep runs again.
    let w_b = ready_worker(url_ab, MODEL);
    let list_b = PublishedList::new(Arc::from([Arc::clone(&w_b)]));
    drop(
        engine
            .place(&request(-100, 0, None, WorkerLists::Single(list_b.lent())))
            .expect("register B"),
    );

    let w_a = ready_worker(url_ab, MODEL);
    let slice_a: Arc<[Arc<dyn Worker>]> = Arc::from([Arc::clone(&w_a)]);
    let list_a = PublishedList::new(Arc::clone(&slice_a));
    let kept_a = engine
        .place(&request(-100, 0, None, WorkerLists::Single(list_a.lent())))
        .expect("book A")
        .kept();
    drop(list_a);

    let fired = Arc::new(AtomicBool::new(false));
    let fired_cb = Arc::clone(&fired);
    let _hook = at_the_rebind(move |_| {
        fired_cb.store(true, SeqCst);
        panic!("simulated rebind panic on B");
    });
    engine.upkeep(Instant::now() + Duration::from_secs(1));
    assert!(fired.load(SeqCst), "automatic rebind panic must fire");
    drop(_hook);

    drop(list_b);
    engine.upkeep(Instant::now() + Duration::from_secs(2));

    let list_a2 = PublishedList::new(Arc::clone(&slice_a));
    let Err(Unplaced::Held(t2)) =
        engine.place(&request(-100, 0, None, WorkerLists::Single(list_a2.lent())))
    else {
        panic!("republishing A after failed rebind and B drop must hold second pick");
    };
    let (woke2, waker2) = in_flight::recording_waker();
    let mut cx2 = Context::from_waker(&waker2);
    let mut turn2 = pin!(engine.turn(t2));
    assert_eq!(turn2.as_mut().poll(&mut cx2), Poll::Pending);
    assert!(!woke2.0.load(SeqCst));

    drop(kept_a);
    assert!(
        woke2.0.load(SeqCst),
        "dropping A's original booking must synchronously wake the held pick"
    );
    assert_eq!(turn2.as_mut().poll(&mut cx2), Poll::Ready(Turn::Now));
    engine.give_up(t2, ReleaseReason::ClientGone);

    // Case 2: Republishing A while B is still live and panicking must also revive A's booking.
    let w_b2 = ready_worker(url_ab, MODEL);
    let list_b2 = PublishedList::new(Arc::from([Arc::clone(&w_b2)]));
    drop(
        engine
            .place(&request(-100, 0, None, WorkerLists::Single(list_b2.lent())))
            .expect("register B2"),
    );
    drop(list_a2);
    let list_a3 = PublishedList::new(Arc::clone(&slice_a));
    let kept_a3 = engine
        .place(&request(-100, 0, None, WorkerLists::Single(list_a3.lent())))
        .expect("book A again")
        .kept();
    drop(list_a3);

    fired.store(false, SeqCst);
    let fired2_cb = Arc::clone(&fired);
    let _hook2 = at_the_rebind(move |_| {
        fired2_cb.store(true, SeqCst);
        panic!("simulated second rebind panic on B2");
    });
    engine.upkeep(Instant::now() + Duration::from_secs(3));
    assert!(
        fired.load(SeqCst),
        "second automatic rebind panic must fire"
    );
    drop(_hook2);
    let list_a4 = PublishedList::new(Arc::clone(&slice_a));
    let Err(Unplaced::Held(t4)) =
        engine.place(&request(-100, 0, None, WorkerLists::Single(list_a4.lent())))
    else {
        panic!("republishing A while B still stands in failed state must hold second pick");
    };
    let (woke4, waker4) = in_flight::recording_waker();
    let mut cx4 = Context::from_waker(&waker4);
    let mut turn4 = pin!(engine.turn(t4));
    assert_eq!(turn4.as_mut().poll(&mut cx4), Poll::Pending);
    assert!(!woke4.0.load(SeqCst));

    drop(kept_a3);
    assert!(
        woke4.0.load(SeqCst),
        "dropping A's booking after republish during failed rebind must wake held pick"
    );
    assert_eq!(turn4.as_mut().poll(&mut cx4), Poll::Ready(Turn::Now));
    engine.give_up(t4, ReleaseReason::ClientGone);
    drop((list_b2, list_a4));
}

#[tokio::test]
async fn failed_automatic_rebind_excludes_expired_worker_from_capacity_until_reconciled() {
    use std::{
        future::Future,
        pin::pin,
        sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst},
        task::{Context, Poll},
        time::Duration,
    };

    use crate::engine::framework::admission::on_join_runtime_state;

    let mut doc = stock("round_robin");
    doc.generation = 1;
    let adm: Admission = serde_json::from_value(json!({
        "load_limits": { "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }] },
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 4, "timeout_ms": 5000 }],
        },
    }))
    .expect("adm");
    doc.admissions.insert("adm".to_owned(), adm);
    doc.bindings[0].matcher.model = MODEL.to_owned();
    doc.bindings[0].admission = Some("adm".to_owned());
    let engine = in_flight::counting_hosted(&doc);

    let url_ab = "http://rebind-cap-excl:8000";
    let w_b = ready_worker(url_ab, MODEL);
    let list_b = PublishedList::new(Arc::from([Arc::clone(&w_b)]));
    drop(
        engine
            .place(&request(-100, 0, None, WorkerLists::Single(list_b.lent())))
            .expect("register B"),
    );

    let raw_guard = WorkerLoadGuard::with_key(Arc::clone(&w_b), None);
    let Err(Unplaced::Held(t1)) =
        engine.place(&request(-100, 0, None, WorkerLists::Single(list_b.lent())))
    else {
        panic!("waiter must queue behind full B");
    };
    let (woke1, waker1) = in_flight::recording_waker();
    let mut cx1 = Context::from_waker(&waker1);
    let mut turn1 = pin!(engine.turn(t1));
    assert_eq!(turn1.as_mut().poll(&mut cx1), Poll::Pending);
    assert!(!woke1.0.load(SeqCst));

    let w_a = ready_worker(url_ab, MODEL);
    w_a.set_status(WorkerStatus::NotReady);
    let list_a = PublishedList::new(Arc::from([Arc::clone(&w_a)]));
    if let Err(Unplaced::Held(t_a)) =
        engine.place(&request(-100, 0, None, WorkerLists::Single(list_a.lent())))
    {
        engine.give_up(t_a, ReleaseReason::ClientGone);
    }
    drop(list_a);
    w_a.set_status(WorkerStatus::Ready);

    let w_b_addr = (&*w_b as *const dyn Worker as *const ()).addr();
    let panic_on = Arc::new(AtomicBool::new(true));
    let panics = Arc::new(AtomicUsize::new(0));
    let panic_on_cb = Arc::clone(&panic_on);
    let panics_cb = Arc::clone(&panics);
    let _hook = on_join_runtime_state(move |worker| {
        let addr = (worker as *const dyn Worker as *const ()).addr();
        if addr == w_b_addr && panic_on_cb.load(SeqCst) {
            panics_cb.fetch_add(1, SeqCst);
            panic!("simulated runtime_state panic on B");
        }
    });

    engine.upkeep(Instant::now() + Duration::from_secs(1));
    assert_eq!(panics.load(SeqCst), 1, "automatic rebind must attempt B");
    assert!(
        !woke1.0.load(SeqCst),
        "failed rebind must not grant FIFO turn against expired A's capacity while B is full"
    );
    assert_eq!(
        turn1.as_mut().poll(&mut cx1),
        Poll::Pending,
        "FIFO waiter must remain pending while failed rebind excludes expired A"
    );

    let mut reported_workers = None;
    engine.admission_load_limits(|use_row| {
        reported_workers = Some(use_row.workers);
    });
    assert_eq!(
        reported_workers,
        Some(0),
        "suspended binding must be excluded from capacity accounting"
    );

    panic_on.store(false, SeqCst);
    engine.upkeep(Instant::now() + Duration::from_secs(2));
    assert!(
        !woke1.0.load(SeqCst),
        "reconciled full B must keep FIFO waiter pending"
    );
    assert_eq!(turn1.as_mut().poll(&mut cx1), Poll::Pending);

    drop(raw_guard);
    assert!(
        woke1.0.load(SeqCst),
        "releasing B's load after reconciliation must synchronously wake the waiter"
    );
    assert_eq!(turn1.as_mut().poll(&mut cx1), Poll::Ready(Turn::Now));

    engine.give_up(t1, ReleaseReason::ClientGone);
    drop(list_b);
}

#[test]
fn rebind_and_load_panic_payload_destructors_reentering_admission_load_limits_do_not_deadlock() {
    use std::{
        panic::panic_any,
        sync::{
            atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst},
            mpsc,
        },
        time::Duration,
    };

    use crate::engine::framework::admission::{at_the_rebind, on_worker_load};

    struct ReentrantPayload {
        engine: &'static InProcess,
        drops: Arc<AtomicUsize>,
    }

    impl Drop for ReentrantPayload {
        fn drop(&mut self) {
            self.engine.admission_load_limits(|_| {});
            self.drops.fetch_add(1, SeqCst);
        }
    }

    fn run_bounded(label: &str, f: impl FnOnce() + Send + 'static) {
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            f();
            let _ = tx.send(());
        });
        rx.recv_timeout(Duration::from_secs(2))
            .unwrap_or_else(|_| panic!("{label}: payload destructor deadlocked under kept"));
    }

    // (a) Automatic rebind panic payload dropping under `swept`.
    {
        let load_limits = json!({
            "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }],
        });
        let engine = hosted(&holding(stock("round_robin"), 1, load_limits, 4));
        let url_ab = "http://rebind-deadlock-ab:8000";
        let w_b = ready_worker(url_ab, MODEL);
        let list_b = PublishedList::new(Arc::from([Arc::clone(&w_b)]));
        drop(
            engine
                .place(&request(-100, 0, None, WorkerLists::Single(list_b.lent())))
                .expect("register B"),
        );
        let w_a = ready_worker(url_ab, MODEL);
        let list_a = PublishedList::new(Arc::from([w_a]));
        drop(
            engine
                .place(&request(-100, 0, None, WorkerLists::Single(list_a.lent())))
                .expect("bind A"),
        );
        drop(list_a);

        let drops = Arc::new(AtomicUsize::new(0));
        let drops_cb = Arc::clone(&drops);
        run_bounded("rebind_failed", move || {
            let _keep_b = list_b;
            let _hook = at_the_rebind(move |_| {
                panic_any(ReentrantPayload {
                    engine,
                    drops: Arc::clone(&drops_cb),
                });
            });
            engine.upkeep(Instant::now() + Duration::from_secs(1));
        });
        assert_eq!(drops.load(SeqCst), 1, "rebind payload destructor must run");
    }

    // (b) Restate `worker.load()` panic payload (`unread`) dropping under `swept`.
    {
        let load_limits = json!({
            "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }],
        });
        let engine = in_flight::counting_hosted(&holding(stock("round_robin"), 1, load_limits, 4));
        let w = ready_worker("http://restate-deadlock:8000", MODEL);
        let list = PublishedList::new(Arc::from([Arc::clone(&w)]));
        drop(
            engine
                .place(&request(-100, 0, None, WorkerLists::Single(list.lent())))
                .expect("register worker"),
        );

        let drops = Arc::new(AtomicUsize::new(0));
        let drops_cb = Arc::clone(&drops);
        let armed = Arc::new(AtomicBool::new(true));
        let armed_cb = Arc::clone(&armed);
        run_bounded("unread", move || {
            let _keep = list;
            let _hook = on_worker_load(move |_| {
                if armed_cb.swap(false, SeqCst) {
                    panic_any(ReentrantPayload {
                        engine,
                        drops: Arc::clone(&drops_cb),
                    });
                }
            });
            engine.upkeep(Instant::now() + Duration::from_secs(1));
        });
        assert_eq!(drops.load(SeqCst), 1, "unread payload destructor must run");
    }

    // (c) Usage scrape `worker.load()` panic payload (`usage_unread`) under `admission_load_limits`.
    {
        let load_limits = json!({
            "single": [{ "limit": 1, "metrics": [{ "name": "candidate.in_flight" }] }],
        });
        let engine = in_flight::counting_hosted(&holding(stock("round_robin"), 1, load_limits, 4));
        let w = ready_worker("http://usage-deadlock:8000", MODEL);
        let list = PublishedList::new(Arc::from([Arc::clone(&w)]));
        drop(
            engine
                .place(&request(-100, 0, None, WorkerLists::Single(list.lent())))
                .expect("register worker"),
        );

        let drops = Arc::new(AtomicUsize::new(0));
        let drops_cb = Arc::clone(&drops);
        let armed = Arc::new(AtomicBool::new(true));
        let armed_cb = Arc::clone(&armed);
        run_bounded("usage_unread", move || {
            let _keep = list;
            let _hook = on_worker_load(move |_| {
                if armed_cb.swap(false, SeqCst) {
                    panic_any(ReentrantPayload {
                        engine,
                        drops: Arc::clone(&drops_cb),
                    });
                }
            });
            engine.admission_load_limits(|_| {});
        });
        assert_eq!(
            drops.load(SeqCst),
            1,
            "usage_unread payload destructor must run"
        );
    }
}

#[test]
fn no_item_epd_placement_catches_cold_list_metadata_panic_as_faulted() {
    use std::panic::{catch_unwind, AssertUnwindSafe};

    use crate::{
        engine::{in_process::LentList, view::FixedFacts, EncodeLists, EncoderFacts, ListCell},
        store::EncodeHandoff,
    };

    const ENC_FACTS: [EncoderFacts; 1] = [EncoderFacts {
        class: 1,
        handoff: EncodeHandoff::Rendezvous,
        references: false,
    }];
    const PREFILL_CLASSES: [u32; 1] = [1];

    let classes = PartnerClasses::number(1, [&[0_u32][..]]);
    let load_limits = json!({
        "prefill": [{ "limit": 10, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [{ "limit": 10, "metrics": [{ "name": "sent.requests" }] }],
        "encode": [{ "limit": 4, "metrics": [{ "name": "load.queued" }] }],
    });
    let presets =
        PolicySpec::epd_presets("round_robin", "round_robin", "round_robin").expect("epd presets");
    let engine = hosted(&holding(presets, 1, load_limits, 4));

    let p_workers: Arc<[Arc<dyn Worker>]> =
        Arc::from([ready_worker("http://epd-cold-p0:8000", MODEL)]);
    let d_workers: Arc<[Arc<dyn Worker>]> =
        Arc::from([ready_worker("http://epd-cold-d0:8000", MODEL)]);
    let e_workers: Arc<[Arc<dyn Worker>]> =
        Arc::from([ready_worker("http://epd-cold-e0:8000", MODEL)]);
    let p_warm = PublishedList::new(Arc::clone(&p_workers));
    let d_warm = PublishedList::new(Arc::clone(&d_workers));
    let e_warm = PublishedList::new(Arc::clone(&e_workers));

    fn make_req<'a>(
        classes: &'a PartnerClasses,
        prefill: LentList<'a>,
        decode: LentList<'a>,
        encoders: LentList<'a>,
    ) -> PlaceRequest<'a> {
        let lists = EncodeLists {
            pair: PairLists {
                prefill,
                decode,
                classes,
                admission: &Open,
                prefill_places: None,
                decode_places: None,
                prefill_stalled: &[],
                prefill_held: &[],
                decode_stalled: &[],
                decode_held: &[],
            },
            encoders,
            encoders_places: None,
            encoders_stalled: &[],
            encoders_held: &[],
            facts: &ENC_FACTS,
            prefill_classes: &PREFILL_CLASSES,
            prepared_input: false,
        };
        PlaceRequest {
            encode: None,
            ..request(-100, 0, None, WorkerLists::Encode(lists))
        }
    }

    drop(
        engine
            .place(&make_req(
                &classes,
                p_warm.lent(),
                d_warm.lent(),
                e_warm.lent(),
            ))
            .expect("warm baseline succeeds"),
    );
    assert_eq!(engine.faults(), 0);

    let short: [FixedFacts; 0] = [];
    for (idx, side) in ["decode", "encoders", "prefill"].into_iter().enumerate() {
        let cold = ListCell::default();
        let req = match idx {
            0 => make_req(
                &classes,
                p_warm.lent(),
                LentList {
                    workers: &d_workers,
                    cell: &cold,
                    facts: Some(&short),
                },
                e_warm.lent(),
            ),
            1 => make_req(
                &classes,
                p_warm.lent(),
                d_warm.lent(),
                LentList {
                    workers: &e_workers,
                    cell: &cold,
                    facts: Some(&short),
                },
            ),
            _ => make_req(
                &classes,
                LentList {
                    workers: &p_workers,
                    cell: &cold,
                    facts: Some(&short),
                },
                d_warm.lent(),
                e_warm.lent(),
            ),
        };
        let outcome = catch_unwind(AssertUnwindSafe(|| engine.place(&req)));
        assert!(
            matches!(
                outcome,
                Ok(Err(Unplaced::Refused(DecisionRefused::Faulted)))
            ),
            "cold {side} list panic must return Faulted instead of unwinding"
        );
        assert_eq!(
            engine.faults(),
            (idx + 1) as u64,
            "cold {side} list fault must increment engine faults"
        );
    }

    // Host rule panics inside `pair::place` must still propagate without counting an engine fault.
    let faults_before = engine.faults();
    let panicking_admits = |_: &dyn Worker| -> bool { panic!("host admits rule panic") };
    let req_with_host_panic = PlaceRequest {
        admits: Some(&panicking_admits),
        ..make_req(&classes, p_warm.lent(), d_warm.lent(), e_warm.lent())
    };
    let propagated = catch_unwind(AssertUnwindSafe(|| engine.place(&req_with_host_panic)));
    assert!(
        propagated.is_err(),
        "host admits panic inside pair::place must propagate outside asked_then_paired's catch"
    );
    assert_eq!(
        engine.faults(),
        faults_before,
        "propagated host rule panic must not count as an engine fault"
    );
}

#[test]
fn automatic_rebind_panic_logs_worker_id_and_rank_without_calling_worker() {
    use std::time::Duration;

    use crate::engine::{framework::admission::at_the_rebind, records::worker_id};

    let load_limits = json!({
        "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }],
    });
    let engine = hosted(&holding(stock("round_robin"), 1, load_limits, 4));

    let url_ab = "http://rebind-warn-host:8000";
    let build_ranked = || -> Arc<dyn Worker> {
        let mut spec = WorkerSpec::new(url_ab);
        spec.models = vec![smg_worker::model_card::ModelCard::new(MODEL)].into();
        let worker = <BasicWorkerBuilder>::from_spec(spec)
            .worker_type(WorkerType::Regular)
            .dp_config(3, 4)
            .health_config(no_health_check())
            .build();
        worker.set_status(WorkerStatus::Ready);
        Arc::new(worker)
    };
    let w_b = build_ranked();
    let list_b = PublishedList::new(Arc::from([Arc::clone(&w_b)]));
    drop(
        engine
            .place(&request(-100, 0, None, WorkerLists::Single(list_b.lent())))
            .expect("register B"),
    );

    let w_a = build_ranked();
    let list_a = PublishedList::new(Arc::from([w_a]));
    drop(
        engine
            .place(&request(-100, 0, None, WorkerLists::Single(list_a.lent())))
            .expect("bind A"),
    );
    drop(list_a);

    let expected_id = format!("worker_id={}", worker_id(&*w_b).0);
    let _hook = at_the_rebind(move |_| {
        panic!("simulated persistent metadata panic on B");
    });

    let first_log = logged(|| {
        engine.upkeep(Instant::now() + Duration::from_secs(1));
    });
    let warns: Vec<_> = first_log
        .lines()
        .filter(|line| line.contains("automatic rebind panicked"))
        .collect();
    assert_eq!(
        warns.len(),
        1,
        "first automatic rebind failure must emit one warning: {first_log}"
    );
    assert!(
        warns[0].contains(&expected_id) && warns[0].contains("rank=3"),
        "warning must log worker_id and rank: {}",
        warns[0]
    );
    assert!(
        !warns[0].contains("rebind-warn-host"),
        "warning must not call the failing worker for its URL: {}",
        warns[0]
    );

    let second_log = logged(|| {
        engine.upkeep(Instant::now() + Duration::from_secs(2));
    });
    assert_eq!(
        second_log
            .lines()
            .filter(|line| line.contains("automatic rebind panicked"))
            .count(),
        0,
        "subsequent failures in the same episode must stay rate-limited: {second_log}"
    );
    drop(list_b);
}

#[tokio::test]
async fn a_worker_read_panic_in_restate_counts_upkeep_fault_publishes_latch_and_runs_tickets_sweep()
{
    use std::{
        pin::pin,
        sync::atomic::{AtomicU8, Ordering::SeqCst},
        task::{Context, Poll, Waker},
        time::Duration,
    };

    use smg_worker::{
        identity::basic::ConnectionMode,
        load::state::{one_rank_load_reqs_only, LoadSnapshot},
        model_card::ModelCard,
        test_support::{
            panicking_reads, PANIC_METADATA, PANIC_ROUTING_STATE, PANIC_STATUS, PANIC_URL,
        },
    };

    fn poll_once<F: std::future::Future>(fut: std::pin::Pin<&mut F>) -> Poll<F::Output> {
        let mut cx = Context::from_waker(Waker::noop());
        fut.poll(&mut cx)
    }
    let snapshot = |entries: &[(usize, i32)], at: Instant| {
        let reports = entries.iter().map(|&(place, running)| {
            let mut report = one_rank_load_reqs_only(0, 0.0, 0.0);
            report.sampled_at = Some(at);
            report.loads[0].num_running_reqs = running;
            report.loads[0].max_running_requests = 0;
            (url(place), report)
        });
        LoadSnapshot::from_loads_for_test(reports.collect())
    };
    let load_limits = json!({ "single": [{
        "limit": "load.max_running",
        "metrics": [{ "name": "load.running" }, { "name": "sent.requests" }],
        "reopen_at_percent": 50,
    }] });

    for panic_bit in [PANIC_URL, PANIC_ROUTING_STATE, PANIC_STATUS, PANIC_METADATA] {
        for panicker in [0_usize, 1] {
            let other = 1 - panicker;
            let engine = hosted(&holding(stock("round_robin"), 1, load_limits.clone(), 8));
            let masks = [Arc::new(AtomicU8::new(0)), Arc::new(AtomicU8::new(0))];
            let workers: Arc<[Arc<dyn Worker>]> = (0..2)
                .map(|at| {
                    let w = <BasicWorkerBuilder>::new(url(at))
                        .worker_type(WorkerType::Regular)
                        .connection_mode(ConnectionMode::Http)
                        .model(ModelCard::new(MODEL))
                        .health_config(no_health_check())
                        .label("max_running_requests", "4")
                        .build();
                    w.set_status(WorkerStatus::Ready);
                    panicking_reads(Arc::new(w), Arc::clone(&masks[at]))
                })
                .collect();
            let members = PublishedList::new(Arc::clone(&workers));
            let place = |ticket: Option<Ticket>| {
                let req = request(-100, 0, ticket, WorkerLists::Single(members.lent()));
                engine.place(&req)
            };

            let t0 = Instant::now();
            engine.reported(&snapshot(&[(0, 4), (1, 4)], t0), t0);
            let Err(Unplaced::Held(ticket1)) = place(None).map(|_| ()) else {
                panic!("bit={panic_bit} panicker={panicker}: both workers must hold at 4/4");
            };
            if panic_bit == PANIC_STATUS {
                workers[panicker].set_status(WorkerStatus::NotReady);
            }

            // Publication pass: panicker faults, other worker opens, latch publishes, ticket1 wakes.
            let t1 = t0 + Duration::from_millis(50);
            let open_other = snapshot(&[(panicker, 4), (other, 0)], t1);
            let before_pub = engine.upkeep_faults();
            masks[panicker].store(panic_bit, SeqCst);
            engine.reported(&open_other, t1);
            assert_eq!(
                engine.upkeep_faults(),
                before_pub + 1,
                "bit={panic_bit} panicker={panicker}: publication panic must count one upkeep fault"
            );
            assert_eq!(engine.faults(), 0, "no decision fault");
            let wait1 = pin!(engine.turn(ticket1));
            assert_eq!(
                poll_once(wait1),
                Poll::Ready(Turn::Now),
                "bit={panic_bit} panicker={panicker}: publication must publish latch and wake ticket"
            );

            // End ticket1's turn, close `other` via NotReady, enqueue ticket2, then sweep `other` Ready.
            masks[panicker].store(0, SeqCst);
            drop(place(Some(ticket1)).expect("turned request places on open other worker"));
            if panic_bit == PANIC_URL {
                // `url()` on sweep is only read by `warn_of_no_window` (tested below).
                continue;
            }
            let t2 = t1 + Duration::from_millis(50);
            workers[other].set_status(WorkerStatus::NotReady);
            engine.upkeep(t2);
            let Err(Unplaced::Held(ticket2)) = place(None).map(|_| ()) else {
                panic!("bit={panic_bit} panicker={panicker}: both workers must hold again");
            };

            workers[other].set_status(WorkerStatus::Ready);
            let before_sweep = engine.upkeep_faults();
            masks[panicker].store(panic_bit, SeqCst);
            engine.upkeep(t2 + Duration::from_secs(1));
            assert_eq!(
                engine.upkeep_faults(),
                before_sweep + 1,
                "bit={panic_bit} panicker={panicker}: sweep panic must count one upkeep fault"
            );
            assert_eq!(engine.faults(), 0, "no decision fault on sweep");
            let wait2 = pin!(engine.turn(ticket2));
            assert_eq!(
                poll_once(wait2),
                Poll::Ready(Turn::Now),
                "bit={panic_bit} panicker={panicker}: sweep must restate other, publish latch, and run tickets.sweep"
            );
            masks[panicker].store(0, SeqCst);
            drop(place(Some(ticket2)).expect("second turned request places on other worker"));
        }
    }

    // Sweep pass with `url()` panicking in `warn_of_no_window` still runs `tickets.sweep`.
    let no_window_limits = json!({ "single": [{
        "limit": "load.max_running",
        "metrics": [{ "name": "sent.requests" }],
        "reopen_at_percent": 50,
    }] });
    for panicker in [0_usize, 1] {
        let other = 1 - panicker;
        let engine = hosted(&holding(
            stock("round_robin"),
            1,
            no_window_limits.clone(),
            8,
        ));
        let masks = [Arc::new(AtomicU8::new(0)), Arc::new(AtomicU8::new(0))];
        let workers: Arc<[Arc<dyn Worker>]> = (0..2)
            .map(|at| {
                let mut builder = <BasicWorkerBuilder>::new(url(at))
                    .worker_type(WorkerType::Regular)
                    .connection_mode(ConnectionMode::Http)
                    .model(ModelCard::new(MODEL))
                    .health_config(no_health_check());
                if at != panicker {
                    builder = builder.label("max_running_requests", "4");
                }
                let w = builder.build();
                w.set_status(WorkerStatus::NotReady);
                panicking_reads(Arc::new(w), Arc::clone(&masks[at]))
            })
            .collect();
        let members = PublishedList::new(Arc::clone(&workers));
        let place = |ticket: Option<Ticket>| {
            let req = request(-100, 0, ticket, WorkerLists::Single(members.lent()));
            engine.place(&req)
        };
        let Err(Unplaced::Held(ticket)) = place(None).map(|_| ()) else {
            panic!("panicker={panicker}: both workers NotReady must hold");
        };
        workers[panicker].set_status(WorkerStatus::Ready);
        workers[other].set_status(WorkerStatus::Ready);
        let before = engine.upkeep_faults();
        masks[panicker].store(PANIC_URL, SeqCst);
        engine.upkeep(Instant::now() + Duration::from_secs(1));
        assert_eq!(
            engine.upkeep_faults(),
            before + 1,
            "panicker={panicker}: warn_of_no_window url() panic must count one upkeep fault"
        );
        assert_eq!(engine.faults(), 0, "no decision fault");
        let wait = pin!(engine.turn(ticket));
        assert_eq!(
            poll_once(wait),
            Poll::Ready(Turn::Now),
            "panicker={panicker}: warn_of_no_window url() panic must still publish latch and run tickets.sweep"
        );
        masks[panicker].store(0, SeqCst);
        drop(place(Some(ticket)).expect("turned request places after sweep"));
    }
}

#[tokio::test]
async fn failed_automatic_rebind_preserves_request_size_veto_without_restoring_queue_capacity() {
    use std::{
        future::Future,
        pin::pin,
        sync::atomic::{AtomicU8, Ordering::SeqCst},
        task::{Context, Poll},
        time::Duration,
    };

    use smg_worker::test_support::{panicking_reads, PANIC_METADATA};

    let doc: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "default": {
                "filter": ["healthy", { "has-capacity": { "refuse_when_all_overloaded": true } }],
                "pick": "round-robin"
            }
        },
        "admissions": {
            "adm": {
                "load_limits": {
                    "single": [{
                        "limit": 1000,
                        "metrics": [
                            { "name": "sent.tokens" },
                            { "name": "request.prompt_tokens" }
                        ]
                    }]
                },
                "scheduler": {
                    "retry_after_s": { "min": 1, "max": 2 },
                    "queues": [{ "priority": -1, "size": 4, "timeout_ms": 5000 }]
                }
            }
        },
        "bindings": [{ "match": { "model": MODEL }, "profile": "default", "admission": "adm" }]
    }))
    .expect("valid policy spec");
    let engine = hosted(&doc);

    let url_ab = "http://rebind-req-veto-ab:8000";
    let mask_b = Arc::new(AtomicU8::new(0));
    let w_b = panicking_reads(ready_worker(url_ab, MODEL), Arc::clone(&mask_b));
    let list_b = PublishedList::new(Arc::from([Arc::clone(&w_b)]));
    let tokens_100 = vec![1_u32; 100];
    let tokens_500 = vec![1_u32; 500];
    let tokens_1100 = vec![1_u32; 1100];
    fn sized<'a>(
        list: &'a PublishedList,
        priority: i32,
        tokens: &'a [u32],
        ticket: Option<Ticket>,
    ) -> PlaceRequest<'a> {
        PlaceRequest {
            prompt: Prompt {
                tokens: Some(tokens),
                ..Prompt::NONE
            },
            ..request(priority, 0, ticket, WorkerLists::Single(list.lent()))
        }
    }

    drop(
        engine
            .place(&sized(&list_b, 0, &tokens_100, None))
            .expect("register B and cache list_b"),
    );

    let w_a = ready_worker(url_ab, MODEL);
    let list_a = PublishedList::new(Arc::from([w_a]));
    drop(
        engine
            .place(&sized(&list_a, 0, &tokens_100, None))
            .expect("rebind same-key A"),
    );
    drop(list_a);

    let before = engine.upkeep_faults();
    mask_b.store(PANIC_METADATA, SeqCst);
    engine.upkeep(Instant::now() + Duration::from_secs(1));
    assert_eq!(
        engine.upkeep_faults(),
        before + 1,
        "B metadata panic during automatic rebind must count one upkeep fault"
    );
    mask_b.store(0, SeqCst);

    let oversized = engine.place(&sized(&list_b, 0, &tokens_1100, None));
    assert!(
        matches!(
            oversized,
            Err(Unplaced::Shed {
                reason: ShedReason::Saturated,
                ..
            })
        ),
        "suspended binding must keep request-size veto on cached surviving B: {oversized:?}"
    );

    let Err(Unplaced::Held(t1)) = engine.place(&sized(&list_b, -100, &tokens_100, None)) else {
        panic!("held-band request must queue while binding is suspended");
    };
    let (woke1, waker1) = in_flight::recording_waker();
    let mut cx1 = Context::from_waker(&waker1);
    let mut turn1 = pin!(engine.turn(t1));
    assert_eq!(
        turn1.as_mut().poll(&mut cx1),
        Poll::Pending,
        "suspended binding must not restore queue capacity"
    );
    assert!(!woke1.0.load(SeqCst));

    let mut reported_workers = None;
    engine.admission_load_limits(|use_row| {
        reported_workers = Some(use_row.workers);
    });
    assert_eq!(
        reported_workers,
        Some(0),
        "suspended binding must stay excluded from capacity accounting"
    );

    engine.upkeep(Instant::now() + Duration::from_secs(2));
    assert!(
        woke1.0.load(SeqCst),
        "reconciling idle B on next sweep must wake waiting ticket"
    );
    assert_eq!(turn1.as_mut().poll(&mut cx1), Poll::Ready(Turn::Now));
    drop(
        engine
            .place(&sized(&list_b, -100, &tokens_100, Some(t1)))
            .expect("turned ticket places on reconciled B"),
    );

    let still_oversized = engine.place(&sized(&list_b, 0, &tokens_1100, None));
    assert!(
        matches!(
            still_oversized,
            Err(Unplaced::Shed {
                reason: ShedReason::Saturated,
                ..
            })
        ),
        "reconciled idle B must still refuse 1100-token request against 1000 limit: {still_oversized:?}"
    );
    drop(
        engine
            .place(&sized(&list_b, 0, &tokens_500, None))
            .expect("reconciled idle B must accept 500-token request"),
    );
    drop(list_b);
}

#[tokio::test]
async fn panicking_deferred_worker_drop_during_reported_still_wakes_fifo_waiter() {
    use std::{
        future::Future,
        pin::pin,
        sync::atomic::{AtomicBool, AtomicU8, Ordering::SeqCst},
        task::{Context, Poll},
        time::Duration,
    };

    use smg_worker::{
        identity::basic::RequestCompletionSink,
        load::state::{one_rank_load_reqs_only, LoadSnapshot},
        test_support::{panicking_reads, PANIC_URL},
    };

    use crate::engine::framework::admission::at_the_suspended_merge;

    #[derive(Debug)]
    struct PanicSinkOnDrop(Arc<AtomicBool>);

    impl RequestCompletionSink for PanicSinkOnDrop {
        fn request_completed(&self, _worker: &dyn Worker) {}
    }

    impl Drop for PanicSinkOnDrop {
        fn drop(&mut self) {
            self.0.store(true, SeqCst);
            panic!("deferred completion sink drop panic during reported");
        }
    }

    let load_limits = json!({
        "single": [{
            "limit": 5,
            "metrics": [{ "name": "load.queued" }, { "name": "sent.requests" }],
        }]
    });
    let engine = hosted(&holding(stock("round_robin"), 1, load_limits, 8));

    let t0 = Instant::now();
    let url_w1 = "http://reported-panic-w1:8000";
    let w1 = ready_worker(url_w1, MODEL);
    let list_w1 = PublishedList::new(Arc::from([Arc::clone(&w1)]));

    let url_b = "http://reported-panic-b:8000";
    let sink_panicked = Arc::new(AtomicBool::new(false));
    let inner_b = ready_worker(url_b, "model-b");
    inner_b.set_completion_sink(Some(Arc::new(PanicSinkOnDrop(Arc::clone(&sink_panicked)))));
    let mask_b = Arc::new(AtomicU8::new(0));
    let wb = panicking_reads(inner_b, Arc::clone(&mask_b));
    let wb_weak = Arc::downgrade(&wb);
    let wa = ready_worker(url_b, "model-b");

    let snap_pair = |q_w1: i32, q_b: i32, at: Instant| {
        let mut l1 = one_rank_load_reqs_only(q_w1, 0.0, 0.0);
        l1.sampled_at = Some(at);
        let mut lb = one_rank_load_reqs_only(q_b, 0.0, 0.0);
        lb.sampled_at = Some(at);
        LoadSnapshot::from_loads_with_sources_for_test(
            vec![(url_w1.to_owned(), l1), (url_b.to_owned(), lb)],
            |u| {
                if u == url_w1 {
                    Some(Arc::clone(&w1))
                } else if u == url_b {
                    Some(Arc::clone(&wb))
                } else {
                    None
                }
            },
        )
    };
    let s_init = snap_pair(10, 10, t0);
    let s_reopen = snap_pair(0, 10, t0 + Duration::from_secs(2));

    engine.reported(&s_init, t0);
    let Err(Unplaced::Held(ticket)) =
        engine.place(&request(-100, 0, None, WorkerLists::Single(list_w1.lent())))
    else {
        panic!("held-band request must queue behind busy w1");
    };
    let (woke, waker) = in_flight::recording_waker();
    let mut cx = Context::from_waker(&waker);
    let mut turn = pin!(engine.turn(ticket));
    assert_eq!(turn.as_mut().poll(&mut cx), Poll::Pending);
    assert!(!woke.0.load(SeqCst));

    let list_b = PublishedList::new(Arc::from([Arc::clone(&wb)]));
    drop(
        engine
            .place(&PlaceRequest::of(
                "model-b",
                WorkerLists::Single(list_b.lent()),
            ))
            .expect("register B"),
    );
    let list_a = PublishedList::new(Arc::from([wa]));
    drop(
        engine
            .place(&PlaceRequest::of(
                "model-b",
                WorkerLists::Single(list_a.lent()),
            ))
            .expect("rebind key to A"),
    );
    drop(list_a);

    let before_suspend = engine.upkeep_faults();
    mask_b.store(PANIC_URL, SeqCst);
    engine.upkeep(t0 + Duration::from_secs(1));
    assert_eq!(engine.upkeep_faults(), before_suspend + 1);

    drop(wb);
    assert_eq!(
        wb_weak.strong_count(),
        1,
        "only list_b may strongly reference wb before reported"
    );

    let before_report = engine.upkeep_faults();
    at_the_suspended_merge(move || drop(list_b));
    engine.reported(&s_reopen, t0 + Duration::from_secs(2));

    assert!(
        sink_panicked.load(SeqCst),
        "deferred completion sink drop must have run and panicked"
    );
    assert_eq!(
        engine.upkeep_faults(),
        before_report + 1,
        "panicking deferred worker destructor during reported must be counted as an upkeep fault"
    );
    assert!(
        woke.0.load(SeqCst),
        "panicking deferred worker destructor during reported must not skip waking waiting FIFO tickets"
    );
    assert_eq!(
        turn.as_mut().poll(&mut cx),
        Poll::Ready(Turn::Now),
        "waiting FIFO ticket must receive its turn immediately from reported"
    );
    drop(
        engine
            .place(&request(
                -100,
                0,
                Some(ticket),
                WorkerLists::Single(list_w1.lent()),
            ))
            .expect("turned ticket must place on reopened w1"),
    );
    drop(list_w1);
}

#[test]
fn a_scheduler_without_mode_holds_when_load_limit_is_full() {
    let mut document = stock("round_robin");
    let written = json!({
        "load_limits": { "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] },
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "size": 4, "timeout_ms": 1000 }],
        },
    });
    let admission: Admission = serde_json::from_value(written).expect("a well-formed admission");
    document.generation = 1;
    document.admissions.insert("batch".to_owned(), admission);
    document.bindings[0].admission = Some("batch".to_owned());
    let engine = hosted(&document);
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let req = || request(0, 0, None, WorkerLists::Single(members.lent()));
    let first = engine.place(&req()).expect("first request passes");
    let second = engine.place(&req());
    assert!(
        matches!(second, Err(Unplaced::Held(_))),
        "second request must be held without scheduler.mode: {:?}",
        second.map(|_| ())
    );
    drop(first);
}

#[tokio::test]
async fn missing_reports_do_not_block_scheduler_while_local_limit_still_enforces() {
    use smg_worker::load::state::{one_rank_load_reqs_only, LoadSnapshot};

    let load_limits = json!({
        "single": [
            { "limit": 4, "metrics": [{ "name": "load.running" }, { "name": "sent.requests" }] },
            { "limit": 1, "metrics": [{ "name": "sent.requests" }] },
        ],
    });
    let document = holding(stock("round_robin"), 1, load_limits, 4);
    let engine = hosted(&document);
    let list = pool(1);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |ticket: Option<Ticket>| {
        engine.place(&request(
            -100,
            0,
            ticket,
            WorkerLists::Single(members.lent()),
        ))
    };

    let mut first = place(None).expect("first request must be picked without waiting for a report");
    first.sent(Side::Single);
    let Err(Unplaced::Held(waiting)) = place(None).map(|_| ()) else {
        panic!("local sent.requests limit must still hold before any report arrives");
    };
    first.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    drop(first);
    assert_eq!(engine.turn(waiting).await, Turn::Now);
    let mut second = place(Some(waiting)).expect("turned request places once local room frees");
    second.sent(Side::Single);
    second.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    drop(second);

    let mut load = one_rank_load_reqs_only(0, 0.0, 0.0);
    load.loads[0].num_running_reqs = 4;
    let snapshot = LoadSnapshot::from_loads_for_test(vec![(list[0].url().to_owned(), load)]);
    engine.reported(&snapshot, Instant::now());
    assert!(
        matches!(place(None).map(|_| ()), Err(Unplaced::Held(_))),
        "reported load at ceiling must hold"
    );

    list[0].set_status(WorkerStatus::NotReady);
    let unready_engine = hosted(&document);
    let unready_members = PublishedList::new(Arc::clone(&list));
    let unready = unready_engine.place(&request(
        -100,
        0,
        None,
        WorkerLists::Single(unready_members.lent()),
    ));
    assert!(
        matches!(unready.map(|_| ()), Err(Unplaced::Held(_))),
        "not-ready worker with no report must still hold"
    );
}

#[tokio::test]
async fn a_lone_mixed_limit_enforces_local_sends_and_in_flight_before_reports() {
    use smg_worker::load::state::{one_rank_load_reqs_only, LoadSnapshot};

    let mixed_sends = json!({
        "single": [
            { "limit": 1, "metrics": [{ "name": "load.running" }, { "name": "sent.requests" }] },
        ],
    });
    let mut doc = stock("round_robin");
    let profile = doc.profiles.values_mut().next().expect("preset profile");
    profile.filter = vec![
        FilterSpec::Name("healthy".into()),
        FilterSpec::Name("has-capacity".into()),
    ];
    profile.pick = serde_json::from_value(json!("passthrough")).expect("passthrough pick");
    let document = holding(doc, 1, mixed_sends, 4);

    // 1-worker pool: lone mixed limit allows first request and holds second until first ends.
    let engine = hosted(&document);
    let one = pool(1);
    let one_members = PublishedList::new(Arc::clone(&one));
    let place_one = |ticket: Option<Ticket>| {
        engine.place(&request(
            -100,
            0,
            ticket,
            WorkerLists::Single(one_members.lent()),
        ))
    };
    let mut first = place_one(None).expect("first request passes without a report");
    first.sent(Side::Single);
    let Err(Unplaced::Held(waiting)) = place_one(None).map(|_| ()) else {
        panic!("second request must be held by lone mixed limit before any report arrives");
    };
    first.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    drop(first);
    assert_eq!(engine.turn(waiting).await, Turn::Now);
    let mut second = place_one(Some(waiting)).expect("turned request places once first send ends");
    second.sent(Side::Single);
    second.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    drop(second);

    // 2-worker pool with has-capacity + passthrough: second request must veto w0 and pick w1,
    // then third request must hold.
    let two_engine = hosted(&document);
    let two = pool(2);
    let two_members = PublishedList::new(Arc::clone(&two));
    let place_two = |ticket: Option<Ticket>| {
        two_engine.place(&request(
            -100,
            0,
            ticket,
            WorkerLists::Single(two_members.lent()),
        ))
    };
    let mut p0 = place_two(None).expect("first picks w0");
    let w0_picked = p0.worker.url().to_owned();
    p0.sent(Side::Single);
    let mut p1 = place_two(None).expect("second picks the remaining idle worker");
    let w1_picked = p1.worker.url().to_owned();
    assert_ne!(
        w0_picked, w1_picked,
        "has-capacity must veto the locally saturated unreported worker"
    );
    p1.sent(Side::Single);
    assert!(
        matches!(place_two(None).map(|_| ()), Err(Unplaced::Held(_))),
        "third request must hold once both unreported workers hit local limit"
    );
    p0.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    p1.ended(Side::Single, Outcome::reported(200, TransportClass::Ok));
    drop((p0, p1));

    // Once a real report arrives at ceiling, it holds too.
    let mut load = one_rank_load_reqs_only(0, 0.0, 0.0);
    load.loads[0].num_running_reqs = 1;
    let snap = LoadSnapshot::from_loads_for_test(vec![(one[0].url().to_owned(), load)]);
    engine.reported(&snap, Instant::now());
    assert!(
        matches!(place_one(None).map(|_| ()), Err(Unplaced::Held(_))),
        "reported load at ceiling must hold"
    );

    // Lone mixed load.running + candidate.in_flight limit enforces live guards before reports.
    let mixed_in_flight = json!({
        "single": [
            {
                "limit": 1,
                "metrics": [{ "name": "load.running" }, { "name": "candidate.in_flight" }],
            },
        ],
    });
    let in_flight_doc = holding(stock("round_robin"), 2, mixed_in_flight, 4);
    let in_flight_engine = in_flight::counting_hosted(&in_flight_doc);
    let if_pool = pool(1);
    let if_members = PublishedList::new(Arc::clone(&if_pool));
    let place_if = |ticket: Option<Ticket>| {
        in_flight_engine.place(&request(
            -100,
            0,
            ticket,
            WorkerLists::Single(if_members.lent()),
        ))
    };
    let placed = place_if(None).expect("first in-flight request passes without a report");
    let guard = in_flight::placed_guard(placed);
    let Err(Unplaced::Held(if_wait)) = place_if(None).map(|_| ()) else {
        panic!("lone mixed candidate.in_flight limit must hold while guard is live");
    };
    drop(guard);
    assert_eq!(in_flight_engine.turn(if_wait).await, Turn::Now);
    let after = place_if(Some(if_wait)).expect("turned request places once guard drops");
    drop(after);
}
