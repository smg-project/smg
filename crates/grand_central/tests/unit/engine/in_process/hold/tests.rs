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
    load::state::LoadSnapshot,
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
mod recheck;
mod refusal_block;
mod relisted;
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

    let kept_first = {
        let first_pub = PublishedList::new(Arc::clone(&workers));
        let req = request(-100, 0, None, WorkerLists::Single(first_pub.lent()));
        engine.place(&req).expect("first pick").kept()
    };
    engine.upkeep(Instant::now());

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
    assert_eq!(held(engine), (vec![1.0], 0), "one send and no booking");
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
    assert_eq!(held(engine2), (vec![], 1), "no row between two lists");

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

fn churn_spec(limit: u32) -> PolicySpec {
    let mut doc = stock("least_load");
    doc.bindings[0].overload = Some(
        serde_json::from_value(json!({ "enabled": true, "shed_when_all_vetoed": false }))
            .expect("overload"),
    );
    let load_limits = json!({
        "single": [{
            "limit": limit,
            "metrics": [{ "name": "load.running" }, { "name": "sent.requests" }],
        }],
    });
    holding(doc, 1, load_limits, 16)
}

fn running_snapshot(rows: &[(&Arc<dyn Worker>, i32)], at: Instant) -> Arc<LoadSnapshot> {
    use smg_worker::load::state::one_rank_load;

    let entries = rows
        .iter()
        .map(|(w, running)| {
            let mut load = one_rank_load(0, 0.0, 0.0);
            load.loads[0].num_running_reqs = *running;
            load.sampled_at = Some(at);
            (w.url().to_owned(), load)
        })
        .collect();
    LoadSnapshot::from_loads_for_test(entries)
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_turned_ticket_does_not_overadmit_when_a_worker_leaves_before_its_return() {
    use std::time::Duration;

    let engine = hosted(&churn_spec(4));
    let w0 = ready_worker("http://churn-w0:8000", MODEL);
    let w1 = ready_worker("http://churn-w1:8000", MODEL);
    let start = Instant::now();
    engine.admitted_loads(&running_snapshot(&[(&w0, 4), (&w1, 4)], start), start);

    let list_both = PublishedList::new(Arc::from([Arc::clone(&w0), Arc::clone(&w1)]));
    let req_both = request(-100, 0, None, WorkerLists::Single(list_both.lent()));
    let Err(Unplaced::Held(ticket)) = engine.place(&req_both) else {
        panic!("must hold when both workers are at limit 4");
    };
    assert_eq!(counted(engine, AdmissionResult::Held), 1);

    let t1 = start + Duration::from_millis(50);
    engine.admitted_loads(&running_snapshot(&[(&w0, 4), (&w1, 3)], t1), t1);
    assert_eq!(engine.turn(ticket).await, Turn::Now);

    drop(list_both);
    let list_one = PublishedList::new(Arc::from([Arc::clone(&w0)]));
    let retry = request(-100, 0, Some(ticket), WorkerLists::Single(list_one.lent()));
    let Err(Unplaced::Held(again)) = engine.place(&retry) else {
        panic!("over-admitted 5th pick onto full surviving worker");
    };
    assert_eq!(again.id, ticket.id, "must keep original ticket id");
    assert_eq!(
        counted(engine, AdmissionResult::Held),
        1,
        "no double hold count"
    );

    let t2 = t1 + Duration::from_millis(50);
    engine.admitted_loads(&running_snapshot(&[(&w0, 3)], t2), t2);
    assert_eq!(engine.turn(again).await, Turn::Now);
    let retry_ok = request(-100, 0, Some(again), WorkerLists::Single(list_one.lent()));
    let placed = engine
        .place(&retry_ok)
        .expect("now fits once w0 frees a slot");
    assert_eq!(placed.worker.url(), w0.url());
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_turned_ticket_stands_on_unreported_worker_and_two_returns_do_not_stall() {
    use std::time::Duration;

    let engine = hosted(&churn_spec(1));
    let w0 = ready_worker("http://unrep-w0:8000", MODEL);
    let w1 = ready_worker("http://unrep-w1:8000", MODEL);
    let w2 = ready_worker("http://unrep-w2:8000", MODEL);
    let start = Instant::now();
    engine.admitted_loads(
        &running_snapshot(&[(&w0, 1), (&w1, 1), (&w2, 1)], start),
        start,
    );

    let list_all = PublishedList::new(Arc::from([
        Arc::clone(&w0),
        Arc::clone(&w1),
        Arc::clone(&w2),
    ]));
    let req = request(-100, 0, None, WorkerLists::Single(list_all.lent()));
    let Err(Unplaced::Held(t1)) = engine.place(&req) else {
        panic!("first request must hold");
    };
    let Err(Unplaced::Held(t2)) = engine.place(&req) else {
        panic!("second request must hold");
    };

    let at = start + Duration::from_millis(50);
    engine.admitted_loads(&running_snapshot(&[(&w0, 0), (&w1, 0), (&w2, 1)], at), at);
    assert_eq!(engine.turn(t1).await, Turn::Now);
    assert_eq!(engine.turn(t2).await, Turn::Now);

    let w_unrep = ready_worker("http://unrep-new:8000", MODEL);
    let at2 = at + Duration::from_millis(50);
    engine.admitted_loads(&running_snapshot(&[(&w0, 1), (&w1, 1)], at2), at2);
    drop(list_all);
    let list_mixed = PublishedList::new(Arc::from([
        Arc::clone(&w0),
        Arc::clone(&w1),
        Arc::clone(&w_unrep),
    ]));

    let r1 = request(-100, 0, Some(t1), WorkerLists::Single(list_mixed.lent()));
    let Err(Unplaced::Held(t1_again)) = engine.place(&r1) else {
        panic!("first of two turns against one open worker must wait again");
    };
    assert_eq!(t1_again.id, t1.id);

    let r2 = request(-100, 0, Some(t2), WorkerLists::Single(list_mixed.lent()));
    let placed = engine
        .place(&r2)
        .expect("second turn must proceed onto the open unreported worker without stalling");
    assert_eq!(placed.worker.url(), w_unrep.url());
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_turned_ticket_waits_again_on_fresh_zero_capacity_signal() {
    use std::time::Duration;

    use smg_worker::{
        load::state::one_rank_load_reqs_only,
        worker::{NamedValue, WorkerLoadResponse},
    };

    let mut doc = stock("round_robin");
    doc.bindings[0].overload = Some(
        serde_json::from_value(json!({ "enabled": true, "shed_when_all_vetoed": false }))
            .expect("overload"),
    );
    let sig = json!({ "unit": "requests", "max_age_ms": 60_000 });
    doc.signals.insert(
        "slots".to_owned(),
        serde_json::from_value(sig).expect("signal"),
    );
    let load_limits = json!({
        "single": [{
            "limit": "signal.slots",
            "metrics": [{ "name": "sent.requests" }],
        }],
    });
    let engine = hosted(&holding(doc, 1, load_limits, 8));
    let w0 = ready_worker("http://zero-cap-w0:8000", MODEL);
    let snap = |slots: f64, at: Instant| {
        let mut load = WorkerLoadResponse {
            sampled_at: Some(at),
            ..one_rank_load_reqs_only(0, 0.0, 0.0)
        };
        load.loads[0].values = vec![NamedValue {
            name: "slots".into(),
            unit: "requests".into(),
            value: slots,
            age_ms: None,
        }];
        LoadSnapshot::from_loads_for_test(vec![(w0.url().to_owned(), load)])
    };

    let start = Instant::now();
    engine.admitted_loads(&snap(1.0, start), start);
    let list = PublishedList::new(Arc::from([Arc::clone(&w0)]));
    let req = request(-100, 0, None, WorkerLists::Single(list.lent()));
    let _first = engine.place(&req).expect("first fills capacity 1");
    let Err(Unplaced::Held(ticket)) = engine.place(&req) else {
        panic!("second must hold");
    };

    let t1 = start + Duration::from_millis(50);
    engine.admitted_loads(&snap(2.0, t1), t1);
    assert_eq!(engine.turn(ticket).await, Turn::Now);

    let t2 = t1 + Duration::from_millis(50);
    engine.admitted_loads(&snap(0.0, t2), t2);
    let retry = request(-100, 0, Some(ticket), WorkerLists::Single(list.lent()));
    let Err(Unplaced::Held(again)) = engine.place(&retry) else {
        panic!("returning turn must not place onto fresh zero-capacity worker");
    };
    assert_eq!(again.id, ticket.id);
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn stale_banded_returning_turn_rechecks_band_level_and_wakes_higher_band() {
    use std::{
        future::Future,
        pin::pin,
        task::{Context, Poll, Waker},
    };

    let load_limits = json!({
        "single": [{
            "limit": 4,
            "metrics": [{ "name": "sent.requests" }],
            "reopen_at_percent": 100,
        }],
    });
    let queues = json!([
        { "priority": -100, "size": 4, "timeout_ms": 10_000, "limit_percent": 50 },
        { "priority": -10, "size": 4, "timeout_ms": 10_000, "limit_percent": 100 },
    ]);
    let engine = hosted(&queued(
        holding(stock("round_robin"), 1, load_limits, 8),
        queues,
    ));
    let members = PublishedList::new(pool(1));
    let place = |priority: i32, ticket: Option<Ticket>| {
        engine.place(&request(
            priority,
            0,
            ticket,
            WorkerLists::Single(members.lent()),
        ))
    };

    let mut b1 = place(0, None).expect("1/4");
    b1.sent(Side::Single);
    let mut b2 = place(0, None).expect("2/4 closes 50% band level");
    b2.sent(Side::Single);
    let Err(Unplaced::Held(low)) = place(-100, None) else {
        panic!("low band must hold at 2/4");
    };
    drop(b2);
    assert_eq!(engine.turn(low).await, Turn::Now);

    // Unheld pick restores 2/4: level 1 (50%) is closed while level 0 (100%) stays open.
    let mut b3 = place(0, None).expect("2/4 closes level 1 again");
    b3.sent(Side::Single);
    let Err(Unplaced::Held(high)) = place(-10, None) else {
        panic!("high band waits behind low's outstanding booked turn");
    };
    let mut cx = Context::from_waker(Waker::noop());
    let mut high_wait = pin!(engine.turn(high));
    assert!(high_wait.as_mut().poll(&mut cx).is_pending());

    let Err(Unplaced::Held(low_again)) = place(-100, Some(low)) else {
        panic!("low-band returning turn must requeue when its 50% band level is closed");
    };
    assert_eq!(low_again.id, low.id);
    assert_eq!(
        high_wait.as_mut().poll(&mut cx),
        Poll::Ready(Turn::Now),
        "releasing low-band turn must wake waiting high-band ticket"
    );
    let placed_high = place(-10, Some(high)).expect("high band places at 2/4");
    drop((placed_high, b1, b3));
}

#[tokio::test(flavor = "current_thread")]
async fn aged_returning_turn_passes_while_its_lowered_band_level_is_closed() {
    use std::{
        future::Future,
        pin::pin,
        task::{Context, Poll, Waker},
        time::Duration,
    };

    let load_limits = json!({
        "single": [{
            "limit": 4,
            "metrics": [{ "name": "sent.requests" }],
            "reopen_at_percent": 100,
        }],
    });
    let queues = json!([
        {
            "priority": -100,
            "size": 4,
            "timeout_ms": 60_000,
            "starvation_threshold_ms": 1_000,
            "limit_percent": 50,
        },
        { "priority": -10, "size": 4, "timeout_ms": 60_000, "limit_percent": 100 },
    ]);
    let engine = hosted(&queued(
        holding(stock("round_robin"), 1, load_limits, 8),
        queues,
    ));
    let members = PublishedList::new(pool(1));
    let place = |priority: i32, ticket: Option<Ticket>| {
        engine.place(&request(
            priority,
            0,
            ticket,
            WorkerLists::Single(members.lent()),
        ))
    };

    let mut b1 = place(0, None).expect("1/4");
    b1.sent(Side::Single);
    let mut b2 = place(0, None).expect("2/4 closes 50% band level");
    b2.sent(Side::Single);
    let Err(Unplaced::Held(low)) = place(-100, None) else {
        panic!("low band must hold at 2/4");
    };
    let mut cx = Context::from_waker(Waker::noop());
    let mut low_wait = pin!(engine.turn(low));
    assert!(low_wait.as_mut().poll(&mut cx).is_pending());

    engine.sweep(Instant::now() + Duration::from_secs(2));
    assert_eq!(low_wait.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));

    let placed = place(-100, Some(low))
        .expect("aged returning turn must pass while its lowered 50% band level is closed");
    drop((placed, b1, b2));
}

#[tokio::test]
async fn unsent_booking_preserved_across_rebind_cancel_send_and_hysteresis() {
    use std::{
        future::Future,
        pin::pin,
        sync::atomic::Ordering::SeqCst,
        task::{Context, Poll, Waker},
    };

    fn ask(l: &PublishedList, t: Option<Ticket>) -> PlaceRequest<'_> {
        request(-100, 0, t, WorkerLists::Single(l.lent()))
    }

    // Subcase A: sent.requests=1, A -> B -> A via sweep, unsent request canceled wakes waiter.
    let req_limits =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
    let engine = hosted(&holding(stock("round_robin"), 1, req_limits, 8));
    let url = "http://replace-cancel:8000";
    let list_a = PublishedList::new(Arc::from([ready_worker(url, MODEL)]));
    let kept_a = engine.place(&ask(&list_a, None)).expect("book on A").kept();
    {
        let list_b = PublishedList::new(Arc::from([ready_worker(url, MODEL)]));
        drop(engine.place(&ask(&list_b, None)).expect("seed B"));
    }
    engine.upkeep(Instant::now());

    let Err(Unplaced::Held(ticket)) = engine.place(&ask(&list_a, None)) else {
        panic!("rebound A must keep its unsent booking and hold second request");
    };
    let (woke, waker) = in_flight::recording_waker();
    let mut cx = Context::from_waker(&waker);
    let mut turn = pin!(engine.turn(ticket));
    assert_eq!(turn.as_mut().poll(&mut cx), Poll::Pending);
    assert!(!woke.0.load(SeqCst));

    drop(kept_a);
    assert!(
        woke.0.load(SeqCst),
        "canceling revived unsent booking must wake waiter on A"
    );
    assert_eq!(turn.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
    let placed_a = engine
        .place(&ask(&list_a, Some(ticket)))
        .expect("second request places on A after first cancels")
        .kept();
    drop((placed_a, list_a));

    // Subcase B: sent.tokens=100, A -> B -> A on fresh slice, unsent request sent converts once.
    let tok_limits =
        json!({ "single": [{ "limit": 100, "metrics": [{ "name": "sent.tokens" }] }] });
    let tok_engine = hosted(&holding(stock("round_robin"), 1, tok_limits, 8));
    let tok_url = "http://replace-send:8000";
    let worker_a = ready_worker(tok_url, MODEL);
    let tok_a1 = PublishedList::new(Arc::from([Arc::clone(&worker_a)]));
    let tok_b = PublishedList::new(Arc::from([ready_worker(tok_url, MODEL)]));
    let tok_a2 = PublishedList::new(Arc::from([Arc::clone(&worker_a)]));
    fn tok_req<'a>(list: &'a PublishedList, tokens: &'a [u32]) -> PlaceRequest<'a> {
        PlaceRequest {
            prompt: Prompt {
                tokens: Some(tokens),
                ..Prompt::NONE
            },
            ..request(-100, 0, None, WorkerLists::Single(list.lent()))
        }
    }
    let prompt_tokens = [1_u32; 100];

    let mut kept_tok = tok_engine
        .place(&tok_req(&tok_a1, &prompt_tokens))
        .expect("100-token booking on A")
        .kept();
    drop(
        tok_engine
            .place(&tok_req(&tok_b, &prompt_tokens))
            .expect("rebind A -> B"),
    );
    let Err(Unplaced::Held(tok_ticket)) = tok_engine.place(&tok_req(&tok_a2, &prompt_tokens))
    else {
        panic!("republished A on new slice must preserve A's 100-token unsent booking");
    };
    assert_eq!(held(tok_engine), (vec![100.0], 1));

    let mut noop_cx = Context::from_waker(Waker::noop());
    let mut tok_turn = pin!(tok_engine.turn(tok_ticket));
    assert_eq!(tok_turn.as_mut().poll(&mut noop_cx), Poll::Pending);

    kept_tok.sent(Side::Single);
    assert_eq!(
        held(tok_engine),
        (vec![100.0], 0),
        "sending revived booking must convert to one send without double-counting"
    );
    assert_eq!(
        tok_turn.as_mut().poll(&mut noop_cx),
        Poll::Pending,
        "converting revived booking to send must not wake waiting ticket"
    );
    tok_engine.give_up(tok_ticket, ReleaseReason::ClientGone);
    drop((kept_tok, tok_a2, tok_b, tok_a1, worker_a));

    // Subcase C: reopen_at_percent=50 hysteresis survives A -> B -> A rebind.
    let hyst_limits = json!({
        "single": [{
            "limit": 4,
            "reopen_at_percent": 50,
            "metrics": [{ "name": "sent.requests" }],
        }]
    });
    let hyst = hosted(&holding(stock("round_robin"), 1, hyst_limits, 8));
    let hyst_url = "http://replace-hyst:8000";
    let hw_a = ready_worker(hyst_url, MODEL);
    let hl_a1 = PublishedList::new(Arc::from([Arc::clone(&hw_a)]));
    let (b1, b2, b3) = (
        hyst.place(&ask(&hl_a1, None)).expect("1/4").kept(),
        hyst.place(&ask(&hl_a1, None)).expect("2/4").kept(),
        hyst.place(&ask(&hl_a1, None)).expect("3/4").kept(),
    );
    drop(hyst.place(&ask(&hl_a1, None)).expect("4/4 closes band"));
    let hl_b = PublishedList::new(Arc::from([ready_worker(hyst_url, MODEL)]));
    drop(hyst.place(&ask(&hl_b, None)).expect("rebind A -> B"));
    let hl_a2 = PublishedList::new(Arc::from([Arc::clone(&hw_a)]));
    let Err(Unplaced::Held(t_hyst)) = hyst.place(&ask(&hl_a2, None)) else {
        panic!("revived A at 3/4 with reopen_at_percent=50 must stay closed until <= 2");
    };
    let (woke_h, waker_h) = in_flight::recording_waker();
    let mut cx_h = Context::from_waker(&waker_h);
    let mut turn_h = pin!(hyst.turn(t_hyst));
    assert_eq!(turn_h.as_mut().poll(&mut cx_h), Poll::Pending);
    drop(b3);
    assert!(woke_h.0.load(SeqCst));
    assert_eq!(turn_h.as_mut().poll(&mut cx_h), Poll::Ready(Turn::Now));
    let placed_h = hyst
        .place(&ask(&hl_a2, Some(t_hyst)))
        .expect("reopens at 2/4")
        .kept();
    drop((placed_h, b1, b2, hl_a2, hl_b, hl_a1, hw_a));
}

#[tokio::test]
async fn unsent_bookings_survive_rapid_rebinds_and_clear_on_removal() {
    use std::{
        future::Future,
        pin::pin,
        sync::atomic::Ordering::SeqCst,
        task::{Context, Poll},
    };

    fn ask(l: &PublishedList, t: Option<Ticket>) -> PlaceRequest<'_> {
        request(-100, 0, t, WorkerLists::Single(l.lent()))
    }

    // Subcase A: rapid replacements A -> B -> C -> A -> B keep each registration's unsent booking.
    let one_limit = json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
    let engine = hosted(&holding(stock("round_robin"), 1, one_limit.clone(), 8));
    let url = "http://rapid-replace:8000";
    let w_a = ready_worker(url, MODEL);
    let w_b = ready_worker(url, MODEL);
    let w_c = ready_worker(url, MODEL);
    let la1 = PublishedList::new(Arc::from([Arc::clone(&w_a)]));
    let lb1 = PublishedList::new(Arc::from([Arc::clone(&w_b)]));
    let lc1 = PublishedList::new(Arc::from([Arc::clone(&w_c)]));

    let r_a = engine.place(&ask(&la1, None)).expect("r_a on A").kept();
    let mut r_b = engine.place(&ask(&lb1, None)).expect("r_b on B").kept();
    let r_c = engine.place(&ask(&lc1, None)).expect("r_c on C").kept();

    let la2 = PublishedList::new(Arc::from([Arc::clone(&w_a)]));
    let Err(Unplaced::Held(t_a)) = engine.place(&ask(&la2, None)) else {
        panic!("A must still hold r_a after A -> B -> C -> A");
    };
    let (woke, waker) = in_flight::recording_waker();
    let mut cx = Context::from_waker(&waker);
    let mut turn_a = pin!(engine.turn(t_a));
    assert_eq!(turn_a.as_mut().poll(&mut cx), Poll::Pending);
    drop(r_a);
    assert!(woke.0.load(SeqCst));
    assert_eq!(turn_a.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
    let placed_a = engine
        .place(&ask(&la2, Some(t_a)))
        .expect("places on A once r_a cancels")
        .kept();

    let lb2 = PublishedList::new(Arc::from([Arc::clone(&w_b)]));
    let Err(Unplaced::Held(t_b)) = engine.place(&ask(&lb2, None)) else {
        panic!("B must still hold r_b after B -> C -> A -> B");
    };
    let (woke_b, waker_b) = in_flight::recording_waker();
    let mut cx_b = Context::from_waker(&waker_b);
    let mut turn_b = pin!(engine.turn(t_b));
    assert_eq!(turn_b.as_mut().poll(&mut cx_b), Poll::Pending);
    r_b.sent(Side::Single);
    assert!(
        !woke_b.0.load(SeqCst),
        "sending revived r_b must not wake waiting ticket on B"
    );
    assert_eq!(
        turn_b.as_mut().poll(&mut cx_b),
        Poll::Pending,
        "sending revived r_b keeps B full"
    );
    engine.give_up(t_b, ReleaseReason::ClientGone);
    drop((placed_a, r_b, r_c, lb2, la2, lc1, lb1, la1, w_c, w_b, w_a));

    // Subcase B: rebind to surviving registration B -> A -> B -> A via upkeep sweep.
    let ping = hosted(&holding(stock("round_robin"), 1, one_limit.clone(), 8));
    let ping_url = "http://rebind-surviving:8000";
    let pw_b: Arc<[Arc<dyn Worker>]> = Arc::from([ready_worker(ping_url, MODEL)]);
    let pw_a: Arc<[Arc<dyn Worker>]> = Arc::from([ready_worker(ping_url, MODEL)]);
    let list_pb = PublishedList::new(Arc::clone(&pw_b));
    drop(ping.place(&ask(&list_pb, None)).expect("seed B"));
    let kept_pa = {
        let pub_a = PublishedList::new(Arc::clone(&pw_a));
        ping.place(&ask(&pub_a, None)).expect("book A").kept()
    };
    ping.upkeep(Instant::now());
    let pub_a2 = PublishedList::new(Arc::clone(&pw_a));
    let Err(Unplaced::Held(t_pa)) = ping.place(&ask(&pub_a2, None)) else {
        panic!("republished A must hold while A's unsent booking survives sweep rebind");
    };
    let (woke_p, waker_p) = in_flight::recording_waker();
    let mut cx_p = Context::from_waker(&waker_p);
    let mut turn_p = pin!(ping.turn(t_pa));
    assert_eq!(turn_p.as_mut().poll(&mut cx_p), Poll::Pending);
    drop(kept_pa);
    assert!(woke_p.0.load(SeqCst));
    assert_eq!(turn_p.as_mut().poll(&mut cx_p), Poll::Ready(Turn::Now));
    let placed_pa = ping
        .place(&ask(&pub_a2, Some(t_pa)))
        .expect("second pick succeeds after booking drops")
        .kept();
    drop((placed_pa, pub_a2, list_pb));

    // Subcase C: genuine removal without replacement, then later re-add of a fresh worker.
    let rem = hosted(&holding(stock("round_robin"), 1, one_limit, 8));
    let rem_url = "http://remove-readd:8000";
    let gone_only = {
        let list_gone = PublishedList::new(Arc::from([ready_worker(rem_url, MODEL)]));
        rem.place(&ask(&list_gone, None)).expect("book gone").kept()
    };
    rem.upkeep(Instant::now());
    assert_eq!(held(rem), (vec![], 1));
    drop(gone_only);
    assert_eq!(held(rem), (vec![], 0));

    let kept_old = {
        let list_old = PublishedList::new(Arc::from([ready_worker(rem_url, MODEL)]));
        rem.place(&ask(&list_old, None)).expect("book old").kept()
    };
    rem.upkeep(Instant::now());
    let list_fresh = PublishedList::new(Arc::from([ready_worker(rem_url, MODEL)]));
    let fresh = rem
        .place(&ask(&list_fresh, None))
        .expect("fresh worker added after genuine removal must start empty")
        .kept();
    drop(kept_old);
    assert_eq!(
        held(rem),
        (vec![1.0], 1),
        "dropping removed worker's old booking must not disturb fresh worker"
    );
    drop((fresh, list_fresh));
}

#[tokio::test]
async fn pre_registration_sibling_panic_preserves_revived_parked_unsent_booking() {
    use std::{
        future::Future,
        pin::pin,
        sync::atomic::{AtomicBool, AtomicU8, Ordering::SeqCst},
        task::{Context, Poll},
    };

    use smg_worker::test_support::{panicking_reads_with, PANIC_URL};

    fn ask(l: &PublishedList, t: Option<Ticket>) -> PlaceRequest<'_> {
        request(-100, 0, t, WorkerLists::Single(l.lent()))
    }

    let one_limit = json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
    let engine = hosted(&holding(stock("round_robin"), 1, one_limit, 8));
    let url = "http://rebind-panic-park:8000";
    let w_a = ready_worker(url, MODEL);
    let w_b = ready_worker(url, MODEL);
    let panic_mask = Arc::new(AtomicU8::new(0));
    let sibling_panicked = Arc::new(AtomicBool::new(false));
    let hit = Arc::clone(&sibling_panicked);
    let w_bad = panicking_reads_with(
        ready_worker("http://rebind-panic-sibling:8000", MODEL),
        Arc::clone(&panic_mask),
        Arc::new(move || hit.store(true, SeqCst)),
    );

    let r_a = {
        let la1 = PublishedList::new(Arc::from([Arc::clone(&w_a)]));
        engine.place(&ask(&la1, None)).expect("r_a on A").kept()
    };
    {
        let lb = PublishedList::new(Arc::from([Arc::clone(&w_b)]));
        drop(engine.place(&ask(&lb, None)).expect("replace A with B"));
    }
    drop(w_b);

    let lab = PublishedList::new(Arc::from([Arc::clone(&w_a), Arc::clone(&w_bad)]));
    let _ = engine.members_of(lab.lent());
    panic_mask.store(PANIC_URL, SeqCst);
    assert!(
        engine.place(&ask(&lab, None)).is_err(),
        "sibling w_bad panic must abort the placement before standing.push"
    );
    assert!(
        sibling_panicked.load(SeqCst),
        "sibling w_bad must panic in join_pool"
    );
    drop(lab);

    engine.upkeep(Instant::now());

    let la2 = PublishedList::new(Arc::from([Arc::clone(&w_a)]));
    let Err(Unplaced::Held(t_a)) = engine.place(&ask(&la2, None)) else {
        panic!("pre-registration sibling panic must keep A's parked unsent booking revivable");
    };
    let (woke, waker) = in_flight::recording_waker();
    let mut cx = Context::from_waker(&waker);
    let mut turn_a = pin!(engine.turn(t_a));
    assert_eq!(turn_a.as_mut().poll(&mut cx), Poll::Pending);
    drop(r_a);
    assert!(woke.0.load(SeqCst));
    assert_eq!(turn_a.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
    let placed = engine
        .place(&ask(&la2, Some(t_a)))
        .expect("second request places on A once revived r_a cancels")
        .kept();
    drop((placed, la2, w_bad, w_a));
}

#[tokio::test]
async fn short_lived_republication_preserves_parked_unsent_booking() {
    use std::{
        future::Future,
        pin::pin,
        sync::atomic::Ordering::SeqCst,
        task::{Context, Poll},
    };

    fn ask(l: &PublishedList, t: Option<Ticket>) -> PlaceRequest<'_> {
        request(-100, 0, t, WorkerLists::Single(l.lent()))
    }

    let one_limit = json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
    let engine = hosted(&holding(stock("round_robin"), 1, one_limit, 8));
    let url = "http://short-lived-repub:8000";
    let w_a = ready_worker(url, MODEL);
    let retained_a = Arc::from([Arc::clone(&w_a)]);
    let r_a = {
        let pub_a = PublishedList::new(Arc::clone(&retained_a));
        engine.place(&ask(&pub_a, None)).expect("book on A").kept()
    };
    engine.upkeep(Instant::now());

    {
        let transient_a = PublishedList::new(Arc::from([Arc::clone(&w_a)]));
        let Err(Unplaced::Held(t_tmp)) = engine.place(&ask(&transient_a, None)) else {
            panic!("transient slice must revive parked booking on A");
        };
        engine.give_up(t_tmp, ReleaseReason::ClientGone);
    }
    engine.upkeep(Instant::now());

    let repub_a = PublishedList::new(Arc::clone(&retained_a));
    let Err(Unplaced::Held(t_a)) = engine.place(&ask(&repub_a, None)) else {
        panic!("republishing original retained slice must preserve unsent booking after transient slice dropped");
    };
    let (woke, waker) = in_flight::recording_waker();
    let mut cx = Context::from_waker(&waker);
    let mut turn_a = pin!(engine.turn(t_a));
    assert_eq!(turn_a.as_mut().poll(&mut cx), Poll::Pending);
    drop(r_a);
    assert!(woke.0.load(SeqCst));
    assert_eq!(turn_a.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
    let placed = engine
        .place(&ask(&repub_a, Some(t_a)))
        .expect("second request places once unsent booking cancels")
        .kept();
    drop((placed, repub_a, retained_a, w_a));

    // Subcase B: retained slice expires while overlapping transient slice keeps member standing.
    let eng_ov = hosted(&holding(
        stock("round_robin"),
        1,
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] }),
        8,
    ));
    let w_ov = ready_worker("http://short-lived-overlap:8000", MODEL);
    let retained_ov = Arc::from([Arc::clone(&w_ov)]);
    let pub_ov = PublishedList::new(Arc::clone(&retained_ov));
    let r_ov = eng_ov
        .place(&ask(&pub_ov, None))
        .expect("book on ov")
        .kept();
    {
        let transient_ov = PublishedList::new(Arc::from([Arc::clone(&w_ov)]));
        let Err(Unplaced::Held(t_tmp)) = eng_ov.place(&ask(&transient_ov, None)) else {
            panic!("overlapping transient slice must see live booking");
        };
        eng_ov.give_up(t_tmp, ReleaseReason::ClientGone);
        drop(pub_ov);
        eng_ov.upkeep(Instant::now());
    }
    eng_ov.upkeep(Instant::now());
    let repub_ov = PublishedList::new(Arc::clone(&retained_ov));
    let Err(Unplaced::Held(t_ov)) = eng_ov.place(&ask(&repub_ov, None)) else {
        panic!("republishing retained slice after overlapping transient slice dropped must preserve booking");
    };
    eng_ov.give_up(t_ov, ReleaseReason::ClientGone);
    drop((r_ov, repub_ov, retained_ov, w_ov));
}
