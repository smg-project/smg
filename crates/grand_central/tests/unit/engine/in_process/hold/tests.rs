//! Under `enforce`, a held priority can pass while a worker has room. The selected worker
//! carries the booking until the send counts or the request is released. With workers but
//! no room, a ticket can hold the request until room opens.

use std::{sync::Arc, time::Instant};

use serde_json::{json, Value};
use smg_worker::{
    identity::{basic::Worker, builder::BasicWorkerBuilder},
    load::state::LoadSnapshot,
    test_support::{no_health_check, ready_worker},
    worker::{WorkerSpec, WorkerStatus, WorkerType},
};

use crate::{
    document::spec::{
        Admission, AdmissionMode, AppliedSpec, DecodePick, FilterSpec, Override, PolicySpec,
    },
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
            "mode": "enforce",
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
    let catalog = StageRegistry::builtin();
    let applied = AppliedSpec::validate_in(document, &catalog, &[]);
    let applied = applied.expect("the document validates");
    Box::leak(Box::new(InProcess::new(applied)))
}

/// A controller ignores the spec's `share` and uses the whole limit.
fn served(document: &PolicySpec) -> &'static InProcess {
    let catalog = StageRegistry::builtin().reading_no_share();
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
fn a_count_only_admission_at_a_share_under_one_books_a_pass_to_its_send() {
    let load_limits =
        json!({ "single": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }] });
    let engine = log_hosted(&logging(stock("round_robin"), 1, load_limits, 0.5));
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let place = || {
        let request = request(-100, 0, None, WorkerLists::Single(members.lent()));
        engine.place(&request).expect("a placement")
    };
    let mut passed = [place(), place(), place(), place()];
    let mut over = place();
    let also_over = place();
    assert_eq!(
        counted(engine, AdmissionResult::Passed),
        4,
        "one a worker: its half of each"
    );
    assert_eq!(counted(engine, AdmissionResult::WouldHold), 2);
    assert_eq!(
        held(engine),
        (vec![4.0], 4),
        "each pass is on its worker ahead of its send, and no other request"
    );
    assert_eq!(stood(engine), (vec![vec![1.0; 4]], 0));
    let at = passed
        .iter()
        .position(|p| Arc::ptr_eq(&p.worker, &over.worker))
        .expect("one booking on every worker");
    passed.swap(0, at);
    let [shared, mut first, second, last] = passed;
    first.sent(Side::Single);
    assert_eq!(held(engine), (vec![4.0], 3), "a send is read once");
    over.sent(Side::Single);
    assert_eq!(held(engine), (vec![5.0], 3), "read at its send alone");
    // The extra send keeps its worker full even if a booking there ends.
    drop(shared);
    assert_eq!(held(engine), (vec![4.0], 2));
    assert_eq!(stood(engine), (vec![vec![1.0; 4]], 0));
    let third_over = place();
    assert_eq!(counted(engine, AdmissionResult::WouldHold), 3);
    let reopened = Arc::clone(&second.worker);
    drop(second);
    assert_eq!(held(engine), (vec![3.0], 1), "given up ahead of its send");
    let fits = place();
    assert_eq!(counted(engine, AdmissionResult::Passed), 5);
    assert!(Arc::ptr_eq(&fits.worker, &reopened));
    drop(last);
    assert_eq!(held(engine), (vec![3.0], 1));
    drop((first, over, also_over, third_over, fits));
    assert_eq!(held(engine), (vec![2.0], 0), "the two sends");
}

#[test]
fn a_count_only_admission_at_the_whole_share_books_nothing_behind_its_judgment() {
    let load_limits =
        json!({ "single": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }] });
    let engine = log_hosted(&logging(stock("round_robin"), 1, load_limits, 1.0));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let place = || {
        let request = request(-100, 0, None, WorkerLists::Single(members.lent()));
        engine.place(&request).expect("a placement")
    };
    let mut burst: Vec<_> = (0..6).map(|_| place()).collect();
    assert_eq!(
        counted(engine, AdmissionResult::Passed),
        6,
        "each finds both workers with room"
    );
    assert_eq!(
        (held(engine), stood(engine).1),
        ((vec![0.0], 0), 0),
        "no part stands on a worker, and no turn is out"
    );
    let document = engine.in_force();
    let admitted = document
        .spec
        .engine()
        .admitted()
        .expect("an admission is on");
    assert!(!admitted.holds(), "no word of a lease ends a booking");
    for placed in burst.iter_mut().take(4) {
        placed.sent(Side::Single);
    }
    assert_eq!(held(engine), (vec![4.0], 0));
    let late = place();
    assert_eq!(
        counted(engine, AdmissionResult::WouldHold),
        1,
        "each worker stands at its limit"
    );
    drop((burst, late));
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
fn a_pair_under_count_only_at_a_share_under_one_books_as_under_enforce() {
    let load_limits = json!({
        "prefill": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [{ "limit": 8, "metrics": [{ "name": "sent.requests" }] }],
    });
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let engine = log_hosted(&logging(presets, 1, load_limits, 0.5));
    let sides = Sides::two();
    let place = || engine.place(&sides.request(false)).expect("a placement");
    let mut first = place();
    assert_eq!(counted(engine, AdmissionResult::Passed), 1, "judged once");
    assert_eq!(
        held(engine),
        (vec![1.0, 1.0], 1),
        "the prefill books, and the decode is a send"
    );
    first.sent(Side::Prefill);
    assert_eq!(held(engine), (vec![1.0, 1.0], 0), "the prefill is a send");

    let fitted: Vec<_> = (0..3).map(|_| place()).collect();
    assert_eq!(held(engine), (vec![4.0, 4.0], 3));
    assert_eq!(stood(engine).0, [[2.0, 2.0], [2.0, 2.0]]);
    let over = place();
    assert_eq!(counted(engine, AdmissionResult::Passed), 4);
    assert_eq!(counted(engine, AdmissionResult::WouldHold), 1);
    assert_eq!(held(engine), (vec![4.0, 5.0], 3), "it books none");
    drop((first, fitted, over));
}

fn asked(engine: &InProcess, lists: WorkerLists<'_>, seed: u64) -> Decision {
    let asker = Asker {
        ticket: None,
        wait_left: None,
        minted_under: 3 << LeaseId::MINTED_UNDER,
        holds: true,
        gateway: GatewayId(7),
        body_tokens: 0,
    };
    let mut request = stated();
    request.facts.priority = -100;
    request.facts.seed = seed;
    if matches!(lists, WorkerLists::Pair(_)) {
        request.facts.phase = Phase::Prefill;
    }
    let asks = Asks {
        members: lists,
        ..Asks::of(request, None)
    };
    let document = engine.in_force();
    let front = engine.under(&document);
    let decided = front.decide_without_lease_beside(&asks, Some(&asker), Instant::now(), None);
    decided.expect("a decision").0
}

#[test]
fn a_controllers_single_under_count_only_is_counted_once_and_keeps_no_booking() {
    let load_limits =
        json!({ "single": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }] });
    let engine = served(&logging(stock("round_robin"), 1, load_limits, 0.5));
    let members = PublishedList::new(pool(4));
    for seed in 1..=6 {
        let decided = asked(engine, WorkerLists::Single(members.lent()), seed);
        assert!(decided.pick().is_some(), "no pick: {decided:?}");
    }
    assert_eq!(counted(engine, AdmissionResult::Passed), 6, "each once");
    assert_eq!(counted(engine, AdmissionResult::WouldHold), 0);
    assert_eq!(held(engine), (vec![0.0], 0), "nothing stays booked");
}

#[test]
fn a_controllers_pair_under_count_only_is_counted_once_and_keeps_no_booking() {
    let load_limits = json!({
        "prefill": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [{ "limit": 8, "metrics": [{ "name": "sent.requests" }] }],
    });
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let engine = served(&logging(presets, 1, load_limits, 0.5));
    let sides = Sides::two();
    for seed in 1..=6 {
        let decided = asked(engine, WorkerLists::Pair(sides.lists()), seed);
        assert!(decided.pick().is_some(), "no pick: {decided:?}");
    }
    assert_eq!(counted(engine, AdmissionResult::Passed), 6, "each once");
    assert_eq!(counted(engine, AdmissionResult::WouldHold), 0);
    assert_eq!(held(engine), (vec![0.0, 0.0], 0), "nothing stays booked");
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
        true,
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

    // Worker w1 departs before the turned request returns.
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

    // Open two workers so both tickets get booked turns.
    let at = start + Duration::from_millis(50);
    engine.admitted_loads(&running_snapshot(&[(&w0, 0), (&w1, 0), (&w2, 1)], at), at);
    assert_eq!(engine.turn(t1).await, Turn::Now);
    assert_eq!(engine.turn(t2).await, Turn::Now);

    // Replace fleet with two full reporting workers and one unreported worker (free=0, open=1).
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
        load::state::{one_rank_load_reqs_only, LoadSnapshot},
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

    // Worker reports fresh zero capacity before the turn returns.
    let t2 = t1 + Duration::from_millis(50);
    engine.admitted_loads(&snap(0.0, t2), t2);
    let retry = request(-100, 0, Some(ticket), WorkerLists::Single(list.lent()));
    let Err(Unplaced::Held(again)) = engine.place(&retry) else {
        panic!("returning turn must not place onto fresh zero-capacity worker");
    };
    assert_eq!(again.id, ticket.id);
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_busy_draining_worker_finishing_requests_does_not_reopen_load_limits() {
    let engine = hosted(&churn_spec(4));
    let w0 = ready_worker("http://drain-w0:8000", MODEL);
    let w1 = ready_worker("http://drain-w1:8000", MODEL);
    let start = Instant::now();
    engine.admitted_loads(&running_snapshot(&[(&w0, 0), (&w1, 0)], start), start);

    let list = PublishedList::new(Arc::from([Arc::clone(&w0), Arc::clone(&w1)]));
    let req = request(-100, 0, None, WorkerLists::Single(list.lent()));
    let mut on_w0 = Vec::new();
    let mut on_w1 = Vec::new();
    for _ in 0..8 {
        let mut p = engine.place(&req).expect("within limit 4 per worker");
        p.sent(Side::Single);
        if p.worker.url() == w0.url() {
            on_w0.push(p);
        } else {
            on_w1.push(p);
        }
    }
    assert_eq!((on_w0.len(), on_w1.len()), (4, 4));
    let Err(Unplaced::Held(ticket)) = engine.place(&req) else {
        panic!("9th request must wait");
    };

    // Drain w1 in place and finish 3 of its 4 requests without waiting for the 1s sweep.
    w1.set_status(WorkerStatus::Draining);
    for p in on_w1.drain(..3) {
        drop(p);
    }

    tokio::select! {
        biased;
        turn = engine.turn(ticket) => panic!("draining worker reopened queue with {turn:?}"),
        () = tokio::task::yield_now() => {}
    }
    let Err(Unplaced::Held(_)) = engine.place(&req) else {
        panic!("new arrival must remain held while w0 is full and w1 is draining");
    };
}

#[tokio::test(flavor = "current_thread")]
async fn a_delayed_poll_stamped_before_dispatch_does_not_clear_in_flight_send_credit() {
    use std::time::Duration;

    let engine = hosted(&churn_spec(4));
    let w0 = ready_worker("http://poll-lag-w0:8000", MODEL);
    let t0 = Instant::now();
    engine.admitted_loads(&running_snapshot(&[(&w0, 3)], t0), t0);

    let list = PublishedList::new(Arc::from([Arc::clone(&w0)]));
    let req = request(-100, 0, None, WorkerLists::Single(list.lent()));

    // Poll begins before the 4th dispatch lands, while w0 reports 3 running.
    let t_poll_start = Instant::now();
    std::thread::sleep(Duration::from_millis(5));
    let mut fourth = engine.place(&req).expect("4th slot fits");
    fourth.sent(Side::Single);

    // Delayed poll delivers later carrying its pre-send sampled_at (< dispatch instant).
    std::thread::sleep(Duration::from_millis(5));
    let t_deliver = Instant::now();
    engine.admitted_loads(&running_snapshot(&[(&w0, 3)], t_poll_start), t_deliver);
    let Err(Unplaced::Held(fifth)) = engine.place(&req) else {
        panic!("delayed poll stamped before dispatch must not clear 4th send credit");
    };

    // By contrast, a post-await timestamp after dispatch clears the credit and wakes `fifth`.
    engine.admitted_loads(&running_snapshot(&[(&w0, 3)], t_deliver), t_deliver);
    assert_eq!(engine.turn(fifth).await, Turn::Now);
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn draining_worker_below_limit_closes_open_for_returning_turn_and_recovers_on_ready() {
    use std::time::Duration;

    let engine = hosted(&churn_spec(4));
    let w0 = ready_worker("http://drain-open-w0:8000", MODEL);
    let w1 = ready_worker("http://drain-open-w1:8000", MODEL);
    let start = Instant::now();
    engine.admitted_loads(&running_snapshot(&[(&w0, 4), (&w1, 4)], start), start);

    let list = PublishedList::new(Arc::from([Arc::clone(&w0), Arc::clone(&w1)]));
    let req = request(-100, 0, None, WorkerLists::Single(list.lent()));
    let Err(Unplaced::Held(ticket)) = engine.place(&req) else {
        panic!("must hold when both workers are at limit 4");
    };

    // Open w1 below its limit so the ticket gets a booked turn.
    let t1 = start + Duration::from_millis(50);
    engine.admitted_loads(&running_snapshot(&[(&w0, 4), (&w1, 3)], t1), t1);
    assert_eq!(engine.turn(ticket).await, Turn::Now);

    // w1 begins draining while below limit, with no overload clear and no restate before return.
    w1.set_status(WorkerStatus::Draining);
    let retry = request(-100, 0, Some(ticket), WorkerLists::Single(list.lent()));
    let Err(Unplaced::Held(again)) = engine.place(&retry) else {
        panic!("returning turn must not place onto full survivor w0 when w1 started draining");
    };
    assert_eq!(again.id, ticket.id);

    // Returning w1 to Ready reopens capacity via the readiness observer without waiting for sweep.
    w1.set_status(WorkerStatus::Ready);
    assert_eq!(engine.turn(again).await, Turn::Now);
    let placed = engine
        .place(&request(
            -100,
            0,
            Some(again),
            WorkerLists::Single(list.lent()),
        ))
        .expect("w1 accepts turn after returning to Ready");
    assert_eq!(placed.worker.url(), w1.url());
}

#[tokio::test(flavor = "current_thread")]
async fn uses_told_defers_readiness_observer_wakes_until_kept_unlocks() {
    use std::{sync::mpsc, time::Duration};

    let engine = hosted(&churn_spec(4));
    let w0 = ready_worker("http://uses-told-w0:8000", MODEL);
    let start = Instant::now();
    engine.admitted_loads(&running_snapshot(&[(&w0, 4)], start), start);

    let list = PublishedList::new(Arc::from([Arc::clone(&w0)]));
    let req = request(-100, 0, None, WorkerLists::Single(list.lent()));
    let Err(Unplaced::Held(ticket)) = engine.place(&req) else {
        panic!("must hold when worker is at limit 4");
    };

    w0.set_status(WorkerStatus::Draining);
    let t1 = start + Duration::from_millis(50);
    engine.admitted_loads(&running_snapshot(&[(&w0, 3)], t1), t1);

    let admitted = engine
        .standing_spec()
        .engine()
        .admitted()
        .expect("admitted");
    let w0_cb = Arc::clone(&w0);
    let handle = tokio::runtime::Handle::current();
    let (tx, rx) = mpsc::channel();
    let worker = std::thread::spawn(move || {
        let _entered = handle.enter();
        let mut flipped = false;
        admitted.uses_told(|_, _| {
            assert!(
                !admitted.kept_locked(),
                "uses_told must release kept before invoking callback"
            );
            if !flipped {
                flipped = true;
                w0_cb.set_status(WorkerStatus::Ready);
            }
        });
        assert!(flipped, "uses_told must invoke callback at least once");
        let _ = tx.send(());
    });
    rx.recv_timeout(Duration::from_secs(5))
        .expect("uses_told must release kept before callback so readiness wakes cannot deadlock");
    worker.join().expect("scrape thread joins cleanly");
    assert_eq!(engine.turn(ticket).await, Turn::Now);
}

#[tokio::test(flavor = "current_thread")]
async fn uses_told_draining_worker_updates_open_before_callback_returns() {
    use std::{sync::mpsc, time::Duration};

    let engine = hosted(&churn_spec(4));
    let w0 = ready_worker("http://scrape-drain-w0:8000", MODEL);
    let w1 = ready_worker("http://scrape-drain-w1:8000", MODEL);
    let start = Instant::now();
    engine.admitted_loads(&running_snapshot(&[(&w0, 4), (&w1, 4)], start), start);

    let list = PublishedList::new(Arc::from([Arc::clone(&w0), Arc::clone(&w1)]));
    let req = request(-100, 0, None, WorkerLists::Single(list.lent()));
    let Err(Unplaced::Held(ticket)) = engine.place(&req) else {
        panic!("must hold when both workers are at limit 4");
    };

    let t1 = start + Duration::from_millis(50);
    engine.admitted_loads(&running_snapshot(&[(&w0, 4), (&w1, 3)], t1), t1);
    assert_eq!(engine.turn(ticket).await, Turn::Now);

    let admitted = engine
        .standing_spec()
        .engine()
        .admitted()
        .expect("admitted");
    let (drained_tx, drained_rx) = mpsc::channel();
    let (resume_tx, resume_rx) = mpsc::channel();
    let w1_cb = Arc::clone(&w1);
    let scrape = std::thread::spawn(move || {
        let mut drained = false;
        admitted.uses_told(|_, _| {
            if !drained {
                drained = true;
                w1_cb.set_status(WorkerStatus::Draining);
                let _ = drained_tx.send(());
                let _ = resume_rx.recv_timeout(Duration::from_secs(5));
            }
        });
    });
    drained_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("scrape callback must drain w1");

    // Returning turn uses cached limits while the scrape callback is still running: w1's drain
    // must already have closed `open` rather than waiting for `uses_told` to return.
    let retry = request(-100, 0, Some(ticket), WorkerLists::Single(list.lent()));
    let placed = engine.place(&retry);
    let _ = resume_tx.send(());
    scrape.join().expect("scrape thread joins cleanly");

    let Err(Unplaced::Held(again)) = placed else {
        panic!(
            "returning turn must not place onto full survivor w0 while scrape callback drained w1"
        );
    };
    assert_eq!(again.id, ticket.id);
    engine.give_up(again, ReleaseReason::ClientGone);
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn readiness_recovery_after_not_ready_restate_reports_real_usage_before_next_restate() {
    use std::time::Duration;

    let engine = hosted(&churn_spec(4));
    let w0 = ready_worker("http://usage-recover-w0:8000", MODEL);
    let start = Instant::now();
    engine.admitted_loads(&running_snapshot(&[(&w0, 4)], start), start);

    let list = PublishedList::new(Arc::from([Arc::clone(&w0)]));
    let req = request(-100, 0, None, WorkerLists::Single(list.lent()));
    let Err(Unplaced::Held(ticket)) = engine.place(&req) else {
        panic!("must hold when worker is at limit 4");
    };

    // Restate while Draining with load 3/4, then recover to Ready via observer with no restate.
    w0.set_status(WorkerStatus::Draining);
    let t1 = start + Duration::from_millis(50);
    engine.admitted_loads(&running_snapshot(&[(&w0, 3)], t1), t1);

    let admitted = engine
        .standing_spec()
        .engine()
        .admitted()
        .expect("admitted");
    let scrape = || {
        let mut seen = Vec::new();
        admitted.uses(|u| seen.push((u.workers, u.used, u.ceiling)));
        seen
    };
    assert_eq!(scrape(), vec![(0, 0.0, 0.0)]);

    w0.set_status(WorkerStatus::Ready);
    assert_eq!(
        scrape(),
        vec![(1, 3.0, 4.0)],
        "readiness recovery must report retained 3/4 usage before the next restate"
    );

    let mut page = String::new();
    engine.render_series(&mut page);
    let ratio_line = page
        .lines()
        .find(|line| line.starts_with("smg_policy_admission_load_limit_use_ratio{"))
        .expect("usage metric line");
    assert!(
        ratio_line.ends_with(" 0.75"),
        "recovered 3/4 worker must render 0.75 utilization, not 1.0: {ratio_line}"
    );
    engine.give_up(ticket, ReleaseReason::ClientGone);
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
