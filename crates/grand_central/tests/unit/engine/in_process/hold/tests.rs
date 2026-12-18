//! Under `enforce`, a held priority can pass while a worker has room. The selected worker
//! carries the booking until the send counts or the request is released. With workers but
//! no room, a ticket can hold the request until room opens.

use std::{sync::Arc, time::Instant};

use serde_json::{json, Value};
use smg_worker::{
    identity::{basic::Worker, builder::BasicWorkerBuilder},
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
mod decode_call;
mod dispatched;
mod each_worker;
mod in_flight;
mod limits;
mod order;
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

/// The original queue size caps all replacements together. Each covers its priority and
/// lower priorities down to the next queue.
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

/// Keep the engine for the process lifetime, as the host does.
fn hosted(document: &PolicySpec) -> &'static InProcess {
    Box::leak(Box::new(InProcess::new(validated(document))))
}

/// Omitting the mode defaults to `count-only`. `share` applies to each worker's limit
/// for the negative priorities covered here.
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

/// This host does not advertise support for holding requests.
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

/// Total use per load limit and the number of requests with parts booked before send.
fn held(engine: &InProcess) -> (Vec<f64>, usize) {
    let mut used = Vec::new();
    engine.admission_load_limits(|load_limit| used.push(load_limit.used));
    let document = engine.in_force();
    let admitted = document.spec.engine().admitted();
    (used, booked(admitted.expect("an admission is on")))
}

/// Loads per limit in worker address order, plus outstanding turns without a worker.
/// Loads include the last restate and subsequent unsent picks and sends.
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
    // With this two-send limit, one send fills the host's half share on a worker.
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

/// For a pinned request kept from the profile here, admission counts the send itself and
/// ends the booking at send so the load limit counts the request once.
#[test]
fn a_request_its_rule_keeps_from_the_profile_books_until_its_send_or_its_release() {
    let load_limits =
        json!({ "single": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }] });
    let mut document = holding(stock("round_robin"), 1, load_limits, 8);
    document.view.headers = vec!["x-talk".to_owned()];
    let rule = serde_json::from_str(r#"{"sticky_header":"x-talk","rule_placed":"untold"}"#);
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

/// Issuing the ticket already counted the request. A never-issued or consumed number
/// counts as a new arrival here.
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

/// After an unanswered controller call, the host already counted `held` when it minted the
/// ticket. Local admission still judges and books as for a new arrival without recounting it.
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

    // A controller supplies its term and counts the same number as a new arrival here.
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

/// Waiting tickets get a retry hint. Closing still allows requests that fit.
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

/// If the new leader has no record and no room, it files the old number and counts the hold
/// once. Retries while waiting keep that number.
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

/// In split-placement tests the host keeps these lists for process life because the sides
/// can outlive the placing call.
struct Sides {
    published: [PublishedList; 2],
    classes: PartnerClasses,
}

impl Sides {
    /// Two prefills and two decodes, each prefill paired with each decode.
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

    /// The caller admits all workers and restricts neither side to specific places.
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

    // The first send leaves three prefill slots. Both decodes still have room.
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

    // Three more pairs exhaust this host's half of each prefill. The next decode still counts
    // at issue, but its prefill books nothing before send.
    let fitted: Vec<_> = (0..3).map(|_| place()).collect();
    assert_eq!(held(engine), (vec![4.0, 4.0], 3));
    assert_eq!(stood(engine).0, [[2.0, 2.0], [2.0, 2.0]]);
    let over = place();
    assert_eq!(counted(engine, AdmissionResult::Passed), 4);
    assert_eq!(counted(engine, AdmissionResult::WouldHold), 1);
    assert_eq!(held(engine), (vec![4.0, 5.0], 3), "it books none");
    drop((first, fitted, over));
}

/// A gateway that holds requests asks at a held priority without a ticket. The controller
/// entry used here issues no lease.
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

/// If the controller honored the half share and kept bookings, the fifth request would not fit.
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

/// The controller judges the pair at entry. Only `enforce` keeps a booking here.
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

/// While decode is only chosen, its booking ends when a send or decode call counts it,
/// or when prefill ends first.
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

/// When the sessions rule keeps decode from the profile, issue alone counts no send. The
/// booking survives prefill's end until admission counts the send or the side is released.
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
    let rule = serde_json::from_str(r#"{"sticky_header":"x-talk","rule_placed":"untold"}"#);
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

    // The first pair goes through the profiles, so its decode counts at the call.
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

/// For decodes issued alongside prefill here, only the one placed by the profile counts
/// as a send at issue.
#[test]
fn a_kept_decode_issued_with_its_prefill_books_on_past_its_prefills_end() {
    let load_limits = json!({
        "prefill": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }],
    });
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let mut document = holding(presets, 1, load_limits, 8);
    document.view.headers = vec!["x-talk".to_owned()];
    let rule = serde_json::from_str(r#"{"sticky_header":"x-talk","rule_placed":"untold"}"#);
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

/// Below full share, `count-only` books a passing pair as `enforce` does. Both pinned sides
/// stay booked until sent or released when the sessions rule keeps them from the profiles.
#[test]
fn a_kept_side_books_on_to_its_send_under_count_only_at_a_share_under_one() {
    let load_limits = json!({
        "prefill": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }],
    });
    let presets = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    let mut document = logging(presets, 1, load_limits, 0.5);
    document.view.headers = vec!["x-talk".to_owned()];
    let rule = serde_json::from_str(r#"{"sticky_header":"x-talk","rule_placed":"untold"}"#);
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

/// A picker that names every worker the filters keep, in the list's order.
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

/// Removing `healthy` leaves unready workers as candidates for `InOrder`.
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

/// Only the first decision counts and books. Giving up its four targets releases that booking,
/// and neither of the two retries books again.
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

/// Here a holding document uses the next generation to prevent inline decode on its leases.
/// At `u64::MAX` these cases use a gap between generations or a number below the first.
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

/// Allowing eviction routes lease events out of line like decode so the last event can end
/// the listing. The other documents here use their own generation for lease events.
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
    // What a thread that read the first document keeps of it.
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
    // The named profile must match the active document's `tells_in_line` value here.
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

/// A new request at a held priority passes admission on an empty pool, even at either
/// `count-only` share here. Placement then sheds for lack of endpoints.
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

/// The caller's booking flag must agree with the load limits, checked by debug assertions.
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
    let rule = serde_json::from_str(r#"{"sticky_header":"x-talk","rule_placed":"untold"}"#);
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

    // The pinned pair can send its decode even after releasing its unsent prefill.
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

/// An enabled admission logs closure even with zero refusals.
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

#[test]
fn a_turned_ticket_does_not_overadmit_when_a_worker_leaves_before_its_return() {
    use std::time::Duration;

    use smg_worker::load::state::{one_rank_load_reqs_only, LoadSnapshot};

    let spec: PolicySpec = serde_yaml::from_str(
        r#"apiVersion: smg.policy/v1
view:
  max_report_age_ms: 5000
profiles:
  default:
    filter: [healthy, not-overloaded]
    score: [least-load]
    pick: best
admissions:
  gate:
    load_limits:
      single:
        - limit: 4
          metrics: [{ name: load.running }, { name: sent.requests }]
    scheduler:
      mode: enforce
      retry_after_s: { min: 1, max: 5 }
      queues:
        - size: 64
          timeout_ms: 60000
bindings:
  - match: { model: "*" }
    profile: default
    admission: gate
    overload: { enabled: true, shed_when_all_vetoed: false }
"#,
    )
    .expect("valid policy");
    let engine = hosted(&spec);
    let w1 = ready_worker(&url(1), MODEL);
    let w2 = ready_worker(&url(2), MODEL);
    let two = PublishedList::new(Arc::from([Arc::clone(&w1), Arc::clone(&w2)]));
    let now = Instant::now();
    let snap = |at: Instant, r1: i32, r2: Option<i32>| {
        let mut rows = Vec::new();
        let mut l1 = one_rank_load_reqs_only(0, 0.0, 0.0);
        l1.sampled_at = Some(at);
        l1.loads[0].num_running_reqs = r1;
        rows.push((url(1), l1));
        if let Some(r2) = r2 {
            let mut l2 = one_rank_load_reqs_only(0, 0.0, 0.0);
            l2.sampled_at = Some(at);
            l2.loads[0].num_running_reqs = r2;
            rows.push((url(2), l2));
        }
        Arc::new(LoadSnapshot::from_loads_for_test(rows))
    };

    // Both workers are full at 4/4, so two arrivals take tickets.
    engine.reported(&snap(now, 4, Some(4)), now);
    let ask_req = |ticket| PlaceRequest {
        ticket,
        ..PlaceRequest::of(MODEL, WorkerLists::Single(two.lent()))
    };
    let t1 = match engine.place(&ask_req(None)) {
        Err(Unplaced::Held(ticket)) => ticket,
        other => panic!("expected first ticket, got {other:?}"),
    };
    let t2 = match engine.place(&ask_req(None)) {
        Err(Unplaced::Held(ticket)) => ticket,
        other => panic!("expected second ticket, got {other:?}"),
    };

    // Both workers drop to 3/4, granting turns to both tickets (`turns_out == 2`).
    let t_open = now + Duration::from_millis(10);
    engine.reported(&snap(t_open, 3, Some(3)), t_open);

    // Worker 2 departs while both turned tickets are returning.
    let one = PublishedList::new(Arc::from([Arc::clone(&w1)]));
    drop(two);
    let t_left = t_open + Duration::from_millis(10);
    engine.reported(&snap(t_left, 3, None), t_left);
    engine.upkeep(t_left);

    let ask_one = |ticket| PlaceRequest {
        ticket,
        ..PlaceRequest::of(MODEL, WorkerLists::Single(one.lent()))
    };
    // First turned ticket fills worker 1's one remaining slot (3 -> 4).
    let p1 = engine
        .place(&ask_one(Some(t1)))
        .expect("first turn takes worker 1's fourth slot");
    assert_eq!(p1.worker.url(), w1.url());

    // Worker 1 is now at 4/4: the second turned ticket must re-queue, not over-admit a 5th pick.
    match engine.place(&ask_one(Some(t2))) {
        Err(Unplaced::Held(ticket)) => assert_eq!(ticket.id, t2.id),
        Ok(picked) => panic!(
            "over-admitted 5th pick onto full worker {}",
            picked.worker.url()
        ),
        Err(other) => panic!("expected re-queued ticket, got {other:?}"),
    }
    drop(p1);
}

#[test]
fn a_turned_ticket_does_not_overadmit_when_two_returns_overlap_after_a_worker_leaves() {
    use std::{
        sync::{mpsc, Mutex},
        thread,
        time::Duration,
    };

    use smg_worker::load::state::{one_rank_load_reqs_only, LoadSnapshot};

    #[derive(Debug)]
    struct PauseFirstPicker {
        entered: Mutex<Option<mpsc::Sender<()>>>,
        release: Mutex<Option<mpsc::Receiver<()>>>,
    }

    impl Lifecycle for PauseFirstPicker {}

    impl Picker for PauseFirstPicker {
        fn name(&self) -> &'static str {
            "pause-first"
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
            let tx = self.entered.lock().expect("lock").take();
            if let Some(tx) = tx {
                let _ = tx.send(());
                let rx = self.release.lock().expect("lock").take();
                if let Some(rx) = rx {
                    let _ = rx.recv_timeout(Duration::from_secs(5));
                }
            }
            push_drawn(candidates, kept, out);
        }
    }

    let spec: PolicySpec = serde_yaml::from_str(
        r#"apiVersion: smg.policy/v1
view:
  max_report_age_ms: 5000
profiles:
  default:
    filter: [healthy, not-overloaded]
    score: [least-load]
    pick: pause-first
admissions:
  gate:
    load_limits:
      single:
        - limit: 4
          metrics: [{ name: load.running }, { name: sent.requests }]
    scheduler:
      mode: enforce
      retry_after_s: { min: 1, max: 5 }
      queues:
        - size: 64
          timeout_ms: 60000
bindings:
  - match: { model: "*" }
    profile: default
    admission: gate
    overload: { enabled: true, shed_when_all_vetoed: false }
"#,
    )
    .expect("valid policy");
    let (entered_tx, entered_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let mut catalog = StageRegistry::builtin().holding_requests();
    let picker = Arc::new(PauseFirstPicker {
        entered: Mutex::new(Some(entered_tx)),
        release: Mutex::new(Some(release_rx)),
    });
    // Register a one-shot picker wrapper that shares the channels.
    #[derive(Debug)]
    struct SharedPicker(Arc<PauseFirstPicker>);
    impl Lifecycle for SharedPicker {}
    impl Picker for SharedPicker {
        fn name(&self) -> &'static str {
            self.0.name()
        }
        fn pick(
            &self,
            facts: &RequestFacts<'_>,
            candidates: &[Candidate],
            kept: &[u32],
            scores: &[f32],
            tie: TieBand,
            out: &mut Targets,
        ) {
            self.0.pick(facts, candidates, kept, scores, tie, out);
        }
    }
    let shared = Arc::clone(&picker);
    catalog
        .picker("pause-first", move || {
            Box::new(SharedPicker(Arc::clone(&shared)))
        })
        .expect("free picker name");
    let applied = AppliedSpec::validate_in(&spec, &catalog, &[]).expect("valid spec");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));

    let w1 = ready_worker(&url(1), MODEL);
    let w2 = ready_worker(&url(2), MODEL);
    let two = PublishedList::new(Arc::from([Arc::clone(&w1), Arc::clone(&w2)]));
    let now = Instant::now();
    let snap = |at: Instant, r1: i32, r2: Option<i32>| {
        let mut rows = Vec::new();
        let mut l1 = one_rank_load_reqs_only(0, 0.0, 0.0);
        l1.sampled_at = Some(at);
        l1.loads[0].num_running_reqs = r1;
        rows.push((url(1), l1));
        if let Some(r2) = r2 {
            let mut l2 = one_rank_load_reqs_only(0, 0.0, 0.0);
            l2.sampled_at = Some(at);
            l2.loads[0].num_running_reqs = r2;
            rows.push((url(2), l2));
        }
        Arc::new(LoadSnapshot::from_loads_for_test(rows))
    };

    engine.reported(&snap(now, 4, Some(4)), now);
    let ask_two = |ticket| PlaceRequest {
        ticket,
        ..PlaceRequest::of(MODEL, WorkerLists::Single(two.lent()))
    };
    let t1 = match engine.place(&ask_two(None)) {
        Err(Unplaced::Held(ticket)) => ticket,
        other => panic!("expected first ticket, got {other:?}"),
    };
    let t2 = match engine.place(&ask_two(None)) {
        Err(Unplaced::Held(ticket)) => ticket,
        other => panic!("expected second ticket, got {other:?}"),
    };

    // Both workers drop to 3/4, granting turns to t1 and t2.
    let t_open = now + Duration::from_millis(10);
    engine.reported(&snap(t_open, 3, Some(3)), t_open);

    // Worker 2 departs while both turns are outstanding (`free == 1`, `turns_out == 2`).
    let one = Arc::new(PublishedList::new(Arc::from([Arc::clone(&w1)])));
    drop(two);
    let t_left = t_open + Duration::from_millis(10);
    engine.reported(&snap(t_left, 3, None), t_left);
    engine.upkeep(t_left);

    // Thread 1 starts placing t1 and pauses after Tickets::admit, before Booking::keep records it.
    let one_t1 = Arc::clone(&one);
    let first = thread::spawn(move || {
        let req = PlaceRequest {
            ticket: Some(t1),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(one_t1.lent()))
        };
        engine.place(&req).map(|p| p.worker.url().to_owned())
    });
    entered_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("first return entered decide");

    // While t1 has not yet recorded its pick, t2 returns concurrently and must re-queue.
    let req2 = PlaceRequest {
        ticket: Some(t2),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(one.lent()))
    };
    let second = engine.place(&req2);
    let _ = release_tx.send(());
    let p1_url = first
        .join()
        .expect("first thread finished")
        .expect("first return takes worker 1's fourth slot");
    assert_eq!(p1_url, w1.url());

    match second {
        Err(Unplaced::Held(ticket)) => assert_eq!(ticket.id, t2.id),
        Ok(picked) => panic!(
            "overlapping return over-admitted 5th pick onto {}",
            picked.worker.url()
        ),
        Err(other) => panic!("expected re-queued ticket, got {other:?}"),
    }
}

#[test]
fn a_stale_lower_band_turn_wakes_a_waiting_higher_band_ticket() {
    use std::time::Duration;

    use smg_worker::load::state::{one_rank_load_reqs_only, LoadSnapshot};

    let spec: PolicySpec = serde_yaml::from_str(
        r#"apiVersion: smg.policy/v1
view:
  max_report_age_ms: 5000
profiles:
  default:
    filter: [healthy, not-overloaded]
    score: [least-load]
    pick: best
admissions:
  gate:
    load_limits:
      single:
        - limit: 4
          metrics: [{ name: load.running }, { name: sent.requests }]
    scheduler:
      mode: enforce
      retry_after_s: { min: 1, max: 5 }
      queues:
        - priority: -10
          size: 8
          timeout_ms: 60000
          reserved_share: 0.5
        - priority: -100
          size: 8
          timeout_ms: 60000
bindings:
  - match: { model: "*" }
    profile: default
    admission: gate
    overload: { enabled: true, shed_when_all_vetoed: false }
"#,
    )
    .expect("valid policy");
    let engine = hosted(&spec);
    let w1 = ready_worker(&url(1), MODEL);
    let one = PublishedList::new(Arc::from([Arc::clone(&w1)]));
    let now = Instant::now();
    let snap = |at: Instant, r1: i32| {
        let mut l1 = one_rank_load_reqs_only(0, 0.0, 0.0);
        l1.sampled_at = Some(at);
        l1.loads[0].num_running_reqs = r1;
        Arc::new(LoadSnapshot::from_loads_for_test(vec![(url(1), l1)]))
    };

    // Worker 1 is full at 4/4, so the low-band arrival takes a ticket.
    engine.reported(&snap(now, 4), now);
    let ask = |priority, ticket| PlaceRequest {
        priority,
        ticket,
        ..PlaceRequest::of(MODEL, WorkerLists::Single(one.lent()))
    };
    let low = match engine.place(&ask(-100, None)) {
        Err(Unplaced::Held(ticket)) => ticket,
        other => panic!("expected low-band ticket, got {other:?}"),
    };

    // Worker 1 drops to 1/4 (below low band's 50% mark of 2): low band receives a booked turn.
    let t_open = now + Duration::from_millis(10);
    engine.reported(&snap(t_open, 1), t_open);

    // Worker 1 rises to 3/4: low band has no room (free[1] == 0), while high band has reserved
    // room (free[0] == 1), blocked only by low band's outstanding turn (`turns_out == 1`).
    let t_fill = t_open + Duration::from_millis(10);
    engine.reported(&snap(t_fill, 3), t_fill);
    let high = match engine.place(&ask(-10, None)) {
        Err(Unplaced::Held(ticket)) => ticket,
        other => panic!("expected high-band ticket to wait behind low turn, got {other:?}"),
    };

    // Low band's stale return releases its turn and must wake the waiting high-band ticket.
    match engine.place(&ask(-100, Some(low))) {
        Err(Unplaced::Held(ticket)) => assert_eq!(ticket.id, low.id),
        other => panic!("expected low-band ticket to re-queue, got {other:?}"),
    }

    // High band must now be woken immediately and able to place without waiting for upkeep.
    let placed = engine
        .place(&ask(-10, Some(high)))
        .expect("releasing stale lower-band turn must wake waiting higher-band ticket");
    assert_eq!(placed.worker.url(), w1.url());
    drop(placed);
}
