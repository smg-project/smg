//! The cases of an admission that holds requests in a host's own
//! process: a request of a held band passes while a worker has room and
//! books its part on the worker that its placing call picks, until its
//! send is counted or it is given up; a request that finds no worker with
//! room takes a ticket, and the ticket's turn comes when a worker has room
//! again.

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
mod limits;
mod order;
mod pushed;
mod put_out;
mod put_out_frees;
mod refusal_block;
mod signals;
mod sized;
mod smallest_first;

/// `document` under the generation `number`, whose first binding names
/// the admission `batch`: on, under `enforce`, holding every band under
/// zero, with `load_limits` and at most `queue_size` tickets.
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

/// `document`, whose admission `batch` holds its bands in `queues` in
/// place of its one queue, under that queue's size as the cap of them all.
/// Each queue holds its priority and every band under it, down to the
/// next queue.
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

/// `document` as a host validates it that states each request's priority
/// band and holds requests.
fn validated(document: &PolicySpec) -> AppliedSpec {
    let catalog = StageRegistry::builtin()
        .stating_priorities()
        .holding_requests();
    let applied = AppliedSpec::validate_in(document, &catalog, &[]);
    applied.expect("the document validates")
}

/// The engine of `document` under such a host ([`validated`]), as that
/// host holds it: for the life of the process.
fn hosted(document: &PolicySpec) -> &'static InProcess {
    Box::leak(Box::new(InProcess::new(validated(document))))
}

/// `document` under the generation `number`, whose first binding names
/// the admission `batch`: on, under `count-only`, holding every band under
/// zero, with `load_limits` and the part `share` of each worker's limit.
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

/// The engine of `document` under a host that states each request's
/// priority band and does not say that it holds requests, as that host
/// holds it: for the life of the process.
fn log_hosted(document: &PolicySpec) -> &'static InProcess {
    let catalog = StageRegistry::builtin().stating_priorities();
    let applied = AppliedSpec::validate_in(document, &catalog, &[]);
    let applied = applied.expect("the document validates");
    Box::leak(Box::new(InProcess::new(applied)))
}

/// The engine of `document` under a host that states each request's
/// priority band and reads no `share`, as a controller does, as that
/// host holds it: for the life of the process.
fn served(document: &PolicySpec) -> &'static InProcess {
    let catalog = StageRegistry::builtin()
        .stating_priorities()
        .reading_no_share();
    let applied = AppliedSpec::validate_in(document, &catalog, &[]);
    let applied = applied.expect("the document validates");
    Box::leak(Box::new(InProcess::new(applied)))
}

fn pool(workers: usize) -> Arc<[Arc<dyn Worker>]> {
    let urls = (0..workers).map(url);
    urls.map(|url| ready_worker(&url, MODEL)).collect()
}

/// What `engine` counted of the admission `batch` in the band -100 under
/// the answer `result`.
fn counted(engine: &InProcess, result: AdmissionResult) -> u64 {
    let mut count = 0;
    engine.admission_counts(|row| {
        if row.admission == "batch" && row.band == Some(-100) && row.result == result {
            count = row.count;
        }
    });
    count
}

/// What the workers that each load limit of `engine` counts hold together,
/// as the engine tells it, and how many requests' parts stand on a worker
/// ahead of their send.
fn held(engine: &InProcess) -> (Vec<f64>, usize) {
    let mut used = Vec::new();
    engine.admission_load_limits(|load_limit| used.push(load_limit.used));
    let document = engine.in_force();
    let admitted = document.spec.engine().admitted();
    (used, booked(admitted.expect("an admission is on")))
}

/// What each worker holds under each load limit of `engine`, in the order
/// of the workers' addresses, and the turns that are out: the requests that
/// passed and hold no worker yet. A worker's load is what its last restate
/// stated and what its host put on it since: a pick that is not sent yet,
/// and a send.
fn stood(engine: &InProcess) -> (Vec<Vec<f64>>, u32) {
    let document = engine.in_force();
    let admitted = document.spec.engine().admitted();
    on_workers(admitted.expect("an admission is on"))
}

/// One request of the band `priority` over `lists`, at the decision
/// `attempt` of its call, with the ticket it waited on.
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

/// A request of a held band that passes books its part on the worker that
/// its placing call picks: that worker's load holds the part ahead of its
/// send, and no other worker's does. The send moves the part among the
/// worker's sends, so its load does not move and the load limit reads the
/// request once. A request given up ahead of its send comes off its worker.
/// A request of a band the admission does not hold, and a later decision
/// of a call, book nothing and are not counted.
#[test]
fn a_request_that_passes_books_its_part_until_its_send_or_its_release() {
    // Two workers, each overloaded at two sends.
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

/// Under a document that holds requests, the words of a request that
/// booked no part end no booking. Its send is counted on the load limit as any
/// send is, and the booked request beside it keeps its part until it is
/// given up.
#[test]
fn an_unbooked_requests_words_count_its_send_and_end_no_booking() {
    // Two workers, each overloaded at two sends.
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

/// Under `count-only` at a `share` under 1 a request of a held band that
/// passes books its part as under `enforce`, in a host that does not say
/// it holds requests. The share stands on each worker: this host's half of
/// a worker of two sends is one, so a worker that holds one request of
/// this host has no room for its next, and a request passes while some
/// worker has room: the count says what `enforce` would hold. No request
/// waits: one that does not pass is counted `would-hold` and placed at
/// once with no part booked, and its send reaches its worker as ever. A
/// send and a release end a booking.
#[test]
fn a_count_only_admission_at_a_share_under_one_books_a_pass_to_its_send() {
    // Four workers, each overloaded at two sends: this host's half of each
    // is one. A request passes while a worker holds none of this host's:
    // four of them, one a worker.
    let load_limits =
        json!({ "single": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }] });
    let engine = log_hosted(&logging(stock("round_robin"), 1, load_limits, 0.5));
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let place = || {
        let request = request(-100, 0, None, WorkerLists::Single(members.lent()));
        engine.place(&request).expect("a placement")
    };
    let mut first = place();
    let second = place();
    let passed = [place(), place()];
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
    first.sent(Side::Single);
    assert_eq!(held(engine), (vec![4.0], 3), "a send is read once");
    over.sent(Side::Single);
    assert_eq!(held(engine), (vec![5.0], 3), "read at its send alone");
    // Each worker still holds one request of this host or more: the next
    // request does not pass until a booking ends.
    let third_over = place();
    assert_eq!(counted(engine, AdmissionResult::WouldHold), 3);
    drop(second);
    assert_eq!(held(engine), (vec![4.0], 2), "given up ahead of its send");
    let fits = place();
    assert_eq!(counted(engine, AdmissionResult::Passed), 5);
    drop(passed);
    assert_eq!(held(engine), (vec![3.0], 1));
    drop((first, over, also_over, third_over, fits));
    assert_eq!(held(engine), (vec![2.0], 0), "the two sends");
}

/// Under `count-only` at the whole share a pass books nothing: requests
/// that arrive together each find the workers as the sends left them, so
/// the count reads low under a burst. The document hears no word of a
/// lease for a booking, and a send reaches its worker as ever.
#[test]
fn a_count_only_admission_at_the_whole_share_books_nothing_behind_its_judgment() {
    // Two workers, each overloaded at two sends.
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

/// A word that ends no booking allocates nothing. Under an engine that
/// kept no booking yet, an end asks the map of bookings for no entry:
/// the entry of a key that a map does not hold reserves room for it, and
/// a map that never kept a booking has none. A lease's number and a
/// request's seed are both asked.
#[test]
fn an_end_that_finds_no_booking_allocates_nothing() {
    // Two workers, each overloaded at four sends.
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

/// A request that its binding's sessions rule places alone and keeps from
/// the profile books its part as any request of a held band does. No
/// count of sends takes its send: the admissions' own count does, and the
/// booking ends there, so the load limit reads the request once. Given up ahead
/// of its send, it books its part no more.
#[test]
fn a_request_its_rule_keeps_from_the_profile_books_until_its_send_or_its_release() {
    // Two workers, each overloaded at four sends.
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
    // The key's first request is its profile's: a count of sends takes it.
    let mut first = place();
    first.sent(Side::Single);
    assert_eq!(held(engine), (vec![1.0], 0));
    assert!(!own_count_holds(), "a send its stages hear of");
    // Its next ones follow the pin: the rule places each alone.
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

/// A request of a held band that finds no worker with room takes a ticket,
/// and the admission's one queue holds its `size` tickets at the most: the
/// next request is shed under the admission's name, with a retry hint of
/// the admission's range. A worker has room again where a booked request
/// is given up, and the ticket takes its turn. The turn holds no part: it
/// is out until its request's placing call picks a worker, and the part
/// goes on that worker there. The request placed again with its ticket
/// passes on that turn, and is not counted a second time.
#[tokio::test]
async fn a_request_with_no_room_waits_on_a_ticket_until_room_opens() {
    // Two workers, each overloaded at one send.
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

/// A request that hands back a ticket the file does not hold is a new
/// arrival, whatever number it states: one the file never issued, and
/// one that left the file at its turn. Its pass is counted as a new
/// arrival's is. A pass at its own ticket's turn is the ticket's, which
/// was counted where it was issued.
#[tokio::test]
async fn a_pass_under_a_ticket_not_on_file_is_counted_as_a_new_arrivals() {
    // Two workers, each overloaded at one send.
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
    // The ticket left the file at its turn: stated again, it is no word
    // of a request.
    let again = place(Some(ticket)).expect("room, and a new arrival");
    assert_eq!(counted(engine, AdmissionResult::Passed), 3);
    drop((turned, again));
}

/// A request of a host's own process that states a ticket its host minted
/// itself, for a first ask its controller gave no answer, was counted
/// `held` at that mint. The file judges and books it as a new arrival,
/// and the hold counts no answer to it: a pass, a ticket, a refusal at
/// the cap or one behind the close. A controller's ask that states the
/// same number counts as any new arrival's: the word is a host's own.
#[test]
fn no_answer_is_counted_to_a_request_on_a_ticket_its_host_minted_itself() {
    // Two workers, each overloaded at one send.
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

    // A controller states its term's word beside the ask: the number is
    // no word of the kind there.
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

/// The close of the step ends a waiting ticket with a retry hint, and a
/// request that would take a ticket behind it is declined under the
/// close's name. A request that fits passes all the same.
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

/// A controller states what the step reads of a gateway's ask, at the
/// entry that issues no lease. A request that finds no worker with room
/// takes a ticket whose number bears the term's word. Asked again with
/// that ticket while it waits, it is answered the same ticket, and the
/// hold is counted once. The ask of a gateway that holds no request is
/// shed under the admission's name, as at the cap. At its turn the ask
/// that states the ticket passes on that turn, and is not counted again.
#[test]
fn a_controllers_ask_states_its_ticket_its_term_and_whether_its_gateway_holds() {
    // Two workers, each overloaded at one send.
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

/// A new leader counts the hold of a request that states an older leader's
/// ticket. Its file holds no ticket of that number, so the request is a
/// new arrival there: with no room it is filed under the number it states,
/// and the hold is counted once, as for a ticket this leader mints. Asked
/// again with the ticket while it waits, it is answered the same ticket
/// and counted no more.
#[test]
fn a_new_leader_counts_the_hold_of_an_older_leaders_ticket() {
    // Two workers, each overloaded at one send.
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

/// The admission of a pair's caller in these cases: every worker is
/// admitted.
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

/// A side's list of `count` ready workers of `worker_type`.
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

/// The two lists of a pair's cases, as its host publishes them.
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

    /// [`Self::two`] with its second prefill not ready: no load limit
    /// counts that worker and no profile picks it, so a case knows which
    /// prefill takes each pair. A profile that reads holders draws among
    /// the prefills that hold equally little of a prompt.
    fn one_prefill() -> Self {
        let sides = Self::two();
        sides.published[0].workers()[1].set_status(WorkerStatus::NotReady);
        sides
    }

    /// The two lists as a pair's caller hands them: every worker is
    /// admitted, and its host holds neither side to places.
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

    /// One request of the band -100 over the two lists, which asks its
    /// decode again where `later`.
    fn request(&self, later: bool) -> PlaceRequest<'_> {
        PlaceRequest {
            decode_again: later,
            ..request(-100, 0, None, WorkerLists::Pair(self.lists()))
        }
    }
}

/// A pair books its part on the worker of each side that its placing call
/// picks, under its lease. The prefill's part stands on its prefill to the
/// prefill's send. A decode issued with its prefill is in the count of
/// sends from that issue, so the decode's part ends behind the decision:
/// the load limit reads the decode once. A pair given up takes its
/// prefill's part off its worker, and no word takes a counted decode back.
/// A pair that finds no worker with room on one side takes a ticket and
/// books none.
#[test]
fn a_pair_books_its_prefill_to_its_send_and_its_decode_to_its_issue() {
    // Two prefills, each overloaded at two sends, and two decodes at four.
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

    // A pair passes while a prefill has room, and its profile's turn then
    // names its prefill: the round robin puts three of the next four on
    // the prefill that holds the send, and the other prefill has room
    // until its second. The pair behind them takes a ticket.
    let fitted: Vec<_> = (0..4).map(|_| place().expect("room")).collect();
    assert_eq!(held(engine), (vec![5.0, 6.0], 4));
    assert_eq!(
        stood(engine),
        (vec![vec![2.0, 3.0], vec![3.0, 3.0]], 0),
        "each part on the workers its call picked"
    );
    let waits = place().map(|_| ());
    assert!(
        matches!(waits, Err(Unplaced::Held(_))),
        "no prefill has room: {waits:?}"
    );
    assert_eq!(counted(engine, AdmissionResult::Passed), 6);
    assert_eq!(counted(engine, AdmissionResult::Held), 1);
    assert_eq!(held(engine), (vec![5.0, 6.0], 4), "a held pair books none");
    drop((first, fitted));
}

/// A pair of a held band under `count-only` at a `share` under 1 takes the
/// road of a pair whose admission holds requests. It is judged once, and
/// a pass books its part on its two workers under its lease, as under
/// `enforce`. The share stands on each worker: this host's half of a
/// prefill of four sends is two, and a pair passes while a prefill has
/// room. The pair behind them is counted `would-hold` and placed at once,
/// with no part booked.
#[test]
fn a_pair_under_count_only_at_a_share_under_one_books_as_under_enforce() {
    // Two prefills, each overloaded at four sends, and two decodes at
    // eight: this host's half of each prefill is two.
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

    // Three more pairs pass: one beside the send on its prefill, and two
    // on the other prefill. Each prefill then holds this host's half. The
    // next does not pass: its decode is a send at its issue, and its
    // prefill is on no worker ahead of its send.
    let fitted: Vec<_> = (0..3).map(|_| place()).collect();
    assert_eq!(held(engine), (vec![4.0, 4.0], 3));
    assert_eq!(stood(engine).0, [[2.0, 2.0], [2.0, 2.0]]);
    let over = place();
    assert_eq!(counted(engine, AdmissionResult::Passed), 4);
    assert_eq!(counted(engine, AdmissionResult::WouldHold), 1);
    assert_eq!(held(engine), (vec![4.0, 5.0], 3), "it books none");
    drop((first, fitted, over));
}

/// The decision of the request of seed `seed` that a controller asks
/// `engine` for over `lists`, a single request's one list or a pair's
/// two: a request of the held band, from a gateway that holds requests
/// and states no ticket. The entry that issues no lease decides it, with
/// the controller's word of the ask.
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

/// A controller reads no `share`: its engine is built at the whole one.
/// So at its deciding call a single request under `count-only` is counted
/// once and keeps no booking, whatever share the spec states. A part
/// that stayed booked at the half would leave the fifth ask no room.
#[test]
fn a_controllers_single_under_count_only_is_counted_once_and_keeps_no_booking() {
    // Four workers, each overloaded at two sends: a half of each is one.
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

/// At a controller's deciding call a pair under `count-only` is counted
/// once, by the judge of the entry, and keeps no booking, whatever share
/// the spec states. The hold behind that entry answers for an admission
/// that keeps a booking, and a controller's keeps one under `enforce`
/// alone.
#[test]
fn a_controllers_pair_under_count_only_is_counted_once_and_keeps_no_booking() {
    // Two prefills, each overloaded at four sends, and two decodes at
    // eight: a half of each prefill is two.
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

/// A pair that sends its decode later books the decodes' part while the
/// decode stands chosen. The part ends where a count of sends takes the
/// decode: at the send of the chosen decode, or at the decode call that
/// issues the side. A prefill that ends with its decode still chosen takes
/// the part with it.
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

/// A decode that a decode call issues, and that its sessions rule keeps
/// from the profile, is in no count of sends at that issue: the
/// admissions' own count takes it at its send. So the decodes' part books
/// on from the call to that send, past its prefill's end, and the load limit
/// reads the pair once all along. Given up behind its call, the side books
/// its part no more.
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

    // The talk's first pair is its profiles': a count of sends takes each
    // side, the decode at its call.
    let mut first = engine.place(&request).expect("room on both pools");
    first.sent(Side::Prefill);
    assert_eq!(first.decode_again(&request), Ok(()));
    first.sent(Side::Decode);
    assert_eq!(held(engine), (vec![1.0, 1.0], 0));
    assert!(!own_count_holds(), "sends their stages hear of");

    // Its next pair follows the pins: the rule places each side alone.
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

    // A kept decode that never goes ends its part at its release, behind
    // its prefill's end too.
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

/// A decode issued with its prefill, that its sessions rule keeps from the
/// profile, is in no count of sends at that issue either. Its prefill may
/// end ahead of its send: the decodes' part stands past that end, until
/// the decode's send or its release, and the load limit reads the pair once all
/// along.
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

    // The talk's first pair is its profiles': a count of sends takes its
    // decode at its issue, with its prefill.
    let mut first = engine.place(&request).expect("room on both pools");
    first.sent(Side::Prefill);
    first.sent(Side::Decode);
    assert_eq!(held(engine), (vec![1.0, 1.0], 0));

    // Its next pair follows the pins: the rule places each side alone, and
    // both parts book on.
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

    // The same with the side's release behind its prefill's end.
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

/// Under `count-only` at a `share` under 1 the admission keeps a booking as
/// under `enforce`, so a side its sessions rule keeps from the profile
/// books on to its send there too. A kept decode issued with its prefill
/// stands booked past its prefill's end, the admissions' own count takes
/// its send, and the load limit reads the pair once all along.
#[test]
fn a_kept_side_books_on_to_its_send_under_count_only_at_a_share_under_one() {
    // Two workers a side, each overloaded at four sends: this host's half
    // of each worker is two.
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

    // The talk's first pair is its profiles': a count of sends takes its
    // decode at its issue, with its prefill.
    let mut first = engine.place(&request).expect("a placement");
    first.sent(Side::Prefill);
    first.sent(Side::Decode);
    assert_eq!(held(engine), (vec![1.0, 1.0], 0));
    assert!(!own_count_holds(), "sends their stages hear of");

    // Its next pair follows the pins: the rule places each side alone, and
    // both parts book on.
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

/// The engine of `document` with [`InOrder`] in every profile's pick and
/// without the `healthy` filter, so that a worker that is not ready stays
/// a candidate of the decision, under the host of these cases
/// ([`hosted`]).
fn in_order(document: PolicySpec) -> &'static InProcess {
    Box::leak(Box::new(InProcess::new(in_order_spec(document))))
}

/// The spec of [`in_order`]'s engine, for a case that makes the engine
/// under a host of its own.
fn in_order_spec(mut document: PolicySpec) -> AppliedSpec {
    let healthy = FilterSpec::Name("healthy".to_owned());
    for profile in document.profiles.values_mut() {
        profile.pick = "in-order".into();
        profile.filter.retain(|filter| *filter != healthy);
    }
    let mut catalog = StageRegistry::builtin()
        .stating_priorities()
        .holding_requests();
    let added = catalog.picker("in-order", || Box::new(InOrder));
    added.expect("a free name");
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    applied.expect("the document validates")
}

/// A placing call that can send to no target of a decision gives that
/// decision up by name and decides again. The request is asked at the
/// call's first decision alone: it is counted once and books its part
/// there. The release ends the booking of the pick the call gives up, and
/// a decision it makes again books none. A call that finds no worker
/// leaves no part booked. A decision names four workers, and a call makes
/// three.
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

/// A picker whose every decision panics.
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

/// The engine of `document` with [`Panics`] in every profile's pick, under
/// the host of these cases ([`hosted`]).
fn panicking(mut document: PolicySpec) -> &'static InProcess {
    for profile in document.profiles.values_mut() {
        profile.pick = "panics".into();
    }
    let mut catalog = StageRegistry::builtin()
        .stating_priorities()
        .holding_requests();
    let added = catalog.picker("panics", || Box::new(Panics));
    added.expect("a free name");
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    Box::leak(Box::new(InProcess::new(
        applied.expect("the document validates"),
    )))
}

/// A request that passes and whose decision unwinds leaves no part on a
/// worker and no turn out: the turn ends where the panic passes it. Over
/// two workers, six requests in a row pass the step and fault at their
/// decision. None is held behind a turn that a fault left: two turns left
/// out would hold the third. The load limit reads nothing. So it is for a
/// pair, on the workers of both its sides.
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

/// A document one of whose admissions holds requests issues no decode
/// side in line: the number it issues in line by stands above its own,
/// and no lease told under it bears that one. The last number a document
/// can bear has none above it: the word stands at a number no document of
/// the engine bears, one under its first document's or between two in a
/// row. A document that holds nothing issues in line behind its own
/// leases. Each of them tells the words of its own leases in line, by its
/// own number.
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

    // Two documents in a row at the top: the number under the first one's
    // is still borne by none.
    let engine = InProcess::new(holds(last - 1));
    assert_eq!(told(&engine), last);
    engine.apply(holds(last)).expect("the last number");
    assert_eq!(told(&engine), last - 2);
}

/// A document one of whose admissions may put a placed request out tells
/// no lease's word in line: the number stands above its own, where its
/// decode calls' stands, and each word takes the door out of line, where a
/// lease's last word ends its request's listing. A document whose queues
/// state no such right tells its leases' words by its own number.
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

/// A thread keeps a document for one entry more behind an apply, and may
/// be told there a lease the next document issued. The document in force
/// tells that word: the request's send ends its booking under the document
/// that booked it, and the load limit reads the request once.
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

/// The hold is the admission's for a request that names its profile: it
/// books its part under the load limits every request of its binding
/// reads, waits on a ticket where no worker has room under them, and its
/// send ends its booking there.
#[test]
fn a_request_that_names_its_profile_is_held_by_its_bindings_admission() {
    // Two workers, each overloaded at one send.
    let load_limits =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
    let mut document = stock("round_robin");
    let other = document.profiles["round_robin"].clone();
    document.profiles.insert("other".to_owned(), other);
    document.bindings[0].profile_override = Override::Allowed;
    let document = holding(document, 1, load_limits, 8);
    let catalog = StageRegistry::builtin()
        .stating_priorities()
        .holding_requests()
        .naming_profiles();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    let applied = applied.expect("the document validates");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));
    // The document held for the named profile issues no decode side in
    // line either: it issues by the number of the document in force.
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

/// A new request of a held band at a pool with no worker passes with
/// nothing booked and takes no ticket: it is shed with no endpoint. It is
/// counted as passed, under `count-only` too, at either share.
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

/// The step holds its caller's word of the admission to the load limits' own:
/// a caller that says an admission keeps a booking which keeps none is
/// stopped, in a build that checks its debug words. The cases run in one.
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

/// A ticket that waits across a pushed spec keeps its place under the
/// later spec's load limits, which count no worker until a request asks a list
/// of its model. The upkeep's pass says so once: one ticket's turn comes
/// with nothing booked, and its request, placed again, has the list
/// asked. The others wait on.
#[tokio::test]
async fn a_ticket_that_waits_across_a_pushed_spec_has_a_list_asked() {
    // One worker, overloaded at one send.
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

    // The later spec keeps the admission: no request asked its load limits.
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

/// A split pair whose host gives up its decode side while the decode
/// still stands chosen says no word of that side. The decodes' part
/// leaves with the prefill's last word all the same: its end where the
/// prefill went out, and its release where it never did.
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
    // The sides of a split placement outlive the call that placed it:
    // the lists they read are their host's for the life of the process.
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

/// A split pair whose host gives up its prefill side before it went out
/// says that side's release alone. A decode issued with that prefill,
/// that its sessions rule keeps from the profile, is still to go: its
/// part stays on its decode past that release, as past its prefill's end,
/// until its send, which the admissions' own count takes.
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
    // The sides of a split placement outlive the call that placed it:
    // the lists they read are their host's for the life of the process.
    let sides: &'static Sides = Box::leak(Box::new(Sides::two()));
    let talks: &'static [(&str, &str); 1] = &[("x-talk", "talk-1")];
    let request = PlaceRequest {
        headers: talks,
        ..sides.request(false)
    };

    // The talk's first pair is its profiles': a count of sends takes its
    // decode at its issue, with its prefill.
    let mut first = engine.place(&request).expect("room on both pools");
    first.sent(Side::Prefill);
    first.sent(Side::Decode);
    assert_eq!(held(engine), (vec![1.0, 1.0], 0));

    // Its next pair follows the pins, and both parts book on. Its host
    // gives the prefill up unsent and still sends the decode.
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

/// A picker that names every worker the filters keep, in the list's
/// order, and panics at each end of a lease: its completion and its
/// release.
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

/// The engine of `document` with [`PanicsAtAnEnd`] in every profile's
/// pick, under the host of these cases ([`hosted`]).
fn panicking_at_an_end(mut document: PolicySpec) -> &'static InProcess {
    for profile in document.profiles.values_mut() {
        profile.pick = "panics-at-an-end".into();
    }
    let mut catalog = StageRegistry::builtin()
        .stating_priorities()
        .holding_requests();
    let added = catalog.picker("panics-at-an-end", || Box::new(PanicsAtAnEnd));
    added.expect("a free name");
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    Box::leak(Box::new(InProcess::new(
        applied.expect("the document validates"),
    )))
}

/// A stage that panics at a lease's word is held and counted, and the
/// word goes on for nobody behind it. The booking ends all the same: it
/// ends ahead of the stages' word. A single given up ahead of its send, a
/// pair given up whole, and a prefill that ends with its decode still
/// chosen leave no part on a worker.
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

/// The close's log line is the admission step's. An engine whose document
/// turns an admission on says its close, a close that refuses nobody too.
/// One whose document turns none on closes in silence.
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
