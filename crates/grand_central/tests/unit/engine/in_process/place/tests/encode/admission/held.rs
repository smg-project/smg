//! An encode request under an admission that holds requests (`mode:
//! enforce`). At its call's first ask it takes the pair's step: it passes
//! where a prefill and a decode have room, and its part stands on the two
//! that its decision picks, or it takes a ticket, with an item as with
//! none. A held request has no decision: no lease, and no encoder. A part
//! that stands is kept under the pair's lease, and that lease's words end
//! it.

use std::{
    pin::pin,
    time::{Duration, Instant},
};

use serde_json::{json, Value};

use super::{admitted::by_turns, encoders_load_limit::queued, *};
use crate::{
    document::spec::Admission,
    engine::{
        decision::BINDING,
        framework::admission::{booked::tests::booked, AdmissionResult},
        in_process::task::tests::{monitor, settle},
        Turn,
    },
    tracking::lease::Side,
};

/// One item, under a key its host holds as a fingerprint.
const KEYS: [Identity<'static>; 1] = [Identity::hashed(1)];

/// An engine under `document`, whose first binding names the admission
/// `batch`: on, under `enforce`, holding every band under zero, with
/// `load_limits` and at most eight tickets. Its host states each request's
/// priority band and holds requests.
fn holding(mut document: PolicySpec, lines: Value) -> &'static InProcess {
    let written = json!({
        "load_limits": lines,
        "scheduler": {
            "mode": "enforce",
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }],
        },
    });
    let admission: Admission = serde_json::from_value(written).expect("a well-formed admission");
    document.generation = 1;
    document.admissions.insert("batch".to_owned(), admission);
    document.bindings[0].admission = Some("batch".to_owned());
    let catalog = StageRegistry::builtin()
        .stating_priorities()
        .holding_requests();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    hosted(InProcess::new(applied.expect("the document validates")))
}

/// The use of each load limit of `engine`, and how many requests book a part.
fn held(engine: &InProcess) -> (Vec<f64>, usize) {
    let mut used = Vec::new();
    engine.admission_load_limits(|line| used.push(line.used));
    let document = engine.in_force();
    let admitted = document.spec.engine().admitted();
    (used, booked(admitted.expect("an admission is on")))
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

/// One request of the band -100 over the lists of `three`, with `encode`
/// its items and the ticket it waited on.
fn request<'a>(
    three: &'a Three,
    said: Said<'a>,
    encode: Option<EncodeItems<'static>>,
    ticket: Option<Ticket>,
) -> PlaceRequest<'a> {
    PlaceRequest {
        priority: -100,
        encode,
        ticket,
        ..PlaceRequest::of(MODEL, WorkerLists::Encode(three.lists(said)))
    }
}

/// An encode request books its part as its pair does, under its pair's
/// lease. The prefills' part books on to the prefill's send: the load limit
/// reads the same just ahead of that send and just behind it. The decode
/// is issued with its prefill, so it is a send from that issue, and the
/// decodes' part ends behind the decision. A request that finds each
/// prefill at its limit takes a ticket and books none, with an item as
/// with none. A request given up ends its prefill's part.
#[test]
fn an_encode_request_books_its_part_as_its_pair_does() {
    // Two prefills of two sends each, and two decodes of four.
    let lines = json!({
        "prefill": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }],
        "decode": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }],
    });
    let engine = holding(by_turns(), lines);
    let three = Three::of([2, 2, 1], |_, _| false);
    let said: Said<'_> = (&[PLAIN; 1], &[1; 2]);
    let item = EncodeItems {
        keys: &KEYS,
        ..EncodeItems::default()
    };
    let place = |encode| engine.place(&request(&three, said, encode, None));

    let mut first = place(Some(item)).expect("room on both pools");
    assert_eq!(first.encoders.workers().len(), 1, "the item's encoder");
    assert_eq!(
        held(engine),
        (vec![1.0, 1.0], 1),
        "the prefill books, and the decode is a send"
    );
    first.sent(Side::Prefill);
    assert_eq!(
        held(engine),
        (vec![1.0, 1.0], 0),
        "the prefill is a send: the load limit reads the same"
    );
    first.sent(Side::Decode);
    assert_eq!(held(engine), (vec![1.0, 1.0], 0), "the decode is read once");

    let second = place(Some(item)).expect("room on both pools");
    assert_eq!(held(engine), (vec![2.0, 2.0], 1));

    // Each prefill takes two sends, and the profile places by turns: two
    // more requests fit, one on each prefill, and the next takes a ticket.
    let fitted: Vec<_> = (0..2).map(|_| place(Some(item)).expect("room")).collect();
    assert_eq!(held(engine), (vec![4.0, 4.0], 3));
    let waits = place(Some(item)).map(drop);
    assert!(
        matches!(waits, Err(Unplaced::Held(_))),
        "each prefill is at its limit: {waits:?}"
    );
    let bare = place(None).map(drop);
    assert!(
        matches!(bare, Err(Unplaced::Held(_))),
        "with no item, by the pair's road: {bare:?}"
    );
    assert_eq!(counted(engine, AdmissionResult::Passed), 4);
    assert_eq!(counted(engine, AdmissionResult::Held), 2);
    assert_eq!(
        held(engine),
        (vec![4.0, 4.0], 3),
        "a held request books none"
    );

    drop(second);
    assert_eq!(held(engine), (vec![3.0, 4.0], 2), "given up whole");
    drop((first, fitted));
}

/// A held encode request waits on its ticket and is placed at its turn,
/// with its item's encoder. Room opens where a placed request is given
/// up: the upkeep's pass gives the ticket its turn, and a turn puts
/// nothing on a worker. The request placed again with its ticket passes
/// on that turn, its part stands on the prefill that it picks, and it is
/// not counted a second time.
#[tokio::test]
async fn a_held_encode_request_is_placed_at_its_tickets_turn() {
    // One prefill of one send.
    let lines = json!({ "prefill": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
    let engine = holding(by_turns(), lines);
    let three = Three::of([1, 1, 1], |_, _| false);
    let said: Said<'_> = (&[PLAIN; 1], &[1; 1]);
    let item = EncodeItems {
        keys: &KEYS,
        ..EncodeItems::default()
    };
    let place = |ticket| engine.place(&request(&three, said, Some(item), ticket));

    let first = place(None).expect("room");
    assert_eq!(held(engine), (vec![1.0], 1));
    let waits = place(None).map(drop);
    let Err(Unplaced::Held(ticket)) = waits else {
        panic!("the load limit is full: {waits:?}");
    };
    assert_eq!(counted(engine, AdmissionResult::Held), 1);
    assert_eq!(held(engine), (vec![1.0], 1), "a held request books none");

    drop(first);
    assert_eq!(held(engine), (vec![0.0], 0));
    engine.sweep(Instant::now());
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    assert_eq!(held(engine).0, [0.0], "a turn puts nothing on a worker");
    let placed = place(Some(ticket)).expect("its turn came");
    assert_eq!(placed.encoders.workers().len(), 1, "the item's encoder");
    assert_eq!(
        counted(engine, AdmissionResult::Passed),
        1,
        "a turn is the ticket's: it is not counted again"
    );
    assert_eq!(held(engine), (vec![1.0], 1));
    drop(placed);
    assert_eq!(held(engine), (vec![0.0], 0));
}

/// A request given up at an encoder is asked again by its call, and that
/// later ask passes with no part booked, as a pair's does behind a target
/// it could not send to. The first decision takes an encoder whose breaker
/// is open, so the call gives it up: the booking ends with it. Behind that
/// release the load limits read nothing of the request, and from its prefill's
/// send they read its part.
#[test]
fn a_request_given_up_at_an_encoder_books_no_part_at_its_later_ask() {
    let lines = json!({ "prefill": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }] });
    let engine = holding(keeping(), lines);
    let three = Three::of([1, 1, 2], |_, _| false);
    // The first encoder holds fewer requests, and its breaker is open.
    three.workers[2][1].increment_load();
    trip(&three.workers[2][0]);
    let item = EncodeItems {
        keys: &KEYS,
        ..EncodeItems::default()
    };
    let request = PlaceRequest {
        priority: -100,
        ..asking(three.lists((&[PLAIN; 2], &[1])), item)
    };
    let mut placement = engine.place(&request).expect("a placement");
    assert_eq!(three.places(&placement), (0, 0, vec![1]), "decided again");
    assert_eq!(
        counted(engine, AdmissionResult::Passed),
        1,
        "asked once a call"
    );
    assert_eq!(
        held(engine),
        (vec![0.0], 0),
        "the pick given up ended its booking, and the later ask books none"
    );
    placement.sent(Side::Prefill);
    assert_eq!(
        held(engine),
        (vec![1.0], 0),
        "from its send the load limit reads it"
    );
}

/// A booking stands while the encoders work: the request has passed, and
/// its part is work on its way to the prefills. The upkeep's pass ends no
/// booking by a clock, however late. The request's host ends it: by the
/// prefill's send, or by letting the request go. So no booking outlives
/// its request in the host.
#[test]
fn a_booking_stands_until_its_send_or_until_its_host_lets_the_request_go() {
    let lines = json!({ "prefill": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }] });
    let engine = holding(by_turns(), lines);
    let three = Three::of([1, 1, 1], |_, _| false);
    let said: Said<'_> = (&[PLAIN; 1], &[1; 1]);
    let item = EncodeItems {
        keys: &KEYS,
        ..EncodeItems::default()
    };
    let placement = engine
        .place(&request(&three, said, Some(item), None))
        .expect("room");
    assert_eq!(held(engine), (vec![1.0], 1));
    // An hour on, the encoders still at work: the pass ends nothing.
    engine.sweep(Instant::now() + Duration::from_secs(3600));
    assert_eq!(held(engine), (vec![1.0], 1), "no clock ends a booking");
    drop(placement);
    assert_eq!(held(engine), (vec![0.0], 0), "its host let the request go");
}

/// Two load limits under a view that reads a report for fifteen seconds: the
/// prefills' counts sends against a limit no case reaches, and the
/// encoders' reads the requests that wait at each encoder, four an
/// encoder.
fn gated_by_encoders() -> &'static InProcess {
    let lines = json!({
        "prefill": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }] }],
        "encode": [{ "limit": 4, "metrics": [{ "name": "load.queued" }] }],
    });
    let mut document = by_turns();
    document.view.max_report_age_ms = Some(15_000);
    holding(document, lines)
}

/// A model with no encoder at all, under an admission with a load limit
/// of the `encode` role. That load limit counts nobody, and closes nothing:
/// no request is held by it. A request with no item is judged by its
/// pair's load limits alone, and books its part. A request with an item passes
/// the hold too. Its decision then sheds it, as it does under no
/// admission, and its booking ends there. The load limit's ratio on the series'
/// page reads 0 and its workers zero: it closes nothing.
#[test]
fn a_model_with_no_encoder_holds_no_request_by_its_encoders_line() {
    let engine = gated_by_encoders();
    let three = Three::of([1, 1, 0], |_, _| false);
    let said: Said<'_> = (&[], &[1; 1]);
    let item = EncodeItems {
        keys: &KEYS,
        ..EncodeItems::default()
    };
    let place = |encode| engine.place(&request(&three, said, encode, None));

    let bare = place(None).expect("judged by its pair's load limits alone");
    assert_eq!(held(engine).1, 1, "its part is booked");
    let shed = place(Some(item)).map(drop);
    assert!(
        matches!(shed, Err(Unplaced::Shed { .. })),
        "no encoder for its item: {shed:?}"
    );
    assert_eq!(counted(engine, AdmissionResult::Held), 0, "no ticket by it");
    assert_eq!(
        counted(engine, AdmissionResult::Passed),
        2,
        "both passed the hold"
    );
    assert_eq!(held(engine).1, 1, "a request placed nowhere books no part");
    let mut page = String::new();
    engine.render_series(&mut page);
    let labels = format!(r#"{{admission="batch",model="{MODEL}",role="encode",load_limit="0"}}"#);
    for row in [
        format!("smg_policy_admission_load_limit_use_ratio{labels} 0"),
        format!("smg_policy_admission_load_limit_workers{labels} 0"),
    ] {
        assert!(page.lines().any(|line| line == row), "{row}: {page}");
    }
    drop(bare);
}

/// The prefills' load limit is at its ceiling, and the model holds no
/// encoder. A request with no item waits for the prefills' load limit, on a
/// ticket. A first ask with an item does not wait: a pool of its road holds
/// no worker, so it passes the hold with nothing booked, and its decision
/// sheds it. The empty pool of the encoders gives no ticket its turn: the
/// ticket waits on for its pair's load limit, and has its turn when that
/// opens.
#[tokio::test(start_paused = true)]
async fn an_empty_pool_of_the_encoders_gives_no_ticket_its_turn() {
    // One prefill of one send, and the encoders' load limit.
    let lines = json!({
        "prefill": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }],
        "encode": [{ "limit": 4, "metrics": [{ "name": "load.queued" }] }],
    });
    let mut document = by_turns();
    document.view.max_report_age_ms = Some(15_000);
    let engine = holding(document, lines);
    let three = Three::of([1, 1, 0], |_, _| false);
    let said: Said<'_> = (&[], &[1; 1]);
    let item = EncodeItems {
        keys: &KEYS,
        ..EncodeItems::default()
    };
    let place = |encode, ticket| engine.place(&request(&three, said, encode, ticket));

    let first = place(None, None).expect("room on the prefills' load limit");
    let waits = place(None, None).map(drop);
    let Err(Unplaced::Held(ticket)) = waits else {
        panic!("the prefills' load limit is full: {waits:?}");
    };
    let shed = place(Some(item), None).map(drop);
    assert!(
        matches!(shed, Err(Unplaced::Shed { .. })),
        "no encoder for its item, and no wait: {shed:?}"
    );
    assert_eq!(counted(engine, AdmissionResult::Held), 1, "one ticket");
    assert_eq!(held(engine).1, 1, "the first request's part alone");

    // Two whole passes of the load limits: the encoders' empty pool frees
    // nobody. One wait stands across them: a wait that is dropped gives its
    // ticket up.
    let mut turn = pin!(engine.turn(ticket));
    engine.sweep(Instant::now());
    engine.sweep(Instant::now());
    let early = tokio::time::timeout(Duration::from_millis(100), turn.as_mut()).await;
    assert!(early.is_err(), "the ticket waits for its pair's load limit");

    drop(first);
    engine.sweep(Instant::now());
    assert_eq!(turn.await, Turn::Now);
    assert_eq!(held(engine).0[0], 0.0, "a turn puts nothing on a worker");
    let placed = place(None, Some(ticket)).expect("its turn came");
    assert_eq!(held(engine).0[0], 1.0, "its part stands on the prefill");
    drop(placed);
}

/// A request with an item waits on a ticket, and its model's encoders all
/// leave while it waits: their host lends an empty list from then on. The
/// pool that emptied gives the ticket no turn. It waits on for its pair's
/// load limit, and has its turn when a report opens that load limit. Its
/// request is placed again with the ticket, and its decision sheds it: no
/// encoder stands for its item. The turn ends with that answer: the
/// prefill's room goes to the next request.
#[tokio::test(start_paused = true)]
async fn a_ticket_with_an_item_whose_encoders_left_waits_for_its_pairs_line() {
    // The prefills' load limit reads their reports beside this host's
    // sends: one waits where one fits. The encoders' load limit reads their
    // reports.
    let lines = json!({
        "prefill": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }, { "name": "load.queued" }] }],
        "encode": [{ "limit": 4, "metrics": [{ "name": "load.queued" }] }],
    });
    let mut document = by_turns();
    document.view.max_report_age_ms = Some(15_000);
    let engine = holding(document, lines);
    let mut three = Three::of([1, 1, 1], |_, _| false);
    // The encoder reports one request, and the prefill `waiting` of them.
    let reports = |waiting| {
        let mut stated = queued(&[1]);
        let prefill = queued(&[waiting]).into_values().next();
        stated.insert(
            "http://prefill-0:8000".to_owned(),
            prefill.expect("one report"),
        );
        stated
    };
    let (feed, channel) = monitor(&reports(1));
    engine.set_loads(channel);
    #[expect(
        clippy::disallowed_methods,
        reason = "the case holds the task's handle and ends the task"
    )]
    let task = tokio::spawn(engine.run());
    settle().await;
    let item = EncodeItems {
        keys: &KEYS,
        ..EncodeItems::default()
    };

    let stands: Said<'_> = (&[PLAIN; 1], &[1; 1]);
    let waits = engine
        .place(&request(&three, stands, Some(item), None))
        .map(drop);
    let Err(Unplaced::Held(ticket)) = waits else {
        panic!("the prefills' load limit is at its ceiling: {waits:?}");
    };
    let mut turn = pin!(engine.turn(ticket));

    // The encoders all leave. Two whole passes of the load limits: the pool
    // that emptied frees nobody.
    three.published[2] =
        PublishedList::with_facts(Arc::from(Vec::new()), |_| FixedFacts::default());
    engine.sweep(Instant::now());
    engine.sweep(Instant::now());
    let early = tokio::time::timeout(Duration::from_millis(100), turn.as_mut()).await;
    assert!(early.is_err(), "the ticket waits for its pair's load limit");

    // The prefill reports none: its load limit opens, and the turn comes.
    feed.publish(&reports(0));
    settle().await;
    assert_eq!(turn.await, Turn::Now);
    assert_eq!(held(engine).0[0], 0.0, "a turn puts nothing on a worker");
    let left: Said<'_> = (&[], &[1; 1]);
    let shed = engine
        .place(&request(&three, left, Some(item), Some(ticket)))
        .map(drop);
    assert!(
        matches!(shed, Err(Unplaced::Shed { .. })),
        "no encoder for its item: {shed:?}"
    );
    // A request with no item passes behind that answer: the one prefill's
    // room stood under the turn until then.
    let next = engine.place(&request(&three, left, None, None));
    let next = next.expect("the turn ended with the answer");
    let (used, booked) = held(engine);
    assert_eq!((used[0], booked), (1.0, 1), "the next request's part");
    drop(next);
    task.abort();
}

/// An encoder with no room holds every request of its admission's bands,
/// with an item as with none: one latch stands for all the load limits of a
/// model. The encoder is overloaded while its report stands at its limit. A
/// later report gives it room again, and the first ticket has its turn
/// then: its request is placed with its item's encoder.
#[tokio::test(start_paused = true)]
async fn an_encoder_with_no_room_holds_a_request_with_an_item_and_one_with_none() {
    let engine = gated_by_encoders();
    let three = Three::of([1, 1, 1], |_, _| false);
    let said: Said<'_> = (&[PLAIN; 1], &[1; 1]);
    let (feed, channel) = monitor(&queued(&[3]));
    engine.set_loads(channel);
    #[expect(
        clippy::disallowed_methods,
        reason = "the case holds the task's handle and ends the task"
    )]
    let task = tokio::spawn(engine.run());
    settle().await;
    let item = EncodeItems {
        keys: &KEYS,
        ..EncodeItems::default()
    };
    let place = |encode, ticket| engine.place(&request(&three, said, encode, ticket));

    let first = place(Some(item), None).expect("three wait where four fit");
    feed.publish(&queued(&[5]));
    settle().await;
    let waits = place(Some(item), None).map(drop);
    let Err(Unplaced::Held(ticket)) = waits else {
        panic!("the encoder has no room: {waits:?}");
    };
    let bare = place(None, None).map(drop);
    assert!(
        matches!(bare, Err(Unplaced::Held(_))),
        "a request with no item reads it: {bare:?}"
    );
    assert_eq!(counted(engine, AdmissionResult::Held), 2);

    feed.publish(&queued(&[1]));
    settle().await;
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    let placed = place(Some(item), Some(ticket)).expect("its turn came");
    assert_eq!(placed.encoders.workers().len(), 1, "the item's encoder");
    drop((first, placed));
    task.abort();
}

/// No hold takes a request with an item whose own binding states another
/// plan: its decision declines it under the binding's name, and its host
/// places it. The model's binding here is a pair's, under an admission
/// that holds requests. A request with no item is the pair's: one books
/// its part, and the next takes a ticket. A request with an item is
/// declined at once behind that full load limit. It takes no ticket, books
/// nothing, and no answer counts it.
#[test]
fn no_hold_takes_a_request_with_an_item_of_another_plans_binding() {
    // One prefill of one send.
    let lines = json!({ "prefill": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
    let pair = PolicySpec::pair_presets("round_robin", "round_robin").expect("the presets");
    let engine = holding(pair, lines);
    let three = Three::of([1, 1, 1], |_, _| false);
    let said: Said<'_> = (&[PLAIN; 1], &[1; 1]);
    let item = EncodeItems {
        keys: &KEYS,
        ..EncodeItems::default()
    };
    let place = |encode| engine.place(&request(&three, said, encode, None));

    let first = place(None).expect("room: the pair's own road");
    assert_eq!(held(engine), (vec![1.0], 1));
    let declined = place(Some(item)).map(drop);
    let under_its_binding = matches!(
        declined,
        Err(Unplaced::Shed {
            emptied_by: BINDING,
            ..
        })
    );
    assert!(under_its_binding, "declined at once: {declined:?}");
    assert_eq!(counted(engine, AdmissionResult::Held), 0, "no ticket");
    assert_eq!(counted(engine, AdmissionResult::Passed), 1, "the pair's");
    assert_eq!(held(engine), (vec![1.0], 1), "nothing more is booked");
    let bare = place(None).map(drop);
    assert!(
        matches!(bare, Err(Unplaced::Held(_))),
        "one with no item waits as a pair: {bare:?}"
    );
    drop(first);
}
