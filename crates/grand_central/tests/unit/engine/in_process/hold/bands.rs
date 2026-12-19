//! A queue's own words in a host's own process, from the document to the
//! ticket: the queue of an admission's scheduler that takes a request's
//! band states the wait its ticket is told and the size that sheds the
//! next, and a queue's reserve keeps its share of every load limit from
//! the bands under it, until a ticket of theirs is starved.

use std::time::Duration;

use super::*;
use crate::engine::{
    framework::admission::Part,
    in_process::tickets::{Room, Rooms},
};

/// A request of a band in a queue of one ticket finds the load limit
/// full: its ticket states that queue's longest wait, and at the queue's
/// size the next request of the band is shed under the admission's name,
/// with a hint of the scheduler's range. A band of another queue takes a
/// ticket still, for its own queue's longest wait, until the scheduler's
/// cap bounds the tickets of every queue together. The queue's refusal is
/// counted `band-full` while the scheduler's hold has room, and `full`
/// where both caps stand reached.
#[test]
fn a_band_reads_its_entrys_longest_wait_and_cap() {
    // Two workers of one send each: the load limit's ceiling is two.
    let load_limits =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
    let queues = json!([
        { "priority": -101, "size": 3, "timeout_ms": 1000 },
        { "priority": -100, "size": 1, "timeout_ms": 250 },
        { "priority": -1, "size": 3, "timeout_ms": 1000 },
    ]);
    let document = queued(holding(stock("round_robin"), 1, load_limits, 3), queues);
    let engine = hosted(&document);
    let members = PublishedList::new(pool(2));
    let place = |priority: i32| {
        let request = request(priority, 0, None, WorkerLists::Single(members.lent()));
        engine.place(&request)
    };
    let fitted: Vec<_> = (0..2).map(|_| place(-100).expect("room")).collect();
    let waits = |answer: Result<_, Unplaced>| match answer.map(|_| ()) {
        Err(Unplaced::Held(ticket)) => ticket,
        other => panic!("the load limit is full: {other:?}"),
    };

    let own = waits(place(-100));
    assert_eq!(own.max_wait_micros, 250_000, "the queue's longest wait");
    let full = place(-100).map(|_| ());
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
        "the queue holds one ticket: {full:?}"
    );
    // The queue's own size refused, with room under the scheduler's cap of
    // three: the count names that refusal by itself, and `full` stays the
    // scheduler's.
    assert_eq!(counted(engine, AdmissionResult::BandFull), 1);
    assert_eq!(counted(engine, AdmissionResult::Full), 0);

    let other = waits(place(-50));
    assert_eq!(other.max_wait_micros, 1_000_000, "the other queue's wait");
    waits(place(-50));
    let over = place(-50).map(|_| ());
    let shed = matches!(
        over,
        Err(Unplaced::Shed {
            reason: ShedReason::FlowLimit,
            ..
        })
    );
    assert!(shed, "the scheduler holds three tickets: {over:?}");
    // Both caps stand reached now. The band's next refusal is the
    // scheduler's: a larger size of the queue's would not have held it.
    let both = place(-100).map(|_| ());
    assert!(matches!(both, Err(Unplaced::Shed { .. })), "{both:?}");
    assert_eq!(counted(engine, AdmissionResult::Full), 1);
    assert_eq!(counted(engine, AdmissionResult::BandFull), 1);
    drop(fitted);
}

/// A later document's store and its push stand under one hold of the
/// file's lock: a request behind the store waits for the push, finds the
/// moved ticket in its queue, and is shed at the queue's size.
#[test]
fn a_request_behind_the_store_of_a_later_document_waits_for_its_push() {
    // Two workers of one send each: the load limit's ceiling is two.
    let load_limits =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
    let of = |number: u64, own: i32| {
        let queues = json!([
            { "priority": -200, "size": 3, "timeout_ms": 1000 },
            { "priority": own, "size": 1, "timeout_ms": 250 },
        ]);
        let document = holding(stock("round_robin"), number, load_limits.clone(), 3);
        queued(document, queues)
    };
    let engine = hosted(&of(1, -1));
    let members: &'static PublishedList = Box::leak(Box::new(PublishedList::new(pool(2))));
    let place = move || {
        let request = request(-100, 0, None, WorkerLists::Single(members.lent()));
        engine.place(&request)
    };
    let mut sent: Vec<_> = (0..2).map(|_| place().expect("room")).collect();
    for placed in &mut sent {
        placed.sent(Side::Single);
    }
    let standing = place().map(drop);
    assert!(matches!(standing, Err(Unplaced::Held(_))), "{standing:?}");

    let refused = asked_behind_the_store(engine, &of(2, -50), move || place().map(drop));
    assert!(
        matches!(
            refused,
            Err(Unplaced::Shed {
                reason: ShedReason::FlowLimit,
                emptied_by: ADMISSION,
                ..
            })
        ),
        "the queue holds its one ticket: {refused:?}"
    );
    assert_eq!(counted(engine, AdmissionResult::BandFull), 1);
    drop(sent);
}

/// A request behind a later document's store passes no waiting ticket.
#[test]
fn a_request_behind_the_store_of_a_later_document_passes_no_waiting_ticket() {
    let load_limits =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
    let of = |number: u64, own: i32| {
        let queues = json!([{ "priority": own, "size": 3, "timeout_ms": 1000 }]);
        let document = holding(stock("round_robin"), number, load_limits.clone(), 3);
        queued(document, queues)
    };
    let engine = hosted(&of(1, -1));
    let members: &'static PublishedList = Box::leak(Box::new(PublishedList::new(pool(1))));
    let place = move |ticket: Option<Ticket>| {
        let request = request(-100, 0, ticket, WorkerLists::Single(members.lent()));
        engine.place(&request)
    };
    let first = place(None).expect("room");
    let waits = place(None).map(drop);
    let Err(Unplaced::Held(standing)) = waits else {
        panic!("the load limit is full: {waits:?}");
    };

    let behind = asked_behind_the_store(engine, &of(2, -50), move || place(None).map(drop));
    assert!(
        matches!(behind, Err(Unplaced::Held(_))),
        "the place went to the ticket that waited: {behind:?}"
    );
    let turned = place(Some(standing)).expect("its turn came at the push");
    drop((first, turned));
}

/// Puts `later` in force on `engine` and answers what `ask` answered on a
/// second thread behind the store. The case fails unless that request
/// reaches the file's lock, held by the push.
fn asked_behind_the_store(
    engine: &'static InProcess,
    later: &PolicySpec,
    ask: impl FnOnce() -> Result<(), Unplaced> + Send + 'static,
) -> Result<(), Unplaced> {
    use std::{cell::Cell, rc::Rc, sync::mpsc, thread};

    use crate::engine::in_process::{
        document::tests::behind_the_store, tickets::tests::at_the_file,
    };

    let asked = Rc::new(Cell::new(None));
    let asks = Rc::clone(&asked);
    let (reaches, reached) = mpsc::channel();
    behind_the_store(move || {
        let asking = thread::spawn(move || {
            at_the_file(move || reaches.send(()).expect("the case waits for the word"));
            ask()
        });
        let at_the_lock = reached.recv_timeout(Duration::from_secs(30));
        assert!(at_the_lock.is_ok(), "the request comes to the file's lock");
        assert!(!asking.is_finished(), "the request waits for the push");
        asks.set(Some(asking));
    });
    engine
        .apply(validated(later))
        .expect("a number above the standing");
    let asking = asked.take().expect("the step ran behind the store");
    asking.join().expect("the thread's call")
}

/// The count of a queue's own size is told where a scheduler's queues
/// split its bands, a count of zero too, in each band they hold. A
/// document whose one queue holds every band tells no row of it: the
/// queue's size is the cap. Neither does a scheduler of several queues
/// once its mode is `count-only`: it refuses no request at a cap.
#[test]
fn the_count_of_an_entrys_own_cap_is_told_where_an_entry_is_listed() {
    let told = |mode: AdmissionMode, queues: Option<Value>| {
        let load_limits =
            json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
        let mut document = holding(stock("round_robin"), 1, load_limits, 3);
        if let Some(queues) = queues {
            document = queued(document, queues);
        }
        let batch = document.admissions.get_mut("batch").expect("the admission");
        let scheduler = batch.scheduler.as_mut().expect("a scheduler");
        scheduler.mode = mode;
        let mut rows = Vec::new();
        hosted(&document).admission_counts(|row| {
            if row.result == AdmissionResult::BandFull {
                rows.push((row.band, row.count));
            }
        });
        rows
    };
    let enforce = AdmissionMode::Enforce;
    assert!(told(enforce, None).is_empty(), "one queue, no row");
    let queues = json!([
        { "priority": -101, "size": 3, "timeout_ms": 1000 },
        { "priority": -100, "size": 1, "timeout_ms": 250 },
        { "priority": -1, "size": 3, "timeout_ms": 1000 },
    ]);
    let counting = told(AdmissionMode::CountOnly, Some(queues.clone()));
    assert!(counting.is_empty(), "no row under count-only: {counting:?}");
    let listed = told(enforce, Some(queues));
    assert!(listed.contains(&(Some(-100), 0)), "{listed:?}");
    assert!(listed.iter().all(|(_, count)| *count == 0), "{listed:?}");
}

/// `document`, whose admission `batch` holds its bands in two queues of
/// its one queue's size and wait: the bands from -10 to -1, which reserve
/// half of every load limit, and the bands under them.
fn reserving(document: PolicySpec) -> PolicySpec {
    let batch = document.admissions.get("batch").expect("the admission");
    let scheduler = batch.scheduler.as_ref().expect("a scheduler");
    let (size, wait) = (scheduler.queues[0].size, scheduler.queues[0].timeout_ms);
    let queues = json!([
        { "priority": -11, "size": size, "timeout_ms": wait },
        {
            "priority": -1,
            "size": size,
            "timeout_ms": wait,
            "reserved_share": 0.5,
        },
    ]);
    queued(document, queues)
}

/// What `engine` counted of the admission `batch` under the answer
/// `result` in `band`: one of the four bands that are counted by name, or
/// `None` for every other band together.
fn counted_in(engine: &InProcess, band: Option<i32>, result: AdmissionResult) -> u64 {
    let mut count = 0;
    engine.admission_counts(|row| {
        if row.admission == "batch" && row.band == band && row.result == result {
            count = row.count;
        }
    });
    count
}

#[tokio::test]
async fn a_band_under_a_reserve_waits_while_the_reserve_takes_the_band_over_it() {
    // Each worker holds two sends. The half reserve leaves one for band -100.
    let load_limits =
        json!({ "single": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }] });
    let engine = hosted(&reserving(holding(stock("round_robin"), 1, load_limits, 3)));
    let members = PublishedList::new(pool(2));
    let place = |priority: i32, ticket: Option<Ticket>| {
        let request = request(priority, 0, ticket, WorkerLists::Single(members.lent()));
        engine.place(&request)
    };
    let mut low: Vec<_> = (0..2).map(|_| place(-100, None).expect("room")).collect();
    let waits = place(-100, None).map(|_| ());
    let Err(Unplaced::Held(ticket)) = waits else {
        panic!("both workers are at the lower mark of one: {waits:?}");
    };
    assert_eq!(held(engine).0, [2.0], "one pick on each worker");
    // Band -5 can place a second request on each worker.
    let high: Vec<_> = (0..2)
        .map(|_| place(-5, None).expect("the reserve"))
        .collect();
    assert_eq!(held(engine).0, [4.0]);
    // The band -5 is counted with the bands that have no row of their own.
    assert_eq!(counted_in(engine, None, AdmissionResult::Passed), 2);

    // Both workers fall from two picks to one, still at the lower mark.
    drop(high);
    engine.sweep(Instant::now());
    assert_eq!(held(engine).0, [2.0]);
    assert!(!engine.tickets.turned_for(ticket.id, MODEL, FIRST));
    // Zero on one worker clears its lower mark. The turn leaves 0 + 1
    // picks on the workers. Placing the ticket adds one.
    drop(low.pop());
    engine.sweep(Instant::now());
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    assert_eq!(held(engine).0, [1.0], "the turn adds no load");
    let placed = place(-100, Some(ticket)).expect("its turn came");
    assert_eq!(held(engine).0, [2.0], "the new pick counts");
    drop((placed, low));
}

/// A turn of the band under a reserve comes back to a worker at that
/// band's mark again: its ticket waits again, and the room that its turn
/// kept goes to the ticket of the band over it, which the worker has room for.
#[tokio::test]
async fn a_turn_given_back_under_a_reserve_goes_to_the_band_over_it() {
    // The worker holds two sends. The half reserve leaves one for band -100.
    let load_limits =
        json!({ "single": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }] });
    let engine = hosted(&reserving(holding(stock("round_robin"), 1, load_limits, 3)));
    let members = PublishedList::new(pool(1));
    let place = |priority: i32, ticket: Option<Ticket>| {
        let request = request(priority, 0, ticket, WorkerLists::Single(members.lent()));
        engine.place(&request)
    };
    let waits = |answer: Result<_, Unplaced>| match answer.map(|_| ()) {
        Err(Unplaced::Held(ticket)) => ticket,
        other => panic!("the worker has no room for its band: {other:?}"),
    };
    let stays = place(-100, None).expect("room under the lower mark");
    let low = waits(place(-100, None));
    drop(stays);
    engine.sweep(Instant::now());
    assert_eq!(engine.turn(low).await, Turn::Now);
    // The one worker with room is kept for the turn that is out.
    let high = waits(place(-5, None));

    // A send of a band that is not held takes the worker to the lower mark.
    let mut sent = place(0, None).expect("no admission holds its band");
    sent.sent(Side::Single);
    let again = waits(place(-100, Some(low)));
    assert_eq!(again.id, low.id, "its own ticket");
    assert!(!engine.tickets.turned_for(again.id, MODEL, FIRST));
    assert_eq!(engine.turn(high).await, Turn::Now, "the reserve's band");
    let placed = place(-5, Some(high)).expect("its turn came");
    assert_eq!(held(engine).0, [2.0], "the send and the reserve's pick");
    drop((placed, sent));
}

#[tokio::test]
async fn a_starved_ticket_takes_the_room_a_reserve_keeps_from_its_band() {
    // The worker holds two sends. A three-quarter reserve leaves a mark
    // of half a send for band -100, whose tickets age at 100 milliseconds.
    let load_limits =
        json!({ "single": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }] });
    let queues = json!([
        { "priority": -101, "size": 3, "timeout_ms": 1000 },
        {
            "priority": -100,
            "size": 3,
            "timeout_ms": 1000,
            "starvation_threshold_ms": 100,
        },
        { "priority": -11, "size": 3, "timeout_ms": 1000 },
        {
            "priority": -1,
            "size": 3,
            "timeout_ms": 1000,
            "reserved_share": 0.75,
        },
    ]);
    let mut document = queued(holding(stock("round_robin"), 1, load_limits, 3), queues);
    document.bindings[0]
        .overload
        .get_or_insert_default()
        .shed_when_all_vetoed = true;
    let engine = hosted(&document);
    let members = PublishedList::new(pool(1));
    let place = |ticket: Option<Ticket>| {
        let request = request(-100, 0, ticket, WorkerLists::Single(members.lent()));
        engine.place(&request)
    };
    // A ticket of the band, between an instant ahead of its issue and one
    // behind it.
    let issue = || {
        let ahead = Instant::now();
        let waits = place(None).map(|_| ());
        let Err(Unplaced::Held(ticket)) = waits else {
            panic!("the worker is over the lower mark: {waits:?}");
        };
        (ticket, ahead, Instant::now())
    };
    let age = Duration::from_millis(100);

    // The first pick brings the worker from zero to one, over half a send.
    let initial = place(None).expect("the idle worker has room");
    let (first, ahead, behind) = issue();
    engine.sweep(ahead);
    assert!(!engine.tickets.turned_for(first.id, MODEL, FIRST));
    // At its threshold the ticket sees one pick under the whole mark of two.
    engine.sweep(behind + age);
    assert_eq!(engine.turn(first).await, Turn::Now);
    assert_eq!(held(engine).0, [1.0], "only the first pick");
    let placed = place(Some(first)).expect("its turn came");
    assert_eq!(held(engine).0, [2.0], "the pick fills the reserve");

    // Two picks reach the whole mark. Taking one off leaves one, above
    // the lower mark of 0.5 and below the whole reopen mark of 1.8.
    let (next, _, later) = issue();
    engine.sweep(later + age);
    assert!(!engine.tickets.turned_for(next.id, MODEL, FIRST));
    drop(initial);
    engine.sweep(later + age);
    assert_eq!(engine.turn(next).await, Turn::Now);
    assert_eq!(held(engine).0, [1.0], "only the pick that remains");
    let taken = place(Some(next)).expect("its turn came");
    assert_eq!(held(engine).0, [2.0], "the reserve is full again");
    drop((placed, taken));
}

#[test]
fn a_queue_covering_every_priority_sizes_a_ticket_only_until_it_starves() {
    use super::super::{step, Step};

    let now = Instant::now();
    for order in ["first-fit", "best-fit"] {
        let limits =
            json!({ "single": [{ "limit": 100, "metrics": [{ "name": "sent.tokens" }] }] });
        let queues = json!([{
            "size": 3, "timeout_ms": 1000, "starvation_threshold_ms": 100, "order": order
        }]);
        let engine = hosted(&queued(holding(stock("round_robin"), 1, limits, 3), queues));
        let members = PublishedList::new(pool(1));
        let lists = WorkerLists::Single(members.lent());
        let placed = engine.place(&PlaceRequest {
            prompt: Prompt {
                tokens: Some(&[7; 60]),
                ..Prompt::NONE
            },
            ..request(0, 0, None, lists)
        });
        let placed = placed.expect("60 of 100 tokens");
        let document = engine.in_force();
        let room = document.room("batch", MODEL, FIRST).expect("the admission");
        let turn = Part {
            tokens: 40,
            uncached: 0,
        };
        assert!(Room::book(&room, turn, FIRST, Some(i32::MAX)));
        let facts = RequestFacts {
            model: MODEL,
            prompt_tokens: 50,
            ..RequestFacts::default()
        };
        let own = engine.under(&document);
        let Step::Answer(Decision::Queue(queue)) =
            step(own, &room, &facts, FIRST, None, None, now, true)
        else {
            panic!("the only worker has a turn out");
        };
        Room::unbook(&room, turn, FIRST);
        let turned = |ms| {
            engine
                .tickets
                .sweep(&*document, now + Duration::from_millis(ms));
            engine.tickets.turned_for(queue.ticket, MODEL, FIRST)
        };
        assert_eq!([turned(99), turned(100)], [false, true], "{order}");
        engine
            .tickets
            .give_up(queue.ticket, &*document, now + Duration::from_millis(100));
        drop(placed);
    }
}

#[test]
fn a_rooms_look_says_what_its_booking_says_over_each_kind_of_load_limit() {
    let check = |term: &str, reserves: bool| {
        let load_limits = json!({ "single": [{ "limit": 1000, "metrics": [{ "name": term }] }] });
        let mut document = holding(stock("round_robin"), 1, load_limits, 3);
        if reserves {
            document = reserving(document);
        }
        let engine = hosted(&document);
        let members = PublishedList::new(pool(2));
        let ids = [7_u32; 600];
        let prompt = Prompt {
            tokens: Some(&ids),
            ..Prompt::NONE
        };
        let lists = WorkerLists::Single(members.lent());
        let first = engine.place(&PlaceRequest {
            prompt,
            ..request(-5, 0, None, lists)
        });
        let first = first.expect("room for the first request");
        assert_eq!(held(engine), (vec![600.0], 1), "{term}");
        let room = engine.in_force().room("batch", MODEL, FIRST);
        let room = room.expect("the admission holds the model's requests");
        let part = Part {
            tokens: 500,
            uncached: 100,
        };
        // The workers hold 600 and zero. Both have room under 1,000.
        // Under the half reserve only the idle worker is below 500.
        // A turn stands while there are more workers with room than turns out.
        let lower = if reserves { 1 } else { 2 };
        for (band, free) in [(-100, lower), (-5, 2)] {
            for out in 0..=free {
                let looked = Room::candidate(&room, part, FIRST, band);
                let booked = Room::book(&room, part, FIRST, Some(band));
                let room_left = out < free;
                assert_eq!(
                    (looked, booked),
                    (room_left, room_left),
                    "{term}, reserve {reserves}, band {band}, {out} turns out"
                );
            }
            assert_eq!(held(engine), (vec![600.0], 1), "only the pick counts");
            for _ in 0..free {
                Room::unbook(&room, part, FIRST);
            }
        }
        drop(first);
    };
    for term in ["sent.tokens", "sent.uncached_tokens"] {
        for reserves in [false, true] {
            check(term, reserves);
        }
    }
}

/// Under `count-only` a reserve holds nothing and is counted: a request of
/// a band under the queue that finds its band's ceiling full is placed at
/// once and counted `would-hold`, while the load limit's use is under its
/// whole ceiling. A request of the queue's own band passes into the
/// reserve.
#[test]
fn a_reserve_under_count_only_counts_what_it_would_hold_and_places_it() {
    // Two workers of two sends each: the load limit's ceiling is four, and
    // the bands under the queue read two of it.
    let load_limits =
        json!({ "single": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }] });
    let engine = log_hosted(&reserving(logging(
        stock("round_robin"),
        1,
        load_limits,
        1.0,
    )));
    let members = PublishedList::new(pool(2));
    let place = |priority: i32| {
        let request = request(priority, 0, None, WorkerLists::Single(members.lent()));
        engine.place(&request).expect("a placement")
    };
    // Nothing is booked at the whole share: a send alone is in the use.
    let mut sent = [place(-100), place(-100)];
    for placed in &mut sent {
        placed.sent(Side::Single);
    }
    assert_eq!(held(engine).0, [2.0]);
    let over = place(-100);
    let high = place(-5);
    let low = |result| counted_in(engine, Some(-100), result);
    assert_eq!(low(AdmissionResult::Passed), 2);
    assert_eq!(low(AdmissionResult::WouldHold), 1, "at its band's ceiling");
    // The band -5 is counted with the bands that have no row of their own.
    assert_eq!(counted_in(engine, None, AdmissionResult::Passed), 1);
    assert_eq!(counted_in(engine, None, AdmissionResult::WouldHold), 0);
    drop((sent, over, high));
}

#[tokio::test]
async fn a_load_limit_clears_for_a_band_at_the_reopen_mark_of_its_own_ceiling() {
    // Each worker closes at eight and reopens at four. The half reserve
    // gives band -100 a mark of four and a reopen mark of two.
    let load_limits = json!({
        "single": [
            { "limit": 8, "metrics": [{ "name": "sent.requests" }], "reopen_at_percent": 50 },
        ],
    });
    let engine = hosted(&reserving(holding(stock("round_robin"), 1, load_limits, 8)));
    let members = PublishedList::new(pool(4));
    let place = |priority: i32, ticket: Option<Ticket>| {
        let request = request(priority, 0, ticket, WorkerLists::Single(members.lent()));
        engine.place(&request)
    };
    let waits = |priority: i32| match place(priority, None).map(|_| ()) {
        Err(Unplaced::Held(ticket)) => ticket,
        other => panic!("no room for the band {priority}: {other:?}"),
    };
    let turned = |ticket: Ticket| engine.tickets.turned_for(ticket.id, MODEL, FIRST);
    let swept = || {
        engine.sweep(Instant::now());
        held(engine).0
    };
    // Four rounds in each band put four low and four high picks on each worker.
    let mut low: Vec<_> = (0..16).map(|_| place(-100, None).expect("room")).collect();
    let lower = waits(-100);
    let mut high: Vec<_> = (0..16)
        .map(|_| place(-5, None).expect("the reserve"))
        .collect();
    let upper = waits(-5);
    assert_eq!(held(engine).0, [32.0]);

    // Five picks on each worker leave both tickets waiting. One worker
    // falling to four gives the upper ticket its turn at 4 + 3 * 5.
    high.truncate(4);
    assert_eq!(swept(), [20.0]);
    assert_eq!([upper, lower].map(turned), [false, false]);
    drop(high.pop());
    assert_eq!(swept(), [19.0]);
    assert_eq!([upper, lower].map(turned), [true, false]);
    assert_eq!(engine.turn(upper).await, Turn::Now);
    let upper = place(-5, Some(upper)).expect("its turn came");
    assert_eq!(held(engine).0, [20.0], "the upper pick adds one");

    // Three low picks on each worker are under four but over two.
    // One worker falling to two gives the lower ticket its turn at 2 + 3 * 3.
    drop((upper, high));
    low.truncate(12);
    assert_eq!(swept(), [12.0]);
    assert!(!turned(lower));
    drop(low.pop());
    assert_eq!(swept(), [11.0]);
    assert_eq!(engine.turn(lower).await, Turn::Now);
    let lower = place(-100, Some(lower)).expect("its turn came");
    assert_eq!(held(engine).0, [12.0], "the lower pick adds one");
    drop((lower, low));
}

/// Shares such as 0.7 times 90 read a step under 63, where a whole percent stands exactly.
#[tokio::test]
async fn a_whole_ceiling_and_a_whole_mark_stand_exactly() {
    let hosting = |limit: u16, field: &str, percent: u8| {
        let mut load_limit = json!({ "limit": limit, "metrics": [{ "name": "sent.requests" }] });
        load_limit[field] = json!(percent);
        let load_limits = json!({ "single": [load_limit] });
        hosted(&holding(stock("round_robin"), 1, load_limits, 8))
    };
    let members = PublishedList::new(pool(1));
    let place = |engine: &'static InProcess, ticket: Option<Ticket>| {
        let request = request(-100, 0, ticket, WorkerLists::Single(members.lent()));
        engine.place(&request)
    };

    for (limit, percent, ceiling) in [(90_u16, 30_u8, 63_u16), (625, 36, 400)] {
        let engine = hosting(limit, "headroom_percent", percent);
        let placed: Vec<_> = (0..ceiling)
            .map(|_| place(engine, None).expect("under the ceiling"))
            .collect();
        assert_eq!(held(engine).0, [f64::from(ceiling)], "{percent}");
        let over = place(engine, None).map(|_| ());
        assert!(
            matches!(over, Err(Unplaced::Held(_))),
            "{percent}: the ceiling is {ceiling}: {over:?}"
        );
        drop(placed);
    }

    for (limit, percent, mark) in [(100_u16, 29_u8, 29_u16), (90, 70, 63), (50, 58, 29)] {
        let engine = hosting(limit, "reopen_at_percent", percent);
        let mut placed: Vec<_> = (0..limit)
            .map(|_| place(engine, None).expect("under the ceiling"))
            .collect();
        let ticket = match place(engine, None).map(|_| ()) {
            Err(Unplaced::Held(ticket)) => ticket,
            other => panic!("the load limit is full: {other:?}"),
        };
        // The use behind the upkeep's pass, and whether the ticket has its turn.
        let swept = || {
            engine.sweep(Instant::now());
            let turned = engine.tickets.turned_for(ticket.id, MODEL, FIRST);
            (held(engine).0, turned)
        };
        let over = f64::from(mark + 1);
        placed.truncate(usize::from(mark + 1));
        assert_eq!(swept(), (vec![over], false), "{percent}: over the mark");
        placed.truncate(usize::from(mark));
        let at = (vec![f64::from(mark)], true);
        assert_eq!(swept(), at, "{percent}: the turn comes at the mark");
        assert_eq!(engine.turn(ticket).await, Turn::Now);
        let turned = place(engine, Some(ticket)).expect("its turn came");
        drop((turned, placed));
    }
}

/// 100 less 15 percent is 85, and the mark, 90 percent of 85, is 76.5: the turn comes at 76.
#[tokio::test]
async fn a_full_load_limit_is_crossed_at_its_whole_ceiling() {
    let load_limits = json!({
        "single": [{
            "limit": 100,
            "metrics": [{ "name": "sent.requests" }],
            "headroom_percent": 15,
        }],
    });
    let engine = hosted(&holding(stock("round_robin"), 1, load_limits, 8));
    let members = PublishedList::new(pool(1));
    let place = |ticket: Option<Ticket>| {
        let request = request(-100, 0, ticket, WorkerLists::Single(members.lent()));
        engine.place(&request)
    };
    let mut placed: Vec<_> = (0..85)
        .map(|_| place(None).expect("under the ceiling of 85"))
        .collect();
    assert_eq!(held(engine).0, [85.0]);
    let ticket = match place(None).map(|_| ()) {
        Err(Unplaced::Held(ticket)) => ticket,
        other => panic!("the load limit is full: {other:?}"),
    };
    // The use behind the upkeep's pass, once `left` requests are still in flight, and
    // whether the ticket has its turn.
    let mut swept = |left: u16| {
        placed.truncate(usize::from(left));
        engine.sweep(Instant::now());
        let turned = engine.tickets.turned_for(ticket.id, MODEL, FIRST);
        (held(engine).0, turned)
    };
    for left in [84_u16, 80, 77] {
        let over = (vec![f64::from(left)], false);
        assert_eq!(swept(left), over, "crossed over its mark");
    }
    assert_eq!(swept(76), (vec![76.0], true), "the turn comes at the mark");
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    let turned = place(Some(ticket)).expect("its turn came");
    drop((turned, placed));
}

/// A worker at 2 stands under its own ceiling of 2.4 and takes a third: ten workers take 30.
#[test]
fn each_worker_under_a_ceiling_of_a_fraction_takes_the_request_that_crosses_it() {
    let load_limits = json!({
        "single": [{
            "limit": 3,
            "metrics": [{ "name": "sent.requests" }],
            "headroom_percent": 20,
        }],
    });
    let engine = hosted(&holding(stock("round_robin"), 1, load_limits, 8));
    let members = PublishedList::new(pool(10));
    let place = || {
        let request = request(-100, 0, None, WorkerLists::Single(members.lent()));
        engine.place(&request)
    };
    let placed: Vec<_> = (0..30)
        .map(|_| place().expect("a worker under its ceiling of 2.4"))
        .collect();
    assert_eq!(held(engine).0, [30.0]);
    let over = place().map(|_| ());
    assert!(
        matches!(over, Err(Unplaced::Held(_))),
        "each worker stands at 3: {over:?}"
    );
    drop(placed);
}

/// A limit of 0.007 keeps its own bits, where 0.007 times 100 over 100 is another number.
#[test]
fn a_limit_under_no_headroom_stands_as_written() {
    let load_limits = json!({
        "single": [{
            "limit": 0.007,
            "metrics": [{ "name": "sent.requests", "multiplier": 0.001 }],
        }],
    });
    let engine = hosted(&holding(stock("round_robin"), 1, load_limits, 8));
    let members = PublishedList::new(pool(1));
    let request = request(-100, 0, None, WorkerLists::Single(members.lent()));
    let placed = engine.place(&request).expect("under the ceiling");
    let mut ceilings = Vec::new();
    engine.admission_load_limits(|load_limit| ceilings.push(load_limit.ceiling.to_bits()));
    assert_eq!(ceilings, [0.007_f64.to_bits()]);
    drop(placed);
}
