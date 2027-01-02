use std::time::Duration;

use super::*;
use crate::engine::{
    framework::admission::Part,
    in_process::tickets::{Room, Rooms},
};

#[test]
fn a_band_reads_its_entrys_longest_wait_and_cap() {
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
    let both = place(-100).map(|_| ());
    assert!(matches!(both, Err(Unplaced::Shed { .. })), "{both:?}");
    assert_eq!(counted(engine, AdmissionResult::Full), 1);
    assert_eq!(counted(engine, AdmissionResult::BandFull), 1);
    drop(fitted);
}

#[test]
fn a_request_behind_the_store_of_a_later_document_waits_for_its_push() {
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

#[test]
fn the_count_of_an_entrys_own_cap_is_told_where_an_entry_is_listed() {
    let told = |queues: Option<Value>| {
        let load_limits =
            json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
        let mut document = holding(stock("round_robin"), 1, load_limits, 3);
        if let Some(queues) = queues {
            document = queued(document, queues);
        }
        let mut rows = Vec::new();
        hosted(&document).admission_counts(|row| {
            if row.result == AdmissionResult::BandFull {
                rows.push((row.band, row.count));
            }
        });
        rows
    };
    assert!(told(None).is_empty(), "one queue, no row");
    let queues = json!([
        { "priority": -101, "size": 3, "timeout_ms": 1000 },
        { "priority": -100, "size": 1, "timeout_ms": 250 },
        { "priority": -1, "size": 3, "timeout_ms": 1000 },
    ]);
    let listed = told(Some(queues));
    assert!(listed.contains(&(Some(-100), 0)), "{listed:?}");
    assert!(listed.iter().all(|(_, count)| *count == 0), "{listed:?}");
}

fn reserving(document: PolicySpec) -> PolicySpec {
    let batch = document.admissions.get("batch").expect("the admission");
    let scheduler = batch.scheduler.as_ref().expect("a scheduler");
    let (size, wait) = (scheduler.queues[0].size, scheduler.queues[0].timeout_ms);
    let queues = json!([
        {
            "priority": -11,
            "size": size,
            "timeout_ms": wait,
            "limit_percent": 50,
        },
        {
            "priority": -1,
            "size": size,
            "timeout_ms": wait,
        },
    ]);
    queued(document, queues)
}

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
    let high: Vec<_> = (0..2)
        .map(|_| place(-5, None).expect("the reserve"))
        .collect();
    assert_eq!(held(engine).0, [4.0]);
    assert_eq!(counted_in(engine, None, AdmissionResult::Passed), 2);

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

#[tokio::test]
async fn a_starved_ticket_takes_the_room_a_reserve_keeps_from_its_band() {
    // The worker holds two sends. A three-quarter reserve leaves a mark
    // of half a send for band -100, whose tickets age at 100 milliseconds.
    let load_limits =
        json!({ "single": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }] });
    let queues = json!([
        { "priority": -101, "size": 3, "timeout_ms": 1000, "limit_percent": 25 },
        {
            "priority": -100,
            "size": 3,
            "timeout_ms": 1000,
            "limit_percent": 25,
            "starvation_threshold_ms": 100,
        },
        { "priority": -11, "size": 3, "timeout_ms": 1000, "limit_percent": 25 },
        {
            "priority": -1,
            "size": 3,
            "timeout_ms": 1000,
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
    let issue = || {
        let ahead = Instant::now();
        let waits = place(None).map(|_| ());
        let Err(Unplaced::Held(ticket)) = waits else {
            panic!("the worker is over the lower mark: {waits:?}");
        };
        (ticket, ahead, Instant::now())
    };
    let age = Duration::from_millis(100);

    let initial = place(None).expect("the idle worker has room");
    let (first, ahead, behind) = issue();
    engine.sweep(ahead);
    assert!(!engine.tickets.turned_for(first.id, MODEL, FIRST));
    engine.sweep(behind + age);
    assert_eq!(engine.turn(first).await, Turn::Now);
    assert_eq!(held(engine).0, [1.0], "only the first pick");
    let placed = place(Some(first)).expect("its turn came");
    assert_eq!(held(engine).0, [2.0], "the pick fills the reserve");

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
            output: 0,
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
            output: 0,
        };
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

#[test]
fn a_reserve_holds_the_lower_band_while_the_upper_band_passes() {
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
        engine.place(&request)
    };
    let mut sent = [place(-100).expect("1"), place(-100).expect("2")];
    for placed in &mut sent {
        placed.sent(Side::Single);
    }
    assert_eq!(held(engine).0, [2.0]);
    assert!(matches!(place(-100), Err(Unplaced::Held(_))));
    let high = place(-5).expect("upper band passes");
    let low = |result| counted_in(engine, Some(-100), result);
    assert_eq!(low(AdmissionResult::Passed), 2);
    assert_eq!(low(AdmissionResult::Held), 1, "at its band's ceiling");
    assert_eq!(counted_in(engine, None, AdmissionResult::Passed), 1);
    assert_eq!(counted_in(engine, None, AdmissionResult::Held), 0);
    drop((sent, high));
}

#[tokio::test]
async fn a_load_limit_clears_for_a_band_at_the_reopen_mark_of_its_own_ceiling() {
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
    let mut low: Vec<_> = (0..16).map(|_| place(-100, None).expect("room")).collect();
    let lower = waits(-100);
    let mut high: Vec<_> = (0..16)
        .map(|_| place(-5, None).expect("the reserve"))
        .collect();
    let upper = waits(-5);
    assert_eq!(held(engine).0, [32.0]);

    high.truncate(4);
    assert_eq!(swept(), [20.0]);
    assert_eq!([upper, lower].map(turned), [false, false]);
    drop(high.pop());
    assert_eq!(swept(), [19.0]);
    assert_eq!([upper, lower].map(turned), [true, false]);
    assert_eq!(engine.turn(upper).await, Turn::Now);
    let upper = place(-5, Some(upper)).expect("its turn came");
    assert_eq!(held(engine).0, [20.0], "the upper pick adds one");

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

#[tokio::test]
async fn a_starved_ticket_passes_over_the_highest_queues_limit_percent() {
    let load_limits =
        json!({ "single": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }] });
    let queues = json!([
        {
            "priority": -11,
            "size": 4,
            "timeout_ms": 1000,
            "limit_percent": 50,
            "starvation_threshold_ms": 50,
        },
        {
            "size": 4,
            "timeout_ms": 1000,
            "limit_percent": 75,
        },
    ]);
    let document = queued(holding(stock("round_robin"), 1, load_limits, 8), queues);
    let engine = hosted(&document);
    let members = PublishedList::new(pool(1));
    let place = |priority: i32, ticket: Option<Ticket>| {
        let request = request(priority, 0, ticket, WorkerLists::Single(members.lent()));
        engine.place(&request)
    };
    let placed: Vec<_> = (0..3).map(|_| place(0, None).expect("under 75%")).collect();
    let Err(Unplaced::Held(low)) = place(-100, None).map(|_| ()) else {
        panic!("lower queue must wait at 75% load");
    };
    let Err(Unplaced::Held(high)) = place(0, None).map(|_| ()) else {
        panic!("top queue must wait at its own 75% ceiling");
    };
    engine.sweep(Instant::now() + Duration::from_millis(60));
    assert_eq!(engine.turn(low).await, Turn::Now);
    let turned = place(-100, Some(low)).expect("starved ticket takes whole room");
    assert!(!engine.tickets.turned_for(high.id, MODEL, FIRST));
    drop((turned, placed));
}

fn narrow_reopen_doc(load_limits: Value) -> PolicySpec {
    let queues = json!([
        {
            "priority": -100,
            "size": 64,
            "timeout_ms": 60_000,
            "limit_percent": 50,
        },
        {
            "priority": 0,
            "size": 64,
            "timeout_ms": 60_000,
            "limit_percent": 100,
        },
    ]);
    queued(holding(stock("round_robin"), 1, load_limits, 64), queues)
}

#[tokio::test]
async fn single_reopened_worker_does_not_funnel_queued_lower_band_burst_and_preserves_liveness() {
    let load_limits = json!({
        "single": [{ "limit": 112, "metrics": [{ "name": "sent.requests" }] }],
    });
    let engine = hosted(&narrow_reopen_doc(load_limits));
    let list = pool(16);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |priority: i32, ticket: Option<Ticket>| {
        let req = request(priority, 0, ticket, WorkerLists::Single(members.lent()));
        engine.place(&req)
    };
    let turned = |ticket: Ticket| engine.tickets.turned_for(ticket.id, MODEL, FIRST);

    // Normal full-fleet open fill reaches every worker's 50% ceiling (56 * 16 = 896).
    let mut by_worker: Vec<Vec<_>> = (0..16).map(|_| Vec::new()).collect();
    for _ in 0..(16 * 56) {
        let placed = place(-100, None).expect("open fleet fills to 50% ceiling");
        let idx = list
            .iter()
            .position(|w| w.url() == placed.worker.url())
            .expect("worker in pool");
        by_worker[idx].push(placed);
    }
    assert!(
        by_worker.iter().all(|picks| picks.len() == 56),
        "each worker fills to 56"
    );

    let mut waiting = Vec::new();
    for _ in 0..20 {
        let Err(Unplaced::Held(ticket)) = place(-100, None) else {
            panic!("all 16 workers closed at 56/112");
        };
        waiting.push(ticket);
    }

    // 15 workers sit closed in the hysteresis band [50.4, 56); W0 drops to 50 and reopens.
    for picks in by_worker.iter_mut().skip(1) {
        picks.truncate(52);
    }
    assert!(
        !turned(waiting[0]),
        "workers at 52 remain closed in hysteresis"
    );
    by_worker[0].truncate(50);
    assert!(turned(waiting[0]), "W0 at 50 reopens for one ticket");
    assert!(!turned(waiting[1]), "only one turn books while free == 1");

    assert_eq!(engine.turn(waiting[0]).await, Turn::Now);
    let p0 = place(-100, Some(waiting[0])).expect("first reopened ticket places");
    assert_eq!(p0.worker.url(), list[0].url());
    by_worker[0].push(p0);

    assert!(
        !turned(waiting[1]),
        "single reopened worker must re-close at 51 above 50.4 without chaining wake_one"
    );
    engine.sweep(Instant::now());
    assert!(
        !turned(waiting[1]),
        "sweep must not burst more tickets onto the single reopened worker at 51"
    );

    // Liveness and spread: W1 dropping to 50 wakes T1 onto W1, then W0 dropping 51 -> 50 wakes T2.
    by_worker[1].truncate(50);
    assert!(turned(waiting[1]), "W1 reopening wakes T1");
    assert_eq!(engine.turn(waiting[1]).await, Turn::Now);
    let p1 = place(-100, Some(waiting[1])).expect("T1 places on W1");
    assert_eq!(p1.worker.url(), list[1].url());
    by_worker[1].push(p1);
    assert!(!turned(waiting[2]), "W1 re-closes at 51 after one ticket");

    by_worker[0].truncate(50);
    assert!(turned(waiting[2]), "W0 dropping back to 50 wakes T2");
    assert_eq!(engine.turn(waiting[2]).await, Turn::Now);
    let p2 = place(-100, Some(waiting[2])).expect("T2 places on W0");
    assert_eq!(p2.worker.url(), list[0].url());
    by_worker[0].push(p2);
    assert!(!turned(waiting[3]), "W0 re-closes at 51 again");

    // Genuine headroom below reopen mark (45 <= 50.4) fills 45 -> 51 (6 tickets) without stalling.
    by_worker[0].truncate(45);
    for &ticket in &waiting[3..9] {
        assert_eq!(engine.turn(ticket).await, Turn::Now);
        let placed = place(-100, Some(ticket)).expect("room below reopen mark");
        assert_eq!(placed.worker.url(), list[0].url());
        by_worker[0].push(placed);
    }
    assert!(
        !turned(waiting[9]),
        "W0 closes again once load crosses 50.4 at 51"
    );

    for ticket in &waiting[9..] {
        engine.give_up(*ticket, ReleaseReason::ClientGone);
    }
    drop(by_worker);
}

#[tokio::test]
async fn single_reopened_worker_does_not_funnel_unqueued_lower_band_arrivals() {
    let load_limits = json!({
        "single": [{ "limit": 112, "metrics": [{ "name": "sent.requests" }] }],
    });
    let engine = hosted(&narrow_reopen_doc(load_limits));
    let list = pool(16);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |priority: i32| {
        let req = request(priority, 0, None, WorkerLists::Single(members.lent()));
        engine.place(&req)
    };

    let mut by_worker: Vec<Vec<_>> = (0..16).map(|_| Vec::new()).collect();
    for _ in 0..(16 * 56) {
        let placed = place(-100).expect("open fleet fills to 56");
        let idx = list
            .iter()
            .position(|w| w.url() == placed.worker.url())
            .expect("worker in pool");
        by_worker[idx].push(placed);
    }
    for picks in by_worker.iter_mut().skip(1) {
        picks.truncate(52);
    }
    by_worker[0].truncate(50);

    let first = place(-100).expect("first unqueued arrival takes reopened W0");
    assert_eq!(first.worker.url(), list[0].url());
    by_worker[0].push(first);

    let second = place(-100);
    let Err(Unplaced::Held(held_ticket)) = second else {
        panic!("second unqueued lower-band arrival must hold instead of funneling onto W0");
    };
    engine.give_up(held_ticket, ReleaseReason::ClientGone);

    // Top band (level 0, limit_percent 100) keeps its normal hysteresis band unchanged.
    let top_needed = 16 * 112 - by_worker.iter().map(Vec::len).sum::<usize>();
    for _ in 0..top_needed {
        let placed = place(0).expect("top band fills all 16 workers to 112");
        let idx = list
            .iter()
            .position(|w| w.url() == placed.worker.url())
            .expect("worker in pool");
        by_worker[idx].push(placed);
    }
    assert!(
        by_worker.iter().all(|picks| picks.len() == 112),
        "top band fills all 16 workers to 112"
    );
    for picks in by_worker.iter_mut().skip(1) {
        picks.truncate(105);
    }
    by_worker[0].truncate(100);
    let high1 = place(0).expect("top band takes 100 -> 101");
    let high2 = place(0).expect("top band keeps open hysteresis band 101 -> 102");
    assert_eq!(high1.worker.url(), list[0].url());
    assert_eq!(high2.worker.url(), list[0].url());
    drop((high1, high2, by_worker));
}

#[tokio::test]
async fn multiple_reopened_workers_and_full_fleet_reopen_preserve_capacity() {
    let load_limits = json!({
        "single": [{
            "limit": 112,
            "metrics": [{ "name": "load.running" }, { "name": "sent.requests" }],
        }],
    });
    let engine = hosted(&narrow_reopen_doc(load_limits));
    let list = pool(16);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |priority: i32, ticket: Option<Ticket>| {
        let req = request(priority, 0, ticket, WorkerLists::Single(members.lent()));
        engine.place(&req)
    };
    let turned = |ticket: Ticket| engine.tickets.turned_for(ticket.id, MODEL, FIRST);
    let mut now = Instant::now();
    let mut report = |loads: &[i32; 16]| {
        now += Duration::from_secs(1);
        let rows: Vec<_> = list.iter().zip(loads).map(|(w, &r)| (w, r)).collect();
        engine.admitted_loads(&running_snapshot(&rows, now), now);
    };

    // Part A: normal uneven fill on a worker that never closed reaches full ceiling (52 -> 56).
    let mut uneven = [56; 16];
    uneven[15] = 52;
    let first_staff = place(0, None).expect("staffs pool");
    drop(first_staff);
    report(&uneven);
    let mut fill_w15 = Vec::new();
    for _ in 0..4 {
        let p = place(-100, None).expect("never-closed W15 fills all 4 slots to 56");
        assert_eq!(p.worker.url(), list[15].url());
        fill_w15.push(p);
    }
    let Err(Unplaced::Held(t_edge)) = place(-100, None) else {
        panic!("W15 must close at 56");
    };
    engine.give_up(t_edge, ReleaseReason::ClientGone);
    drop(fill_w15);

    // Part B: 4 of 16 workers reopen together (narrow: 4 * 2 < 16) -> 4 tickets wake (1 each).
    report(&[56; 16]);
    let mut waiting = Vec::new();
    for _ in 0..10 {
        let Err(Unplaced::Held(t)) = place(-100, None) else {
            panic!("all 16 closed at 56");
        };
        waiting.push(t);
    }
    let mut four_open = [52; 16];
    four_open[..4].fill(50);
    report(&four_open);
    for (idx, &ticket) in waiting.iter().take(4).enumerate() {
        assert!(turned(ticket), "reopened worker {idx} wakes one ticket");
    }
    assert!(
        !turned(waiting[4]),
        "at most 4 turns out for 4 open workers"
    );
    let mut four_placed = Vec::new();
    for &ticket in &waiting[..4] {
        assert_eq!(engine.turn(ticket).await, Turn::Now);
        four_placed.push(place(-100, Some(ticket)).expect("reopened ticket places"));
    }
    let urls: std::collections::HashSet<&str> =
        four_placed.iter().map(|p| p.worker.url()).collect();
    assert_eq!(urls.len(), 4, "4 tickets spread 1 each across 4 workers");
    assert!(
        !turned(waiting[4]),
        "all 4 narrow-reopened workers re-close at 51 without waking T4"
    );
    for &t in &waiting[4..] {
        engine.give_up(t, ReleaseReason::ClientGone);
    }
    drop(four_placed);
    report(&[56; 16]);

    // Part C: half the fleet (8 of 16) reopening together lifts narrow cap (8 * 6 = 48 slots).
    let mut eight_open = [52; 16];
    eight_open[..8].fill(50);
    report(&eight_open);
    let mut half_fleet = Vec::new();
    for _ in 0..(8 * 6) {
        half_fleet.push(place(-100, None).expect("8 reopened workers use full 50 -> 56 range"));
    }
    let Err(Unplaced::Held(t_half)) = place(-100, None) else {
        panic!("8 reopened workers close at 56 after 48 placements");
    };
    engine.give_up(t_half, ReleaseReason::ClientGone);
    drop(half_fleet);
    report(&[56; 16]);

    // Part D: all 16 workers reopen together (wide: 16 * 2 >= 16) -> full 50 -> 56 capacity (96).
    report(&[50; 16]);
    let mut full_fleet = Vec::new();
    for _ in 0..(16 * 6) {
        full_fleet.push(place(-100, None).expect("full-fleet reopen uses all 6 slots per worker"));
    }
    let Err(Unplaced::Held(t_full)) = place(-100, None) else {
        panic!("full fleet closes at 56 after 96 placements");
    };
    engine.give_up(t_full, ReleaseReason::ClientGone);
    drop(full_fleet);

    // Part E: Held::restate closes a narrowly reopened worker when reported load rises without picks.
    report(&[56; 16]);
    let mut one_open = [52; 16];
    one_open[0] = 50;
    report(&one_open);
    let mut rose_without_pick = one_open;
    rose_without_pick[0] = 51;
    report(&rose_without_pick);
    let Err(Unplaced::Held(t_restate)) = place(-100, None) else {
        panic!("Held::restate must re-close narrowly reopened W0 when report rises 50 -> 51");
    };
    engine.give_up(t_restate, ReleaseReason::ClientGone);
}

#[tokio::test]
async fn single_worker_pool_and_multi_level_and_churn_behave_cleanly() {
    let load_limits = json!({
        "single": [{
            "limit": 100,
            "metrics": [{ "name": "load.running" }, { "name": "sent.requests" }],
        }],
    });
    // 1-worker pool keeps full [45, 50) reopen capacity (no narrow cap with counted == 1).
    let solo = hosted(&narrow_reopen_doc(load_limits.clone()));
    let solo_list = pool(1);
    let solo_members = PublishedList::new(Arc::clone(&solo_list));
    let solo_place = |p: i32| {
        solo.place(&request(
            p,
            0,
            None,
            WorkerLists::Single(solo_members.lent()),
        ))
    };
    drop(solo_place(0).expect("staffs solo worker"));
    let t0 = Instant::now();
    solo.admitted_loads(&running_snapshot(&[(&solo_list[0], 50)], t0), t0);
    let t1 = t0 + Duration::from_secs(1);
    solo.admitted_loads(&running_snapshot(&[(&solo_list[0], 45)], t1), t1);
    let solo_picks: Vec<_> = (0..5)
        .map(|_| solo_place(-100).expect("solo worker uses full 45 -> 50 range"))
        .collect();
    assert!(matches!(solo_place(-100), Err(Unplaced::Held(_))));
    drop(solo_picks);

    // 2-worker pool with 1 reopened (free == 1, counted == 2) is narrow via `free <= 1`.
    let pair = hosted(&narrow_reopen_doc(load_limits.clone()));
    let pair_list = pool(2);
    let pair_members = PublishedList::new(Arc::clone(&pair_list));
    let pair_place = |p: i32| {
        pair.place(&request(
            p,
            0,
            None,
            WorkerLists::Single(pair_members.lent()),
        ))
    };
    drop(pair_place(0).expect("staffs 2-worker pool"));
    let p0 = Instant::now();
    pair.admitted_loads(
        &running_snapshot(&[(&pair_list[0], 50), (&pair_list[1], 50)], p0),
        p0,
    );
    let p1 = p0 + Duration::from_secs(1);
    pair.admitted_loads(
        &running_snapshot(&[(&pair_list[0], 45), (&pair_list[1], 47)], p1),
        p1,
    );
    let pair_first = pair_place(-100).expect("W0 reopens at 45 in 2-worker pool");
    assert_eq!(pair_first.worker.url(), pair_list[0].url());
    let Err(Unplaced::Held(t_pair)) = pair_place(-100) else {
        panic!("1 of 2 reopened workers must re-close at 46 above 45");
    };
    pair.give_up(t_pair, ReleaseReason::ClientGone);
    drop(pair_first);

    // 3-tier bands (100% / 75% / 50%): narrow re-close at level 2 leaves level 1 open on all 16.
    let queues = json!([
        { "priority": -100, "size": 64, "timeout_ms": 60_000, "limit_percent": 50 },
        { "priority": -10, "size": 64, "timeout_ms": 60_000, "limit_percent": 75 },
        { "priority": 0, "size": 64, "timeout_ms": 60_000, "limit_percent": 100 },
    ]);
    let tiered = hosted(&queued(
        holding(stock("round_robin"), 1, load_limits, 64),
        queues,
    ));
    let list = pool(16);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |p: i32| tiered.place(&request(p, 0, None, WorkerLists::Single(members.lent())));
    drop(place(0).expect("staffs tiered pool"));
    let mut now = Instant::now();
    let report = |now: &mut Instant, loads: &[i32; 16]| {
        *now += Duration::from_secs(1);
        let rows: Vec<_> = list.iter().zip(loads).map(|(w, &r)| (w, r)).collect();
        tiered.admitted_loads(&running_snapshot(&rows, *now), *now);
    };
    report(&mut now, &[50; 16]);
    let mut level2_one = [47; 16];
    level2_one[0] = 45;
    report(&mut now, &level2_one);

    let low1 = place(-100).expect("W0 reopens at 45 for level 2");
    assert_eq!(low1.worker.url(), list[0].url());
    let Err(Unplaced::Held(t_low2)) = place(-100) else {
        panic!("level 2 re-closes on W0 at 46");
    };
    tiered.give_up(t_low2, ReleaseReason::ClientGone);
    let mid_picks: Vec<_> = (0..16)
        .map(|_| place(-10).expect("level 1 (75%) stays open across all 16 workers"))
        .collect();
    drop((mid_picks, low1));

    // Cancelled pick (unpicked) reopens W0 at 45 for another arrival.
    let low_again = place(-100).expect("cancelled pick reopened W0 at 45");
    assert_eq!(low_again.worker.url(), list[0].url());
    drop(low_again);

    // Readiness drop clears narrow-reopen state so recovery uses full [45, 50) room.
    list[0].set_status(WorkerStatus::NotReady);
    now += Duration::from_secs(1);
    tiered.sweep(now);
    list[0].set_status(WorkerStatus::Ready);
    now += Duration::from_secs(1);
    tiered.sweep(now);
    let recovered: Vec<_> = (0..5)
        .map(|_| place(-100).expect("recovered W0 fills 45 -> 50"))
        .collect();
    let Err(Unplaced::Held(t_rec)) = place(-100) else {
        panic!("recovered W0 closes at 50");
    };
    tiered.give_up(t_rec, ReleaseReason::ClientGone);
    drop(recovered);

    // Closing W4 and W5 leaves 2 of 4 open; settle_wide bumps wide_gen so W0 keeps [45, 50) after W1 closes.
    let shrink = hosted(&narrow_reopen_doc(json!({
        "single": [{
            "limit": 100,
            "metrics": [{ "name": "load.running" }, { "name": "sent.requests" }],
        }],
    })));
    let six = pool(6);
    let six_members = PublishedList::new(Arc::clone(&six));
    drop(
        shrink
            .place(&request(
                0,
                0,
                None,
                WorkerLists::Single(six_members.lent()),
            ))
            .expect("staffs 6-worker pool"),
    );
    let mut s_now = Instant::now();
    let s_report = |now: &mut Instant, slice: &[Arc<dyn Worker>], loads: &[i32]| {
        *now += Duration::from_secs(1);
        let rows: Vec<_> = slice.iter().zip(loads).map(|(w, &r)| (w, r)).collect();
        shrink.admitted_loads(&running_snapshot(&rows, *now), *now);
    };
    s_report(&mut s_now, &six, &[50, 50, 50, 50, 50, 50]);
    s_report(&mut s_now, &six, &[45, 45, 47, 47, 47, 47]);
    let four_slice: Arc<[Arc<dyn Worker>]> = six[..4].iter().cloned().collect();
    let four_members = PublishedList::new(Arc::clone(&four_slice));
    drop(
        shrink
            .place(&request(
                0,
                0,
                None,
                WorkerLists::Single(four_members.lent()),
            ))
            .expect("registers 4-worker list"),
    );
    drop(six_members);
    s_now += Duration::from_secs(1);
    shrink.sweep(s_now);
    // Close W1 so pool is narrow again (1 of 4 open); W0 keeps full ceiling after settle_wide bumped wide_gen.
    s_report(&mut s_now, &four_slice, &[45, 50, 47, 47]);
    let mut survivor = Vec::new();
    for _ in 0..5 {
        let req = request(-100, 0, None, WorkerLists::Single(four_members.lent()));
        let placed = shrink
            .place(&req)
            .expect("departure wide_gen bump lets W0 fill full 45 -> 50 range");
        assert_eq!(placed.worker.url(), six[0].url());
        survivor.push(placed);
    }
    let Err(Unplaced::Held(t_surv)) = shrink.place(&request(
        -100,
        0,
        None,
        WorkerLists::Single(four_members.lent()),
    )) else {
        panic!("W0 closes at 50 after filling all 5 slots");
    };
    shrink.give_up(t_surv, ReleaseReason::ClientGone);
    drop(survivor);
    drop(members);
}

#[test]
fn swapping_the_only_open_worker_keeps_narrow_cap_in_both_visit_orders() {
    let load_limits = json!({
        "single": [{
            "limit": 100,
            "metrics": [{ "name": "load.running" }, { "name": "sent.requests" }],
        }],
    });
    let engine = hosted(&narrow_reopen_doc(load_limits));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |p: i32| engine.place(&request(p, 0, None, WorkerLists::Single(members.lent())));
    drop(place(0).expect("staffs 2-worker pool"));

    let mut now = Instant::now();
    let mut report = |loads: [i32; 2]| {
        now += Duration::from_secs(1);
        let rows = [(&list[0], loads[0]), (&list[1], loads[1])];
        engine.admitted_loads(&running_snapshot(&rows, now), now);
    };

    // Start both closed, then open W0 only: [45, 50].
    report([50, 50]);
    report([45, 50]);

    // Swapping in both directions covers both FxHashMap iteration orders (open-before-close and close-before-open).
    for (swap, open_idx) in [([50, 45], 1), ([45, 50], 0)] {
        report(swap);
        let first = place(-100).expect("swapped open worker takes first lower-band arrival");
        assert_eq!(first.worker.url(), list[open_idx].url());
        let second = place(-100);
        let Err(Unplaced::Held(t)) = second else {
            panic!("swap {swap:?} must keep narrow cap on W{open_idx} regardless of visit order");
        };
        engine.give_up(t, ReleaseReason::ClientGone);
        drop(first);
    }
}

#[test]
fn missing_signal_clears_uncounted_rules_reopen_bits_without_band_inversion() {
    use smg_worker::{
        load::state::one_rank_load_reqs_only,
        worker::{NamedValue, WorkerLoadResponse},
    };

    let load_limits = json!({
        "single": [{
            "limit": 100,
            "metrics": [{ "name": "signal.x" }, { "name": "sent.requests" }],
        }],
    });
    let queues = json!([
        { "priority": -100, "size": 32, "timeout_ms": 60_000, "limit_percent": 50 },
        { "priority": -10, "size": 32, "timeout_ms": 60_000, "limit_percent": 54 },
        { "priority": 0, "size": 32, "timeout_ms": 60_000, "limit_percent": 100 },
    ]);
    let mut doc = queued(holding(stock("round_robin"), 1, load_limits, 32), queues);
    doc.signals.insert(
        "x".to_owned(),
        serde_json::from_value(json!({ "unit": "reqs", "max_age_ms": 60_000 })).expect("signal"),
    );
    let engine = hosted(&doc);
    let list = pool(3);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |p: i32| engine.place(&request(p, 0, None, WorkerLists::Single(members.lent())));
    drop(place(0).expect("staffs 3-worker pool"));

    let mut now = Instant::now();
    let mut report = |vals: [Option<f64>; 3]| {
        now += Duration::from_secs(1);
        let entries = list
            .iter()
            .zip(vals)
            .map(|(w, val)| {
                let mut load = WorkerLoadResponse {
                    sampled_at: Some(now),
                    ..one_rank_load_reqs_only(0, 0.0, 0.0)
                };
                if let Some(value) = val {
                    load.loads[0].values.push(NamedValue {
                        name: "x".into(),
                        unit: "reqs".into(),
                        value,
                        age_ms: None,
                    });
                }
                (w.url().to_owned(), load)
            })
            .collect();
        engine.admitted_loads(&LoadSnapshot::from_loads_for_test(entries), now);
    };

    // Sequence: 54 -> 48 (54% reopens narrowly) -> missing x -> 45 -> 49.
    report([Some(54.0), Some(54.0), Some(54.0)]);
    report([Some(48.0), Some(54.0), Some(54.0)]);
    report([None, Some(54.0), Some(54.0)]);
    report([Some(45.0), Some(54.0), Some(54.0)]);
    report([Some(49.0), Some(54.0), Some(54.0)]);

    // Check low (-100) before mid (-10): a mid pick at 49 -> 50 would cross level 2's ceiling.
    let low = place(-100);
    let low_ok = low.is_ok();
    match low {
        Ok(p) => drop(p),
        Err(Unplaced::Held(t)) => engine.give_up(t, ReleaseReason::ClientGone),
        Err(other) => panic!("unexpected low result: {other:?}"),
    }
    let mid = place(-10);
    let mid_ok = mid.is_ok();
    match mid {
        Ok(p) => drop(p),
        Err(Unplaced::Held(t)) => engine.give_up(t, ReleaseReason::ClientGone),
        Err(other) => panic!("unexpected mid result: {other:?}"),
    }
    assert!(
        !low_ok || mid_ok,
        "lower 50% band must never pass where higher 54% band is closed (mid={mid_ok}, low={low_ok})"
    );
    assert!(
        mid_ok && low_ok,
        "uncounted gap clears stale reopen bit so both 54% and 50% stay open at 49"
    );
}

#[tokio::test]
async fn staggered_two_limit_recovery_wakes_ticket_without_ping_pong() {
    use smg_worker::load::state::one_rank_load_reqs_only;

    let load_limits = json!({
        "single": [
            { "limit": 100, "metrics": [{ "name": "load.running" }, { "name": "sent.requests" }] },
            { "limit": 100, "metrics": [{ "name": "load.queued" }, { "name": "sent.requests" }] },
        ],
    });
    let engine = hosted(&narrow_reopen_doc(load_limits));
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |p: i32, ticket: Option<Ticket>| {
        engine.place(&request(p, 0, ticket, WorkerLists::Single(members.lent())))
    };
    let turned = |t: Ticket| engine.tickets.turned_for(t.id, MODEL, FIRST);
    drop(place(0, None).expect("staffs 2-worker pool"));

    let mut now = Instant::now();
    let mut report = |rows: [(i32, i32); 2]| {
        now += Duration::from_secs(1);
        let entries = list
            .iter()
            .zip(rows)
            .map(|(w, (running, queued))| {
                let mut load = one_rank_load_reqs_only(queued, 0.0, 0.0);
                load.loads[0].num_running_reqs = running;
                load.sampled_at = Some(now);
                (w.url().to_owned(), load)
            })
            .collect();
        engine.admitted_loads(&LoadSnapshot::from_loads_for_test(entries), now);
    };

    report([(50, 50), (50, 50)]);
    let Err(Unplaced::Held(t1)) = place(-100, None) else {
        panic!("both workers closed at (50, 50)");
    };
    let Err(Unplaced::Held(t2)) = place(-100, None) else {
        panic!("second ticket queues behind t1");
    };

    // Rule 0 clears while Rule 1 still vetoes: W0 stays closed and must not arm Rule 0 early.
    report([(45, 46), (50, 50)]);
    assert!(!turned(t1), "Rule 1 at 46 still vetoes W0");

    // Rule 1 clears while Rule 0 rises to 46 (< 50): W0 gains room under all queue rules and wakes t1.
    report([(46, 45), (50, 50)]);
    assert!(
        turned(t1),
        "staggered (45,46) -> (46,45) recovery must open W0 and wake t1"
    );
    assert_eq!(engine.turn(t1).await, Turn::Now);
    let p1 = place(-100, Some(t1)).expect("t1 places on W0");
    assert_eq!(p1.worker.url(), list[0].url());
    assert!(
        !turned(t2),
        "Rule 1 armed on actual reopen closes W0 at (47, 46) after t1"
    );
    engine.give_up(t2, ReleaseReason::ClientGone);
    drop(p1);
}

#[test]
fn two_limit_staggered_reopen_never_admits_lower_band_when_higher_band_closes() {
    use smg_worker::load::state::one_rank_load_reqs_only;

    let load_limits = json!({
        "single": [
            { "limit": 100, "metrics": [{ "name": "load.running" }, { "name": "sent.requests" }] },
            { "limit": 100, "metrics": [{ "name": "load.queued" }, { "name": "sent.requests" }] },
        ],
    });
    let queues = json!([
        { "priority": -100, "size": 32, "timeout_ms": 60_000, "limit_percent": 50 },
        { "priority": -10, "size": 32, "timeout_ms": 60_000, "limit_percent": 54 },
        { "priority": 0, "size": 32, "timeout_ms": 60_000, "limit_percent": 100 },
    ]);
    let doc = queued(holding(stock("round_robin"), 1, load_limits, 32), queues);
    let engine = hosted(&doc);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |p: i32| engine.place(&request(p, 0, None, WorkerLists::Single(members.lent())));
    drop(place(0).expect("staffs 2-worker pool"));

    let mut now = Instant::now();
    let mut report = |rows: [(i32, i32); 2]| {
        now += Duration::from_secs(1);
        let entries = list
            .iter()
            .zip(rows)
            .map(|(w, (running, queued))| {
                let mut load = one_rank_load_reqs_only(queued, 0.0, 0.0);
                load.loads[0].num_running_reqs = running;
                load.sampled_at = Some(now);
                (w.url().to_owned(), load)
            })
            .collect();
        engine.admitted_loads(&LoadSnapshot::from_loads_for_test(entries), now);
    };

    // (54,54) -> (45,46) -> (49,45): at 49, running closes 54% (49 > 48.6) and must also close 50%.
    report([(54, 54), (54, 54)]);
    report([(45, 46), (54, 54)]);
    report([(49, 45), (54, 54)]);

    let low = place(-100);
    let low_ok = low.is_ok();
    match low {
        Ok(p) => drop(p),
        Err(Unplaced::Held(t)) => engine.give_up(t, ReleaseReason::ClientGone),
        Err(other) => panic!("unexpected low result: {other:?}"),
    }
    let mid = place(-10);
    let mid_ok = mid.is_ok();
    match mid {
        Ok(p) => drop(p),
        Err(Unplaced::Held(t)) => engine.give_up(t, ReleaseReason::ClientGone),
        Err(other) => panic!("unexpected mid result: {other:?}"),
    }
    assert!(
        !low_ok || mid_ok,
        "lower 50% band must never pass where higher 54% band is closed (mid={mid_ok}, low={low_ok})"
    );
    assert!(
        !low_ok && !mid_ok,
        "both 54% and 50% close monotonically at (49, 45)"
    );
}

#[test]
fn two_limit_deeper_veto_never_admits_lower_band_when_higher_band_closes() {
    use smg_worker::load::state::one_rank_load_reqs_only;

    let load_limits = json!({
        "single": [
            { "limit": 100, "metrics": [{ "name": "load.running" }, { "name": "sent.requests" }] },
            { "limit": 100, "metrics": [{ "name": "load.queued" }, { "name": "sent.requests" }] },
        ],
    });
    let queues = json!([
        { "priority": -100, "size": 32, "timeout_ms": 60_000, "limit_percent": 50 },
        { "priority": -10, "size": 32, "timeout_ms": 60_000, "limit_percent": 54 },
        { "priority": 0, "size": 32, "timeout_ms": 60_000, "limit_percent": 100 },
    ]);
    let doc = queued(holding(stock("round_robin"), 1, load_limits, 32), queues);
    let engine = hosted(&doc);
    let list = pool(3);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |p: i32| engine.place(&request(p, 0, None, WorkerLists::Single(members.lent())));
    drop(place(0).expect("staffs 3-worker pool"));

    let mut now = Instant::now();
    let mut report = |rows: [(i32, i32); 3]| {
        now += Duration::from_secs(1);
        let entries = list
            .iter()
            .zip(rows)
            .map(|(w, (running, queued))| {
                let mut load = one_rank_load_reqs_only(queued, 0.0, 0.0);
                load.loads[0].num_running_reqs = running;
                load.sampled_at = Some(now);
                (w.url().to_owned(), load)
            })
            .collect();
        engine.admitted_loads(&LoadSnapshot::from_loads_for_test(entries), now);
    };

    // (54,0) -> (48,0) -> (44,50) -> (49,44): A@1 closing at 49 must also close level 2.
    report([(54, 0), (54, 0), (54, 0)]);
    report([(48, 0), (54, 0), (54, 0)]);
    report([(44, 50), (54, 0), (54, 0)]);
    report([(49, 44), (54, 0), (54, 0)]);

    let low = place(-100);
    let low_ok = low.is_ok();
    match low {
        Ok(p) => drop(p),
        Err(Unplaced::Held(t)) => engine.give_up(t, ReleaseReason::ClientGone),
        Err(other) => panic!("unexpected low result: {other:?}"),
    }
    let mid = place(-10);
    let mid_ok = mid.is_ok();
    match mid {
        Ok(p) => drop(p),
        Err(Unplaced::Held(t)) => engine.give_up(t, ReleaseReason::ClientGone),
        Err(other) => panic!("unexpected mid result: {other:?}"),
    }
    assert!(
        !low_ok || mid_ok,
        "lower 50% band must never pass where higher 54% band is closed (mid={mid_ok}, low={low_ok})"
    );
    assert!(
        !low_ok && !mid_ok,
        "both 54% and 50% close monotonically at (49, 44)"
    );
}

#[test]
fn peer_recovering_missing_signal_arms_narrow_cap_in_both_visit_orders() {
    use smg_worker::{
        load::state::one_rank_load_reqs_only,
        worker::{NamedValue, WorkerLoadResponse},
    };

    let load_limits = json!({
        "single": [{
            "limit": 100,
            "metrics": [{ "name": "signal.x" }, { "name": "sent.requests" }],
        }],
    });
    let mut doc = narrow_reopen_doc(load_limits);
    doc.signals.insert(
        "x".to_owned(),
        serde_json::from_value(json!({ "unit": "reqs", "max_age_ms": 60_000 })).expect("signal"),
    );
    let engine = hosted(&doc);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |p: i32| engine.place(&request(p, 0, None, WorkerLists::Single(members.lent())));
    drop(place(0).expect("staffs 2-worker pool"));

    let mut now = Instant::now();
    let mut report = |vals: [Option<f64>; 2]| {
        now += Duration::from_secs(1);
        let entries = list
            .iter()
            .zip(vals)
            .map(|(w, val)| {
                let mut load = WorkerLoadResponse {
                    sampled_at: Some(now),
                    ..one_rank_load_reqs_only(0, 0.0, 0.0)
                };
                if let Some(value) = val {
                    load.loads[0].values.push(NamedValue {
                        name: "x".into(),
                        unit: "reqs".into(),
                        value,
                        age_ms: None,
                    });
                }
                (w.url().to_owned(), load)
            })
            .collect();
        engine.admitted_loads(&LoadSnapshot::from_loads_for_test(entries), now);
    };

    // Cover both visit orders: [50, missing] -> [45, 50] and [missing, 50] -> [50, 45].
    for (before, after, open_idx) in [
        ([Some(50.0), None], [Some(45.0), Some(50.0)], 0),
        ([None, Some(50.0)], [Some(50.0), Some(45.0)], 1),
    ] {
        report(before);
        report(after);
        let first = place(-100).expect("reopened worker takes first lower-band arrival");
        assert_eq!(first.worker.url(), list[open_idx].url());
        let Err(Unplaced::Held(t)) = place(-100) else {
            panic!("W{open_idx} must keep narrow cap when peer recovers missing signal");
        };
        engine.give_up(t, ReleaseReason::ClientGone);
        drop(first);
    }
}

#[test]
fn earlier_narrow_reopen_closed_by_wide_publication_reconciles_to_full_ceiling() {
    let load_limits = json!({
        "single": [{
            "limit": 112,
            "metrics": [{ "name": "load.running" }, { "name": "sent.requests" }],
        }],
    });
    let engine = hosted(&narrow_reopen_doc(load_limits));
    let list = pool(16);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |p: i32| engine.place(&request(p, 0, None, WorkerLists::Single(members.lent())));
    drop(place(0).expect("staffs 16-worker pool"));

    let mut now = Instant::now();
    let mut report = |loads: &[i32; 16]| {
        now += Duration::from_secs(1);
        let rows: Vec<_> = list.iter().zip(loads).map(|(w, &r)| (w, r)).collect();
        engine.admitted_loads(&running_snapshot(&rows, now), now);
    };

    // Pub 1: W0 reopens alone (1 of 16, narrow).
    report(&[56; 16]);
    let mut one_open = [52; 16];
    one_open[0] = 50;
    report(&one_open);

    // Pub 2: W0 rises to 51 while W1..W8 reopen to 50 (wide: 9 of 16 below ceiling 56).
    let mut wide = [52; 16];
    wide[0] = 51;
    wide[1..=8].fill(50);
    report(&wide);

    let mut placed = Vec::new();
    while let Ok(p) = place(-100) {
        placed.push(p);
        assert!(placed.len() <= 60, "bounded capacity");
    }
    assert_eq!(
        placed.len(),
        53,
        "W0 at 51 must reconcile open under wide settlement (5 + 8*6 = 53 placements)"
    );
    drop(placed);
}

#[test]
fn propagated_narrow_closure_reopens_on_wide_settlement() {
    use smg_worker::load::state::one_rank_load_reqs_only;

    let load_limits = json!({
        "single": [
            { "limit": 100, "metrics": [{ "name": "load.running" }, { "name": "sent.requests" }] },
            { "limit": 100, "metrics": [{ "name": "load.queued" }, { "name": "sent.requests" }] },
        ],
    });
    let queues = json!([
        { "priority": -100, "size": 32, "timeout_ms": 60_000, "limit_percent": 50 },
        { "priority": -10, "size": 32, "timeout_ms": 60_000, "limit_percent": 54 },
        { "priority": 0, "size": 32, "timeout_ms": 60_000, "limit_percent": 100 },
    ]);
    let doc = queued(
        holding(stock("round_robin"), 1, load_limits, 32),
        queues.clone(),
    );
    let engine = hosted(&doc);
    let list = pool(2);
    let members = PublishedList::new(Arc::clone(&list));
    let place = |p: i32| engine.place(&request(p, 0, None, WorkerLists::Single(members.lent())));
    drop(place(0).expect("staffs 2-worker pool"));

    let mut now = Instant::now();
    let mut report = |rows: [(i32, i32); 2]| {
        now += Duration::from_secs(1);
        let entries = list
            .iter()
            .zip(rows)
            .map(|(w, (running, queued))| {
                let mut load = one_rank_load_reqs_only(queued, 0.0, 0.0);
                load.loads[0].num_running_reqs = running;
                load.sampled_at = Some(now);
                (w.url().to_owned(), load)
            })
            .collect();
        engine.admitted_loads(&LoadSnapshot::from_loads_for_test(entries), now);
    };

    // W0 gains 54% only at step 2, then propagates 54% narrow closure to 50% as W1 reopens both.
    report([(54, 54), (54, 54)]);
    report([(45, 46), (54, 54)]);
    report([(49, 45), (45, 45)]);

    let mut placed = Vec::new();
    loop {
        match place(-100) {
            Ok(p) => {
                placed.push(p);
                assert!(placed.len() <= 10, "bounded capacity");
            }
            Err(Unplaced::Held(t)) => {
                engine.give_up(t, ReleaseReason::ClientGone);
                break;
            }
            Err(other) => panic!("unexpected -100 result: {other:?}"),
        }
    }
    assert_eq!(
        placed.len(),
        6,
        "propagated 50% narrow closure must reopen on wide settlement (W0 gets 1, W1 gets 5)"
    );
    assert!(
        placed.iter().any(|p| p.worker.url() == list[0].url()),
        "W0 must accept a 50% placement at (49, 45) after wide settlement"
    );
    drop(placed);

    // Converse: when W0 also had its own 50% reopen and only 54% settles wide, 50% stays capped.
    report([(54, 54), (54, 54)]);
    report([(45, 45), (54, 54)]);
    report([(49, 45), (45, 48)]);

    let Err(Unplaced::Held(t)) = place(-100) else {
        panic!("W0 must keep its own 50% narrow cap when 50% settles narrow");
    };
    engine.give_up(t, ReleaseReason::ClientGone);
    let mut mid = Vec::new();
    loop {
        match place(-10) {
            Ok(p) => {
                mid.push(p);
                assert!(mid.len() <= 16, "bounded 54% capacity");
            }
            Err(Unplaced::Held(t)) => {
                engine.give_up(t, ReleaseReason::ClientGone);
                break;
            }
            Err(other) => panic!("unexpected -10 result: {other:?}"),
        }
    }
    assert_eq!(
        mid.len(),
        11,
        "54% settled wide so W0 takes 5 and W1 takes 6"
    );
    drop(mid);

    // Case B: W0 gains 54% only at step 2, then L1 settles wide while Rule 1 opens L2 narrowly.
    let load_limits_1k = json!({
        "single": [
            { "limit": 1000, "metrics": [{ "name": "load.running" }, { "name": "sent.requests" }] },
            { "limit": 1000, "metrics": [{ "name": "load.queued" }, { "name": "sent.requests" }] },
        ],
    });
    let doc_1k = queued(holding(stock("round_robin"), 1, load_limits_1k, 32), queues);
    let engine_1k = hosted(&doc_1k);
    let list_1k = pool(2);
    let members_1k = PublishedList::new(Arc::clone(&list_1k));
    let place_1k =
        |p: i32| engine_1k.place(&request(p, 0, None, WorkerLists::Single(members_1k.lent())));
    drop(place_1k(0).expect("staffs 2-worker pool"));
    let mut report_1k = |rows: [(i32, i32); 2]| {
        now += Duration::from_secs(1);
        let entries = list_1k
            .iter()
            .zip(rows)
            .map(|(w, (running, queued))| {
                let mut load = one_rank_load_reqs_only(queued, 0.0, 0.0);
                load.loads[0].num_running_reqs = running;
                load.sampled_at = Some(now);
                (w.url().to_owned(), load)
            })
            .collect();
        engine_1k.admitted_loads(&LoadSnapshot::from_loads_for_test(entries), now);
    };
    report_1k([(540, 540), (540, 540)]);
    report_1k([(450, 460), (540, 540)]);
    report_1k([(487, 450), (450, 480)]);
    let one = place_1k(-100).expect("W0 reopens 50% for one request when 54% settles wide");
    assert_eq!(one.worker.url(), list_1k[0].url());
    let Err(Unplaced::Held(t)) = place_1k(-100) else {
        panic!("W0's narrow Rule 1 50% reopen must cap 50% after one request");
    };
    engine_1k.give_up(t, ReleaseReason::ClientGone);
    drop(one);
}
