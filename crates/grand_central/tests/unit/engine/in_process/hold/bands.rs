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
        { "priority": { "max": -101 }, "size": 3, "timeout_ms": 1000 },
        { "priority": { "min": -100, "max": -100 }, "size": 1, "timeout_ms": 250 },
        { "priority": { "min": -99, "max": -1 }, "size": 3, "timeout_ms": 1000 },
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
        { "priority": { "max": -101 }, "size": 3, "timeout_ms": 1000 },
        { "priority": { "min": -100, "max": -100 }, "size": 1, "timeout_ms": 250 },
        { "priority": { "min": -99, "max": -1 }, "size": 3, "timeout_ms": 1000 },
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
        { "priority": { "max": -11 }, "size": size, "timeout_ms": wait },
        {
            "priority": { "min": -10, "max": -1 },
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

/// A queue's reserve keeps its share of every load limit from the bands
/// under the queue. A request of such a band takes a ticket at its band's
/// ceiling, while the load limit's use is under its whole ceiling, and a
/// request of the queue's own band is placed at once into the reserve. The
/// ticket's turn comes where the use falls under its band's ceiling.
#[tokio::test]
async fn a_band_under_a_reserve_waits_while_the_reserve_takes_the_band_over_it() {
    // Two workers of two sends each: the load limit's ceiling is four, and
    // the bands under the queue read two of it.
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
        panic!("the band's ceiling is two: {waits:?}");
    };
    assert_eq!(held(engine).0, [2.0], "half of the load limit stands free");
    // The queue's own band reads the whole ceiling, past the ticket.
    let high: Vec<_> = (0..2)
        .map(|_| place(-5, None).expect("the reserve"))
        .collect();
    assert_eq!(held(engine).0, [4.0]);
    // The band -5 is counted with the bands that have no row of their own.
    assert_eq!(counted_in(engine, None, AdmissionResult::Passed), 2);

    // The reserve empties, and the use stands at the lower band's ceiling.
    drop(high);
    engine.sweep(Instant::now());
    assert_eq!(held(engine).0, [2.0], "no turn at its band's ceiling");
    // A place under that ceiling frees: the ticket's turn comes.
    drop(low.pop());
    engine.sweep(Instant::now());
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    assert_eq!(held(engine).0, [2.0], "the turn books the ticket's part");
    let placed = place(-100, Some(ticket)).expect("its turn came");
    drop((placed, low));
}

/// A starved ticket is tried against each load limit's whole ceiling: no
/// reserve holds it back. A request over its band's ceiling and under the
/// load limit's fits nowhere by its band's ceiling, so it takes a ticket
/// while nothing uses the load limit. At its queue's threshold the
/// upkeep's pass gives it its turn, into the reserve. The next request of
/// the band finds the load limit crossed for its band, and its ticket
/// takes the rest of the reserve the same way.
#[tokio::test]
async fn a_starved_ticket_takes_the_room_a_reserve_keeps_from_its_band() {
    // One worker of two sends: the load limit's ceiling is two. The bands
    // from -10 to -1 reserve three quarters of it, so the bands under them
    // read half a send. The band -100 ages at a tenth of a second.
    let load_limits =
        json!({ "single": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }] });
    let queues = json!([
        { "priority": { "max": -101 }, "size": 3, "timeout_ms": 1000 },
        {
            "priority": { "min": -100, "max": -100 },
            "size": 3,
            "timeout_ms": 1000,
            "starvation_threshold_ms": 100,
        },
        { "priority": { "min": -99, "max": -11 }, "size": 3, "timeout_ms": 1000 },
        {
            "priority": { "min": -10, "max": -1 },
            "size": 3,
            "timeout_ms": 1000,
            "reserved_share": 0.75,
        },
    ]);
    let document = queued(holding(stock("round_robin"), 1, load_limits, 3), queues);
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
            panic!("one send is over its band's ceiling: {waits:?}");
        };
        (ticket, ahead, Instant::now())
    };
    let age = Duration::from_millis(100);

    // A pass that finds the ticket under its threshold: the reserve stays
    // free, though nothing uses the load limit.
    let (first, ahead, behind) = issue();
    engine.sweep(ahead);
    assert_eq!(held(engine).0, [0.0], "no turn by its band's ceiling");
    // Starved, it books under the whole ceiling.
    engine.sweep(behind + age);
    assert_eq!(engine.turn(first).await, Turn::Now);
    assert_eq!(held(engine).0, [1.0], "into the reserve");
    let placed = place(Some(first)).expect("its turn came");

    // The use stands over the band's ceiling now, and the next ticket's
    // turn comes at its threshold all the same.
    let (next, _, later) = issue();
    assert_eq!(held(engine).0, [1.0], "crossed for its band");
    engine.sweep(later + age);
    assert_eq!(engine.turn(next).await, Turn::Now);
    assert_eq!(held(engine).0, [2.0], "the rest of the reserve");
    let taken = place(Some(next)).expect("its turn came");
    drop((placed, taken));
}

/// The room's look says what its booking says over real load limits of
/// each kind that the room's one dispatch tells apart
/// ([`Room::candidate`], [`Room::book`]): with a queue's reserve over the
/// part's band and with none, under a load limit that reads a request's
/// whole prompt and under one that reads its tokens left to prefill. Both
/// read the reserve: a part that fits the load limit's ceiling and not the
/// lower band's holds for the queue's own band alone. Both read the size:
/// a long prompt with few tokens left holds where the load limit reads
/// those tokens.
#[test]
fn a_rooms_look_says_what_its_booking_says_over_each_kind_of_load_limit() {
    // One answer of a fresh room, by the look or by the booking. Two
    // workers of 1,000 tokens each: the load limit's ceiling is 2,000, and
    // the bands under a reserve read 1,000 of it. A first request of the
    // band -5 has the model's list asked, and books 600.
    let answer = |term: &str, reserves: bool, part: Part, band: i32, look: bool| {
        let load_limits = json!({
            "single": [{ "limit": 1000, "metrics": [{ "name": term }] }],
        });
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
        let said = if look {
            Room::candidate(&room, part, FIRST, band)
        } else {
            Room::book(&room, part, FIRST, band)
        };
        drop(first);
        said
    };
    let part = |tokens, uncached| Part { tokens, uncached };
    // Three whole prompts, and two long prompts with few tokens left.
    let parts = [
        part(300, 300),
        part(500, 500),
        part(1500, 1500),
        part(500, 100),
        part(1500, 300),
    ];
    for term in ["sent.tokens", "sent.uncached_tokens"] {
        for reserves in [false, true] {
            for band in [-100, -5] {
                for part in parts {
                    let looked = answer(term, reserves, part, band, true);
                    let booked = answer(term, reserves, part, band, false);
                    let (tokens, left) = (part.tokens, part.uncached);
                    assert_eq!(
                        looked, booked,
                        "{term}, reserve {reserves}, band {band}: {tokens} with {left} left"
                    );
                }
            }
        }
    }
    for look in [true, false] {
        // The reserve: 600 and 500 are over the lower band's 1,000 alone.
        let whole = part(500, 500);
        assert!(!answer("sent.tokens", true, whole, -100, look), "{look}");
        assert!(answer("sent.tokens", true, whole, -5, look), "{look}");
        assert!(answer("sent.tokens", false, whole, -100, look), "{look}");
        // The size: 600 and 1,500 are over 2,000, and 600 and 300 are not.
        let long = part(1500, 300);
        assert!(!answer("sent.tokens", false, long, -5, look), "{look}");
        assert!(
            answer("sent.uncached_tokens", false, long, -5, look),
            "{look}"
        );
        // Both at once: 900 tokens left fit the lower band's 1,000.
        assert!(
            answer("sent.uncached_tokens", true, long, -100, look),
            "{look}"
        );
        assert!(
            !answer("sent.uncached_tokens", true, part(1500, 500), -100, look),
            "{look}"
        );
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

/// A request whose part is over its band's ceiling alone takes no reserved
/// room: it waits, on an idle pool too, and a request of the queue's own
/// band is placed into the reserve past it. Only a part over the load
/// limit's whole ceiling waits for a quiet pool and passes.
#[test]
fn a_request_over_its_bands_ceiling_alone_waits_on_an_idle_pool() {
    // One worker of one send: the load limit's ceiling is one, and the
    // bands under the queue read half of it, less than one request.
    let load_limits =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
    let engine = hosted(&reserving(holding(stock("round_robin"), 1, load_limits, 3)));
    let members = PublishedList::new(pool(1));
    let place = |priority: i32| {
        let request = request(priority, 0, None, WorkerLists::Single(members.lent()));
        engine.place(&request)
    };
    let waits = place(-100).map(|_| ());
    let held_at_once = matches!(waits, Err(Unplaced::Held(_)));
    assert!(held_at_once, "half a request's room: {waits:?}");
    assert_eq!(held(engine).0, [0.0], "the whole load limit stands free");
    let high = place(-5).expect("the reserve");
    assert_eq!(held(engine).0, [1.0]);
    drop(high);
}

/// Under `count-only` such a request is placed and counted `would-hold`:
/// its band's ceiling holds less than its part, on an idle pool too.
#[test]
fn a_request_over_its_bands_ceiling_alone_is_counted_would_hold() {
    let load_limits =
        json!({ "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] });
    let engine = log_hosted(&reserving(logging(
        stock("round_robin"),
        1,
        load_limits,
        1.0,
    )));
    let members = PublishedList::new(pool(1));
    let request = request(-100, 0, None, WorkerLists::Single(members.lent()));
    let placed = engine.place(&request).expect("a placement");
    let low = |result| counted_in(engine, Some(-100), result);
    assert_eq!(
        low(AdmissionResult::WouldHold),
        1,
        "over its band's ceiling"
    );
    assert_eq!(low(AdmissionResult::Passed), 0);
    drop(placed);
}

/// A load limit is crossed and clears for a band by the band's own ceiling.
/// At its whole ceiling it is crossed for every band, and it clears first
/// for the bands over the reserve, at the reopen mark of the whole ceiling.
/// The bands under the reserve wait on, until the use is back at the reopen
/// mark of their own ceiling.
#[tokio::test]
async fn a_load_limit_clears_for_a_band_at_the_reopen_mark_of_its_own_ceiling() {
    // Four workers of two sends each: the load limit's ceiling is eight,
    // and it reopens at four. The bands under the queue read four of it,
    // and reopen at two.
    let load_limits = json!({
        "single": [{
            "limit": 2,
            "metrics": [{ "name": "sent.requests" }],
            "reopen_at_percent": 50,
        }],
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
    // The use behind the upkeep's pass, which gives each ticket that fits
    // its turn.
    let swept = || {
        engine.sweep(Instant::now());
        held(engine).0
    };
    let mut low: Vec<_> = (0..4).map(|_| place(-100, None).expect("room")).collect();
    let lower = waits(-100);
    let mut high: Vec<_> = (0..4)
        .map(|_| place(-5, None).expect("the reserve"))
        .collect();
    let upper = waits(-5);
    assert_eq!(held(engine).0, [8.0]);

    // Over the whole ceiling's reopen mark no ticket's turn comes.
    high.truncate(1);
    assert_eq!(swept(), [5.0], "crossed for every band");
    // At that mark the load limit clears for the band over the reserve.
    high.clear();
    assert_eq!(swept(), [5.0], "the upper ticket's turn books its part");
    assert_eq!(engine.turn(upper).await, Turn::Now);
    let upper = place(-5, Some(upper)).expect("its turn came");
    // Under the lower band's ceiling and over its reopen mark, the lower
    // ticket waits on.
    low.truncate(2);
    assert_eq!(swept(), [3.0], "crossed for the bands under the reserve");
    // At its own reopen mark its turn comes.
    low.truncate(1);
    assert_eq!(swept(), [3.0], "the lower ticket's turn books its part");
    assert_eq!(engine.turn(lower).await, Turn::Now);
    let lower = place(-100, Some(lower)).expect("its turn came");
    drop((upper, lower, low));
}

/// A percent is a whole number, and a whole ceiling and a whole mark stand
/// exactly. A limit less its headroom takes its whole ceiling of requests,
/// and the next one waits: 63 of 90 behind 30 percent, where the share 0.7
/// times 90 stands a step under 63, and 400 of 625 behind 36 percent. A
/// crossed load limit clears at its whole mark and stays crossed one request
/// over it: 29 of 100, 63 of 90 and 29 of 50, where the shares 0.29, 0.7
/// and 0.58 each stand a step under. A load limit that writes no headroom
/// keeps its whole limit: each row of a mark fills it.
#[tokio::test]
async fn a_whole_ceiling_and_a_whole_mark_stand_exactly() {
    // One worker under the one percent that the case writes.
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
        // The use behind the upkeep's pass, which gives a ticket that fits
        // its turn.
        let swept = || {
            engine.sweep(Instant::now());
            held(engine).0
        };
        let over = f64::from(mark + 1);
        placed.truncate(usize::from(mark + 1));
        assert_eq!(swept(), [over], "{percent}: crossed over the mark");
        placed.truncate(usize::from(mark));
        assert_eq!(swept(), [over], "{percent}: the ticket's turn books");
        assert_eq!(engine.turn(ticket).await, Turn::Now);
        let turned = place(engine, Some(ticket)).expect("its turn came");
        drop((turned, placed));
    }
}

/// A full load limit is crossed at its whole ceiling, and waits for its
/// reopen mark. A limit of 100 less 15 percent is 85: the worker takes 85
/// requests, and the next one waits. It still waits while requests end,
/// down to 77 in flight, and takes its turn at 76: the mark is 90 percent
/// of 85, which is 76.5. A ceiling a step over 85 is never reached: the
/// load limit would not cross, and the first end would place the request
/// that waits.
#[tokio::test]
async fn a_full_load_limit_is_crossed_at_its_whole_ceiling() {
    let load_limits = json!({
        "single": [{ "limit": 100, "metrics": [{ "name": "sent.requests" }], "headroom_percent": 15 }],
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
    // The use behind the upkeep's pass, which gives a ticket that fits its
    // turn, once `left` requests are still in flight.
    let mut swept = |left: u16| {
        placed.truncate(usize::from(left));
        engine.sweep(Instant::now());
        held(engine).0
    };
    for left in [84_u16, 80, 77] {
        assert_eq!(swept(left), [f64::from(left)], "crossed over its mark");
    }
    assert_eq!(swept(76), [77.0], "the ticket's turn books at the mark");
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    let turned = place(Some(ticket)).expect("its turn came");
    drop((turned, placed));
}

/// Request 24 passes and request 25 waits. Ten workers under a limit of 3
/// and a headroom of 20 percent hold 2.4 each, and 24 together: the sum of
/// the ten bounds reads 23.999999999999996, a step under 24. A use within
/// one part in two to the 40th of a ceiling is at it, so the pool takes
/// its 24 requests, is full there, and holds the next.
#[test]
fn request_24_passes_and_request_25_waits() {
    let load_limits = json!({
        "single": [{ "limit": 3, "metrics": [{ "name": "sent.requests" }], "headroom_percent": 20 }],
    });
    let engine = hosted(&holding(stock("round_robin"), 1, load_limits, 8));
    let members = PublishedList::new(pool(10));
    let place = || {
        let request = request(-100, 0, None, WorkerLists::Single(members.lent()));
        engine.place(&request)
    };
    let placed: Vec<_> = (0..24)
        .map(|_| place().expect("under the ceiling of 24"))
        .collect();
    assert_eq!(held(engine).0, [24.0]);
    let over = place().map(|_| ());
    assert!(
        matches!(over, Err(Unplaced::Held(_))),
        "the ceiling is 24: {over:?}"
    );
    drop(placed);
}

/// A headroom of 0 computes nothing: a limit stands as its spec writes it.
/// A limit of 0.007 keeps its own bits as the worker's ceiling, where 0.007
/// times 100 over 100 is another number.
#[test]
fn a_limit_under_no_headroom_stands_as_written() {
    let load_limits = json!({
        "single": [{ "limit": 0.007, "metrics": [{ "name": "sent.requests", "multiplier": 0.001 }] }],
    });
    let engine = hosted(&holding(stock("round_robin"), 1, load_limits, 8));
    let members = PublishedList::new(pool(1));
    // The first ask enters the worker in the load limit.
    let request = request(-100, 0, None, WorkerLists::Single(members.lent()));
    let placed = engine.place(&request).expect("under the ceiling");
    let mut ceilings = Vec::new();
    engine.admission_load_limits(|load_limit| ceilings.push(load_limit.ceiling.to_bits()));
    assert_eq!(ceilings, [0.007_f64.to_bits()]);
    drop(placed);
}
