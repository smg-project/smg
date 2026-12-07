//! A band's own words in a host's own process, from the document to the
//! ticket: the entry of an admission's `bands` that names a request's band
//! states the wait its ticket is told and the cap that sheds the next, and
//! an entry's reserve keeps its share of every load limit from the bands
//! under it, until a ticket of theirs is starved.

use std::time::Duration;

use super::*;
use crate::engine::{
    framework::admission::Part,
    in_process::tickets::{Room, Rooms},
};

/// A request of a band that an entry names finds the load limit full: its
/// ticket states the entry's longest wait, and at the entry's cap the
/// next request of the band is shed under the admission's name, with a
/// hint of the admission's range. A band that no entry names takes a
/// ticket still, for the admission's longest wait, until the admission's
/// cap bounds the tickets of every band together. The entry's refusal is
/// counted `band-full` while the admission's hold has room, and `full`
/// where both caps stand reached.
#[test]
fn a_band_reads_its_entrys_longest_wait_and_cap() {
    // Two workers of one send each: the load limit's ceiling is two.
    let load_limits = json!([{ "used": { "sent.requests": 1 }, "capacity": 1 }]);
    let mut document = holding(stock("round_robin"), 1, load_limits, 3);
    let entry = json!({
        "priority": { "min": -100, "max": -100 },
        "queue_size": 1,
        "queue_timeout_ms": 250,
    });
    let batch = document.admissions.get_mut("batch");
    batch.expect("the admission").bands = vec![serde_json::from_value(entry).expect("an entry")];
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
    assert_eq!(own.max_wait_micros, 250_000, "the entry's longest wait");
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
        "the entry holds one ticket: {full:?}"
    );
    // The entry's own cap refused, with room in the admission's three: the
    // count names that refusal by itself, and `full` stays the admission's.
    assert_eq!(counted(engine, AdmissionResult::BandFull), 1);
    assert_eq!(counted(engine, AdmissionResult::Full), 0);

    let other = waits(place(-50));
    assert_eq!(other.max_wait_micros, 1_000_000, "the admission's wait");
    waits(place(-50));
    let over = place(-50).map(|_| ());
    let shed = matches!(
        over,
        Err(Unplaced::Shed {
            reason: ShedReason::FlowLimit,
            ..
        })
    );
    assert!(shed, "the admission holds three tickets: {over:?}");
    // Both caps stand reached now. The band's next refusal is the
    // admission's: a larger cap of the entry's would not have held it.
    let both = place(-100).map(|_| ());
    assert!(matches!(both, Err(Unplaced::Shed { .. })), "{both:?}");
    assert_eq!(counted(engine, AdmissionResult::Full), 1);
    assert_eq!(counted(engine, AdmissionResult::BandFull), 1);
    drop(fitted);
}

/// The count of an entry's own cap is told where the admission lists an
/// entry, a count of zero too, in each band the admission's range holds. A
/// document that lists none tells no row of it: its counts read as they
/// did. Neither does the same admission once its mode is `count-only`: it
/// refuses no request at a cap.
#[test]
fn the_count_of_an_entrys_own_cap_is_told_where_an_entry_is_listed() {
    let told = |mode: &str, entries: Vec<Value>| {
        let load_limits = json!([{ "used": { "sent.requests": 1 }, "capacity": 1 }]);
        let mut document = holding(stock("round_robin"), 1, load_limits, 3);
        let bands = entries.into_iter().map(serde_json::from_value);
        let bands: Result<Vec<_>, _> = bands.collect();
        let batch = document.admissions.get_mut("batch").expect("the admission");
        batch.mode = serde_json::from_value(json!(mode)).expect("a mode");
        batch.bands = bands.expect("the entries");
        let mut rows = Vec::new();
        hosted(&document).admission_counts(|row| {
            if row.result == AdmissionResult::BandFull {
                rows.push((row.band, row.count));
            }
        });
        rows
    };
    assert!(told("enforce", Vec::new()).is_empty(), "no entry, no row");
    let entry = json!({
        "priority": { "min": -100, "max": -100 },
        "queue_size": 1,
        "queue_timeout_ms": 250,
    });
    let counting = told("count-only", vec![entry.clone()]);
    assert!(counting.is_empty(), "no row under count-only: {counting:?}");
    let listed = told("enforce", vec![entry]);
    assert!(listed.contains(&(Some(-100), 0)), "{listed:?}");
    assert!(listed.iter().all(|(_, count)| *count == 0), "{listed:?}");
}

/// `document`, whose admission `batch` lists one entry: the bands from -10
/// to -1, which reserve half of every load limit.
fn reserving(mut document: PolicySpec) -> PolicySpec {
    let entry = json!({ "priority": { "min": -10, "max": -1 }, "reserved_share": 0.5 });
    let batch = document.admissions.get_mut("batch");
    batch.expect("the admission").bands = vec![serde_json::from_value(entry).expect("an entry")];
    document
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

/// An entry's reserve keeps its share of every load limit from the bands
/// under the entry. A request of such a band takes a ticket at its band's
/// ceiling, while the load limit's use is under its whole ceiling, and a
/// request of the entry's own band is placed at once into the reserve. The
/// ticket's turn comes where the use falls under its band's ceiling.
#[tokio::test]
async fn a_band_under_a_reserve_waits_while_the_reserve_takes_the_band_over_it() {
    // Two workers of two sends each: the load limit's ceiling is four, and
    // the bands under the entry read two of it.
    let load_limits = json!([{ "used": { "sent.requests": 1 }, "capacity": 2 }]);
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
    // The entry's own band reads the whole ceiling, past the ticket.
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
/// while nothing uses the load limit. At its entry's threshold the
/// upkeep's pass gives it its turn, into the reserve. The next request of
/// the band finds the load limit crossed for its band, and its ticket
/// takes the rest of the reserve the same way.
#[tokio::test]
async fn a_starved_ticket_takes_the_room_a_reserve_keeps_from_its_band() {
    // One worker of two sends: the load limit's ceiling is two. The bands
    // from -10 to -1 reserve three quarters of it, so the bands under them
    // read half a send. The band -100 ages at a tenth of a second.
    let load_limits = json!([{ "used": { "sent.requests": 1 }, "capacity": 2 }]);
    let mut document = holding(stock("round_robin"), 1, load_limits, 3);
    let entries = json!([
        { "priority": { "min": -10, "max": -1 }, "reserved_share": 0.75 },
        { "priority": { "min": -100, "max": -100 }, "starvation_threshold_ms": 100 },
    ]);
    let batch = document.admissions.get_mut("batch");
    batch.expect("the admission").bands = serde_json::from_value(entries).expect("two entries");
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
/// ([`Room::candidate`], [`Room::book`]): with an entry's reserve over the
/// part's band and with none, under a load limit that reads a request's
/// whole prompt and under one that reads its tokens left to prefill. Both
/// read the reserve: a part that fits the load limit's ceiling and not the
/// lower band's holds for the entry's own band alone. Both read the size:
/// a long prompt with few tokens left holds where the load limit reads
/// those tokens.
#[test]
fn a_rooms_look_says_what_its_booking_says_over_each_kind_of_load_limit() {
    // One answer of a fresh room, by the look or by the booking. Two
    // workers of 1,000 tokens each: the load limit's ceiling is 2,000, and
    // the bands under a reserve read 1,000 of it. A first request of the
    // band -5 has the model's list asked, and books 600.
    let answer = |term: &str, reserves: bool, part: Part, band: i32, look: bool| {
        let load_limits = json!([{ "used": { term: 1 }, "capacity": 1000 }]);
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
/// a band under the entry that finds its band's ceiling full is placed at
/// once and counted `would-hold`, while the load limit's use is under its
/// whole ceiling. A request of the entry's own band passes into the
/// reserve.
#[test]
fn a_reserve_under_count_only_counts_what_it_would_hold_and_places_it() {
    // Two workers of two sends each: the load limit's ceiling is four, and
    // the bands under the entry read two of it.
    let load_limits = json!([{ "used": { "sent.requests": 1 }, "capacity": 2 }]);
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
/// room: it waits, on an idle pool too, and a request of the entry's own
/// band is placed into the reserve past it. Only a part over the load
/// limit's whole ceiling waits for a quiet pool and passes.
#[test]
fn a_request_over_its_bands_ceiling_alone_waits_on_an_idle_pool() {
    // One worker of one send: the load limit's ceiling is one, and the
    // bands under the entry read half of it, less than one request.
    let load_limits = json!([{ "used": { "sent.requests": 1 }, "capacity": 1 }]);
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
    let load_limits = json!([{ "used": { "sent.requests": 1 }, "capacity": 1 }]);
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
    // and it reopens at four. The bands under the entry read four of it,
    // and reopen at two.
    let load_limits = json!([{
        "used": { "sent.requests": 1 },
        "capacity": 2,
        "reopen": 0.5,
    }]);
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
