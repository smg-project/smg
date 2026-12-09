//! Ageing in the file of tickets: the first ticket of a queue's entry
//! that waited the entry's `starvation_threshold_ms` is starved, and is
//! tried ahead of the order where room opens. The ask that takes such a
//! turn up counts the ticket as aged.

use super::*;
use crate::engine::framework::admission::BandTerms;

/// The age the cases' entries state: half a second.
const AGE: Duration = Duration::from_millis(500);

/// One entry for the bands from `bands.0` to `bands.1`, which ages at
/// `starves_ms` milliseconds, and at zero does not. Its cap and its
/// longest wait are the admission's own, and it reads the room whole.
fn entry(bands: (i32, i32), starves_ms: u32) -> BandTerms {
    BandTerms {
        bands,
        queue_timeout_ms: 10_000,
        starvation_threshold_ms: starves_ms,
        queue_size: 3,
        queue_order: QueueOrder::Fifo,
        limit_percent: 100,
    }
}

/// A document whose one room has no free place and states `entries`.
fn ageing(entries: &[BandTerms]) -> Spec {
    let pool = Pool {
        entries: BandEntries::of(entries.iter().copied()),
        ..Pool::with_room(0)
    };
    Spec::default().with(ADMISSION, MODEL, pool)
}

/// The request of `band` that was issued the ticket `id`, asking again
/// with it.
fn again(band: i32, id: u64) -> Asked<'static> {
    Asked {
        ticket: Some(id),
        ..asked(band, id)
    }
}

/// Under its threshold a ticket waits behind the higher band. At the
/// threshold it is starved: it takes the next room ahead of a higher
/// band's ticket, its turn books at once, and the ask that takes the turn
/// up counts it as aged, behind the wait to its turn.
#[test]
fn a_starved_ticket_takes_the_next_room_ahead_of_a_higher_band() {
    let spec = ageing(&[entry((-100, -100), 500)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let low = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    let high = held(tickets.admit(&asked(-10, 2), spec.pool(), &spec, now));

    // A millisecond under the threshold: the order stands.
    let under = now + AGE - Duration::from_millis(1);
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), under);
    assert_eq!(stands(&tickets, high), Some(Wait::Now));
    assert_eq!(stands(&tickets, low), None, "not starved yet");

    // At the threshold the low ticket goes ahead of the next high one.
    let next = held(tickets.admit(&asked(-10, 3), spec.pool(), &spec, under));
    spec.pool().free.set(2);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE);
    assert_eq!(stands(&tickets, low), Some(Wait::Now), "starved");
    assert_eq!(stands(&tickets, next), None, "the higher band waits");
    assert_eq!(spec.pool().booked.get(), 2, "a starved turn books at once");

    let passed = tickets.admit(&again(-100, low), spec.pool(), &spec, now + AGE);
    assert_eq!(
        passed,
        Admitted::Passed {
            booked: Some((PART, 1))
        }
    );
    assert_eq!(ended(spec.pool()), [(-100, TicketEnd::Aged, AGE)]);
}

/// A lower `first-fit` entry states no threshold. Its ticket fits the
/// room a millisecond before its deadline. It takes the room only when
/// the higher ticket that does not fit leaves.
#[test]
fn a_ticket_of_an_entry_with_no_threshold_goes_ahead_of_no_higher_band() {
    let lower = BandTerms {
        queue_order: QueueOrder::FirstFit,
        ..entry((-100, -11), 0)
    };
    let spec = ageing(&[lower, entry((-10, -1), 0)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let low = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    let large = Asked {
        part: Part { tokens: 64, ..PART },
        ..asked(-10, 2)
    };
    let high = held(tickets.admit(&large, spec.pool(), &spec, now));

    spec.pool().largest.set(PART.tokens);
    spec.pool().free.set(1);
    let wait = Duration::from_millis(lower.queue_timeout_ms.into());
    let last = wait - Duration::from_millis(1);
    for age in [Duration::ZERO, AGE, wait / 2, last] {
        wake(&tickets, ADMISSION, MODEL, spec.pool(), now + age);
        assert_eq!(stands(&tickets, low), None, "at {age:?}");
        assert_eq!(stands(&tickets, high), None, "it does not fit");
        assert_eq!(spec.pool().booked.get(), 0);
    }
    tickets.give_up(high, &spec, now + last);
    assert_eq!(stands(&tickets, low), Some(Wait::Now), "it fits");
}

/// A starved ticket reads the room whole, whatever its own entry's ceiling
/// and that of the entry over it. The highest entry states three quarters
/// of the room here, up to the highest band there is, and the starved
/// ticket's entry half: with three places of four taken, neither band has
/// room, and the starved ticket takes the fourth.
#[test]
fn a_starved_ticket_reads_the_whole_room_over_every_entrys_own_ceiling() {
    let stating = |bands: (i32, i32), starves_ms: u32, percent: u8| BandTerms {
        limit_percent: percent,
        ..entry(bands, starves_ms)
    };
    let entries = [
        stating((-100, -11), 500, 50),
        stating((-10, i32::MAX), 0, 75),
    ];
    let pool = Pool {
        entries: BandEntries::of(entries),
        ..Pool::with_room(4)
    };
    let spec = Spec::default().with(ADMISSION, MODEL, pool);
    let (tickets, now) = (Tickets::default(), Instant::now());
    spec.pool().booked.set(3);
    let low = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    let high = held(tickets.admit(&asked(-10, 2), spec.pool(), &spec, now));

    // Under the threshold the one free place lies over both ceilings.
    let under = now + AGE - Duration::from_millis(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), under);
    assert_eq!(stands(&tickets, low), None, "not starved yet");
    assert_eq!(stands(&tickets, high), None, "at its entry's ceiling");

    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE);
    assert_eq!(stands(&tickets, low), Some(Wait::Now), "the whole room");
    assert_eq!(stands(&tickets, high), None, "still at its ceiling");
    assert_eq!(spec.pool().booked.get(), 4);
}

/// A band whose entry states no threshold does not age, and neither does
/// a band that no entry names: however long its ticket waited, the higher
/// band goes first.
#[test]
fn a_band_that_states_no_threshold_does_not_age() {
    let spec = ageing(&[entry((-100, -100), 0), entry((-50, -50), 500)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let unaged = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    let unnamed = held(tickets.admit(&asked(-70, 2), spec.pool(), &spec, now));
    let high = held(tickets.admit(&asked(-10, 3), spec.pool(), &spec, now));
    spec.pool().free.set(1);
    let late = now + Duration::from_secs(9);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), late);
    assert_eq!(stands(&tickets, high), Some(Wait::Now));
    assert_eq!(stands(&tickets, unaged), None, "its entry states no age");
    assert_eq!(stands(&tickets, unnamed), None, "no entry names its band");
}

/// The starved tickets are tried the lowest band's first, whatever the
/// order the document lists their entries in: with room for one the
/// lowest entry's ticket goes, and the next entry's with the next room.
/// Both go ahead of the higher band.
#[test]
fn the_lowest_band_is_tried_first_among_the_starved() {
    let spec = ageing(&[entry((-50, -50), 500), entry((-100, -100), 500)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let mid = held(tickets.admit(&asked(-50, 1), spec.pool(), &spec, now));
    let low = held(tickets.admit(&asked(-100, 2), spec.pool(), &spec, now));
    let high = held(tickets.admit(&asked(-10, 3), spec.pool(), &spec, now));

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE);
    assert_eq!(stands(&tickets, low), Some(Wait::Now), "the lowest band");
    assert_eq!(stands(&tickets, mid), None);

    spec.pool().free.set(2);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE);
    assert_eq!(stands(&tickets, mid), Some(Wait::Now), "the next entry");
    assert_eq!(stands(&tickets, high), None, "both went ahead of it");

    spec.pool().free.set(3);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE);
    assert_eq!(stands(&tickets, high), Some(Wait::Now));
}

/// A starved ticket that does not fit is passed over: the order goes on
/// without it, and the higher band's ticket takes the room.
#[test]
fn the_order_goes_on_past_a_starved_ticket_that_does_not_fit() {
    let spec = ageing(&[entry((-100, -100), 500)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let large = Asked {
        part: Part {
            tokens: 64,
            uncached: 0,
        },
        ..asked(-100, 1)
    };
    let low = held(tickets.admit(&large, spec.pool(), &spec, now));
    let high = held(tickets.admit(&asked(-10, 2), spec.pool(), &spec, now));

    // Room for a part of the cases' size, and none for the large one.
    spec.pool().largest.set(PART.tokens);
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE);
    assert_eq!(stands(&tickets, low), None, "starved, and it does not fit");
    assert_eq!(stands(&tickets, high), Some(Wait::Now), "the order went on");
}

/// A starved ticket that fits goes ahead of a new arrival too, whatever
/// the arrival's band: the arrival finds the room taken and takes a
/// ticket. Under the threshold an arrival of a higher band passes.
#[test]
fn a_starved_ticket_goes_ahead_of_an_arrival_of_a_higher_band() {
    let spec = ageing(&[entry((-100, -100), 500)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let low = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));

    spec.pool().free.set(1);
    let under = now + AGE - Duration::from_millis(1);
    let passed = tickets.admit(&asked(-10, 2), spec.pool(), &spec, under);
    assert_eq!(
        passed,
        Admitted::Arrived {
            booked: Some((PART, 1))
        }
    );
    assert_eq!(stands(&tickets, low), None, "not starved yet");

    spec.pool().free.set(2);
    let arrived = tickets.admit(&asked(-10, 3), spec.pool(), &spec, now + AGE);
    assert!(matches!(arrived, Admitted::Held { .. }), "{arrived:?}");
    assert_eq!(
        stands(&tickets, low),
        Some(Wait::Now),
        "the starved one went"
    );
    assert_eq!(spec.pool().booked.get(), 2);
}

/// Behind a starved ticket's turn an arrival reads the order as that turn
/// left it. Where room is left and nobody waits any more, the arrival
/// passes: the ticket that went stands ahead of it no more.
#[test]
fn an_arrival_passes_with_the_room_a_starved_turn_left() {
    let spec = ageing(&[entry((-100, -100), 500)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let low = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));

    spec.pool().free.set(2);
    let arrived = tickets.admit(&asked(-100, 2), spec.pool(), &spec, now + AGE);
    assert_eq!(stands(&tickets, low), Some(Wait::Now), "it went first");
    assert_eq!(
        arrived,
        Admitted::Arrived {
            booked: Some((PART, 1))
        },
        "room is left, and nobody waits"
    );
    assert_eq!(spec.pool().booked.get(), 2);
}

/// So it reads the queue: the place a starved ticket's turn freed in an
/// admission that stood full is the arrival's. It files behind the
/// tickets that wait on: the room that is left is their order's.
#[test]
fn an_arrival_takes_the_place_a_starved_turn_freed_in_a_full_queue() {
    let spec = ageing(&[entry((-100, -100), 500)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let low = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    held(tickets.admit(&asked(-10, 2), spec.pool(), &spec, now));
    held(tickets.admit(&asked(-10, 3), spec.pool(), &spec, now));

    spec.pool().free.set(2);
    let next = tickets.admit(&asked(-10, 4), spec.pool(), &spec, now + AGE);
    assert_eq!(stands(&tickets, low), Some(Wait::Now), "starved");
    assert!(matches!(next, Admitted::Held { .. }), "{next:?}");
    assert_eq!(spec.pool().booked.get(), 1, "the starved turn's alone");
}

/// And so it reads its entry's own cap: an entry that still holds its
/// `queue_size` of waiting tickets behind the pass refuses the arrival of
/// its band.
#[test]
fn an_arrival_of_a_full_entry_is_refused_behind_the_pass() {
    let capped = BandTerms {
        queue_size: 2,
        ..entry((-100, -100), 500)
    };
    let spec = ageing(&[capped]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    held(tickets.admit(&asked(-100, 2), spec.pool(), &spec, now));

    // No room opened: the starved tickets wait on, and their entry is full.
    let refused = tickets.admit(&asked(-100, 3), spec.pool(), &spec, now + AGE);
    assert!(matches!(refused, Admitted::Full { .. }), "{refused:?}");
}

/// A starved ticket's turn that no ask takes up ends as abandoned, as any
/// turn does, and its booking ends with it.
#[test]
fn a_starved_turn_that_nobody_takes_up_ends_as_abandoned() {
    let spec = ageing(&[entry((-100, -100), 500)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let low = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE);
    assert_eq!(stands(&tickets, low), Some(Wait::Now));

    tickets.sweep(&spec, now + AGE + DISPATCH_TTL);
    assert_eq!(ended(spec.pool()), [(-100, TicketEnd::Abandoned, AGE)]);
    assert_eq!(spec.pool().booked.get(), 0, "its booking ended");
}

/// No timer is kept for a threshold. Room that opened with no event is
/// found by the upkeep's pass, which tries the ticket that turned starved
/// since the last one.
#[test]
fn the_upkeeps_pass_tries_a_ticket_that_turned_starved() {
    let spec = ageing(&[entry((-100, -100), 500)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let low = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    let high = held(tickets.admit(&asked(-10, 2), spec.pool(), &spec, now));
    spec.pool().free.set(1);
    tickets.sweep(&spec, now + AGE);
    assert_eq!(stands(&tickets, low), Some(Wait::Now));
    assert_eq!(stands(&tickets, high), None);
}

/// The room that a leaving ticket frees is tried for the starved ticket
/// first, as the room that a load report opens is.
#[test]
fn the_room_a_ticket_leaves_goes_to_a_starved_ticket_first() {
    let spec = ageing(&[entry((-100, -100), 500)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let leaves = held(tickets.admit(&asked(-10, 1), spec.pool(), &spec, now));
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, leaves), Some(Wait::Now), "it has the room");
    let low = held(tickets.admit(&asked(-100, 2), spec.pool(), &spec, now));
    let high = held(tickets.admit(&asked(-10, 3), spec.pool(), &spec, now));

    tickets.give_up(leaves, &spec, now + AGE);
    assert_eq!(stands(&tickets, low), Some(Wait::Now), "starved, it went");
    assert_eq!(stands(&tickets, high), None, "the higher band waits");
    assert_eq!(spec.pool().booked.get(), 1);
}

/// Only the first ticket of an entry is asked its age. An older ticket of
/// a lower band of the same entry is not starved while the entry's first
/// one is under the threshold, and it is the entry's first that goes.
#[test]
fn only_an_entrys_first_ticket_is_asked_its_age() {
    let spec = ageing(&[entry((-100, -90), 500)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let older = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    let young = now + Duration::from_millis(400);
    let first = held(tickets.admit(&asked(-90, 2), spec.pool(), &spec, young));
    let high = held(tickets.admit(&asked(-10, 3), spec.pool(), &spec, young));

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE);
    assert_eq!(stands(&tickets, high), Some(Wait::Now), "nobody is starved");
    assert_eq!(stands(&tickets, older), None, "older, and not the first");
    assert_eq!(stands(&tickets, first), None);

    spec.pool().free.set(2);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), young + AGE);
    assert_eq!(
        stands(&tickets, first),
        Some(Wait::Now),
        "the entry's first"
    );
    assert_eq!(stands(&tickets, older), None, "no room is left for it");
}

/// An entry's first ticket is the first over all its bands: one of the
/// entry's lowest band is starved where no higher band of the entry waits.
#[test]
fn a_ticket_of_an_entrys_lowest_band_ages_where_it_is_the_entrys_first() {
    let spec = ageing(&[entry((-100, -50), 500)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let low = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    let high = held(tickets.admit(&asked(-10, 2), spec.pool(), &spec, now));

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE);
    assert_eq!(stands(&tickets, low), Some(Wait::Now), "starved");
    assert_eq!(stands(&tickets, high), None, "it went ahead");
}

/// An entry's threshold ages the tickets of its own bands alone. A ticket
/// that stands first in the order is not asked the age of a higher entry
/// that holds no ticket: under its own entry's threshold its turn is the
/// order's, and the ask that takes it up counts a turn.
#[test]
fn a_higher_entrys_threshold_does_not_age_the_first_ticket_of_a_lower_band() {
    let spec = ageing(&[entry((-100, -100), 5_000), entry((-50, -50), 500)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let low = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));

    // Past the higher entry's threshold, and under its own.
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE);
    assert_eq!(stands(&tickets, low), Some(Wait::Now), "the order's turn");
    let passed = tickets.admit(&again(-100, low), spec.pool(), &spec, now + AGE);
    assert_eq!(
        passed,
        Admitted::Passed {
            booked: Some((PART, 1))
        }
    );
    assert_eq!(ended(spec.pool()), [(-100, TicketEnd::Turn, AGE)]);
}

/// A turn that books nothing is no starved ticket's. Over a pool with no
/// worker every ticket's turn comes as the order has it, and the ask that
/// takes one up counts a turn.
#[test]
fn a_turn_that_books_nothing_is_not_aged() {
    let spec = ageing(&[entry((-100, -100), 500)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let low = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    // A place stands free on the room's count: no turn books it there.
    spec.pool().free.set(1);
    spec.pool().unstaffed.set(true);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE);
    assert_eq!(stands(&tickets, low), Some(Wait::Now));
    assert_eq!(spec.pool().booked.get(), 0, "nothing is booked");

    let passed = tickets.admit(&again(-100, low), spec.pool(), &spec, now + AGE);
    assert_eq!(passed, Admitted::Passed { booked: None });
    assert_eq!(ended(spec.pool()), [(-100, TicketEnd::Turn, AGE)]);
}

/// Between two lists of its host a room counts no worker: one ticket's
/// turn comes with nothing booked, as the order has it, and a starved
/// ticket behind it waits. It books its turn where the next list stands.
#[test]
fn between_two_lists_a_starved_ticket_keeps_its_place_in_the_order() {
    let spec = ageing(&[entry((-100, -100), 500)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let low = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    let high = held(tickets.admit(&asked(-10, 2), spec.pool(), &spec, now));
    // Two places stand free on the room's count: no turn books one there.
    spec.pool().free.set(2);
    spec.pool().unlisted.set(true);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE);
    assert_eq!(stands(&tickets, high), Some(Wait::Now), "the order's first");
    assert_eq!(stands(&tickets, low), None, "the starved ticket waits");
    assert_eq!(spec.pool().booked.get(), 0, "nothing is booked");

    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE);
    assert_eq!(stands(&tickets, low), Some(Wait::Now), "the next list");
    assert_eq!(spec.pool().booked.get(), 1);
}

/// The pass starts again behind each starved turn: the entry's next
/// ticket is its first then, and may be starved too. With room for two,
/// two starved tickets of one entry go ahead of the higher band.
#[test]
fn the_next_ticket_of_an_entry_is_tried_behind_a_starved_turn() {
    let spec = ageing(&[entry((-100, -100), 500)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let first = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    let second = held(tickets.admit(&asked(-100, 2), spec.pool(), &spec, now));
    let high = held(tickets.admit(&asked(-10, 3), spec.pool(), &spec, now));

    spec.pool().free.set(2);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE);
    assert_eq!(stands(&tickets, first), Some(Wait::Now));
    assert_eq!(stands(&tickets, second), Some(Wait::Now), "starved too");
    assert_eq!(stands(&tickets, high), None, "both went ahead of it");
}

/// A starved turn leaves the queue as any turn does: an admission that
/// stood full takes the next ticket.
#[test]
fn a_starved_turn_frees_its_place_in_the_queue() {
    let spec = ageing(&[entry((-100, -100), 500)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let low = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    held(tickets.admit(&asked(-10, 2), spec.pool(), &spec, now));
    held(tickets.admit(&asked(-10, 3), spec.pool(), &spec, now));
    let full = tickets.admit(&asked(-10, 4), spec.pool(), &spec, now);
    assert!(matches!(full, Admitted::Full { .. }), "{full:?}");

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE);
    assert_eq!(stands(&tickets, low), Some(Wait::Now), "starved");
    let next = tickets.admit(&asked(-10, 5), spec.pool(), &spec, now + AGE);
    assert!(matches!(next, Admitted::Held { .. }), "{next:?}");
}

/// A starved turn books on the room of its document. Under the next
/// document its request passes with nothing booked, as any turn's does,
/// and the ticket still counts as aged.
#[test]
fn a_starved_turn_taken_up_under_the_next_document_counts_as_aged() {
    let before = ageing(&[entry((-100, -100), 500)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let low = held(tickets.admit(&asked(-100, 1), before.pool(), &before, now));
    before.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, before.pool(), now + AGE);
    assert_eq!(before.pool().booked.get(), 1, "the turn booked there");

    let after = ageing(&[entry((-100, -100), 500)]).later();
    tickets.applied(&after, now + AGE);
    let passed = tickets.admit(&again(-100, low), after.pool(), &after, now + AGE);
    assert_eq!(passed, Admitted::Passed { booked: None });
    assert_eq!(ended(after.pool()), [(-100, TicketEnd::Aged, AGE)]);
}

/// A starved turn may stand where a later document is applied that holds
/// its ticket no more. It counts there under its admission's name, as
/// aged, behind the wait to its turn. The give-up that follows counts
/// none.
#[test]
fn a_starved_turn_that_stood_counts_as_aged_where_the_next_document_holds_it_no_more() {
    let before = ageing(&[entry((-100, -100), 500)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let low = held(tickets.admit(&asked(-100, 1), before.pool(), &before, now));
    before.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, before.pool(), now + AGE);
    assert_eq!(stands(&tickets, low), Some(Wait::Now));

    let after = Spec::default().later();
    let applied = now + AGE + Duration::from_secs(1);
    tickets.applied(&after, applied);
    let at_the_apply = [(ADMISSION.to_owned(), -100, TicketEnd::Aged, AGE)];
    assert_eq!(by_name(&after), at_the_apply);
    tickets.give_up(low, &after, applied);
    assert_eq!(by_name(&after), at_the_apply, "counted once, at the apply");
}

/// An ask may take a starved turn up under a later document than the file
/// has heard put in force. Where that document holds the ticket no more,
/// the turn counts under its admission's name, as aged, and no room
/// counts it. The apply that follows finds the ticket on file no more.
#[test]
fn a_starved_turn_taken_up_ahead_of_the_apply_counts_as_aged_under_its_name() {
    let next = "daily";
    let before = ageing(&[entry((-100, -100), 500)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let low = held(tickets.admit(&asked(-100, 1), before.pool(), &before, now));
    before.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, before.pool(), now + AGE);
    assert_eq!(stands(&tickets, low), Some(Wait::Now));

    // The later document binds the model to another admission.
    let after = Spec::default()
        .later()
        .with(next, MODEL, Pool::with_room(0));
    let room = after.room(next, MODEL, 1).expect("the later admission");
    let theirs = Asked {
        admission: next,
        ..again(-100, low)
    };
    let passed = tickets.admit(&theirs, room, &after, now + AGE);
    assert_eq!(passed, Admitted::Passed { booked: None });
    let counted = [(ADMISSION.to_owned(), -100, TicketEnd::Aged, AGE)];
    assert_eq!(by_name(&after), counted);
    assert!(ended(room).is_empty(), "no room counts it");

    tickets.applied(&after, now + AGE);
    assert_eq!(by_name(&after), counted, "the apply finds none on file");
}

/// The close counts a starved turn that stands as it counts every ticket
/// on file: as closed, behind the wait to its turn. Under a document that
/// holds the ticket no more it counts under the admission's name, and the
/// give-up that follows counts none.
#[test]
fn the_close_counts_a_starved_turn_that_stands_as_closed() {
    let before = ageing(&[entry((-100, -100), 500)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let low = held(tickets.admit(&asked(-100, 1), before.pool(), &before, now));
    before.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, before.pool(), now + AGE);
    assert_eq!(stands(&tickets, low), Some(Wait::Now));

    let after = Spec::default().later();
    let closed_at = now + AGE + Duration::from_secs(3);
    assert_eq!(tickets.close(&after, closed_at), Some(0), "none waited");
    let closed = [(ADMISSION.to_owned(), -100, TicketEnd::Closed, AGE)];
    assert_eq!(by_name(&after), closed);
    tickets.give_up(low, &after, closed_at);
    assert_eq!(by_name(&after), closed, "counted once, at the close");
}

/// A call may be lent a later document than the file has heard put in
/// force. Its arrival tries no starved ticket on that document's room:
/// the order is woken where the document is applied, as any order is.
#[test]
fn an_arrival_lent_a_later_document_tries_no_starved_ticket() {
    let before = ageing(&[entry((-100, -100), 500)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let low = held(tickets.admit(&asked(-100, 1), before.pool(), &before, now));

    let after = ageing(&[entry((-100, -100), 500)]).later();
    after.pool().free.set(2);
    let arrived = tickets.admit(&asked(-10, 2), after.pool(), &after, now + AGE);
    assert_eq!(
        arrived,
        Admitted::Arrived {
            booked: Some((PART, 1))
        }
    );
    assert_eq!(stands(&tickets, low), None, "the file heard no apply yet");
    assert_eq!(after.pool().booked.get(), 1, "the arrival's own part");

    tickets.applied(&after, now + AGE);
    assert_eq!(stands(&tickets, low), Some(Wait::Now), "at the apply");
    assert_eq!(after.pool().booked.get(), 2);
}

/// A later document may state a threshold. The tickets on file age from
/// their filing, and the starved one goes where that document is applied.
#[test]
fn a_later_documents_threshold_ages_the_tickets_on_file() {
    let before = Spec::of(0);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let low = held(tickets.admit(&asked(-100, 1), before.pool(), &before, now));
    let high = held(tickets.admit(&asked(-10, 2), before.pool(), &before, now));

    let after = ageing(&[entry((-100, -100), 500)]).later();
    after.pool().free.set(1);
    tickets.applied(&after, now + AGE);
    assert_eq!(stands(&tickets, low), Some(Wait::Now));
    assert_eq!(stands(&tickets, high), None);
}

/// Under a controller a starved ticket's turn is listed for the gateway
/// that holds it, ahead of a higher band's ticket: its session tells it
/// as any turn. The list stands open ahead of the turn, so the turn
/// itself lists the ticket.
#[test]
fn a_starved_turn_is_told_to_its_gateways_session() {
    let spec = ageing(&[entry((-100, -100), 500)]);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let north = GatewayId(7);
    let theirs = |band: i32, seed: u64| Asked {
        gateway: north,
        ..asked(band, seed)
    };
    let low = held(tickets.admit(&theirs(-100, 1), spec.pool(), &spec, now));
    let high = held(tickets.admit(&theirs(-10, 2), spec.pool(), &spec, now));
    let turns = tickets.turned_of(north);
    assert!(turns.take().is_empty(), "no turn came yet");

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now + AGE);
    assert_eq!(turns.take(), [low]);
    assert_eq!(stands(&tickets, high), None);
}
