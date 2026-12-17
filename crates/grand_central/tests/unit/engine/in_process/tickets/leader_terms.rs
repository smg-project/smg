//! A new leader starts without its predecessor's tickets. An older ticket presented again
//! can retain its number and sort ahead of new tickets in the same band.

use super::*;

/// As in lease IDs, the count wraps in the low half. The engine draws the base from the lower
/// half of that range. Local counts start at one regardless of base and can exceed the low half.
#[test]
fn a_number_under_a_term_keeps_the_term_over_its_count() {
    let term = 3 << LeaseId::MINTED_UNDER;
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let under = |seed| Asked {
        minted_under: term,
        ..asked(-100, seed)
    };
    assert_eq!(
        held(tickets.admit(&under(1), spec.pool(), &spec, now)),
        term | 1
    );
    assert_eq!(
        held(tickets.admit(&under(2), spec.pool(), &spec, now)),
        term | 2
    );

    let past_the_half = (1 << LeaseId::MINTED_UNDER) | 5;
    assert_eq!(number(term, past_the_half, 0), term | 5);
    assert_eq!(number(term, 1, 40), term | 41, "behind the base");
    assert_eq!(number(term, 2, COUNT), term | 1, "inside its half");
    assert_eq!(
        number(LeaseId::OWN, past_the_half, 40),
        LeaseId::OWN | ARRIVED | past_the_half
    );
    // Put-backs sort ahead of all new arrivals in their queue regardless of issue order.
    assert_eq!(number(PUT_BACK, 7, 40), LeaseId::OWN | 7);
    assert!(number(PUT_BACK, u64::from(u32::MAX), 0) < number(LeaseId::OWN, 1, 0));
    assert!(Tickets::under(&spec).file.lock().base <= COUNT >> 1);
}

/// Filing a waiting request under its old number leaves the new leader's counter unchanged.
#[test]
fn a_ticket_of_an_older_term_keeps_its_place_behind_a_new_leaders_start() {
    let (older, term) = (2 << LeaseId::MINTED_UNDER, 3 << LeaseId::MINTED_UNDER);
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let north = GatewayId(7);
    let under = |seed| Asked {
        minted_under: term,
        gateway: north,
        ..asked(-100, seed)
    };
    let first = held(tickets.admit(&under(1), spec.pool(), &spec, now));
    let second = held(tickets.admit(&under(2), spec.pool(), &spec, now));
    assert_eq!((first, second), (term | 1, term | 2));

    let kept = older | 9;
    let stated = Asked {
        ticket: Some(kept),
        ..under(3)
    };
    let filed = tickets.admit(&stated, spec.pool(), &spec, now);
    assert_eq!(held(filed), kept, "under its own number");
    let again = tickets.admit(&stated, spec.pool(), &spec, now);
    assert_eq!(held(again), kept, "the ticket that waits, again");
    assert_eq!(tickets.file.lock().tickets.len(), 3);

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, kept), Some(Wait::Now));
    assert_eq!(stands(&tickets, first), None, "behind the older ticket");
    assert_eq!(tickets.turned_of(north).take(), [kept]);
    let next = held(tickets.admit(&under(4), spec.pool(), &spec, now));
    assert_eq!(next, term | 3, "the leader's own third");
}

#[test]
fn an_older_terms_tickets_stand_by_band_then_by_number() {
    let (older, term) = (2 << LeaseId::MINTED_UNDER, 3 << LeaseId::MINTED_UNDER);
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let under = |band, ticket| Asked {
        minted_under: term,
        ticket,
        ..asked(band, 1)
    };
    let high = held(tickets.admit(&under(-10, None), spec.pool(), &spec, now));
    let (late, early) = (older | 9, older | 4);
    for stated in [late, early] {
        let filed = tickets.admit(&under(-100, Some(stated)), spec.pool(), &spec, now);
        assert_eq!(held(filed), stated);
    }

    for (turn, first) in [high, early, late].into_iter().enumerate() {
        assert_eq!(stands(&tickets, first), None, "turn {turn}: no room yet");
        spec.pool().free.set(spec.pool().free.get() + 1);
        wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
        assert_eq!(stands(&tickets, first), Some(Wait::Now), "turn {turn}");
    }
}

/// An unfiled older ticket can pass as a new arrival if it fits and no waiting ticket precedes it.
#[test]
fn an_older_terms_ticket_passes_no_ticket_ahead_of_its_number() {
    let (older, term) = (2 << LeaseId::MINTED_UNDER, 3 << LeaseId::MINTED_UNDER);
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let under = |band, ticket| Asked {
        minted_under: term,
        ticket,
        ..asked(band, 1)
    };
    let own = held(tickets.admit(&under(-100, None), spec.pool(), &spec, now));
    let waits = older | 4;
    let filed = tickets.admit(&under(-100, Some(waits)), spec.pool(), &spec, now);
    assert_eq!(held(filed), waits);
    // Room for one opens, and no wake ran yet.
    spec.pool().free.set(1);

    let behind = tickets.admit(&under(-100, Some(older | 9)), spec.pool(), &spec, now);
    assert_eq!(held(behind), older | 9, "an older number waits ahead");
    let first = tickets.admit(&under(-100, Some(older | 2)), spec.pool(), &spec, now);
    assert_eq!(
        first,
        Admitted::Arrived {
            booked: Some((PART, 1)),
            returned: false,
            listable: false,
        },
        "ahead of every ticket that waits"
    );
    assert_eq!(stands(&tickets, own), None);
    assert_eq!(stands(&tickets, waits), None);

    let (tickets, spec) = (Tickets::default(), Spec::of(0));
    let high = held(tickets.admit(&under(-10, None), spec.pool(), &spec, now));
    spec.pool().free.set(1);
    let lower = tickets.admit(&under(-100, Some(older | 2)), spec.pool(), &spec, now);
    assert_eq!(held(lower), older | 2);
    assert_eq!(stands(&tickets, high), None);
}

/// A new arrival can keep only an older leader's number absent from the file.
/// A local host assigns its own number when it must hold a request with a controller ticket.
#[test]
fn a_number_no_older_leader_minted_is_a_new_arrivals() {
    let term = 3 << LeaseId::MINTED_UNDER;
    let (spec, now) = (Spec::of(0), Instant::now());
    let later = 4 << LeaseId::MINTED_UNDER;
    for stated in [term | 77, later | 1, LeaseId::OWN | 5, 5] {
        let tickets = Tickets::default();
        let again = Asked {
            ticket: Some(stated),
            minted_under: term,
            ..asked(-100, 1)
        };
        let taken = held(tickets.admit(&again, spec.pool(), &spec, now));
        assert_eq!(taken, term | 1, "stated {stated:#x}");
    }

    let tickets = Tickets::default();
    let own = Asked {
        ticket: Some((2 << LeaseId::MINTED_UNDER) | 9),
        ..asked(-100, 1)
    };
    let taken = held(tickets.admit(&own, spec.pool(), &spec, now));
    assert_eq!(taken, LeaseId::OWN | ARRIVED | 1);
}

/// Another gateway cannot claim a filed ticket. Filing an older number still requires room in
/// the file and a host that holds requests.
#[test]
fn an_older_terms_ticket_is_one_more_ticket_of_the_file() {
    let (older, term) = (2 << LeaseId::MINTED_UNDER, 3 << LeaseId::MINTED_UNDER);
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let (north, south) = (GatewayId(7), GatewayId(8));
    let of = |gateway, ticket| Asked {
        minted_under: term,
        gateway,
        ticket,
        ..asked(-100, 1)
    };
    let kept = older | 9;
    let theirs = tickets.admit(&of(north, Some(kept)), spec.pool(), &spec, now);
    assert_eq!(held(theirs), kept);
    let no_hold = Asked {
        holds: false,
        ..of(south, Some(older | 3))
    };
    let refused = tickets.admit(&no_hold, spec.pool(), &spec, now);
    assert!(matches!(refused, Admitted::Full { .. }), "{refused:?}");

    let other = tickets.admit(&of(south, Some(kept)), spec.pool(), &spec, now);
    assert_eq!(held(other), term | 1, "another gateway's request");
    let file = tickets.file.lock();
    assert_eq!(file.tickets[&kept].gateway, north, "the first stands");
    assert_eq!(file.held[ADMISSION].waiting, 2);
    drop(file);

    let third = tickets.admit(&of(south, Some(older | 5)), spec.pool(), &spec, now);
    assert_eq!(held(third), older | 5);
    let full = tickets.admit(&of(south, Some(older | 1)), spec.pool(), &spec, now);
    assert!(matches!(full, Admitted::Full { .. }), "{full:?}");
    assert_eq!(tickets.file.lock().tickets.len(), 3);
}
