//! A ticket's number under a controller's term: the term stands over the
//! count, an older leader's ticket keeps its place in a new leader's file
//! as one more ticket of it, and no other number is kept.

use super::*;

/// A ticket's number under a controller's term bears the term in the half
/// over its count, as a lease's id does. The count keeps the low half: one
/// past that half does not reach the term. It starts behind the file's
/// base, which a file its engine builds draws in the count's lower half.
/// Under a host's own word the count keeps every bit below the word, and
/// starts at one over any base.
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
    // The number of a request that was put back bears a host's own bit
    // and stands under every arrival's, whenever either was minted.
    assert_eq!(number(PUT_BACK, 7, 40), LeaseId::OWN | 7);
    assert!(number(PUT_BACK, u64::from(u32::MAX), 0) < number(LeaseId::OWN, 1, 0));
    assert!(Tickets::under(&spec).file.lock().base <= COUNT >> 1);
}

/// A new leader's file holds no ticket of an older leader. A request
/// that states one and must wait is filed under that number, so it stands
/// in its band ahead of the tickets the new leader minted since its
/// start. Asked again while it waits, it is answered the number again.
/// Its turn comes first, and its gateway is told that number. The
/// leader's count of its own tickets does not move.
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

/// An older leader's tickets stand by band, then by number, as every
/// ticket does: behind a higher band's ticket that the new leader minted,
/// and among themselves by the numbers they bear, whichever was stated
/// first.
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

/// A request that states an older leader's ticket passes where it fits
/// and no ticket stands ahead of that number: the tickets the new leader
/// minted for its band stand behind it. The pass is a new arrival's: this
/// leader's file holds no ticket of that number. An older number of its
/// band that waits stands ahead, and so does a higher band's ticket.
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
            booked: Some((PART, 1))
        },
        "ahead of every ticket that waits"
    );
    assert_eq!(stands(&tickets, own), None);
    assert_eq!(stands(&tickets, waits), None);

    // Behind a higher band's ticket an older number waits too.
    let (tickets, spec) = (Tickets::default(), Spec::of(0));
    let high = held(tickets.admit(&under(-10, None), spec.pool(), &spec, now));
    spec.pool().free.set(1);
    let lower = tickets.admit(&under(-100, Some(older | 2)), spec.pool(), &spec, now);
    assert_eq!(held(lower), older | 2);
    assert_eq!(stands(&tickets, high), None);
}

/// No other number is kept. One of the leader's own term that its file
/// holds no more, one of a later term, one a gateway minted and one that
/// bears no term are no word of their request: it is a new arrival, and
/// takes the leader's next number. A host's own file is no leader's: a
/// controller's number stated there takes the host's next.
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

/// An older leader's ticket is one more ticket of the file. The number
/// one gateway's request keeps is no other gateway's: stated by another,
/// it is a new arrival's, and the first stands. At the cap the file
/// refuses a request that states an older ticket, as it refuses a new
/// arrival, and so it refuses one whose host holds no request.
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
