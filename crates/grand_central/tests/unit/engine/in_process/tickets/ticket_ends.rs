//! How the file counts a ticket's end, one end a ticket: at its turn, at
//! its longest wait, at a give-up, at the close, and where a pushed spec
//! holds the ticket no more.

use super::*;

/// One end a ticket, counted on the room in force under the ticket's
/// band. A turn counts where its request takes it up, at the ask that
/// follows, and the wait counted ran from the issue to the turn. A turn
/// nobody takes up counts once, as abandoned, with the wait to its turn.
/// A turn that stands is no end, and its ticket waits no more: the count
/// of the tickets that wait is the one the cap bounds.
#[test]
fn a_turn_counts_where_its_request_takes_it_up_and_as_abandoned_where_none_does() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let taken = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    let left = held(tickets.admit(&asked(-10, 2), spec.pool(), &spec, now));
    assert_eq!(tickets.waiting(), [(Arc::<str>::from(ADMISSION), 2)]);
    spec.pool().free.set(2);
    let turn = now + Duration::from_secs(2);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), turn);
    assert!(
        ended(spec.pool()).is_empty(),
        "a turn that stands is no end"
    );
    assert_eq!(tickets.waiting(), [(Arc::<str>::from(ADMISSION), 0)]);

    let again = Asked {
        ticket: Some(taken),
        ..asked(-100, 1)
    };
    let answer = tickets.admit(&again, spec.pool(), &spec, turn + Duration::from_secs(3));
    assert!(matches!(answer, Admitted::Passed { .. }), "{answer:?}");
    let waited = Duration::from_secs(2);
    assert_eq!(ended(spec.pool()), [(-100, TicketEnd::Turn, waited)]);

    tickets.sweep(&spec, turn + DISPATCH_TTL);
    let both = [
        (-100, TicketEnd::Turn, waited),
        (-10, TicketEnd::Abandoned, waited),
    ];
    assert_eq!(ended(spec.pool()), both);
    tickets.sweep(&spec, turn + DISPATCH_TTL * 2);
    tickets.give_up(left, &spec, turn + DISPATCH_TTL * 2);
    tickets.give_up(taken, &spec, turn + DISPATCH_TTL * 2);
    assert_eq!(ended(spec.pool()), both, "each ticket ended once");
}

/// A ticket past its longest wait counts as waited, with the wait it was
/// issued, however late the word comes: by its host's call, and by the
/// upkeep where nobody waited on it.
#[test]
fn a_longest_wait_counts_the_wait_the_ticket_was_issued() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let late = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    let unwatched = held(tickets.admit(&asked(-10, 2), spec.pool(), &spec, now));
    let wait = TERMS.queue_timeout;
    let hint = tickets.waited(late, &spec, now + wait + Duration::from_millis(3));
    assert!(hint.is_some(), "its longest wait passed");
    assert_eq!(ended(spec.pool()), [(-100, TicketEnd::Waited, wait)]);
    tickets.sweep(&spec, now + wait + DISPATCH_TTL);
    assert!(tickets.waiter(unwatched).is_none(), "the upkeep took it");
    assert_eq!(
        ended(spec.pool()),
        [
            (-100, TicketEnd::Waited, wait),
            (-10, TicketEnd::Waited, wait),
        ]
    );
}

/// A ticket its host gives up counts as its client's. One that waits
/// counts the time it waited, and one whose turn came the time to that
/// turn. A ticket handed back under another model is given up: it counts
/// on its own model's room, and the request's own room counts none.
#[test]
fn a_give_up_counts_as_the_clients_in_either_state() {
    let other = "model-b";
    let spec = Spec::of(0).with(ADMISSION, other, Pool::with_room(0));
    let (tickets, now) = (Tickets::default(), Instant::now());
    let waiting = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    let turned = held(tickets.admit(&asked(-10, 2), spec.pool(), &spec, now));
    let handed = held(tickets.admit(&asked(-20, 3), spec.pool(), &spec, now));
    spec.pool().free.set(2);
    wake(
        &tickets,
        ADMISSION,
        MODEL,
        spec.pool(),
        now + Duration::from_secs(1),
    );
    assert_eq!(stands(&tickets, waiting), None, "the lowest band waits on");

    let later = now + Duration::from_secs(4);
    tickets.give_up(waiting, &spec, later);
    tickets.give_up(turned, &spec, later);
    let elsewhere = Asked {
        model: other,
        ticket: Some(handed),
        ..asked(-20, 3)
    };
    let room = spec
        .room(ADMISSION, other, 1)
        .expect("the other model's room");
    let answer = tickets.admit(&elsewhere, room, &spec, later);
    assert!(matches!(answer, Admitted::Held { .. }), "{answer:?}");
    assert_eq!(
        ended(spec.pool()),
        [
            (-100, TicketEnd::Client, Duration::from_secs(4)),
            (-10, TicketEnd::Client, Duration::from_secs(1)),
            (-20, TicketEnd::Client, Duration::from_secs(1)),
        ]
    );
    assert!(ended(room).is_empty(), "the ticket was its own model's");
}

/// The close counts each ticket it ends, as closed, with the time the
/// ticket waited, and none waits behind it. The ticket stays on file for
/// its host to read: the give-up that follows counts none, and neither
/// does the upkeep that takes a ticket nobody read.
#[test]
fn the_close_counts_each_ticket_it_ends_and_a_give_up_behind_it_counts_none() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let read = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    let unread = held(tickets.admit(&asked(-10, 2), spec.pool(), &spec, now));
    let closed_at = now + Duration::from_secs(3);
    assert_eq!(tickets.close(&spec, closed_at), Some(2));
    assert_eq!(tickets.waiting(), [(Arc::<str>::from(ADMISSION), 0)]);
    let closed = |band| (band, TicketEnd::Closed, Duration::from_secs(3));
    let mut counted = ended(spec.pool());
    counted.sort_by_key(|(band, ..)| *band);
    assert_eq!(counted, [closed(-100), closed(-10)]);

    tickets.give_up(read, &spec, closed_at + Duration::from_secs(1));
    tickets.sweep(&spec, now + TERMS.queue_timeout + DISPATCH_TTL);
    assert!(tickets.waiter(unread).is_none(), "the upkeep took it");
    assert_eq!(
        ended(spec.pool()).len(),
        2,
        "each counted once, at the close"
    );
}

/// The close counts a ticket whose turn came and that no ask took up yet
/// too, as closed, by the wait that ran to its turn. The turn stands: its
/// request passes on it behind the close. Neither that ask nor a give-up
/// nor the upkeep counts such a ticket again.
#[test]
fn the_close_counts_a_turn_that_stands_and_its_take_up_counts_none() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let taken = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    let left = held(tickets.admit(&asked(-10, 2), spec.pool(), &spec, now));
    spec.pool().free.set(2);
    let turn = now + Duration::from_secs(2);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), turn);
    assert!(
        ended(spec.pool()).is_empty(),
        "a turn that stands is no end"
    );

    let closed_at = turn + Duration::from_secs(5);
    assert_eq!(tickets.close(&spec, closed_at), Some(0), "no ticket waited");
    let closed = |band| (band, TicketEnd::Closed, Duration::from_secs(2));
    let mut counted = ended(spec.pool());
    counted.sort_by_key(|(band, ..)| *band);
    assert_eq!(
        counted,
        [closed(-100), closed(-10)],
        "by the wait to its turn"
    );

    let again = Asked {
        ticket: Some(taken),
        ..asked(-100, 1)
    };
    let answer = tickets.admit(&again, spec.pool(), &spec, closed_at);
    assert!(matches!(answer, Admitted::Passed { .. }), "{answer:?}");
    tickets.give_up(left, &spec, closed_at);
    tickets.sweep(&spec, turn + DISPATCH_TTL);
    assert_eq!(tickets.close(&spec, turn + DISPATCH_TTL), None);
    assert_eq!(
        ended(spec.pool()).len(),
        2,
        "each counted once, at the close"
    );
}

/// A ticket that a pushed spec holds no more has its turn where the spec
/// is applied. It counts there as a turn, under its admission's name,
/// with the time it waited: the later spec decides its request with no
/// step, so no ask hands the ticket back and no later end of it counts.
/// No room counts it: the name's own count does, where the name stands
/// in the later spec. A ticket the later spec keeps counts at its end, on
/// the later room.
#[test]
fn a_ticket_a_pushed_spec_holds_no_more_counts_as_a_turn_where_the_spec_is_applied() {
    let gone = "nightly";
    let before = Spec::of(0).with(gone, MODEL, Pool::with_room(0));
    let (tickets, now) = (Tickets::default(), Instant::now());
    let kept = held(tickets.admit(&asked(-20, 1), before.pool(), &before, now));
    let unheld = held(tickets.admit(&asked(-100, 2), before.pool(), &before, now));
    let left = Asked {
        admission: gone,
        ..asked(-100, 3)
    };
    let room = before
        .room(gone, MODEL, 1)
        .expect("the admission that leaves");
    let left = held(tickets.admit(&left, room, &before, now));

    let after = Spec::default().with(
        ADMISSION,
        MODEL,
        Pool {
            floor: -50,
            ..Pool::with_room(0)
        },
    );
    let applied = now + Duration::from_secs(2);
    tickets.pushing().applied(&after, applied);
    let waited = Duration::from_secs(2);
    let freed = |name: &str| (name.to_owned(), -100, TicketEnd::Turn, waited);
    assert_eq!(by_name(&after), [freed(ADMISSION), freed(gone)]);
    let rooms = [after.pool(), before.pool(), room];
    assert!(
        rooms.iter().all(|room| ended(room).is_empty()),
        "no room counts a ticket the spec holds no more"
    );

    // No ask takes the two turns up: the upkeep takes both tickets, and
    // counts neither.
    tickets.sweep(&after, applied + DISPATCH_TTL);
    assert!(tickets.waiter(unheld).is_none() && tickets.waiter(left).is_none());
    assert_eq!(by_name(&after).len(), 2);

    tickets.give_up(kept, &after, applied + Duration::from_secs(6));
    assert_eq!(
        ended(after.pool()),
        [(-20, TicketEnd::Client, Duration::from_secs(8))]
    );
    assert_eq!(by_name(&after).len(), 2);
}

/// A pushed spec is in force before the file hears of it
/// ([`Tickets::applied`]). A ticket that leaves in between, under that
/// spec, where it holds the ticket no more, has its end counted under its
/// admission's name, as the end it was: a give-up, a longest wait, and
/// the upkeep's take of a ticket nobody read. No room counts it, and the
/// push's own pass finds none of the three on file.
#[test]
fn a_ticket_that_leaves_ahead_of_the_push_counts_its_end_under_its_name() {
    let before = Spec::of(0);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let given_up = held(tickets.admit(&asked(-100, 1), before.pool(), &before, now));
    let waited = held(tickets.admit(&asked(-20, 2), before.pool(), &before, now));
    let unread = held(tickets.admit(&asked(-10, 3), before.pool(), &before, now));

    // The later spec holds no request of the admission, and the file has
    // not heard of it yet.
    let after = Spec::default().later();
    tickets.give_up(given_up, &after, now + Duration::from_secs(2));
    let late = now + TERMS.queue_timeout;
    assert!(tickets.waited(waited, &after, late).is_some());
    tickets.sweep(&after, late + DISPATCH_TTL);
    assert!(tickets.waiter(unread).is_none(), "the upkeep took it");
    let named = |band, end, secs| (ADMISSION.to_owned(), band, end, Duration::from_secs(secs));
    let counted = [
        named(-100, TicketEnd::Client, 2),
        named(-20, TicketEnd::Waited, 10),
        named(-10, TicketEnd::Waited, 10),
    ];
    assert_eq!(by_name(&after), counted);
    assert!(ended(before.pool()).is_empty(), "no room counts them");

    tickets.pushing().applied(&after, late + DISPATCH_TTL);
    assert_eq!(by_name(&after), counted, "the push finds none on file");
}

/// The close under a pushed spec the file has not heard of yet counts a
/// ticket that spec holds no more as closed, under its admission's name.
/// Neither the push's own pass nor the give-up behind it counts the
/// ticket again.
#[test]
fn the_close_ahead_of_the_push_counts_a_ticket_under_its_name() {
    let before = Spec::of(0);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let waiting = held(tickets.admit(&asked(-100, 1), before.pool(), &before, now));

    let after = Spec::default().later();
    let closed_at = now + Duration::from_secs(3);
    assert_eq!(tickets.close(&after, closed_at), Some(1));
    let closed = [(
        ADMISSION.to_owned(),
        -100,
        TicketEnd::Closed,
        Duration::from_secs(3),
    )];
    assert_eq!(by_name(&after), closed);
    assert!(ended(before.pool()).is_empty(), "no room counts it");

    tickets.pushing().applied(&after, closed_at);
    tickets.give_up(waiting, &after, closed_at);
    assert_eq!(by_name(&after), closed, "counted once, at the close");
}

/// A ticket whose turn stood where a spec is pushed. One whose band the
/// later spec holds no more counts as a turn there, with the wait to its
/// turn, and the give-up that follows counts none. One the later spec still
/// holds counts where its request takes the turn up, on the later room: the
/// load limits its turn booked went, so it passes with nothing booked.
#[test]
fn a_turn_that_stood_counts_at_the_push_where_the_later_spec_holds_it_no_more() {
    let before = Spec::of(0);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let freed = held(tickets.admit(&asked(-100, 1), before.pool(), &before, now));
    let kept = held(tickets.admit(&asked(-20, 2), before.pool(), &before, now));
    before.pool().free.set(2);
    wake(
        &tickets,
        ADMISSION,
        MODEL,
        before.pool(),
        now + Duration::from_secs(1),
    );

    let after = Spec::default().with(
        ADMISSION,
        MODEL,
        Pool {
            floor: -50,
            ..Pool::with_room(2)
        },
    );
    let applied = now + Duration::from_secs(3);
    tickets.pushing().applied(&after, applied);
    let turned = Duration::from_secs(1);
    let at_the_push = [(ADMISSION.to_owned(), -100, TicketEnd::Turn, turned)];
    assert_eq!(by_name(&after), at_the_push);
    tickets.give_up(freed, &after, applied);
    assert_eq!(by_name(&after), at_the_push, "counted once, at the push");

    let again = Asked {
        ticket: Some(kept),
        ..asked(-20, 2)
    };
    let answer = tickets.admit(&again, after.pool(), &after, applied + turned);
    assert_eq!(answer, Admitted::Passed { booked: None });
    assert_eq!(ended(after.pool()), [(-20, TicketEnd::Turn, turned)]);
    assert!(ended(before.pool()).is_empty());
}
