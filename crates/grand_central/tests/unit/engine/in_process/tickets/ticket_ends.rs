//! Count each end once under the stated band in the current room. A missing room or a band
//! dropped at the push sends the end to `Rooms::unheld`. The fixture logs even removed names,
//! though only active admissions accrue counts. For a granted turn, the wait runs from issue
//! to grant, even if the ticket ends later.

use super::*;

/// A turn granted by `wake` frees a slot under the waiting cap without counting an end.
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

/// Neither a late host call nor a late sweep extends the issued wait.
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

/// Returning a ticket under another model counts as a give-up on the ticket's own room.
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

/// Closed tickets stay on file for their hosts to read.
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

/// Close counts a standing turn as closed but leaves it usable.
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

/// Count the two unheld tickets at the push because their requests can skip admission entirely.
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

/// Here a give-up or timeout under the new spec counts as such even before `Tickets::applied`.
#[test]
fn a_ticket_that_leaves_ahead_of_the_push_counts_its_end_under_its_name() {
    let before = Spec::of(0);
    let (tickets, now) = (Tickets::default(), Instant::now());
    let given_up = held(tickets.admit(&asked(-100, 1), before.pool(), &before, now));
    let waited = held(tickets.admit(&asked(-20, 2), before.pool(), &before, now));
    let unread = held(tickets.admit(&asked(-10, 3), before.pool(), &before, now));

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

/// The kept turn passes without a booking because its original load limits are gone.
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
