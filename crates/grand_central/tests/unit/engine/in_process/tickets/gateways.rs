//! Gateway sessions drain turns in grant order. Local hosts wait on tickets directly,
//! so their turns never enter a gateway list.

#[cfg(feature = "controller")]
use std::{sync::mpsc, thread};

use super::*;

#[tokio::test]
async fn a_turn_is_listed_for_the_gateway_that_holds_its_ticket() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let north = GatewayId(7);
    let theirs = |seed| Asked {
        gateway: north,
        ..asked(-100, seed)
    };
    let first = held(tickets.admit(&theirs(1), spec.pool(), &spec, now));
    let own = held(tickets.admit(&asked(-100, 2), spec.pool(), &spec, now));
    let second = held(tickets.admit(&theirs(3), spec.pool(), &spec, now));
    let turns = tickets.turned_of(north);
    assert!(turns.take().is_empty(), "no turn came yet");

    spec.pool().free.set(3);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    let said = tokio::time::timeout(Duration::from_secs(5), turns.told()).await;
    said.expect("the list's word was said");
    assert_eq!(turns.take(), [first, second], "in the turns' order");
    assert!(turns.take().is_empty(), "taken once");
    assert_eq!(stands(&tickets, own), Some(Wait::Now));
    let locals = tickets.turned_of(GatewayId::LOCAL);
    assert!(locals.take().is_empty(), "a host's own ticket");
}

/// Get the list before the new spec stops holding this band. A new session would replay the turn.
#[test]
fn a_turn_at_a_later_document_is_listed_for_its_gateway() {
    let (tickets, before, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let north = GatewayId(7);
    let theirs = Asked {
        gateway: north,
        ..asked(-100, 1)
    };
    let id = held(tickets.admit(&theirs, before.pool(), &before, now));
    let pool = Pool {
        floor: -50,
        ..Pool::with_room(0)
    };
    let turns = tickets.turned_of(north);
    tickets
        .pushing()
        .applied(&Spec::default().with(ADMISSION, MODEL, pool), now);
    assert_eq!(turns.take(), [id]);
}

/// A session may drain turns its stream never sends. Replay the gateway's outstanding turns
/// immediately when a session starts.
#[tokio::test]
async fn a_session_that_starts_is_told_every_turn_that_stands() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let (north, south) = (GatewayId(7), GatewayId(8));
    let of = |gateway, seed| Asked {
        gateway,
        ..asked(-100, seed)
    };
    let first = held(tickets.admit(&of(north, 1), spec.pool(), &spec, now));
    let second = held(tickets.admit(&of(north, 2), spec.pool(), &spec, now));
    let _theirs = held(tickets.admit(&of(south, 3), spec.pool(), &spec, now));
    spec.pool().free.set(3);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    let waits = held(tickets.admit(&of(north, 4), spec.pool(), &spec, now));
    let patience = Duration::from_secs(5);
    let stood = tickets.turned_of(north);
    let said = tokio::time::timeout(patience, stood.told()).await;
    said.expect("the list's word was said");
    assert_eq!(stood.take(), [first, second]);

    let turns = tickets.turned_of(north);
    let said = tokio::time::timeout(patience, turns.told()).await;
    said.expect("the word is said for the session that starts");
    assert_eq!(turns.take(), [first, second], "every turn that stands");

    tickets.give_up(first, &spec, now);
    let turns = tickets.turned_of(north).take();
    assert_eq!(turns, [second, waits], "in the order the turns came");
}

/// Leave the list undrained so stale entries survive until the final check if cleanup fails.
#[test]
fn a_ticket_that_leaves_the_file_leaves_its_gateways_list() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let later = now + Duration::from_millis(1);
    let north = GatewayId(7);
    let theirs = |seed| Asked {
        gateway: north,
        ..asked(-100, seed)
    };
    let waits = |seed, at| held(tickets.admit(&theirs(seed), spec.pool(), &spec, at));
    let ids = [1, 2, 3].map(|seed| waits(seed, now));
    let turns = tickets.turned_of(north);
    spec.pool().free.set(2);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);

    tickets.give_up(ids[0], &spec, later);
    assert_eq!(stands(&tickets, ids[2]), Some(Wait::Now));
    let asks = Asked {
        ticket: Some(ids[1]),
        ..theirs(2)
    };
    let passed = tickets.admit(&asks, spec.pool(), &spec, later);
    assert!(matches!(passed, Admitted::Passed { .. }), "{passed:?}");
    // The third turn expires without a follow-up request, freeing room for the fourth.
    let fourth = waits(4, later);
    tickets.sweep(&spec, later + DISPATCH_TTL);
    let left = ids.map(|id| tickets.waiter(id).is_none());
    assert_eq!(left, [true, true, true], "all three left the file");
    assert_eq!(turns.take(), [fourth], "and the list with it");
}

/// Remove the list last. Releasing a booking can grant another ticket of the same gateway.
/// Vary which ticket wins so one case can remove the booked ticket before the waiting one.
#[test]
fn a_gateway_that_is_let_go_takes_its_tickets_with_it() {
    for second in [-100, -10] {
        let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
        let (north, south) = (GatewayId(7), GatewayId(8));
        let of = |gateway, band, seed| Asked {
            gateway,
            ..asked(band, seed)
        };
        let first = held(tickets.admit(&of(north, -100, 1), spec.pool(), &spec, now));
        let later = held(tickets.admit(&of(north, second, 2), spec.pool(), &spec, now));
        let theirs = held(tickets.admit(&of(south, -100, 3), spec.pool(), &spec, now));
        spec.pool().free.set(1);
        wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
        assert_eq!(spec.pool().booked.get(), 1, "the first turn stands booked");
        assert_eq!(stands(&tickets, theirs), None);
        let souths = tickets.turned_of(south);

        tickets.let_go(north, &spec, now);
        let listed = tickets.file.lock().turned.contains_key(&north);
        assert!(!listed, "its list went, with the turn its own leave gave");
        let left = [first, later].map(|id| tickets.waiter(id).is_none());
        assert_eq!(left, [true, true], "both left the file");
        let ends = ended(spec.pool());
        let given_up = [TicketEnd::Client; 2].map(|end| (end, Duration::ZERO));
        let ends: Vec<_> = ends
            .into_iter()
            .map(|(_, end, waited)| (end, waited))
            .collect();
        assert_eq!(ends, given_up, "each as its host's give-up");
        assert!(tickets.turned_of(north).take().is_empty(), "its list went");
        assert_eq!(stands(&tickets, theirs), Some(Wait::Now));
        assert_eq!(spec.pool().booked.get(), 1, "the next turn, booked");
        assert_eq!(souths.take(), [theirs], "listed as its turn came");
    }
}

/// Under the current spec a replaced session's call returns true, so the caller does not retry.
#[test]
fn a_replaced_sessions_word_takes_no_ticket_off() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let north = GatewayId(7);
    let theirs = |seed| Asked {
        gateway: north,
        ..asked(-100, seed)
    };
    let turned = held(tickets.admit(&theirs(1), spec.pool(), &spec, now));
    let waiting = held(tickets.admit(&theirs(2), spec.pool(), &spec, now));
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(spec.pool().booked.get(), 1, "the turn stands booked");

    assert!(tickets.let_go_unless(north, &spec, now, || true), "taken");
    let stay = [turned, waiting].map(|id| tickets.waiter(id).is_some());
    assert_eq!(stay, [true, true], "both stand");
    assert_eq!(spec.pool().booked.get(), 1, "and the turn's booking");
    assert!(ended(spec.pool()).is_empty(), "no end is counted");
    assert_eq!(tickets.turned_of(north).take(), [turned], "and the list");

    assert!(tickets.let_go_unless(north, &spec, now, || false), "taken");
    let left = [turned, waiting].map(|id| tickets.waiter(id).is_none());
    assert_eq!(left, [true, true], "both left the file");
    let given_up = (-100, TicketEnd::Client, Duration::ZERO);
    assert_eq!(ended(spec.pool()), [given_up; 2], "each as a give-up");
    assert_eq!(spec.pool().booked.get(), 0, "no part stays booked");
}

/// When a current session reports no holdings, the gateway stays. Its existing list must still
/// receive later turns after the tickets are removed.
#[test]
fn a_gateway_that_stays_keeps_its_list_of_turns() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let north = GatewayId(7);
    let theirs = |seed| Asked {
        gateway: north,
        ..asked(-100, seed)
    };
    let gone = held(tickets.admit(&theirs(1), spec.pool(), &spec, now));
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(stands(&tickets, gone), Some(Wait::Now), "its turn came");
    let turns = tickets.turned_of(north);

    assert!(tickets.let_go_unless(north, &spec, now, || false), "taken");
    assert!(turns.take().is_empty(), "what left is listed no more");

    spec.pool().free.set(0);
    let next = held(tickets.admit(&theirs(2), spec.pool(), &spec, now));
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(turns.take(), [next], "the list it holds hears that turn");
}

/// Like local give-up, both calls reject specs older than the file's last apply. Those specs
/// cannot release current bookings. On rejection the caller retries once with the active spec.
#[cfg(feature = "controller")]
#[test]
fn a_gateways_tickets_stay_where_a_call_is_lent_an_earlier_document() {
    let (before, after) = (Spec::of(0), Spec::of(0).later());
    let (tickets, now) = (Tickets::default(), Instant::now());
    tickets.pushing().applied(&after, now);
    let north = GatewayId(7);
    let theirs = |seed| Asked {
        gateway: north,
        ..asked(-100, seed)
    };
    let turned = held(tickets.admit(&theirs(1), after.pool(), &after, now));
    let waiting = held(tickets.admit(&theirs(2), after.pool(), &after, now));
    after.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, after.pool(), now);
    assert_eq!(after.pool().booked.get(), 1, "the turn, booked in force");

    assert!(
        !tickets.give_up_of(north, turned, TicketEnd::Client, &before, now),
        "not taken"
    );
    assert!(!tickets.let_go(north, &before, now), "not taken");
    let stay = [turned, waiting].map(|id| tickets.waiter(id).is_some());
    assert_eq!(stay, [true, true], "both are left to the upkeep");
    assert_eq!(after.pool().booked.get(), 1, "the booking stands");
    assert_eq!(tickets.turned_of(north).take(), [turned], "and the list");

    let taken = tickets.give_up_of(north, turned, TicketEnd::Client, &after, now);
    assert!(taken, "taken");
    assert!(tickets.waiter(turned).is_none(), "given up in force");
    let given_up = (-100, TicketEnd::Client, Duration::ZERO);
    assert_eq!(ended(after.pool()), [given_up], "counted as its host's");
    assert_eq!(tickets.turned_of(north).take(), [waiting], "the next turn");
    assert!(tickets.let_go(north, &after, now), "taken");
    assert!(tickets.waiter(waiting).is_none(), "let go in force");
    assert_eq!(ended(after.pool()), [given_up; 2], "and the one let go");
    assert_eq!(after.pool().booked.get(), 0, "no part stays booked");
}

/// A gateway's word that a wait ran out counts the wait the ticket stood here. The word can
/// come ahead of the deadline on file: a ticket that took the place of one its gateway held
/// before waits there to the earlier deadline. A ticket whose turn came counts to that turn,
/// as `waited` all the same since its client was refused so, and its turn goes to the next.
#[cfg(feature = "controller")]
#[test]
fn an_expired_ticket_counts_the_wait_it_stood_to_its_deadline_at_most_or_to_its_turn() {
    let (tickets, spec, now) = (Tickets::default(), Spec::of(0), Instant::now());
    let north = GatewayId(7);
    let theirs = |seed| Asked {
        gateway: north,
        ..asked(-100, seed)
    };
    let waits = |seed, at| held(tickets.admit(&theirs(seed), spec.pool(), &spec, at));
    let [turned, early, next] = [1, 2, 3].map(|seed| waits(seed, now));
    let turn = now + Duration::from_millis(50);
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), turn);
    assert_eq!(stands(&tickets, turned), Some(Wait::Now), "its turn came");
    let late = waits(4, turn);
    let expired = |id, at| tickets.give_up_of(north, id, TicketEnd::Waited, &spec, at);

    let stood = Duration::from_millis(200);
    assert!(expired(early, now + stood), "ahead of its deadline");
    assert!(expired(turned, now + stood), "behind its turn");
    let held_turn = (stands(&tickets, next), spec.pool().booked.get());
    assert_eq!(
        held_turn,
        (Some(Wait::Now), 1),
        "the next holds the booking"
    );
    let past = turn + TERMS.queue_timeout + Duration::from_secs(1);
    assert!(expired(late, past), "behind its deadline");
    let waited =
        [stood, turn - now, TERMS.queue_timeout].map(|wait| (-100, TicketEnd::Waited, wait));
    assert_eq!(
        ended(spec.pool()),
        waited,
        "to the word, the turn, the deadline"
    );
}

#[cfg(feature = "controller")]
#[test]
fn a_door_asks_once_more_where_its_ask_was_not_taken() {
    let asks = Cell::new(0);
    let answer = |taken: bool| {
        asks.set(asks.get() + 1);
        taken
    };
    once_more(|| answer(false));
    assert_eq!(asks.replace(0), 2, "asked again, and no more");
    once_more(|| answer(true));
    assert_eq!(asks.get(), 1, "taken at once");
}

/// As for local tickets, taking a turn under another admission frees the original booking.
/// Switching admissions before the turn discards the ticket and starts a new arrival.
#[test]
fn a_gateways_ticket_under_another_admission_passes_at_its_turn_and_is_new_before_it() {
    let next = "daily";
    let spec = Spec::of(0).with(next, MODEL, Pool::with_room(0));
    let (tickets, now) = (Tickets::default(), Instant::now());
    let north = GatewayId(7);
    let theirs = |seed| Asked {
        gateway: north,
        ..asked(-100, seed)
    };
    let first = held(tickets.admit(&theirs(1), spec.pool(), &spec, now));
    let second = held(tickets.admit(&theirs(2), spec.pool(), &spec, now));
    let third = held(tickets.admit(&theirs(3), spec.pool(), &spec, now));
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(spec.pool().booked.get(), 1, "the first turn, booked");

    let other = spec.room(next, MODEL, 1).expect("the other admission");
    let moved = |seed, ticket| Asked {
        admission: next,
        ticket: Some(ticket),
        ..theirs(seed)
    };
    assert_eq!(
        tickets.admit(&moved(1, first), other, &spec, now),
        Admitted::Passed { booked: None }
    );
    assert_eq!(stands(&tickets, second), Some(Wait::Now));
    assert_eq!((spec.pool().booked.get(), other.booked.get()), (1, 0));
    let anew = held(tickets.admit(&moved(3, third), other, &spec, now));
    assert_ne!(anew, third, "a ticket of the other admission");
    assert!(tickets.waiter(third).is_none(), "the ticket left the file");
}

/// Sessions check for evictions on every wake, usually for a turn. With no leases named, one
/// flag read suffices. Once named, leases drain on the next take, which clears the flag.
#[cfg(feature = "controller")]
#[test]
fn a_take_with_no_lease_named_takes_no_lock() {
    // A taker that needs the lock cannot reply before the timeout.
    let taken_under_the_lock = |turned: &Arc<Turned>| {
        let held = turned.named.lock();
        let (said, heard) = mpsc::channel();
        let taker = {
            let turned = Arc::clone(turned);
            thread::spawn(move || said.send(turned.take_named()).is_ok())
        };
        let taken = heard.recv_timeout(Duration::from_secs(10));
        drop(held);
        assert!(taker.join().expect("the take ends"), "its answer was read");
        taken
    };
    let turned = Arc::new(Turned::default());
    let none = Ok(Vec::new());
    assert_eq!(taken_under_the_lock(&turned), none, "no lease is named");

    turned.tell_named(41);
    assert_eq!(turned.take_named(), [41], "a lease named is taken");
    assert_eq!(taken_under_the_lock(&turned), none, "the word is clear");
}
