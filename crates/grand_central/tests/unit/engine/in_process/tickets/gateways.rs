//! The tickets a controller's file holds for its gateways: the turns it
//! lists for a gateway and tells a session that starts, what leaves with
//! a ticket or with a gateway let go, a call that is lent an earlier
//! document and the door's one ask more, a gateway's own request at its
//! turn, and a session's take of the leases named to be put out.

#[cfg(feature = "controller")]
use std::{sync::mpsc, thread};

use super::*;

/// A ticket's turn is listed for the gateway that holds it, in the order
/// the turns come, and the list's word ends the wait of that gateway's
/// session. The list is taken once. A host's own ticket is listed
/// nowhere: its host waits on the ticket.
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

/// A ticket whose turn comes where a later document is put in force is
/// listed for its gateway too: the later document holds its band no more.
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
    // The list is held ahead: a session that starts lists a turn anew.
    let turns = tickets.turned_of(north);
    tickets
        .pushing()
        .applied(&Spec::default().with(ADMISSION, MODEL, pool), now);
    assert_eq!(turns.take(), [id]);
}

/// A session that starts is told every turn that stands for its gateway,
/// in the order the turns came, and its wait ends at once. A session
/// before it may have taken a turn that its stream never carried. A turn
/// that was given up is listed no more, and one that came since is told
/// behind the turns that stood before it. A ticket that waits and
/// another gateway's turn are not listed.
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
    // The three turns took the room: the next request waits.
    let waits = held(tickets.admit(&of(north, 4), spec.pool(), &spec, now));
    let patience = Duration::from_secs(5);
    // The session that stands is woken and takes the list. Its stream
    // ends with the frame.
    let stood = tickets.turned_of(north);
    let said = tokio::time::timeout(patience, stood.told()).await;
    said.expect("the list's word was said");
    assert_eq!(stood.take(), [first, second]);

    let turns = tickets.turned_of(north);
    let said = tokio::time::timeout(patience, turns.told()).await;
    said.expect("the word is said for the session that starts");
    assert_eq!(turns.take(), [first, second], "every turn that stands");

    // The room the first gives up is the waiting ticket's. Its turn is
    // listed as it comes, and the turn that stood before it is told ahead.
    tickets.give_up(first, &spec, now);
    let turns = tickets.turned_of(north).take();
    assert_eq!(turns, [second, waits], "in the order the turns came");
}

/// A gateway's list holds no ticket that left the file, whatever a
/// session takes of it. Here no session takes a turn. Each ticket whose
/// turn came leaves the list where it leaves the file: by its host's
/// give-up, by the ask that takes its turn, and at the upkeep's pass
/// behind a turn that no ask followed. The list then holds the one turn
/// that stands.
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
    // The list is the gateway's from here, and no session takes it.
    let turns = tickets.turned_of(north);
    spec.pool().free.set(2);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);

    // Given up: the room it frees is the third ticket's, a moment later.
    tickets.give_up(ids[0], &spec, later);
    assert_eq!(stands(&tickets, ids[2]), Some(Wait::Now));
    // Asked again at its turn: the request passes, and its ticket leaves.
    let asks = Asked {
        ticket: Some(ids[1]),
        ..theirs(2)
    };
    let passed = tickets.admit(&asks, spec.pool(), &spec, later);
    assert!(matches!(passed, Admitted::Passed { .. }), "{passed:?}");
    // A fourth request waits. The upkeep ends the third ticket's turn,
    // which no ask followed, and the fourth takes the room.
    let fourth = waits(4, later);
    tickets.sweep(&spec, later + DISPATCH_TTL);
    let left = ids.map(|id| tickets.waiter(id).is_none());
    assert_eq!(left, [true, true, true], "all three left the file");
    assert_eq!(turns.take(), [fourth], "and the list with it");
}

/// A gateway that its controller lets go takes its tickets with it. One
/// that waits leaves its order, one whose turn stood booked ends its
/// booking, and the list of its turns goes. The room that opens is the
/// next ticket's, another gateway's.
///
/// The list goes behind the tickets. A ticket that leaves can give the
/// gateway's next ticket its turn, which is listed until that one leaves
/// too. The case runs with the turn on the gateway's first ticket and
/// then on its second: whichever the file yields first, one run has the
/// turned ticket leave ahead of the waiting one.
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

/// A session that says its gateway holds nothing lets the gateway's
/// tickets go as a gateway that is let go does, and the gateway stays
/// ([`Tickets::let_go_unless`]). A session that a newer one replaced takes
/// none off: each ticket stands in its place, with its turn's booking and
/// the list of the gateway's turns, and no end is counted. The call is
/// taken all the same: its caller asks no second time.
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

/// The gateway of a session that says it holds nothing stays, and so does
/// the list of its turns ([`Tickets::let_go_unless`]). Each ticket that
/// leaves takes its own place off the list. A session that took the list
/// ahead of that word hears the turn of the gateway's next ticket through
/// it: no second list stands beside it for that turn.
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
    // A session of the gateway holds the list across the word.
    let turns = tickets.turned_of(north);

    assert!(tickets.let_go_unless(north, &spec, now, || false), "taken");
    assert!(turns.take().is_empty(), "what left is listed no more");

    spec.pool().free.set(0);
    let next = held(tickets.admit(&theirs(2), spec.pool(), &spec, now));
    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(turns.take(), [next], "the list it holds hears that turn");
}

/// A gateway's give-up and a gateway let go keep the rule of a host's own
/// give-up ([`Tickets::give_up`]). A call that is lent an earlier document
/// than the file last heard put in force takes no ticket off. A turn's
/// booking stands on the load limits in force, which that call could not end.
/// The same calls under the document in force take the tickets, and end
/// the booking there. Each call answers whether it was taken: the engine's
/// door asks once more where it was not.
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

    // Calls that read the earlier document ahead of the apply.
    assert!(
        !tickets.give_up_of(north, turned, &before, now),
        "not taken"
    );
    assert!(!tickets.let_go(north, &before, now), "not taken");
    let stay = [turned, waiting].map(|id| tickets.waiter(id).is_some());
    assert_eq!(stay, [true, true], "both are left to the upkeep");
    assert_eq!(after.pool().booked.get(), 1, "the booking stands");
    assert_eq!(tickets.turned_of(north).take(), [turned], "and the list");

    assert!(tickets.give_up_of(north, turned, &after, now), "taken");
    assert!(tickets.waiter(turned).is_none(), "given up in force");
    let given_up = (-100, TicketEnd::Client, Duration::ZERO);
    assert_eq!(ended(after.pool()), [given_up], "counted as its host's");
    assert_eq!(tickets.turned_of(north).take(), [waiting], "the next turn");
    assert!(tickets.let_go(north, &after, now), "taken");
    assert!(tickets.waiter(waiting).is_none(), "let go in force");
    assert_eq!(ended(after.pool()), [given_up; 2], "and the one let go");
    assert_eq!(after.pool().booked.get(), 0, "no part stays booked");
}

/// A door of the engine asks the file once more where its first ask was
/// not taken, and no more than that. An ask that was taken is not asked
/// again.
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

/// A gateway's request at its turn is not held again either, whichever
/// admission the document in force names for it: a controller reads the
/// rule of a host's own ticket. The turn's booking ends on the ticket's
/// own room, and the next ticket of that order takes the room. A ticket
/// that still waits is answered again under its own admission alone.
/// Stated under another one it leaves the file, and its request is a new
/// arrival there.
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
    // At its turn: the request passes, and its room is the next ticket's.
    assert_eq!(
        tickets.admit(&moved(1, first), other, &spec, now),
        Admitted::Passed { booked: None }
    );
    assert_eq!(stands(&tickets, second), Some(Wait::Now));
    assert_eq!((spec.pool().booked.get(), other.booked.get()), (1, 0));
    // Before its turn: the ticket leaves, and the request waits anew.
    let anew = held(tickets.admit(&moved(3, third), other, &spec, now));
    assert_ne!(anew, third, "a ticket of the other admission");
    assert!(tickets.waiter(third).is_none(), "the ticket left the file");
}

/// A session asks for the leases named to be put out at each wake of its
/// list, and most wakes are a turn's. Where no lease stands named the take
/// reads one word and takes no lock: it answers while another thread holds
/// the lock of the named leases. A lease named is taken by the next take,
/// once, and the word is clear again behind that take.
#[cfg(feature = "controller")]
#[test]
fn a_take_with_no_lease_named_takes_no_lock() {
    // What a take answers while this thread holds the lock of the named
    // leases: a take that asked for the lock would wait for the drop.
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
