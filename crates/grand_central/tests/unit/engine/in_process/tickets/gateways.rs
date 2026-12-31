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
    let fourth = waits(4, later);
    tickets.sweep(&spec, later + DISPATCH_TTL);
    let left = ids.map(|id| tickets.waiter(id).is_none());
    assert_eq!(left, [true, true, true], "all three left the file");
    assert_eq!(turns.take(), [fourth], "and the list with it");
}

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

/// An expiry ahead of the deadline counts to `now`; a turned ticket counts `waited` to its turn.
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

#[cfg(feature = "controller")]
#[test]
fn a_take_with_no_lease_named_takes_no_lock() {
    // A taker that needs the lock cannot reply before the timeout.
    let taken_under_the_lock = |turned: &Arc<Turned>| {
        let held = turned.named.lock();
        let (said, heard) = mpsc::channel();
        let taker = {
            let turned = Arc::clone(turned);
            thread::spawn(move || said.send(turned.named_now()).is_ok())
        };
        let taken = heard.recv_timeout(Duration::from_secs(10));
        drop(held);
        assert!(taker.join().expect("the take ends"), "its answer was read");
        taken
    };
    let turned = Arc::new(Turned::default());
    let none = Ok(0);
    assert_eq!(taken_under_the_lock(&turned), none, "no lease is named");

    turned.tell_named(41);
    assert_eq!(turned.named_now(), 1);
    let named = turned.next_named_unless(|| false);
    assert_eq!(named, Some(41), "a lease named is taken");
    assert_eq!(taken_under_the_lock(&turned), none, "the word is clear");
}

#[cfg(feature = "controller")]
#[test]
fn a_seat_is_asked_under_the_lock_that_a_lease_is_named_under() {
    let turned = Turned::default();
    turned.tell_named(41);
    turned.tell_named(42);
    let replaced = || {
        assert!(turned.named.try_lock().is_none(), "the list is not locked");
        true
    };
    assert_eq!(turned.next_named_unless(replaced), None);
    assert_eq!(turned.next_named_unless(|| false), Some(41));
    assert_eq!(turned.take_named(), [42]);
}

#[test]
fn a_turned_waker_runs_after_the_file_lock_is_released() {
    use std::{
        pin::pin,
        task::{Context, Wake, Waker},
    };

    struct CheckUnlocked {
        tickets: Arc<Tickets>,
        woke: AtomicBool,
        unlocked: AtomicBool,
    }

    impl Wake for CheckUnlocked {
        fn wake(self: Arc<Self>) {
            self.wake_by_ref();
        }

        fn wake_by_ref(self: &Arc<Self>) {
            self.woke.store(true, Ordering::SeqCst);
            self.unlocked
                .store(self.tickets.file.0.try_lock().is_some(), Ordering::SeqCst);
        }
    }

    let tickets = Arc::new(Tickets::default());
    let (spec, now) = (Spec::of(0), Instant::now());
    let north = GatewayId(7);
    let _id = held(tickets.admit(
        &Asked {
            gateway: north,
            ..asked(-100, 1)
        },
        spec.pool(),
        &spec,
        now,
    ));
    let turns = tickets.turned_of(north);
    let check = Arc::new(CheckUnlocked {
        tickets: Arc::clone(&tickets),
        woke: AtomicBool::new(false),
        unlocked: AtomicBool::new(false),
    });
    let waker = Waker::from(Arc::clone(&check));
    let mut cx = Context::from_waker(&waker);
    let mut told = pin!(turns.told());
    assert!(told.as_mut().poll(&mut cx).is_pending());

    spec.pool().free.set(1);
    wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    assert!(check.woke.load(Ordering::SeqCst));
    assert!(check.unlocked.load(Ordering::SeqCst));

    check.woke.store(false, Ordering::SeqCst);
    check.unlocked.store(false, Ordering::SeqCst);
    let mut told_again = pin!(turns.told());
    assert!(told_again.as_mut().poll(&mut cx).is_pending());
    let _ = tickets.turned_of(north);
    assert!(check.woke.load(Ordering::SeqCst));
    assert!(check.unlocked.load(Ordering::SeqCst));
}

#[tokio::test]
async fn a_batch_of_panicking_wakers_notifies_every_waiter_and_resumes_the_first_panic() {
    use std::{
        panic::{catch_unwind, panic_any, AssertUnwindSafe},
        pin::pin,
        task::{Context, Wake, Waker},
    };

    struct PanicWaker {
        msg: &'static str,
        ran: AtomicBool,
    }

    impl Wake for PanicWaker {
        fn wake(self: Arc<Self>) {
            self.wake_by_ref();
        }

        fn wake_by_ref(self: &Arc<Self>) {
            self.ran.store(true, Ordering::SeqCst);
            panic_any(self.msg);
        }
    }

    struct FlagWaker(AtomicBool);

    impl Wake for FlagWaker {
        fn wake(self: Arc<Self>) {
            self.wake_by_ref();
        }

        fn wake_by_ref(self: &Arc<Self>) {
            self.0.store(true, Ordering::SeqCst);
        }
    }

    let tickets = Tickets::default();
    let (spec, now) = (Spec::of(0), Instant::now());
    let t1 = held(tickets.admit(&asked(-100, 1), spec.pool(), &spec, now));
    let t2 = held(tickets.admit(&asked(-100, 2), spec.pool(), &spec, now));
    let t3 = held(tickets.admit(&asked(-100, 3), spec.pool(), &spec, now));

    let p1 = Arc::new(PanicWaker {
        msg: "first waker panic",
        ran: AtomicBool::new(false),
    });
    let p2 = Arc::new(PanicWaker {
        msg: "second waker panic",
        ran: AtomicBool::new(false),
    });
    let f3 = Arc::new(FlagWaker(AtomicBool::new(false)));

    let w1 = tickets.waiter(t1).expect("t1 waiter");
    let w2 = tickets.waiter(t2).expect("t2 waiter");
    let w3 = tickets.waiter(t3).expect("t3 waiter");
    let waker1 = Waker::from(Arc::clone(&p1));
    let waker2 = Waker::from(Arc::clone(&p2));
    let waker3 = Waker::from(Arc::clone(&f3));
    let mut cx1 = Context::from_waker(&waker1);
    let mut cx2 = Context::from_waker(&waker2);
    let mut cx3 = Context::from_waker(&waker3);
    let mut e1 = pin!(w1.ended());
    let mut e2 = pin!(w2.ended());
    let mut e3 = pin!(w3.ended());
    assert!(e1.as_mut().poll(&mut cx1).is_pending());
    assert!(e2.as_mut().poll(&mut cx2).is_pending());
    assert!(e3.as_mut().poll(&mut cx3).is_pending());

    spec.pool().free.set(3);
    let err = catch_unwind(AssertUnwindSafe(|| {
        wake(&tickets, ADMISSION, MODEL, spec.pool(), now);
    }))
    .expect_err("first waker panic must resume after draining the batch");
    assert_eq!(err.downcast_ref::<&str>(), Some(&"first waker panic"));
    assert!(p1.ran.load(Ordering::SeqCst), "first waker ran");
    assert!(
        p2.ran.load(Ordering::SeqCst),
        "second waker ran without aborting"
    );
    assert!(f3.0.load(Ordering::SeqCst), "third waiter still notified");
    assert!(tickets.file.0.try_lock().is_some(), "file lock released");

    // A panicking waker dropped while already unwinding must not abort.
    let tickets2 = Tickets::default();
    let spec2 = Spec::of(0);
    let u1 = held(tickets2.admit(&asked(-100, 1), spec2.pool(), &spec2, now));
    let u2 = held(tickets2.admit(&asked(-100, 2), spec2.pool(), &spec2, now));
    let up1 = Arc::new(PanicWaker {
        msg: "inner unwind waker panic",
        ran: AtomicBool::new(false),
    });
    let uf2 = Arc::new(FlagWaker(AtomicBool::new(false)));
    let uw1 = tickets2.waiter(u1).expect("u1 waiter");
    let uw2 = tickets2.waiter(u2).expect("u2 waiter");
    let uwaker1 = Waker::from(Arc::clone(&up1));
    let uwaker2 = Waker::from(Arc::clone(&uf2));
    let mut ucx1 = Context::from_waker(&uwaker1);
    let mut ucx2 = Context::from_waker(&uwaker2);
    let mut ue1 = pin!(uw1.ended());
    let mut ue2 = pin!(uw2.ended());
    assert!(ue1.as_mut().poll(&mut ucx1).is_pending());
    assert!(ue2.as_mut().poll(&mut ucx2).is_pending());

    spec2.pool().free.set(2);
    let outer = catch_unwind(AssertUnwindSafe(|| {
        let mut file = tickets2.file.lock();
        let lent = file.under;
        let ages = spec2.pool().entries().ages();
        file.wake(ADMISSION, MODEL, spec2.pool(), ages, lent, now);
        panic!("outer panic while wakes are queued");
    }))
    .expect_err("outer panic must unwind cleanly");
    assert_eq!(
        outer.downcast_ref::<&str>(),
        Some(&"outer panic while wakes are queued")
    );
    assert!(up1.ran.load(Ordering::SeqCst));
    assert!(uf2.0.load(Ordering::SeqCst));
    assert!(tickets2.file.0.try_lock().is_some());

    // Single queued wake (`WakesInner::One`) panicking during unwind also must not abort.
    let tickets3 = Tickets::default();
    let spec3 = Spec::of(0);
    let s1 = held(tickets3.admit(&asked(-100, 1), spec3.pool(), &spec3, now));
    let sp1 = Arc::new(PanicWaker {
        msg: "single unwind waker panic",
        ran: AtomicBool::new(false),
    });
    let sw1 = tickets3.waiter(s1).expect("s1 waiter");
    let swaker1 = Waker::from(Arc::clone(&sp1));
    let mut scx1 = Context::from_waker(&swaker1);
    let mut se1 = pin!(sw1.ended());
    assert!(se1.as_mut().poll(&mut scx1).is_pending());
    spec3.pool().free.set(1);
    let outer_one = catch_unwind(AssertUnwindSafe(|| {
        let mut file = tickets3.file.lock();
        let lent = file.under;
        let ages = spec3.pool().entries().ages();
        file.wake(ADMISSION, MODEL, spec3.pool(), ages, lent, now);
        panic!("outer panic while single wake is queued");
    }))
    .expect_err("outer panic must unwind cleanly");
    assert_eq!(
        outer_one.downcast_ref::<&str>(),
        Some(&"outer panic while single wake is queued")
    );
    assert!(sp1.ran.load(Ordering::SeqCst));
    assert!(tickets3.file.0.try_lock().is_some());
}

#[cfg(feature = "controller")]
#[test]
fn a_stale_session_attach_never_overwrites_a_newer_sessions_wake() {
    use std::{
        pin::pin,
        sync::atomic::AtomicUsize,
        task::{Context, Wake, Waker},
    };

    struct Count(AtomicUsize);
    impl Wake for Count {
        fn wake(self: Arc<Self>) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
        fn wake_by_ref(self: &Arc<Self>) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    let tickets = Tickets::default();
    let north = GatewayId(7);
    let (_, old_wake) = tickets.turned_for_session(north, 1);
    let old_wake = old_wake.expect("first session attaches");
    let (turns, wake2) = tickets.turned_for_session(north, 2);
    let wake2 = wake2.expect("newer session attaches");
    assert!(
        tickets.turned_for_session(north, 1).1.is_none(),
        "older rejected"
    );
    assert!(
        tickets.turned_for_session(north, 2).1.is_none(),
        "equal rejected"
    );

    let count = Arc::new(Count(AtomicUsize::new(0)));
    let waker = Waker::from(Arc::clone(&count));
    let mut cx = Context::from_waker(&waker);
    let mut waiting = pin!(wake2.notified());
    assert!(waiting.as_mut().poll(&mut cx).is_pending());

    turns.again_for(&old_wake);
    assert_eq!(count.0.load(Ordering::SeqCst), 0, "retired wake is ignored");
    turns.again_for(&wake2);
    assert_eq!(count.0.load(Ordering::SeqCst), 1, "current wake fires once");
    assert!(waiting.as_mut().poll(&mut cx).is_ready());
    let mut again = pin!(wake2.notified());
    assert!(
        again.as_mut().poll(&mut cx).is_pending(),
        "no second permit"
    );
}

#[cfg(feature = "controller")]
#[test]
fn a_replacement_attach_with_standing_work_wakes_the_new_session_once() {
    use std::{
        pin::pin,
        sync::atomic::AtomicUsize,
        task::{Context, Wake, Waker},
    };

    struct Count(AtomicUsize);
    impl Wake for Count {
        fn wake(self: Arc<Self>) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
        fn wake_by_ref(self: &Arc<Self>) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    let tickets = Arc::new(Tickets::default());
    let north = GatewayId(7);
    let (turns, old_wake) = tickets.turned_for_session(north, 1);
    let old_wake = old_wake.expect("first attach");

    // Stand a named lease while session 1 is parked, then attach session 2: wake2 gets one permit.
    assert!(turns.tell_named(41));
    let (_, wake2) = tickets.turned_for_session(north, 2);
    let wake2 = wake2.expect("second attach");

    let probe_count = Arc::new(Count(AtomicUsize::new(0)));
    {
        let probe_waker = Waker::from(Arc::clone(&probe_count));
        let mut probe_cx = Context::from_waker(&probe_waker);
        let mut first = pin!(wake2.notified());
        assert!(
            first.as_mut().poll(&mut probe_cx).is_ready(),
            "standing work wakes successor"
        );
        let mut second = pin!(wake2.notified());
        assert!(
            second.as_mut().poll(&mut probe_cx).is_pending(),
            "woken once, not twice"
        );
    }
    assert_eq!(turns.take_named(), [41]);

    // Park an unpolled predecessor on `old_wake` (consume its earlier permit first so it parks).
    let old_count = Arc::new(Count(AtomicUsize::new(0)));
    let old_waker = Waker::from(Arc::clone(&old_count));
    let mut old_cx = Context::from_waker(&old_waker);
    let mut drain_old = pin!(old_wake.notified());
    assert!(drain_old.as_mut().poll(&mut old_cx).is_ready());
    let mut old_wait = pin!(old_wake.notified());
    assert!(old_wait.as_mut().poll(&mut old_cx).is_pending());
    old_count.0.store(0, Ordering::SeqCst);

    // Real-thread check: first name a single lease (100) and verify that one notification wakes
    // the consumer directly (no lingering probe on `wake2`), then stream 101..=300.
    let (ready_tx, ready_rx) = mpsc::channel();
    let (first_tx, first_rx) = mpsc::channel();
    let (done_tx, done_rx) = mpsc::channel();
    let tickets_t = Arc::clone(&tickets);
    let turns_t = Arc::clone(&turns);
    let wake2_t = Arc::clone(&wake2);
    let (seen_tx, seen_rx) = mpsc::channel();
    let consumer = thread::spawn(move || {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()
            .expect("runtime");
        rt.block_on(async {
            let mut got = Vec::new();
            {
                let mut first = pin!(wake2_t.notified());
                assert!(
                    !first.as_mut().enable(),
                    "no stray permit ahead of producer"
                );
                let _ = ready_tx.send(());
                if tokio::time::timeout(Duration::from_secs(5), first)
                    .await
                    .is_ok()
                {
                    while let Some(id) = turns_t.next_named_unless(|| false) {
                        got.push(id);
                    }
                }
            }
            let _ = first_tx.send(got.clone());
            while got.len() < 201 {
                let waited = tokio::time::timeout(Duration::from_secs(5), wake2_t.notified()).await;
                if waited.is_err() {
                    break;
                }
                while let Some(id) = turns_t.next_named_unless(|| false) {
                    got.push(id);
                }
            }
            let _ = seen_tx.send(got);
        });
    });
    let producer = thread::spawn(move || {
        let turns = tickets_t.turned_of(north);
        ready_rx
            .recv_timeout(Duration::from_secs(10))
            .expect("consumer parked on wake2");
        assert!(turns.tell_named(100));
        let first_seen = first_rx
            .recv_timeout(Duration::from_secs(10))
            .expect("consumer answered first wake");
        assert_eq!(first_seen, [100], "first notification reached consumer");
        for id in 101..=300 {
            assert!(turns.tell_named(id));
            thread::yield_now();
        }
        let _ = done_tx.send(());
    });
    done_rx
        .recv_timeout(Duration::from_secs(10))
        .expect("producer finished");
    producer.join().expect("producer joined");
    let got = seen_rx
        .recv_timeout(Duration::from_secs(10))
        .expect("consumer finished");
    consumer.join().expect("consumer joined");
    assert_eq!(got, (100..=300).collect::<Vec<_>>());
    assert_eq!(
        probe_count.0.load(Ordering::SeqCst),
        0,
        "dropped probe received zero wakes"
    );
    assert_eq!(
        old_count.0.load(Ordering::SeqCst),
        0,
        "unpolled predecessor stole zero wakes"
    );
}

#[cfg(feature = "controller")]
#[test]
fn a_deferred_wake_from_before_attach_does_not_double_wake_the_successor() {
    use std::{
        pin::pin,
        sync::atomic::AtomicUsize,
        task::{Context, Wake, Waker},
    };

    struct Count(AtomicUsize);
    impl Wake for Count {
        fn wake(self: Arc<Self>) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
        fn wake_by_ref(self: &Arc<Self>) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    let tickets = Tickets::default();
    let north = GatewayId(7);
    let (turns, old_wake) = tickets.turned_for_session(north, 1);
    let _old = old_wake.expect("session 1 attaches");

    // Queue a lease through production `File::name_out`, keeping its deferred wake across attach.
    let mut file = tickets.file.lock();
    assert!(file.name_out(north, 41));
    let deferred = file.into_wakes();

    let (_, wake2) = tickets.turned_for_session(north, 2);
    let wake2 = wake2.expect("session 2 attaches");
    let count = Arc::new(Count(AtomicUsize::new(0)));
    let waker = Waker::from(Arc::clone(&count));
    let mut cx = Context::from_waker(&waker);
    let mut standing = pin!(wake2.notified());
    assert!(standing.as_mut().poll(&mut cx).is_ready());
    assert_eq!(turns.take_named(), [41]);

    let mut waiting = pin!(wake2.notified());
    assert!(waiting.as_mut().poll(&mut cx).is_pending());
    count.0.store(0, Ordering::SeqCst);

    drop(deferred);
    assert_eq!(
        count.0.load(Ordering::SeqCst),
        0,
        "stale deferred wake must not wake successor"
    );
    assert!(
        waiting.as_mut().poll(&mut cx).is_pending(),
        "no extra permit from stale wake"
    );
}
