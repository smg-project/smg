//! The file through the calls a host makes of its engine: a wait that
//! ends by itself, a dropped wait and the call that give a ticket up, a
//! ticket the engine never issued, and the close at a host's shutdown.

use std::{
    pin::pin,
    task::{Context, Waker},
};

use super::*;

/// An engine as its host holds it, under a stock document: one that keeps
/// no admission, so the tickets of a case are put on its file by the case.
fn engine() -> &'static InProcess {
    let mut document = PolicySpec::preset("round_robin").expect("a built-in preset");
    document.generation = 1;
    let applied = AppliedSpec::validate(&document).expect("the document validates");
    Box::leak(Box::new(InProcess::new(applied)))
}

/// The wait a host makes on a ticket travels with its request: the future
/// is `Send` and borrows nothing of its caller's frame.
fn travels<F: Future + Send + 'static>(wait: F) -> F {
    wait
}

/// The engine's wait, through the call a host makes. A ticket that is on
/// file no more has its turn at once, and so has one whose turn came. A
/// ticket whose longest wait runs out is refused with a hint of its own
/// terms, and leaves the file. A request states no ticket by itself.
#[tokio::test(start_paused = true)]
async fn a_hosts_wait_ends_by_itself_through_the_engines_call() {
    let engine = engine();
    let spec = Spec::of(0).under(engine);
    assert_eq!(travels(engine.turn(ticket(7))).await, Turn::Now);
    assert!(PlaceRequest::of(MODEL, WorkerLists::None).ticket.is_none());

    let turned = held(
        engine
            .tickets
            .admit(&asked(-10, 1), spec.pool(), &spec, Instant::now()),
    );
    let late = held(
        engine
            .tickets
            .admit(&asked(-100, 3), spec.pool(), &spec, Instant::now()),
    );
    spec.pool().free.set(1);
    let tickets = &engine.tickets;
    wake(tickets, ADMISSION, MODEL, spec.pool(), Instant::now());
    assert_eq!(engine.turn(ticket(turned)).await, Turn::Now);
    assert!(
        engine.tickets.waiter(turned).is_some(),
        "its request is still to ask"
    );

    let waited = engine.turn(ticket(late)).await;
    assert_eq!(
        waited,
        Turn::Waited {
            retry_after_secs: 5
        }
    );
    assert!(engine.tickets.waiter(late).is_none());
}

/// A wait dropped before it ends gives its ticket up, with no call of the
/// host's: the ticket leaves its order. The give-up call takes a ticket
/// off the file in any state, and a second call changes nothing.
#[tokio::test(start_paused = true)]
async fn a_dropped_wait_and_the_hosts_call_give_a_ticket_up() {
    let engine = engine();
    let spec = Spec::of(0).under(engine);
    let dropped = held(
        engine
            .tickets
            .admit(&asked(-100, 1), spec.pool(), &spec, Instant::now()),
    );
    let given = held(
        engine
            .tickets
            .admit(&asked(-100, 2), spec.pool(), &spec, Instant::now()),
    );

    #[expect(
        clippy::disallowed_methods,
        reason = "the case holds the task's handle and ends the task"
    )]
    let wait = tokio::spawn(engine.turn(ticket(dropped)));
    tokio::task::yield_now().await;
    assert!(!wait.is_finished());
    wait.abort();
    assert!(wait.await.expect_err("aborted").is_cancelled());
    assert!(
        engine.tickets.waiter(dropped).is_none(),
        "given up at the drop"
    );

    engine.give_up(ticket(given), ReleaseReason::Abandoned);
    assert!(engine.tickets.waiter(given).is_none());
    engine.give_up(ticket(given), ReleaseReason::Abandoned);
}

/// A ticket this engine never issued, as a controller's queue names one:
/// its wait ends at once as a turn, giving it up changes nothing, and the
/// close ends no wait of it. No call panics, and none waits without an
/// end, behind the close too.
#[tokio::test(start_paused = true)]
async fn a_ticket_the_engine_never_issued_ends_every_call_at_once() {
    let (engine, unknown) = (engine(), ticket(7));
    assert_eq!(engine.turn(unknown).await, Turn::Now);
    engine.give_up(unknown, ReleaseReason::ClientGone);
    engine.close_admission();
    assert_eq!(engine.turn(unknown).await, Turn::Now, "behind the close");
    engine.give_up(unknown, ReleaseReason::Abandoned);
}

/// The close, through the call a host makes at its shutdown: a wait that
/// stands ends as closed, with the hint, and its ticket leaves the file.
/// A second close ends nothing.
#[tokio::test(start_paused = true)]
async fn the_hosts_close_ends_a_wait_as_closed() {
    let engine = engine();
    let spec = Spec::of(0).under(engine);
    let id = held(
        engine
            .tickets
            .admit(&asked(-100, 2), spec.pool(), &spec, Instant::now()),
    );
    #[expect(
        clippy::disallowed_methods,
        reason = "the case holds the task's handle and ends the task"
    )]
    let wait = tokio::spawn(engine.turn(ticket(id)));
    tokio::task::yield_now().await;
    engine.close_admission();
    let ended = wait.await.expect("the wait's task");
    assert_eq!(
        ended,
        Turn::Closed {
            retry_after_secs: 4
        }
    );
    assert!(engine.tickets.waiter(id).is_none());
    engine.close_admission();
}

/// A wait stands from the call that asks for it, and not from its first
/// poll. Dropped before any poll, as by a host whose other arm was ready
/// first, it gives its ticket up: the ticket leaves the file, and the
/// next ticket of its band takes the turn. A wait on a ticket that is on
/// file no more gives nothing up.
#[test]
fn a_wait_dropped_before_any_poll_gives_its_ticket_up() {
    let engine = engine();
    let spec = Spec::of(0).under(engine);
    let now = Instant::now();
    let first = held(
        engine
            .tickets
            .admit(&asked(-100, 1), spec.pool(), &spec, now),
    );
    let next = held(
        engine
            .tickets
            .admit(&asked(-100, 2), spec.pool(), &spec, now),
    );
    let wait = engine.turn(ticket(first));
    assert!(
        engine.tickets.waiter(first).is_some(),
        "a wait that stands gives nothing up"
    );
    drop(wait);
    assert!(
        engine.tickets.waiter(first).is_none(),
        "given up at the drop, with no poll"
    );

    // Room for one opens: the ticket that left takes none of it.
    spec.pool().free.set(1);
    wake(&engine.tickets, ADMISSION, MODEL, spec.pool(), now);
    assert_eq!(
        stands(&engine.tickets, next),
        Some(Wait::Now),
        "the next ticket of its band takes the turn"
    );
    assert_eq!(spec.pool().booked.get(), 1);
    drop(engine.turn(ticket(first)));
    assert_eq!(spec.pool().booked.get(), 1, "nothing is given up twice");
}

/// Whichever of four ways a ticket leaves, the next ticket takes its waiter as new.
#[test]
fn a_kept_waiter_serves_the_next_ticket_as_a_new_one() {
    fn turn(engine: &InProcess, spec: &Spec, now: Instant) {
        spec.pool().free.set(1);
        wake(&engine.tickets, ADMISSION, MODEL, spec.pool(), now);
    }
    type Leave = fn(&InProcess, &Spec, u64, Instant);
    let leaves: [(&str, Leave); 4] = [
        ("given up waiting", |engine, spec, id, now| {
            engine.tickets.give_up(id, spec, now);
        }),
        ("given up at its turn", |engine, spec, id, now| {
            turn(engine, spec, now);
            engine.tickets.give_up(id, spec, now);
        }),
        ("its turn taken up", |engine, spec, id, now| {
            turn(engine, spec, now);
            let back = Asked {
                ticket: Some(id),
                ..asked(-100, 1)
            };
            let passed = engine.tickets.admit(&back, spec.pool(), spec, now);
            let booked = Some((PART, 1));
            assert_eq!(passed, Admitted::Passed { booked });
        }),
        ("its turn swept", |engine, spec, _, now| {
            turn(engine, spec, now);
            engine.tickets.sweep(spec, now + DISPATCH_TTL);
        }),
    ];
    let spares = |engine: &InProcess| engine.tickets.file.lock().spare_waiters.count();
    for (how, leave) in leaves {
        let engine = engine();
        let spec = Spec::of(0).under(engine);
        let now = Instant::now();
        let first = held(
            engine
                .tickets
                .admit(&asked(-100, 1), spec.pool(), &spec, now),
        );
        let left = Arc::as_ptr(&engine.tickets.waiter(first).expect("on file"));
        leave(engine, &spec, first, now);
        assert_eq!(spares(engine), 1, "{how}");

        spec.pool().free.set(0);
        let next = Asked {
            wait_left: Some(Duration::from_secs(3)),
            ..asked(-100, 2)
        };
        let next = held(engine.tickets.admit(&next, spec.pool(), &spec, now));
        let taken = engine.tickets.waiter(next).expect("on file");
        assert_eq!(spares(engine), 0, "{how}");
        assert_eq!(Arc::as_ptr(&taken), left, "{how}");
        assert_eq!(taken.read(), None, "{how}");
        assert_eq!(taken.deadline, now + Duration::from_secs(3), "{how}");
        assert_eq!(taken.hint(), 4, "{how}: by the next ticket's own seed");
        let woken = pin!(taken.wake.notified());
        let polled = woken.poll(&mut Context::from_waker(Waker::noop()));
        assert!(polled.is_pending(), "{how}: no wake stored");
    }
}

/// A later ticket's turn never reaches a host still waiting on one that left.
#[tokio::test(start_paused = true)]
async fn a_waiter_a_host_still_holds_serves_no_later_ticket() {
    let engine = engine();
    let spec = Spec::of(0).under(engine);
    let first = held(
        engine
            .tickets
            .admit(&asked(-100, 1), spec.pool(), &spec, Instant::now()),
    );
    #[expect(
        clippy::disallowed_methods,
        reason = "the case holds the task's handle and awaits the task"
    )]
    let wait = tokio::spawn(engine.turn(ticket(first)));
    tokio::task::yield_now().await;
    engine.give_up(ticket(first), ReleaseReason::ClientGone);

    let next = held(
        engine
            .tickets
            .admit(&asked(-100, 2), spec.pool(), &spec, Instant::now()),
    );
    spec.pool().free.set(1);
    wake(
        &engine.tickets,
        ADMISSION,
        MODEL,
        spec.pool(),
        Instant::now(),
    );
    assert_eq!(stands(&engine.tickets, next), Some(Wait::Now));
    assert_eq!(
        wait.await.expect("the wait's task"),
        Turn::Waited {
            retry_after_secs: 3
        },
        "the first ticket's own end and hint"
    );
}

/// The close is written to the log once, by the call that closes the
/// step: one line of information with the requests it refuses, which are
/// the tickets it ended. This engine's document keeps no admission, so
/// the line is written for those tickets. A second close finds the step
/// closed and writes nothing.
#[test]
fn the_hosts_close_is_said_once_with_the_requests_it_refuses() {
    let engine = engine();
    let spec = Spec::of(0).under(engine);
    for seed in [2, 3] {
        let asked = asked(-100, seed);
        held(
            engine
                .tickets
                .admit(&asked, spec.pool(), &spec, Instant::now()),
        );
    }
    let said = logged(|| engine.close_admission());
    assert_eq!(said.lines().count(), 1, "{said}");
    for word in ["INFO", "the admission step closed", "refused=2"] {
        assert!(said.contains(word), "{word}: {said}");
    }
    assert_eq!(logged(|| engine.close_admission()), "");
}
