use std::{
    future::Future,
    panic::{catch_unwind, panic_any, resume_unwind, AssertUnwindSafe},
    pin::{pin, Pin},
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc, Arc,
    },
    task::{Context, Poll, Wake, Waker},
    thread,
    time::Duration,
};

use parking_lot::Mutex;
use tokio::{runtime::Builder, sync::mpsc::unbounded_channel};

use super::*;

struct DropTurnOnWake {
    other: Mutex<Option<Pin<Box<dyn Future<Output = Turn> + Send>>>>,
    woke: AtomicBool,
}

impl Wake for DropTurnOnWake {
    fn wake(self: Arc<Self>) {
        self.wake_by_ref();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.woke.store(true, Ordering::SeqCst);
        drop(self.other.lock().take());
    }
}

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

struct CheckUnlockedWaker {
    link: Link,
    woke: AtomicBool,
    stands: AtomicBool,
}

impl Wake for CheckUnlockedWaker {
    fn wake(self: Arc<Self>) {
        self.wake_by_ref();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.woke.store(true, Ordering::SeqCst);
        self.stands.store(self.link.stands(), Ordering::SeqCst);
    }
}

struct DropOnUnwind<F: FnOnce()>(Option<F>);

impl<F: FnOnce()> Drop for DropOnUnwind<F> {
    fn drop(&mut self) {
        if let Some(run) = self.0.take() {
            run();
        }
    }
}

fn run_bounded(what: &'static str, body: impl FnOnce() + Send + 'static) {
    let (done_tx, done_rx) = mpsc::channel();
    let runner = thread::spawn(move || {
        body();
        let _ = done_tx.send(());
    });
    match done_rx.recv_timeout(Duration::from_secs(15)) {
        Ok(()) | Err(mpsc::RecvTimeoutError::Disconnected) => {}
        Err(mpsc::RecvTimeoutError::Timeout) => {
            panic!("{what} must not deadlock on synchronous waker");
        }
    }
    if let Err(payload) = runner.join() {
        resume_unwind(payload);
    }
}

fn block_in_thread<F>(what: &'static str, make: impl FnOnce() -> F + Send + 'static)
where
    F: Future<Output = ()>,
{
    run_bounded(what, move || {
        let rt = Builder::new_current_thread()
            .enable_time()
            .build()
            .expect("current-thread runtime");
        rt.block_on(make());
    });
}

fn block_paused_in_thread<F>(what: &'static str, make: impl FnOnce() -> F + Send + 'static)
where
    F: Future<Output = ()>,
{
    run_bounded(what, move || {
        let rt = Builder::new_current_thread()
            .enable_time()
            .start_paused(true)
            .build()
            .expect("paused current-thread runtime");
        rt.block_on(make());
    });
}

fn drop_on_wake(
    turn2: impl Future<Output = Turn> + Send + 'static,
) -> (Arc<DropTurnOnWake>, Waker) {
    let mut boxed: Pin<Box<dyn Future<Output = Turn> + Send>> = Box::pin(turn2);
    let mut cx = Context::from_waker(Waker::noop());
    assert!(boxed.as_mut().poll(&mut cx).is_pending());
    let state = Arc::new(DropTurnOnWake {
        other: Mutex::new(Some(boxed)),
        woke: AtomicBool::new(false),
    });
    let waker = Waker::from(Arc::clone(&state));
    (state, waker)
}

#[test]
fn synchronous_waker_dropping_turn_future_during_turns_frame_does_not_deadlock() {
    block_in_thread("Frame::Turns", || async {
        let mut peer = Peer::speaking(8, 3);
        peer.read_hello().await;
        let host = Host::of(holding(true), 2, &peer);
        let request = host.request();
        let t1 = held(&host, &mut peer, &request, queued(TICKET)).await;
        let t2 = held(&host, &mut peer, &request, queued(TICKET + 1)).await;

        let (wake1, waker1) = drop_on_wake(host.engine.turn(t2));
        let mut cx1 = Context::from_waker(&waker1);
        let mut turn1 = pin!(host.engine.turn(t1));
        assert!(turn1.as_mut().poll(&mut cx1).is_pending());

        turned(&host, &peer, &[TICKET]).await;
        assert!(wake1.woke.load(Ordering::SeqCst), "t1 waker ran");
        assert_eq!(turn1.as_mut().poll(&mut cx1), Poll::Ready(Turn::Now));
        assert_eq!(
            report(&mut peer).await,
            given_up(TICKET + 1, Reason::Abandoned)
        );
    });
}

#[test]
fn synchronous_waker_dropping_turn_future_during_redial_asks_again_does_not_deadlock() {
    block_in_thread("State::asks_again", || async {
        let mut peer = Peer::speaking(8, 3);
        peer.read_hello().await;
        let host = Host::of(holding(true), 2, &peer);
        let request = host.request();
        let t1 = held(&host, &mut peer, &request, queued(TICKET)).await;
        let t2 = held(&host, &mut peer, &request, queued(TICKET + 1)).await;
        peer.end_session().await;

        let (wake1, waker1) = drop_on_wake(host.engine.turn(t2));
        let mut cx1 = Context::from_waker(&waker1);
        let mut turn1 = pin!(host.engine.turn(t1));
        assert!(turn1.as_mut().poll(&mut cx1).is_pending());

        drop(peer.redial(8));
        assert!(wake1.woke.load(Ordering::SeqCst), "t1 waker ran");
        assert_eq!(turn1.as_mut().poll(&mut cx1), Poll::Ready(Turn::Now));
        peer.read_hello().await;
        assert_eq!(
            report(&mut peer).await,
            given_up(TICKET + 1, Reason::Abandoned)
        );
    });
}

#[test]
fn synchronous_waker_dropping_turn_future_during_credit_grant_does_not_deadlock() {
    block_in_thread("State::has_room", || async {
        let mut document = admitting();
        let batch = document.admissions.get_mut("batch").expect("the admission");
        let scheduler = batch.scheduler.as_mut().expect("a scheduler");
        scheduler.queues[0].timeout_ms = Some(5_000);
        let mut peer = Peer::speaking(1, 3);
        peer.read_hello().await;
        let host = Host::of(holds(document), 2, &peer);
        let spent = PlaceRequest {
            request_id: Some("\u{9}"),
            ..host.request()
        };
        assert_eq!(host.frame(&mut peer, &spent).ticket, None);

        async fn ask_roomless(host: &Host, req: &PlaceRequest<'_>) -> Ticket {
            let asked = host.ask(req).await;
            assert!(matches!(asked.unavailable(), Some(Unavailable::NoCredit)));
            kept_by(asked.place(req))
        }
        let older = ask_roomless(&host, &host.request()).await;
        let next = PlaceRequest {
            request_id: Some("\u{2}"),
            ..host.request()
        };
        let newer = ask_roomless(&host, &next).await;
        assert!(older.id < newer.id);

        let (wake1, waker1) = drop_on_wake(host.engine.turn(newer));
        let mut cx1 = Context::from_waker(&waker1);
        let mut turn1 = pin!(host.engine.turn(older));
        assert!(turn1.as_mut().poll(&mut cx1).is_pending());

        let term = host.link.term_floor() + 1;
        peer.answer(0, term, Answer::Credit(proto::Credit { window: 1 }));
        read_to(&host, term).await;
        assert!(wake1.woke.load(Ordering::SeqCst), "older waker ran");
        assert_eq!(turn1.as_mut().poll(&mut cx1), Poll::Ready(Turn::Now));
        assert!(!host.link.waited_on(newer.id));
    });
}

/// Direct `Link` lock-discipline check bypassing `tickets.asked.file`: production `asked.rs`
/// callers only file fresh waiters without a registered waker.
#[test]
fn synchronous_waker_reentering_shared_state_during_file_waiter_paths_does_not_deadlock() {
    block_in_thread("file_waiter and file_waiter_for_credit", || async {
        let mut peer = Peer::speaking(8, 3);
        peer.read_hello().await;
        let host = Host::of(holding(true), 2, &peer);
        let request = host.request();

        // 1. file_waiter with an early turn already recorded in State::turned.
        let early_id = TICKET + 90;
        turned(&host, &peer, &[early_id]).await;
        let t1 = held(&host, &mut peer, &request, queued(TICKET)).await;
        let t2 = held(&host, &mut peer, &request, queued(TICKET + 1)).await;
        let waiter1 = host.engine.asked_waiter(TICKET).expect("t1 waiter");
        let (wake1, waker1) = drop_on_wake(host.engine.turn(t2));
        let mut cx1 = Context::from_waker(&waker1);
        let mut turn1 = pin!(host.engine.turn(t1));
        assert!(turn1.as_mut().poll(&mut cx1).is_pending());

        host.link.file_waiter(early_id, &waiter1);
        assert!(wake1.woke.load(Ordering::SeqCst), "early file_waiter woke");
        assert_eq!(turn1.as_mut().poll(&mut cx1), Poll::Ready(Turn::Now));
        assert_eq!(
            report(&mut peer).await,
            given_up(TICKET + 1, Reason::Abandoned)
        );

        // 2. file_waiter replacing a prior entry that already carried `before.turned`.
        let t3 = held(&host, &mut peer, &request, queued(TICKET + 2)).await;
        turned(&host, &peer, &[TICKET + 2]).await;
        turned(&host, &peer, &[TICKET + 2]).await;
        assert_eq!(host.engine.turn(t3).await, Turn::Now);
        let t4 = held(&host, &mut peer, &request, queued(TICKET + 3)).await;
        let t5 = held(&host, &mut peer, &request, queued(TICKET + 4)).await;
        let waiter4 = host.engine.asked_waiter(TICKET + 3).expect("t4 waiter");
        let (wake4, waker4) = drop_on_wake(host.engine.turn(t5));
        let mut cx4 = Context::from_waker(&waker4);
        let mut turn4 = pin!(host.engine.turn(t4));
        assert!(turn4.as_mut().poll(&mut cx4).is_pending());

        host.link.file_waiter(TICKET + 2, &waiter4);
        assert!(wake4.woke.load(Ordering::SeqCst), "before.turned woke");
        assert_eq!(turn4.as_mut().poll(&mut cx4), Poll::Ready(Turn::Now));
        assert_eq!(
            report(&mut peer).await,
            given_up(TICKET + 4, Reason::Abandoned)
        );

        // 3. file_waiter_for_credit while open.credit > 0.
        let t6 = held(&host, &mut peer, &request, queued(TICKET + 5)).await;
        let t7 = held(&host, &mut peer, &request, queued(TICKET + 6)).await;
        let waiter6 = host.engine.asked_waiter(TICKET + 5).expect("t6 waiter");
        let (wake6, waker6) = drop_on_wake(host.engine.turn(t7));
        let mut cx6 = Context::from_waker(&waker6);
        let mut turn6 = pin!(host.engine.turn(t6));
        assert!(turn6.as_mut().poll(&mut cx6).is_pending());

        host.link.file_waiter_for_credit(TICKET + 91, &waiter6);
        assert!(
            wake6.woke.load(Ordering::SeqCst),
            "file_waiter_for_credit woke"
        );
        assert_eq!(turn6.as_mut().poll(&mut cx6), Poll::Ready(Turn::Now));
        assert_eq!(
            report(&mut peer).await,
            given_up(TICKET + 6, Reason::Abandoned)
        );
    });
}

#[test]
fn panicking_waker_batch_notifies_every_waiter_outside_lock_and_resumes_first_panic() {
    block_in_thread("panicking batch in asks_again", || async {
        let mut peer = Peer::speaking(8, 3);
        peer.read_hello().await;
        let host = Host::of(holding(true), 2, &peer);
        let request = host.request();
        let t1 = held(&host, &mut peer, &request, queued(TICKET)).await;
        let t2 = held(&host, &mut peer, &request, queued(TICKET + 1)).await;
        let t3 = held(&host, &mut peer, &request, queued(TICKET + 2)).await;
        peer.end_session().await;

        let p1 = Arc::new(PanicWaker {
            msg: "first link waker panic",
            ran: AtomicBool::new(false),
        });
        let p2 = Arc::new(PanicWaker {
            msg: "second link waker panic",
            ran: AtomicBool::new(false),
        });
        let check3 = Arc::new(CheckUnlockedWaker {
            link: host.link.clone(),
            woke: AtomicBool::new(false),
            stands: AtomicBool::new(false),
        });
        let waker1 = Waker::from(Arc::clone(&p1));
        let waker2 = Waker::from(Arc::clone(&p2));
        let waker3 = Waker::from(Arc::clone(&check3));
        let mut cx1 = Context::from_waker(&waker1);
        let mut cx2 = Context::from_waker(&waker2);
        let mut cx3 = Context::from_waker(&waker3);
        let mut f1 = pin!(host.engine.turn(t1));
        let mut f2 = pin!(host.engine.turn(t2));
        let mut f3 = pin!(host.engine.turn(t3));
        assert!(f1.as_mut().poll(&mut cx1).is_pending());
        assert!(f2.as_mut().poll(&mut cx2).is_pending());
        assert!(f3.as_mut().poll(&mut cx3).is_pending());

        let err = catch_unwind(AssertUnwindSafe(|| {
            drop(peer.redial(8));
        }))
        .expect_err("first waker panic must resume");
        assert_eq!(err.downcast_ref::<&str>(), Some(&"first link waker panic"));
        assert!(!host.link.stands(), "session closed before resuming panic");
        assert!(p1.ran.load(Ordering::SeqCst), "first waker ran");
        assert!(p2.ran.load(Ordering::SeqCst), "second waker ran");
        assert!(check3.woke.load(Ordering::SeqCst), "third waiter notified");
        assert!(
            check3.stands.load(Ordering::SeqCst),
            "Shared::state unlocked during third waker"
        );
        assert_eq!(f1.as_mut().poll(&mut cx1), Poll::Ready(Turn::Now));
        assert_eq!(f2.as_mut().poll(&mut cx2), Poll::Ready(Turn::Now));
        assert_eq!(f3.as_mut().poll(&mut cx3), Poll::Ready(Turn::Now));
    });
}

#[test]
fn turns_frame_overflow_still_notifies_earlier_marked_waiter_outside_lock() {
    block_in_thread("Frame::Turns overflow", || async {
        let mut peer = Peer::speaking(8, 3);
        peer.read_hello().await;
        let host = Host::of(holding(true), 2, &peer);
        let request = host.request();
        let t1 = held(&host, &mut peer, &request, queued(TICKET)).await;

        let check = Arc::new(CheckUnlockedWaker {
            link: host.link.clone(),
            woke: AtomicBool::new(false),
            stands: AtomicBool::new(true),
        });
        let waker = Waker::from(Arc::clone(&check));
        let mut cx = Context::from_waker(&waker);
        let mut f1 = pin!(host.engine.turn(t1));
        assert!(f1.as_mut().poll(&mut cx).is_pending());

        let mut tickets = Vec::with_capacity(1_026);
        tickets.push(TICKET);
        tickets.extend((1..=1_025).map(|n| TICKET + 100 + n));
        let term = host.link.term_floor() + 1;
        peer.controller(
            term,
            Some(controller_frame::Frame::Turns(proto::Turns { tickets })),
        );
        timeout(PATIENCE, host.link.closed())
            .await
            .expect("overflow ends session");
        assert!(
            check.woke.load(Ordering::SeqCst),
            "earlier marked waiter still notified on overflow"
        );
        assert!(
            !check.stands.load(Ordering::SeqCst),
            "session closed and unlocked before waking"
        );
        assert_eq!(f1.as_mut().poll(&mut cx), Poll::Ready(Turn::Now));
        assert!(matches!(
            host.link.ended().as_deref(),
            Some(Error::FrameQueueFull)
        ));
    });
}

#[test]
fn panicking_wakers_dropped_while_unwinding_do_not_abort() {
    block_in_thread("panicking wakers during unwind", || async {
        for count in [1_usize, 2] {
            let mut peer = Peer::speaking(8, 3);
            peer.read_hello().await;
            let host = Host::of(holding(true), 2, &peer);
            let request = host.request();
            let t1 = held(&host, &mut peer, &request, queued(TICKET)).await;
            let t2 = if count == 2 {
                Some(held(&host, &mut peer, &request, queued(TICKET + 1)).await)
            } else {
                None
            };
            peer.end_session().await;

            let p1 = Arc::new(PanicWaker {
                msg: "unwind waker 1",
                ran: AtomicBool::new(false),
            });
            let waker1 = Waker::from(Arc::clone(&p1));
            let mut cx1 = Context::from_waker(&waker1);
            let mut f1 = pin!(host.engine.turn(t1));
            assert!(f1.as_mut().poll(&mut cx1).is_pending());

            let p2 = Arc::new(PanicWaker {
                msg: "unwind waker 2",
                ran: AtomicBool::new(false),
            });
            let waker2 = Waker::from(Arc::clone(&p2));
            let mut cx2 = Context::from_waker(&waker2);
            let mut f2 = t2.map(|t| Box::pin(host.engine.turn(t)));
            if let Some(f2) = f2.as_mut() {
                assert!(f2.as_mut().poll(&mut cx2).is_pending());
            }

            let outer = catch_unwind(AssertUnwindSafe(|| {
                let _guard = DropOnUnwind(Some(|| {
                    drop(peer.redial(8));
                }));
                panic!("outer unwind");
            }))
            .expect_err("outer panic unwinds cleanly");
            assert_eq!(outer.downcast_ref::<&str>(), Some(&"outer unwind"));
            assert!(p1.ran.load(Ordering::SeqCst), "waker 1 ran ({count})");
            assert_eq!(f1.as_mut().poll(&mut cx1), Poll::Ready(Turn::Now));
            if let Some(mut f2) = f2 {
                assert!(p2.ran.load(Ordering::SeqCst), "waker 2 ran ({count})");
                assert_eq!(f2.as_mut().poll(&mut cx2), Poll::Ready(Turn::Now));
            }
        }
    });
}

#[test]
fn panicking_redial_waker_closes_session_without_spawning_readers() {
    block_in_thread("panicking redial waker closes session", || async {
        for count in [1_usize, 2] {
            let mut peer = Peer::speaking(8, 3);
            peer.read_hello().await;
            let host = Host::of(holding(true), 2, &peer);
            let request = host.request();
            let t1 = held(&host, &mut peer, &request, queued(TICKET)).await;
            let t2 = if count == 2 {
                Some(held(&host, &mut peer, &request, queued(TICKET + 1)).await)
            } else {
                None
            };
            peer.end_session().await;

            let p1 = Arc::new(PanicWaker {
                msg: "redial waker 1 panic",
                ran: AtomicBool::new(false),
            });
            let waker1 = Waker::from(Arc::clone(&p1));
            let mut cx1 = Context::from_waker(&waker1);
            let mut f1 = pin!(host.engine.turn(t1));
            assert!(f1.as_mut().poll(&mut cx1).is_pending());

            let p2 = Arc::new(PanicWaker {
                msg: "redial waker 2 panic",
                ran: AtomicBool::new(false),
            });
            let waker2 = Waker::from(Arc::clone(&p2));
            let mut cx2 = Context::from_waker(&waker2);
            let mut f2 = t2.map(|t| Box::pin(host.engine.turn(t)));
            if let Some(f2) = f2.as_mut() {
                assert!(f2.as_mut().poll(&mut cx2).is_pending());
            }

            let (controller, session) = unbounded_channel();
            let (decide, decisions) = unbounded_channel();
            let err = catch_unwind(AssertUnwindSafe(|| peer.redial_over(8, session, decisions)))
                .expect_err("first waker panic must resume");
            assert_eq!(err.downcast_ref::<&str>(), Some(&"redial waker 1 panic"));

            assert!(
                controller.is_closed(),
                "controller stream reader must not spawn on panicking redial ({count})"
            );
            assert!(
                decide.is_closed(),
                "decide stream reader must not spawn on panicking redial ({count})"
            );
            assert!(
                !host.link.stands(),
                "session must be closed before resuming panic ({count})"
            );
            assert!(
                matches!(host.link.ended().as_deref(), Some(Error::LinkEnded)),
                "ended reason recorded ({count})"
            );
            timeout(PATIENCE, host.link.closed())
                .await
                .expect("closed signal fires immediately");
            assert!(p1.ran.load(Ordering::SeqCst), "waker 1 ran ({count})");
            assert_eq!(f1.as_mut().poll(&mut cx1), Poll::Ready(Turn::Now));
            if let Some(mut f2) = f2 {
                assert!(p2.ran.load(Ordering::SeqCst), "waker 2 ran ({count})");
                assert_eq!(f2.as_mut().poll(&mut cx2), Poll::Ready(Turn::Now));
            }
        }
    });
}

#[test]
fn run_bounded_propagates_assertion_panic_instead_of_deadlock_error() {
    let err = catch_unwind(AssertUnwindSafe(|| {
        run_bounded("watchdog", || panic!("ordinary assertion failure"));
    }))
    .expect_err("panic propagates");
    let msg = err
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| err.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("<non-string panic>");
    assert_eq!(msg, "ordinary assertion failure");
}

#[test]
fn panicking_redial_waker_schedules_grace_fallback_without_spawning_readers() {
    block_paused_in_thread("panicking redial grace fallback", || async {
        let grace = Peer::grace();
        let mut peer = Peer::patient(8);
        drop(peer.redial_speaking(8, 3));
        peer.read_hello().await;
        let mut counts = peer.link.serving_bounds();
        assert_eq!(counts.borrow_and_update().0, 0, "welcome stated 0");

        let host = Host::of(holding(true), 2, &peer);
        let request = host.request();
        let t1 = held(&host, &mut peer, &request, queued(TICKET)).await;
        peer.end_session().await;
        sleep(grace / 2).await;
        assert_eq!(counts.borrow().0, 0, "inside prior grace period");

        let p1 = Arc::new(PanicWaker {
            msg: "grace fallback redial panic",
            ran: AtomicBool::new(false),
        });
        let waker1 = Waker::from(Arc::clone(&p1));
        let mut cx1 = Context::from_waker(&waker1);
        let mut f1 = pin!(host.engine.turn(t1));
        assert!(f1.as_mut().poll(&mut cx1).is_pending());

        let (controller, session) = unbounded_channel();
        let (decide, decisions) = unbounded_channel();
        let err = catch_unwind(AssertUnwindSafe(|| peer.redial_over(8, session, decisions)))
            .expect_err("redial waker panic must resume");
        assert_eq!(
            err.downcast_ref::<&str>(),
            Some(&"grace fallback redial panic")
        );
        assert!(controller.is_closed(), "controller reader must not spawn");
        assert!(decide.is_closed(), "decide reader must not spawn");
        assert!(!host.link.stands(), "session closed on panic");
        assert_eq!(counts.borrow().0, 0, "still awaiting grace period");
        assert!(p1.ran.load(Ordering::SeqCst));
        assert_eq!(f1.as_mut().poll(&mut cx1), Poll::Ready(Turn::Now));

        sleep(grace - Duration::from_millis(1)).await;
        assert_eq!(
            counts.borrow().0,
            0,
            "previous timer invalidated and new grace period not yet elapsed"
        );
        assert_eq!(counts.has_changed().ok(), Some(false));

        timeout(Duration::from_secs(1), counts.changed())
            .await
            .expect("grace fallback fires after panicked redial")
            .expect("watch stays open");
        assert_eq!(counts.borrow_and_update().0, 1, "falls back to one host");
    });

    block_paused_in_thread("superseded panicked redial grace timer", || async {
        let grace = Peer::grace();
        let mut peer2 = Peer::patient(8);
        drop(peer2.redial_speaking(8, 3));
        peer2.read_hello().await;
        let mut counts2 = peer2.link.serving_bounds();
        assert_eq!(counts2.borrow_and_update().0, 0);
        let host2 = Host::of(holding(true), 2, &peer2);
        let req2 = host2.request();
        let t2 = held(&host2, &mut peer2, &req2, queued(TICKET)).await;
        peer2.end_session().await;

        let p2 = Arc::new(PanicWaker {
            msg: "superseded redial panic",
            ran: AtomicBool::new(false),
        });
        let waker2 = Waker::from(Arc::clone(&p2));
        let mut cx2 = Context::from_waker(&waker2);
        let mut f2 = pin!(host2.engine.turn(t2));
        assert!(f2.as_mut().poll(&mut cx2).is_pending());

        let (_c2, s2) = unbounded_channel();
        let (_d2, dec2) = unbounded_channel();
        let _ = catch_unwind(AssertUnwindSafe(|| peer2.redial_over(8, s2, dec2)))
            .expect_err("redial waker panic must resume");
        assert!(p2.ran.load(Ordering::SeqCst));
        assert_eq!(f2.as_mut().poll(&mut cx2), Poll::Ready(Turn::Now));

        sleep(grace / 2).await;
        drop(peer2.redial_speaking(8, 3));
        sleep(grace * 2).await;
        assert_eq!(
            counts2.borrow().0,
            0,
            "new standing session supersedes panicked redial's grace timer"
        );
        assert_eq!(counts2.has_changed().ok(), Some(false));
    });
}

#[test]
fn panicking_reader_waker_closes_session_and_schedules_grace_fallback() {
    block_paused_in_thread("panicking controller reader waker", || async {
        let grace = Peer::grace();
        let mut peer = Peer::patient(8);
        drop(peer.redial_speaking(8, 3));
        peer.read_hello().await;
        let mut counts = peer.link.serving_bounds();
        assert_eq!(counts.borrow_and_update().0, 0);
        let host = Host::of(holding(true), 2, &peer);
        let request = host.request();
        let t1 = held(&host, &mut peer, &request, queued(TICKET)).await;
        let t2 = held(&host, &mut peer, &request, queued(TICKET + 1)).await;

        let p1 = Arc::new(PanicWaker {
            msg: "turns reader panic",
            ran: AtomicBool::new(false),
        });
        let check2 = Arc::new(CheckUnlockedWaker {
            link: host.link.clone(),
            woke: AtomicBool::new(false),
            stands: AtomicBool::new(false),
        });
        let waker1 = Waker::from(Arc::clone(&p1));
        let waker2 = Waker::from(Arc::clone(&check2));
        let mut cx1 = Context::from_waker(&waker1);
        let mut cx2 = Context::from_waker(&waker2);
        let mut f1 = pin!(host.engine.turn(t1));
        let mut f2 = pin!(host.engine.turn(t2));
        assert!(f1.as_mut().poll(&mut cx1).is_pending());
        assert!(f2.as_mut().poll(&mut cx2).is_pending());

        let term = host.link.term_floor() + 1;
        peer.controller(
            term,
            Some(controller_frame::Frame::Turns(proto::Turns {
                tickets: vec![TICKET, TICKET + 1],
            })),
        );
        timeout(Duration::from_secs(1), host.link.closed())
            .await
            .expect("controller reader panic must close session");
        assert!(!host.link.stands());
        assert!(matches!(
            host.link.ended().as_deref(),
            Some(Error::LinkEnded)
        ));
        assert!(p1.ran.load(Ordering::SeqCst));
        assert!(check2.woke.load(Ordering::SeqCst));
        assert_eq!(f1.as_mut().poll(&mut cx1), Poll::Ready(Turn::Now));
        assert_eq!(f2.as_mut().poll(&mut cx2), Poll::Ready(Turn::Now));

        sleep(grace - Duration::from_millis(1)).await;
        assert_eq!(counts.borrow().0, 0);
        timeout(Duration::from_secs(1), counts.changed())
            .await
            .expect("controller reader panic schedules grace fallback")
            .expect("watch stays open");
        assert_eq!(counts.borrow_and_update().0, 1);
        peer.join_panicked_controller("turns reader panic").await;
    });

    block_paused_in_thread("panicking decide reader waker", || async {
        let grace = Peer::grace();
        let mut document = admitting();
        let batch = document.admissions.get_mut("batch").expect("the admission");
        let scheduler = batch.scheduler.as_mut().expect("a scheduler");
        scheduler.queues[0].timeout_ms = Some(5_000);
        let mut peer = Peer::patient(1);
        drop(peer.redial_speaking(1, 3));
        peer.read_hello().await;
        let mut counts = peer.link.serving_bounds();
        assert_eq!(counts.borrow_and_update().0, 0);
        let host = Host::of(holds(document), 2, &peer);
        let spent = PlaceRequest {
            request_id: Some("\u{9}"),
            ..host.request()
        };
        assert_eq!(host.frame(&mut peer, &spent).ticket, None);
        let asked = host.ask(&host.request()).await;
        assert!(matches!(asked.unavailable(), Some(Unavailable::NoCredit)));
        let older = kept_by(asked.place(&host.request()));

        let p_credit = Arc::new(PanicWaker {
            msg: "credit reader panic",
            ran: AtomicBool::new(false),
        });
        let waker_c = Waker::from(Arc::clone(&p_credit));
        let mut cx_c = Context::from_waker(&waker_c);
        let mut f_c = pin!(host.engine.turn(older));
        assert!(f_c.as_mut().poll(&mut cx_c).is_pending());

        let term = host.link.term_floor() + 1;
        peer.answer(0, term, Answer::Credit(proto::Credit { window: 1 }));
        timeout(Duration::from_secs(1), host.link.closed())
            .await
            .expect("decide reader panic must close session");
        assert!(!host.link.stands());
        assert!(matches!(
            host.link.ended().as_deref(),
            Some(Error::LinkEnded)
        ));
        assert!(p_credit.ran.load(Ordering::SeqCst));
        assert_eq!(f_c.as_mut().poll(&mut cx_c), Poll::Ready(Turn::Now));

        sleep(grace - Duration::from_millis(1)).await;
        assert_eq!(counts.borrow().0, 0);
        timeout(Duration::from_secs(1), counts.changed())
            .await
            .expect("decide reader panic triggers controller reader grace fallback")
            .expect("watch stays open");
        assert_eq!(counts.borrow_and_update().0, 1);
        peer.join_panicked_decide("credit reader panic").await;
    });
}

#[test]
fn panicking_reader_cleanup_contains_panicking_pending_and_closed_wakers() {
    block_paused_in_thread("panicking reader cleanup double-panic", || async {
        let grace = Peer::grace();
        let mut peer = Peer::patient(8);
        drop(peer.redial_speaking(8, 3));
        peer.read_hello().await;
        let mut counts = peer.link.serving_bounds();
        assert_eq!(counts.borrow_and_update().0, 0);
        let host = Host::of(holding(true), 2, &peer);
        let request = host.request();
        let t1 = held(&host, &mut peer, &request, queued(TICKET)).await;

        let p_turn = Arc::new(PanicWaker {
            msg: "turns reader panic",
            ran: AtomicBool::new(false),
        });
        let waker_turn = Waker::from(Arc::clone(&p_turn));
        let mut cx_turn = Context::from_waker(&waker_turn);
        let mut f_turn = pin!(host.engine.turn(t1));
        assert!(f_turn.as_mut().poll(&mut cx_turn).is_pending());

        let req1 = PlaceRequest {
            request_id: Some("\u{2}"),
            ..host.request()
        };
        let req2 = PlaceRequest {
            request_id: Some("\u{3}"),
            ..host.request()
        };
        let p_ask1 = Arc::new(PanicWaker {
            msg: "pending ask 1 panic",
            ran: AtomicBool::new(false),
        });
        let p_ask2 = Arc::new(PanicWaker {
            msg: "pending ask 2 panic",
            ran: AtomicBool::new(false),
        });
        let waker_ask1 = Waker::from(Arc::clone(&p_ask1));
        let waker_ask2 = Waker::from(Arc::clone(&p_ask2));
        let mut cx_ask1 = Context::from_waker(&waker_ask1);
        let mut cx_ask2 = Context::from_waker(&waker_ask2);
        let mut ask1 = pin!(host
            .engine
            .place_asked(&host.link, &host.objects, &req1, PATIENCE));
        let mut ask2 = pin!(host
            .engine
            .place_asked(&host.link, &host.objects, &req2, PATIENCE));
        assert!(ask1.as_mut().poll(&mut cx_ask1).is_pending());
        assert!(ask2.as_mut().poll(&mut cx_ask2).is_pending());
        assert!(peer.requests.next().await.is_some());
        assert!(peer.requests.next().await.is_some());

        let p_closed = Arc::new(PanicWaker {
            msg: "closed panic",
            ran: AtomicBool::new(false),
        });
        let waker_closed = Waker::from(Arc::clone(&p_closed));
        let mut cx_closed = Context::from_waker(&waker_closed);
        let mut closed = pin!(host.link.closed());
        assert!(closed.as_mut().poll(&mut cx_closed).is_pending());

        let term = host.link.term_floor() + 1;
        peer.controller(
            term,
            Some(controller_frame::Frame::Turns(proto::Turns {
                tickets: vec![TICKET],
            })),
        );
        for _ in 0..64 {
            if !host.link.stands() {
                break;
            }
            tokio::task::yield_now().await;
        }
        assert!(
            !host.link.stands(),
            "session must close without aborting on panicking cleanup wakers"
        );
        timeout(Duration::from_millis(10), host.link.closed())
            .await
            .expect("closed signal ready after panicking cleanup wakers");
        assert!(matches!(
            host.link.ended().as_deref(),
            Some(Error::LinkEnded)
        ));
        assert!(p_turn.ran.load(Ordering::SeqCst));
        assert!(p_ask1.ran.load(Ordering::SeqCst));
        assert!(p_ask2.ran.load(Ordering::SeqCst));
        assert!(p_closed.ran.load(Ordering::SeqCst));

        let mut noop = Context::from_waker(Waker::noop());
        assert_eq!(f_turn.as_mut().poll(&mut noop), Poll::Ready(Turn::Now));
        let Poll::Ready(a1) = ask1.as_mut().poll(&mut noop) else {
            panic!("first pending ask must resolve as ended");
        };
        assert!(matches!(a1.unavailable(), Some(Unavailable::Ended)));
        let Poll::Ready(a2) = ask2.as_mut().poll(&mut noop) else {
            panic!("second pending ask must resolve as ended");
        };
        assert!(matches!(a2.unavailable(), Some(Unavailable::Ended)));
        assert_eq!(closed.as_mut().poll(&mut noop), Poll::Ready(()));

        sleep(grace - Duration::from_millis(1)).await;
        assert_eq!(counts.borrow().0, 0);
        timeout(Duration::from_secs(1), counts.changed())
            .await
            .expect("grace fallback fires after contained cleanup")
            .expect("watch stays open");
        assert_eq!(counts.borrow_and_update().0, 1);
        // A panicking closed() waker can skip the sibling reader's watch slot.
        peer.close_streams();
        peer.join_panicked_controller("turns reader panic").await;
    });
}

#[test]
fn panicking_decide_send_waker_keeps_delivered_ticket_across_redial() {
    block_paused_in_thread("panicking decide send waker keeps ticket", || async {
        let mut peer = Peer::speaking(8, 3);
        peer.read_hello().await;
        let host = Host::of(holding(true), 2, &peer);
        let req = host.request();

        let p_send = Arc::new(PanicWaker {
            msg: "decide send ticket panic",
            ran: AtomicBool::new(false),
        });
        let waker_send = Waker::from(Arc::clone(&p_send));
        let mut cx_send = Context::from_waker(&waker_send);
        let mut ask = pin!(host
            .engine
            .place_asked(&host.link, &host.objects, &req, PATIENCE));
        assert!(ask.as_mut().poll(&mut cx_send).is_pending());

        let sent = peer.requests.next().await.expect("ask went out");
        let [id] = sent.request_id[..] else {
            panic!("request id is one byte");
        };
        peer.answer(id, host.link.term_floor(), queued(TICKET));

        timeout(Duration::from_secs(1), host.link.closed())
            .await
            .expect("panicking decide send must close session");
        assert!(!host.link.stands());
        assert!(matches!(
            host.link.ended().as_deref(),
            Some(Error::LinkEnded)
        ));
        assert!(p_send.ran.load(Ordering::SeqCst));

        let old_peer = peer.redial_speaking(8, 3);
        let Frame::Hello(hello) = report(&mut peer).await else {
            panic!("first frame after redial must be Hello");
        };
        assert!(
            !hello.resume,
            "protocol-3 redial before asker repolls must not claim resume=true over delivered ticket"
        );

        let mut noop = Context::from_waker(Waker::noop());
        let Poll::Ready(asked) = ask.as_mut().poll(&mut noop) else {
            panic!("delivered ticket answer must remain readable");
        };
        let ticket = kept_by(asked.place(&req));
        assert_eq!(ticket.id, TICKET);
        host.engine.give_up(ticket, ReleaseReason::ClientGone);

        peer.end_session().await;
        drop(peer.redial_speaking(8, 3));
        let Frame::Hello(after_give_up) = report(&mut peer).await else {
            panic!("first frame after second redial must be Hello");
        };
        assert!(
            after_give_up.resume,
            "hello resumes cleanly once delivered ticket is given up"
        );
        old_peer
            .join_panicked_decide("decide send ticket panic")
            .await;
    });

    block_paused_in_thread("panicking decide send waker keeps lease", || async {
        let mut peer = Peer::speaking(8, 3);
        peer.read_hello().await;
        let host = Host::of(holding(true), 2, &peer);
        let req = host.request();

        let p_send = Arc::new(PanicWaker {
            msg: "decide send lease panic",
            ran: AtomicBool::new(false),
        });
        let waker_send = Waker::from(Arc::clone(&p_send));
        let mut cx_send = Context::from_waker(&waker_send);
        let mut ask = pin!(host
            .engine
            .place_asked(&host.link, &host.objects, &req, PATIENCE));
        assert!(ask.as_mut().poll(&mut cx_send).is_pending());

        let sent = peer.requests.next().await.expect("ask went out");
        let [id] = sent.request_id[..] else {
            panic!("request id is one byte");
        };
        peer.answer(id, host.link.term_floor(), pick_of(&[host.rows[1]]));

        timeout(Duration::from_secs(1), host.link.closed())
            .await
            .expect("panicking decide send must close session");
        assert!(p_send.ran.load(Ordering::SeqCst));

        let old_peer = peer.redial_speaking(8, 3);
        let Frame::Hello(hello) = report(&mut peer).await else {
            panic!("first frame after redial must be Hello");
        };
        assert_eq!(
            hello.lease_count, 1,
            "redial before asker repolls must still assert delivered lease"
        );
        let Frame::HelloPage(page) = report(&mut peer).await else {
            panic!("second frame after redial must be HelloPage");
        };
        assert!(page.last, "single lease fits on one HelloPage");
        assert_eq!(page.leases.len(), 1);
        assert_eq!(
            page.leases[0].lease.as_ref().map(|lease| lease.id),
            Some(LEASE),
            "hello page must carry original delivered lease id"
        );
        assert_eq!(
            page.leases[0].worker_id, host.rows[1].0,
            "hello page lease must name expected controller worker"
        );

        let mut noop = Context::from_waker(Waker::noop());
        let Poll::Ready(asked) = ask.as_mut().poll(&mut noop) else {
            panic!("delivered lease answer must remain readable");
        };
        let (placed, gave_up) = asked.place_saying(&req);
        assert_eq!(
            gave_up, None,
            "delivered controller pick must not fall back"
        );
        let placed = placed.expect("delivered lease places cleanly");
        assert_eq!(placed.profile, "controller");
        assert!(
            Arc::ptr_eq(&placed.worker, &host.workers[1]),
            "placement must use controller-picked worker"
        );
        drop(placed);
        old_peer
            .join_panicked_decide("decide send lease panic")
            .await;
    });
}

#[test]
fn normal_stream_end_resumes_first_pending_ask_panic_after_draining_handles() {
    block_paused_in_thread("normal stream end resumes first panic", || async {
        let grace = Peer::grace();
        let mut peer = Peer::patient(8);
        drop(peer.redial_speaking(8, 3));
        peer.read_hello().await;
        let mut counts = peer.link.serving_bounds();
        assert_eq!(counts.borrow_and_update().0, 0);
        let host = Host::of(holding(true), 2, &peer);

        let req1 = PlaceRequest {
            request_id: Some("\u{2}"),
            ..host.request()
        };
        let req2 = PlaceRequest {
            request_id: Some("\u{3}"),
            ..host.request()
        };
        let p_ask1 = Arc::new(PanicWaker {
            msg: "normal end pending ask panic",
            ran: AtomicBool::new(false),
        });
        let check_ask2 = Arc::new(CheckUnlockedWaker {
            link: host.link.clone(),
            woke: AtomicBool::new(false),
            stands: AtomicBool::new(true),
        });
        let waker_ask1 = Waker::from(Arc::clone(&p_ask1));
        let waker_ask2 = Waker::from(Arc::clone(&check_ask2));
        let mut cx_ask1 = Context::from_waker(&waker_ask1);
        let mut cx_ask2 = Context::from_waker(&waker_ask2);
        let mut ask1 = pin!(host
            .engine
            .place_asked(&host.link, &host.objects, &req1, PATIENCE));
        let mut ask2 = pin!(host
            .engine
            .place_asked(&host.link, &host.objects, &req2, PATIENCE));
        assert!(ask1.as_mut().poll(&mut cx_ask1).is_pending());
        assert!(ask2.as_mut().poll(&mut cx_ask2).is_pending());
        assert!(peer.requests.next().await.is_some());
        assert!(peer.requests.next().await.is_some());

        let p_closed = Arc::new(PanicWaker {
            msg: "normal end closed panic",
            ran: AtomicBool::new(false),
        });
        let waker_closed = Waker::from(Arc::clone(&p_closed));
        let mut cx_closed = Context::from_waker(&waker_closed);
        let mut closed = pin!(host.link.closed());
        assert!(closed.as_mut().poll(&mut cx_closed).is_pending());

        peer.close_controller();
        for _ in 0..64 {
            if !host.link.stands() {
                break;
            }
            tokio::task::yield_now().await;
        }
        assert!(
            !host.link.stands(),
            "normal stream end closes session before resuming first panic"
        );
        timeout(Duration::from_millis(10), host.link.closed())
            .await
            .expect("closed signal ready after draining all handles");
        assert!(matches!(
            host.link.ended().as_deref(),
            Some(Error::Status(_))
        ));
        assert!(p_ask1.ran.load(Ordering::SeqCst));
        assert!(check_ask2.woke.load(Ordering::SeqCst));
        assert!(
            !check_ask2.stands.load(Ordering::SeqCst),
            "Shared::state unlocked and closed during pending ask drop"
        );
        assert!(p_closed.ran.load(Ordering::SeqCst));

        let mut noop = Context::from_waker(Waker::noop());
        let Poll::Ready(a1) = ask1.as_mut().poll(&mut noop) else {
            panic!("first pending ask must resolve as ended");
        };
        assert!(matches!(a1.unavailable(), Some(Unavailable::Ended)));
        let Poll::Ready(a2) = ask2.as_mut().poll(&mut noop) else {
            panic!("second pending ask must resolve as ended");
        };
        assert!(matches!(a2.unavailable(), Some(Unavailable::Ended)));
        assert_eq!(closed.as_mut().poll(&mut noop), Poll::Ready(()));
        assert!(
            timeout(Duration::from_millis(10), peer.reports.next())
                .await
                .expect("reports stream closes")
                .is_none(),
            "reports handle must be drained"
        );
        assert!(
            timeout(Duration::from_millis(10), peer.requests.next())
                .await
                .expect("requests stream closes")
                .is_none(),
            "requests handle must be drained"
        );

        sleep(grace - Duration::from_millis(1)).await;
        assert_eq!(counts.borrow().0, 0);
        timeout(Duration::from_secs(1), counts.changed())
            .await
            .expect("grace fallback fires after normal stream end panic")
            .expect("watch stays open");
        assert_eq!(counts.borrow_and_update().0, 1);
        // A panicking closed() waker can skip the sibling reader's watch slot.
        peer.close_streams();
        peer.join_panicked_controller("normal end pending ask panic")
            .await;
    });

    block_in_thread(
        "Shared::end while unwinding contains all panics",
        || async {
            let mut peer = Peer::speaking(8, 3);
            peer.read_hello().await;
            let host = Host::of(holding(true), 2, &peer);
            let req = host.request();

            let p_ask = Arc::new(PanicWaker {
                msg: "unwind pending ask panic",
                ran: AtomicBool::new(false),
            });
            let waker_ask = Waker::from(Arc::clone(&p_ask));
            let mut cx_ask = Context::from_waker(&waker_ask);
            let mut ask = pin!(host
                .engine
                .place_asked(&host.link, &host.objects, &req, PATIENCE));
            assert!(ask.as_mut().poll(&mut cx_ask).is_pending());
            assert!(peer.requests.next().await.is_some());

            let p_closed = Arc::new(PanicWaker {
                msg: "unwind closed panic",
                ran: AtomicBool::new(false),
            });
            let waker_closed = Waker::from(Arc::clone(&p_closed));
            let mut cx_closed = Context::from_waker(&waker_closed);
            let mut closed = pin!(host.link.closed());
            assert!(closed.as_mut().poll(&mut cx_closed).is_pending());

            let outer = catch_unwind(AssertUnwindSafe(|| {
                let _guard = DropOnUnwind(Some(|| peer.end_now()));
                panic!("outer unwind");
            }))
            .expect_err("outer panic unwinds cleanly");
            assert_eq!(outer.downcast_ref::<&str>(), Some(&"outer unwind"));
            assert!(!host.link.stands());
            assert!(p_ask.ran.load(Ordering::SeqCst));
            assert!(p_closed.ran.load(Ordering::SeqCst));

            let mut noop = Context::from_waker(Waker::noop());
            let Poll::Ready(asked) = ask.as_mut().poll(&mut noop) else {
                panic!("pending ask must resolve as ended during unwind");
            };
            assert!(matches!(asked.unavailable(), Some(Unavailable::Ended)));
            assert_eq!(closed.as_mut().poll(&mut noop), Poll::Ready(()));
        },
    );
}
