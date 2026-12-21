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
use tokio::{runtime::Builder, sync::mpsc::unbounded_channel, task::yield_now};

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
        let mut document = admitting("enforce");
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

            yield_now().await;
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
