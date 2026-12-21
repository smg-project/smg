use std::{
    any::Any,
    panic::{catch_unwind, panic_any, resume_unwind, AssertUnwindSafe},
    sync::{
        atomic::{AtomicBool, AtomicU32, Ordering},
        mpsc as std_mpsc,
    },
    task::Wake,
    thread,
};

use parking_lot::Mutex;
use tokio::{runtime::Builder, sync::Notify};

use super::*;
use crate::service::proto::Pick;

struct FnWaker<F: Fn() + Send + Sync> {
    ran: AtomicBool,
    done: Notify,
    f: F,
}

impl<F: Fn() + Send + Sync + 'static> Wake for FnWaker<F> {
    fn wake(self: Arc<Self>) {
        self.wake_by_ref();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.ran.store(true, Ordering::SeqCst);
        (self.f)();
        self.done.notify_one();
    }
}

fn fn_waker<F: Fn() + Send + Sync + 'static>(f: F) -> (Arc<FnWaker<F>>, Waker) {
    let state = Arc::new(FnWaker {
        ran: AtomicBool::new(false),
        done: Notify::new(),
        f,
    });
    let waker = Waker::from(Arc::clone(&state));
    (state, waker)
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

fn panic_waker(msg: &'static str) -> (Arc<PanicWaker>, Waker) {
    let state = Arc::new(PanicWaker {
        msg,
        ran: AtomicBool::new(false),
    });
    let waker = Waker::from(Arc::clone(&state));
    (state, waker)
}

fn run_bounded(what: &'static str, body: impl FnOnce() + Send + 'static) {
    let (done_tx, done_rx) = std_mpsc::channel();
    let runner = thread::spawn(move || {
        body();
        let _ = done_tx.send(());
    });
    match done_rx.recv_timeout(WAIT) {
        Ok(()) | Err(std_mpsc::RecvTimeoutError::Disconnected) => {}
        Err(std_mpsc::RecvTimeoutError::Timeout) => {
            panic!("{what} deadlocked re-entering Shared::state");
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

fn picked_single(lease: u64, worker: u64) -> decide_answer::Answer {
    decide_answer::Answer::Decision(Decision {
        leases: vec![Lease {
            id: lease,
            side: Side::Single.into(),
            dispatch_ttl_ms: 10_000,
            ..Lease::default()
        }],
        outcome: Some(decision::Outcome::Pick(Pick {
            targets: vec![Target {
                id: worker,
                dp_rank: 0,
                pair: None,
            }],
        })),
        ..Decision::default()
    })
}

fn queued_ticket(ticket: u64) -> decide_answer::Answer {
    decide_answer::Answer::Decision(Decision {
        outcome: Some(decision::Outcome::Queue(Queue {
            ticket,
            max_wait_micros: 1_000_000,
            ..Queue::default()
        })),
        ..Decision::default()
    })
}

fn spec_push(generation: u64, body: &[u8]) -> controller_frame::Frame {
    controller_frame::Frame::Spec(SpecPush {
        generation,
        document: body.to_vec(),
        format: "yaml".to_owned(),
        ..SpecPush::default()
    })
}

fn panic_str(payload: &(dyn Any + Send)) -> Option<&str> {
    payload
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
}

#[test]
fn read_decide_releases_state_lock_before_sending_answer_and_preserves_bookkeeping() {
    block_in_thread("read_decide lease delivery", || async {
        let mut peer = Peer::speaking(8, 3);
        peer.read_hello().await;
        let link = peer.link.clone();

        let stands = Arc::new(AtomicBool::new(false));
        let had_mark = Arc::new(AtomicBool::new(false));
        let (stands_w, mark_w, link_w) = (Arc::clone(&stands), Arc::clone(&had_mark), link.clone());
        let (w_state, waker) = fn_waker(move || {
            stands_w.store(link_w.stands(), Ordering::SeqCst);
            mark_w.store(link_w.waits_put_out(77).is_some(), Ordering::SeqCst);
            link_w.lets_go_with(999, gone(999));
        });

        let mut ask = pin!(link.ask(request(1), WAIT));
        assert!(ask
            .as_mut()
            .poll(&mut Context::from_waker(&waker))
            .is_pending());
        let _ = within(peer.requests.next()).await.expect("ask sent");

        peer.answer(1, WELCOME_TERM, picked_single(77, 70));
        within(w_state.done.notified()).await;
        let (got, _) = within(ask).await.expect("decision delivered");
        assert_eq!(got.leases[0].id, 77);
        assert!(w_state.ran.load(Ordering::SeqCst));
        assert!(stands.load(Ordering::SeqCst));
        assert!(
            had_mark.load(Ordering::SeqCst),
            "lease must be entered before waking asker"
        );
        assert!(link.shared.state().leases.contains_key(&77));
        let report = within(peer.reports.next())
            .await
            .expect("waker frame queued");
        assert_eq!(report.frame, Some(gone(999)));

        // Ticket delivery: hello.resume must already be false inside the synchronous waker.
        let hello_resume = Arc::new(Mutex::new(None));
        let (resume_w, link_w) = (Arc::clone(&hello_resume), link.clone());
        let (w_ticket, waker_ticket) = fn_waker(move || {
            let frames = link_w.shared.hello(GATEWAY, WELCOME_TERM, 3);
            if let Some(gateway_frame::Frame::Hello(hello)) =
                frames.first().and_then(|f| f.frame.as_ref())
            {
                *resume_w.lock() = Some(hello.resume);
            }
        });
        let mut ask2 = pin!(link.ask(request(2), WAIT));
        assert!(ask2
            .as_mut()
            .poll(&mut Context::from_waker(&waker_ticket))
            .is_pending());
        let _ = within(peer.requests.next()).await.expect("second ask sent");

        peer.answer(2, WELCOME_TERM, queued_ticket(55));
        within(w_ticket.done.notified()).await;
        let _ = within(ask2).await.expect("ticket delivered");
        assert!(w_ticket.ran.load(Ordering::SeqCst));
        assert_eq!(
            *hello_resume.lock(),
            Some(false),
            "unfiled ticket must be recorded before waking asker"
        );

        // Busy delivery must also run with Shared::state unlocked.
        let busy_stands = Arc::new(AtomicBool::new(false));
        let (busy_w, link_w) = (Arc::clone(&busy_stands), link.clone());
        let (w_busy, waker_busy) = fn_waker(move || {
            busy_w.store(link_w.stands(), Ordering::SeqCst);
        });
        let mut ask3 = pin!(link.ask(request(3), WAIT));
        assert!(ask3
            .as_mut()
            .poll(&mut Context::from_waker(&waker_busy))
            .is_pending());
        let _ = within(peer.requests.next()).await.expect("third ask sent");

        peer.answer(
            3,
            WELCOME_TERM,
            decide_answer::Answer::Busy(Busy::default()),
        );
        within(w_busy.done.notified()).await;
        assert!(matches!(
            within(ask3).await,
            Err(DecisionUnavailable::Busy(_))
        ));
        assert!(w_busy.ran.load(Ordering::SeqCst));
        assert!(busy_stands.load(Ordering::SeqCst));
    });
}

#[test]
fn read_decide_closed_receiver_and_waker_completion_preserve_lease_bookkeeping() {
    block_in_thread(
        "read_decide closed receiver and waker completion",
        || async {
            let mut peer = Peer::speaking(8, 3);
            peer.read_hello().await;
            let link = peer.link.clone();
            let session = link.session().expect("session stands");

            // Receiver closed before read_decide locks state must not enter lease/ticket and releases once.
            let mut pending = link
                .shared
                .begin(request(1), None, 0)
                .expect("pending ask queued");
            let _ = within(peer.requests.next()).await.expect("ask sent");
            pending.answer.close();

            link.shared.read_decide(
                session,
                DecideAnswer {
                    request_id: vec![1],
                    term: WELCOME_TERM,
                    answer: Some(picked_single(88, 70)),
                    encode: None,
                },
            );
            assert!(
                !link.shared.state().leases.contains_key(&88),
                "closed receiver must not record lease"
            );
            drop(pending);
            assert!(
                link.shared
                    .state()
                    .open
                    .as_ref()
                    .expect("open")
                    .pending
                    .is_empty(),
                "pending entry cleaned up on Pending::drop"
            );
            let released = within(peer.reports.next())
                .await
                .expect("late decision released");
            assert_eq!(
                released.frame,
                Some(release(88, Side::Single, released::Reason::LateDecision))
            );
            assert!(
                poll(pin!(peer.reports.next())).is_pending(),
                "late decision must be released exactly once"
            );

            let mut pending_ticket = link
                .shared
                .begin(request(3), None, 0)
                .expect("pending ticket ask queued");
            let _ = within(peer.requests.next()).await.expect("ticket ask sent");
            pending_ticket.answer.close();
            link.shared.read_decide(
                session,
                DecideAnswer {
                    request_id: vec![3],
                    term: WELCOME_TERM,
                    answer: Some(queued_ticket(89)),
                    encode: None,
                },
            );
            assert!(
                link.shared.state().unfiled.is_empty(),
                "closed receiver must not record unfiled ticket"
            );
            drop(pending_ticket);
            let released_ticket = within(peer.reports.next())
                .await
                .expect("late ticket released");
            assert_eq!(
                released_ticket.frame,
                Some(gateway_frame::Frame::Released(Released {
                    what: Some(released::What::Ticket(89)),
                    reason: released::Reason::LateDecision.into(),
                    side: Side::Unspecified.into(),
                }))
            );
            assert!(
                poll(pin!(peer.reports.next())).is_pending(),
                "late ticket must be released exactly once"
            );

            // Synchronous waker reporting Completed(91) must see entered lease and remove it cleanly.
            let link_w = link.clone();
            let (w_done, waker_done) = fn_waker(move || {
                link_w.queue_frame(completed(91));
            });
            let mut ask = pin!(link.ask(request(2), WAIT));
            assert!(ask
                .as_mut()
                .poll(&mut Context::from_waker(&waker_done))
                .is_pending());
            let _ = within(peer.requests.next()).await.expect("second ask sent");

            peer.answer(2, WELCOME_TERM, picked_single(91, 70));
            within(w_done.done.notified()).await;
            let _ = within(ask).await.expect("decision delivered");
            assert!(w_done.ran.load(Ordering::SeqCst));
            assert!(
                !link.shared.state().leases.contains_key(&91),
                "completed lease reported inside waker must not linger as zombie"
            );
            let report = within(peer.reports.next()).await.expect("completed report");
            assert_eq!(report.frame, Some(completed(91)));
        },
    );
}

#[test]
fn read_session_gateways_and_spec_sends_release_state_lock() {
    block_in_thread("read_session gateways and spec sends", || async {
        let mut peer = Peer::patient(1);
        peer.read_hello().await;
        let link = peer.link.clone();

        let mut counts = link.gateways();
        let mut pushes = link.spec_pushes();

        let count_stands = Arc::new(AtomicBool::new(false));
        let count_seen = Arc::new(AtomicU32::new(0));
        let (cs_w, cv_w, link_w) = (
            Arc::clone(&count_stands),
            Arc::clone(&count_seen),
            link.clone(),
        );
        let (w_count, waker_count) = fn_waker(move || {
            cs_w.store(link_w.stands(), Ordering::SeqCst);
            cv_w.store(*link_w.gateways().borrow(), Ordering::SeqCst);
            link_w.lets_go_with(101, gone(101));
        });

        let spec_stands = Arc::new(AtomicBool::new(false));
        let spec_seen_count = Arc::new(AtomicU32::new(0));
        let (ss_w, sc_w, link_w) = (
            Arc::clone(&spec_stands),
            Arc::clone(&spec_seen_count),
            link.clone(),
        );
        let (w_spec, waker_spec) = fn_waker(move || {
            ss_w.store(link_w.stands(), Ordering::SeqCst);
            sc_w.store(*link_w.gateways().borrow(), Ordering::SeqCst);
            link_w.spec_ack(7, Ok(()));
        });

        {
            let mut next_count = pin!(counts.changed());
            let mut next_push = pin!(pushes.next());
            assert!(next_count
                .as_mut()
                .poll(&mut Context::from_waker(&waker_count))
                .is_pending());
            assert!(next_push
                .as_mut()
                .poll(&mut Context::from_waker(&waker_spec))
                .is_pending());

            peer.counting(WELCOME_TERM, 3, Some(spec_push(7, b"v1")));
            within(w_count.done.notified()).await;
            within(w_spec.done.notified()).await;

            within(next_count).await.expect("count change delivered");
            let push = within(next_push).await.expect("spec push delivered");
            assert_eq!(push.generation, 7);
        }
        assert_eq!(*counts.borrow_and_update(), 3);

        assert!(w_count.ran.load(Ordering::SeqCst));
        assert!(count_stands.load(Ordering::SeqCst));
        assert_eq!(count_seen.load(Ordering::SeqCst), 3);

        assert!(w_spec.ran.load(Ordering::SeqCst));
        assert!(spec_stands.load(Ordering::SeqCst));
        assert_eq!(
            spec_seen_count.load(Ordering::SeqCst),
            3,
            "gateway count must publish before spec push"
        );

        let first = within(peer.reports.next()).await.expect("first report");
        let second = within(peer.reports.next()).await.expect("second report");
        assert_eq!(first.frame, Some(gone(101)));
        assert_eq!(
            second.frame,
            Some(gateway_frame::Frame::SpecAck(SpecAck {
                generation: 7,
                accepted: true,
                error: String::new(),
            }))
        );
    });
}

#[test]
fn welcomed_and_alone_release_state_lock_before_publishing_gateways() {
    block_in_thread("Shared::welcomed gateways send", || async {
        let link = Link::idle();
        let mut counts = link.gateways();
        let seen_floor = Arc::new(AtomicU32::new(0));
        let seen_count = Arc::new(AtomicU32::new(0));
        let (fl_w, ct_w, link_w) = (
            Arc::clone(&seen_floor),
            Arc::clone(&seen_count),
            link.clone(),
        );
        let (w_state, waker) = fn_waker(move || {
            let floor = u32::try_from(link_w.term_floor()).expect("small term");
            fl_w.store(floor, Ordering::SeqCst);
            ct_w.store(*link_w.gateways().borrow(), Ordering::SeqCst);
        });
        {
            let mut changed = pin!(counts.changed());
            assert!(changed
                .as_mut()
                .poll(&mut Context::from_waker(&waker))
                .is_pending());

            let seat = seated(&link);
            link.shared
                .welcomed(seat.session(), WELCOME_TERM, Some(4), &[]);
            drop(seat);

            assert!(w_state.ran.load(Ordering::SeqCst));
            assert_eq!(seen_floor.load(Ordering::SeqCst), 4);
            assert_eq!(seen_count.load(Ordering::SeqCst), 4);
            within(changed).await.expect("welcomed count observed");
        }
        assert_eq!(*counts.borrow_and_update(), 4);

        // Older controller welcome (None) resets count to 1 outside Shared::state.
        let seen_alone = Arc::new(AtomicU32::new(0));
        let (al_w, link_w) = (Arc::clone(&seen_alone), link.clone());
        let (w_old, waker_old) = fn_waker(move || {
            let _ = link_w.stands();
            al_w.store(*link_w.gateways().borrow(), Ordering::SeqCst);
        });
        {
            let mut changed_old = pin!(counts.changed());
            assert!(changed_old
                .as_mut()
                .poll(&mut Context::from_waker(&waker_old))
                .is_pending());
            let seat2 = seated(&link);
            link.shared
                .welcomed(seat2.session(), WELCOME_TERM + 1, None, &[]);
            drop(seat2);
            assert!(w_old.ran.load(Ordering::SeqCst));
            assert_eq!(seen_alone.load(Ordering::SeqCst), 1);
            within(changed_old).await.expect("older welcome observed");
        }
        assert_eq!(*counts.borrow_and_update(), 1);
    });

    block_paused_in_thread("Shared::alone gateways send", || async {
        let mut peer = Peer::patient(1);
        peer.read_hello().await;
        let link = peer.link.clone();
        let mut counts = link.gateways();

        let stands = Arc::new(AtomicBool::new(true));
        let seen = Arc::new(AtomicU32::new(0));
        let (st_w, ct_w, link_w) = (Arc::clone(&stands), Arc::clone(&seen), link.clone());
        let (w_alone, waker_alone) = fn_waker(move || {
            st_w.store(link_w.stands(), Ordering::SeqCst);
            ct_w.store(*link_w.gateways().borrow(), Ordering::SeqCst);
        });
        {
            let mut changed = pin!(counts.changed());
            assert!(changed
                .as_mut()
                .poll(&mut Context::from_waker(&waker_alone))
                .is_pending());

            peer.end_session().await;
            tokio::time::sleep(GRACE).await;
            within(w_alone.done.notified()).await;
            within(changed).await.expect("grace fallback woke reader");
        }
        assert_eq!(*counts.borrow_and_update(), 1);
        assert!(w_alone.ran.load(Ordering::SeqCst));
        assert!(!stands.load(Ordering::SeqCst));
        assert_eq!(seen.load(Ordering::SeqCst), 1);
    });
}

#[test]
fn read_session_combined_gateways_and_shutdown_or_panics_preserve_invariants() {
    block_in_thread("gateways plus NotLeader closes before waking", || async {
        let mut peer = Peer::patient(1);
        peer.read_hello().await;
        let link = peer.link.clone();
        let mut counts = link.gateways();

        let stands = Arc::new(AtomicBool::new(true));
        let (st_w, link_w) = (Arc::clone(&stands), link.clone());
        let (w_state, waker) = fn_waker(move || {
            st_w.store(link_w.stands(), Ordering::SeqCst);
        });
        {
            let mut changed = pin!(counts.changed());
            assert!(changed
                .as_mut()
                .poll(&mut Context::from_waker(&waker))
                .is_pending());

            peer.counting(
                WELCOME_TERM,
                5,
                Some(controller_frame::Frame::NotLeader(NotLeader {
                    leader_address: "other".to_owned(),
                    ..NotLeader::default()
                })),
            );
            within(w_state.done.notified()).await;
            within(changed).await.expect("count updated");
        }
        within(link.closed()).await;
        assert_eq!(*counts.borrow_and_update(), 5);
        assert!(w_state.ran.load(Ordering::SeqCst));
        assert!(!stands.load(Ordering::SeqCst));
        assert!(matches!(
            link.ended().as_deref(),
            Some(Error::NotLeader(addr)) if addr == "other"
        ));
    });

    block_in_thread(
        "panicking gateways and spec wakers both publish and isolate",
        || async {
            let mut peer = Peer::patient(1);
            peer.read_hello().await;
            let link = peer.link.clone();
            let mut counts = link.gateways();
            let mut pushes = link.spec_pushes();

            let (p_count, w_count) = panic_waker("gateways waker panic");
            let (p_spec, w_spec) = panic_waker("spec waker panic");
            let mut next_count = pin!(counts.changed());
            let mut next_push = pin!(pushes.next());
            assert!(next_count
                .as_mut()
                .poll(&mut Context::from_waker(&w_count))
                .is_pending());
            assert!(next_push
                .as_mut()
                .poll(&mut Context::from_waker(&w_spec))
                .is_pending());

            peer.counting(WELCOME_TERM, 6, Some(spec_push(11, b"v2")));
            within(link.closed()).await;

            assert!(p_count.ran.load(Ordering::SeqCst));
            assert!(p_spec.ran.load(Ordering::SeqCst));
            assert_eq!(*link.gateways().borrow(), 6);
            let push = within(next_push)
                .await
                .expect("spec push must still publish after gateways panic");
            assert_eq!(push.generation, 11);
            assert!(matches!(link.ended().as_deref(), Some(Error::LinkEnded)));
            peer.join_panicked_controller("gateways waker panic").await;
        },
    );

    block_in_thread(
        "panicking gateways on NotLeader keeps NotLeader cause",
        || async {
            let mut peer = Peer::patient(1);
            peer.read_hello().await;
            let link = peer.link.clone();
            let mut counts = link.gateways();

            let (p_count, w_count) = panic_waker("not-leader gateways panic");
            let mut next_count = pin!(counts.changed());
            assert!(next_count
                .as_mut()
                .poll(&mut Context::from_waker(&w_count))
                .is_pending());

            peer.counting(
                WELCOME_TERM,
                7,
                Some(controller_frame::Frame::NotLeader(NotLeader {
                    leader_address: "leader-2".to_owned(),
                    ..NotLeader::default()
                })),
            );
            within(link.closed()).await;

            assert!(p_count.ran.load(Ordering::SeqCst));
            assert_eq!(*link.gateways().borrow(), 7);
            assert!(matches!(
                link.ended().as_deref(),
                Some(Error::NotLeader(addr)) if addr == "leader-2"
            ));
            peer.join_panicked_controller("not-leader gateways panic")
                .await;
        },
    );
}

#[test]
fn reentrant_newer_gateways_and_spec_updates_preserve_latest_order() {
    block_in_thread("reentrant newer gateways and spec ordering", || async {
        let mut peer = Peer::patient(1);
        peer.read_hello().await;
        let link = peer.link.clone();
        let session = link.session().expect("session stands");
        let mut counts = link.gateways();
        let mut pushes = link.spec_pushes();

        // Re-entrant newer gateway count inside count waker must not be overwritten by outer send.
        let link_w = link.clone();
        let (w_count, waker_count) = fn_waker(move || {
            link_w.shared.read_session(
                session,
                ControllerFrame {
                    term: WELCOME_TERM,
                    gateways: Some(5),
                    ..ControllerFrame::default()
                },
            );
        });
        {
            let mut next_count = pin!(counts.changed());
            assert!(next_count
                .as_mut()
                .poll(&mut Context::from_waker(&waker_count))
                .is_pending());
            link.shared.read_session(
                session,
                ControllerFrame {
                    term: WELCOME_TERM,
                    gateways: Some(3),
                    ..ControllerFrame::default()
                },
            );
            assert!(w_count.ran.load(Ordering::SeqCst));
        }
        assert_eq!(*link.gateways().borrow(), 5);

        // Re-entrant newer spec push inside spec waker must not be overwritten by outer send.
        let link_w = link.clone();
        let (w_spec, waker_spec) = fn_waker(move || {
            link_w.shared.read_session(
                session,
                ControllerFrame {
                    term: WELCOME_TERM,
                    frame: Some(spec_push(8, b"newer")),
                    ..ControllerFrame::default()
                },
            );
        });
        {
            let mut next_push = pin!(pushes.next());
            assert!(next_push
                .as_mut()
                .poll(&mut Context::from_waker(&waker_spec))
                .is_pending());
            link.shared.read_session(
                session,
                ControllerFrame {
                    term: WELCOME_TERM,
                    frame: Some(spec_push(7, b"older")),
                    ..ControllerFrame::default()
                },
            );
            assert!(w_spec.ran.load(Ordering::SeqCst));
            let got = within(next_push).await.expect("latest spec push");
            assert_eq!(got.generation, 8);
            assert_eq!(got.document, b"newer");
        }

        // Two distinct SpecPush frames with identical contents must still wake readers.
        let mut next_dup = pin!(pushes.next());
        assert!(poll(next_dup.as_mut()).is_pending());
        link.shared.read_session(
            session,
            ControllerFrame {
                term: WELCOME_TERM,
                frame: Some(spec_push(8, b"newer")),
                ..ControllerFrame::default()
            },
        );
        let dup = within(next_dup).await.expect("identical repeat push wakes");
        assert_eq!(dup.generation, 8);
    });
}

#[test]
fn direct_read_session_unwind_contains_secondary_panics() {
    block_in_thread("direct read_session unwind containment", || async {
        let mut peer = Peer::patient(1);
        peer.read_hello().await;
        let link = peer.link.clone();
        let session = link.session().expect("session stands");
        let mut counts = link.gateways();
        let mut pushes = link.spec_pushes();

        let (p_count, w_count) = panic_waker("direct gateways panic");
        let (p_spec, w_spec) = panic_waker("direct spec panic");
        let mut next_count = pin!(counts.changed());
        let mut next_push = pin!(pushes.next());
        assert!(next_count
            .as_mut()
            .poll(&mut Context::from_waker(&w_count))
            .is_pending());
        assert!(next_push
            .as_mut()
            .poll(&mut Context::from_waker(&w_spec))
            .is_pending());

        let err = catch_unwind(AssertUnwindSafe(|| {
            link.shared.read_session(
                session,
                ControllerFrame {
                    term: WELCOME_TERM,
                    gateways: Some(9),
                    frame: Some(spec_push(12, b"v3")),
                    ..ControllerFrame::default()
                },
            );
        }))
        .expect_err("first panic must resume");
        assert_eq!(panic_str(err.as_ref()), Some("direct gateways panic"));
        assert!(p_count.ran.load(Ordering::SeqCst));
        assert!(p_spec.ran.load(Ordering::SeqCst));
        assert_eq!(*link.gateways().borrow(), 9);
        assert_eq!(
            within(next_push).await.expect("spec published").generation,
            12
        );
    });
}
