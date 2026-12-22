use std::{
    any::Any,
    panic::{catch_unwind, panic_any, AssertUnwindSafe},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    task::Wake,
};

use parking_lot::Mutex;
use rustc_hash::FxHashMap;

use super::*;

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

struct HookWaker<F: Fn() + Send + Sync> {
    ran: AtomicBool,
    f: F,
}

impl<F: Fn() + Send + Sync + 'static> Wake for HookWaker<F> {
    fn wake(self: Arc<Self>) {
        self.wake_by_ref();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.ran.store(true, Ordering::SeqCst);
        (self.f)();
    }
}

fn hook_waker<F: Fn() + Send + Sync + 'static>(f: F) -> (Arc<HookWaker<F>>, Waker) {
    let state = Arc::new(HookWaker {
        ran: AtomicBool::new(false),
        f,
    });
    let waker = Waker::from(Arc::clone(&state));
    (state, waker)
}

fn panic_str(payload: &(dyn Any + Send)) -> Option<&str> {
    payload
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
}

fn poll_dyn<F: Future + ?Sized>(future: Pin<&mut F>) -> Poll<F::Output> {
    future.poll(&mut Context::from_waker(Waker::noop()))
}

struct ArmPending {
    waker: Arc<PanicWaker>,
    wait: Pin<Box<dyn Future<Output = Result<Delivered, oneshot::error::RecvError>>>>,
    _pending: Pending<Arc<Shared>>,
}

fn arm_pending_ask(link: &Link, id: u8, msg: &'static str) -> ArmPending {
    let mut pending = link
        .shared
        .begin_kept(request(id), None, 0)
        .expect("pending ask queued");
    let (sender, mut receiver) = oneshot::channel();
    mem::swap(&mut pending.answer, &mut receiver);
    // Keep the original receiver inside `wait` while `pending` holds a closed channel so
    // `Pending::drop` cannot observe an unconsumed answer.
    drop(sender);
    let (waker, raw) = panic_waker(msg);
    let mut wait: Pin<Box<dyn Future<Output = Result<Delivered, oneshot::error::RecvError>>>> =
        Box::pin(receiver);
    assert!(
        wait.as_mut()
            .poll(&mut Context::from_waker(&raw))
            .is_pending(),
        "pending ask must register its panicking waker"
    );
    ArmPending {
        waker,
        wait,
        _pending: pending,
    }
}

struct ArmStop {
    waker: Arc<PanicWaker>,
    wait: Pin<Box<dyn Future<Output = Result<(), watch::error::RecvError>>>>,
}

fn arm_stop(link: &Link, msg: &'static str) -> ArmStop {
    let mut stopped = link.session_end();
    let (waker, raw) = panic_waker(msg);
    let mut wait: Pin<Box<dyn Future<Output = Result<(), watch::error::RecvError>>>> =
        Box::pin(async move { stopped.changed().await });
    assert!(
        wait.as_mut()
            .poll(&mut Context::from_waker(&raw))
            .is_pending(),
        "session_end watcher must register its panicking waker"
    );
    ArmStop { waker, wait }
}

struct ExtraSeated {
    open: Open,
    requests_waker: Arc<PanicWaker>,
    requests_wait: Pin<Box<dyn Future<Output = Option<DecideRequest>>>>,
    stop_waker: Arc<PanicWaker>,
    stop_wait: Pin<Box<dyn Future<Output = Result<(), watch::error::RecvError>>>>,
}

fn make_extra_seated(requests_msg: &'static str, stop_msg: &'static str) -> ExtraSeated {
    let (reports, _reports_rx) = mpsc::channel(1);
    let (requests, mut requests_rx) = mpsc::unbounded_channel();
    let (stop, mut stopped) = watch::channel(());

    let (requests_waker, w_req) = panic_waker(requests_msg);
    let mut requests_wait: Pin<Box<dyn Future<Output = Option<DecideRequest>>>> =
        Box::pin(async move { requests_rx.recv().await });
    assert!(
        requests_wait
            .as_mut()
            .poll(&mut Context::from_waker(&w_req))
            .is_pending(),
        "extra seated requests stream must register its panicking waker"
    );

    let (stop_waker, w_stop) = panic_waker(stop_msg);
    let mut stop_wait: Pin<Box<dyn Future<Output = Result<(), watch::error::RecvError>>>> =
        Box::pin(async move { stopped.changed().await });
    assert!(
        stop_wait
            .as_mut()
            .poll(&mut Context::from_waker(&w_stop))
            .is_pending(),
        "extra seated stop watcher must register its panicking waker"
    );

    let open = Open {
        stub: stub(Endpoint::from_static(NOWHERE)),
        reports,
        unread: None,
        requests,
        credit: 0,
        pending: FxHashMap::default(),
        _stop: stop,
        retired: Marks::default(),
    };
    ExtraSeated {
        open,
        requests_waker,
        requests_wait,
        stop_waker,
        stop_wait,
    }
}

fn fill_report_queue(link: &Link) {
    for _ in 0..FRAME_QUEUE {
        link.queue_frame(gone(7));
    }
}

type BoxedUnitFuture = Pin<Box<dyn Future<Output = ()> + Send>>;

#[tokio::test]
async fn seat_redial_over_open_contains_pending_and_stop_panics_and_unseats_new_session() {
    let mut peer = Peer::patient(4);
    peer.read_hello().await;
    let link = peer.link.clone();

    let mut pending = link
        .shared
        .begin_kept(request(1), None, 0)
        .expect("pending ask queued");
    let (dummy_tx, mut receiver) = oneshot::channel();
    mem::swap(&mut pending.answer, &mut receiver);
    drop(dummy_tx);

    let new_stop_wait: Arc<Mutex<Option<BoxedUnitFuture>>> = Arc::new(Mutex::new(None));
    let (new_stop_waker, new_stop_raw) = panic_waker("new seated stop panic");
    let link_for_hook = link.clone();
    let new_stop_slot = Arc::clone(&new_stop_wait);
    let (old_ask_waker, old_ask_raw) = hook_waker(move || {
        // `Shared::seat` already installed the new session's `stopped` watch before dropping
        // `before`, so `session_end()` observes the newly seated session.
        let mut stopped = link_for_hook.session_end();
        let mut wait: BoxedUnitFuture = Box::pin(async move {
            let _ = stopped.changed().await;
        });
        assert!(
            wait.as_mut()
                .poll(&mut Context::from_waker(&new_stop_raw))
                .is_pending(),
            "new session_end watcher must register its panicking waker before unwind"
        );
        *new_stop_slot.lock() = Some(wait);
        panic_any("seat old pending ask panic");
    });

    let mut ask_wait = pin!(receiver);
    assert!(
        ask_wait
            .as_mut()
            .poll(&mut Context::from_waker(&old_ask_raw))
            .is_pending(),
        "old pending ask must register its hook waker"
    );
    let mut old_stop = arm_stop(&link, "seat old stop panic");

    let err = catch_unwind(AssertUnwindSafe(|| {
        let (report, _reports) = mpsc::channel(FRAME_QUEUE);
        let (request_tx, _request_rx) = mpsc::unbounded_channel();
        let _ = link.shared.seat(
            stub(Endpoint::from_static(NOWHERE)),
            LEADER_TERM,
            report,
            request_tx,
        );
    }))
    .expect_err("first panic from replaced session must resume");

    assert_eq!(
        panic_str(err.as_ref()),
        Some("seat old pending ask panic"),
        "seat must resume the first panic from the replaced session"
    );
    assert!(
        old_ask_waker.ran.load(Ordering::SeqCst),
        "old pending ask waker must run"
    );
    assert!(
        old_stop.waker.ran.load(Ordering::SeqCst),
        "old stop waker must run under containment"
    );
    assert!(
        new_stop_waker.ran.load(Ordering::SeqCst),
        "SessionPlace::drop must unseat the newly seated session and contain its waker panic"
    );
    assert!(!link.stands(), "old standing session must be closed");
    assert!(
        link.shared.state().seated.is_none(),
        "newly seated session must not remain orphaned after seat unwinds"
    );
    assert!(matches!(link.ended().as_deref(), Some(Error::Redialed)));
    assert!(matches!(
        poll_dyn(old_stop.wait.as_mut()),
        Poll::Ready(Err(_))
    ));
    let mut new_wait = new_stop_wait
        .lock()
        .take()
        .expect("hook registered new session stop watcher");
    assert!(
        poll_dyn(new_wait.as_mut()).is_ready(),
        "newly seated session stop channel must be closed by SessionPlace::drop"
    );

    drop(pending);
    drop(peer.redial(1));
    assert!(link.stands(), "link must recover on a subsequent redial");
}

#[tokio::test]
async fn seat_over_both_open_and_seated_contains_second_open_panic_and_unseats_new_session() {
    let mut peer = Peer::patient(4);
    peer.read_hello().await;
    let link = peer.link.clone();

    let mut open_ask = arm_pending_ask(&link, 1, "seat pair open ask panic");
    let mut open_stop = arm_stop(&link, "seat pair open stop panic");
    let mut extra = make_extra_seated("seat pair seated req panic", "seat pair seated stop panic");
    link.shared.state().seated = Some(extra.open);

    let err = catch_unwind(AssertUnwindSafe(|| {
        let (report, _reports) = mpsc::channel(FRAME_QUEUE);
        let (request_tx, _request_rx) = mpsc::unbounded_channel();
        let _ = link.shared.seat(
            stub(Endpoint::from_static(NOWHERE)),
            LEADER_TERM,
            report,
            request_tx,
        );
    }))
    .expect_err("first panic across replaced open and seated sessions must resume");

    assert_eq!(
        panic_str(err.as_ref()),
        Some("seat pair open ask panic"),
        "seat must resume the first panic from before.0"
    );
    assert!(open_ask.waker.ran.load(Ordering::SeqCst));
    assert!(open_stop.waker.ran.load(Ordering::SeqCst));
    assert!(extra.requests_waker.ran.load(Ordering::SeqCst));
    assert!(extra.stop_waker.ran.load(Ordering::SeqCst));
    assert!(link.shared.state().open.is_none());
    assert!(link.shared.state().seated.is_none());
    assert!(matches!(
        poll_dyn(open_ask.wait.as_mut()),
        Poll::Ready(Err(_))
    ));
    assert!(matches!(
        poll_dyn(open_stop.wait.as_mut()),
        Poll::Ready(Err(_))
    ));
    assert_eq!(poll_dyn(extra.requests_wait.as_mut()), Poll::Ready(None));
    assert!(matches!(
        poll_dyn(extra.stop_wait.as_mut()),
        Poll::Ready(Err(_))
    ));
}

#[tokio::test]
async fn unseat_normal_drop_contains_secondary_panicking_waker() {
    let link = Link::idle();
    let (seat, mut frames) = opening(&link);
    let hello = within(frames.next()).await;
    assert!(hello.is_some(), "opening stream starts with Hello");

    let (reports_waker, w_reports) = panic_waker("unseat reports panic");
    let mut next_frame = pin!(frames.next());
    assert!(
        next_frame
            .as_mut()
            .poll(&mut Context::from_waker(&w_reports))
            .is_pending(),
        "Unread stream must register its panicking waker on seated.unread"
    );
    let mut stop = arm_stop(&link, "unseat stop panic");

    let err = catch_unwind(AssertUnwindSafe(|| drop(seat)))
        .expect_err("first waker panic from unseat must resume");

    assert_eq!(
        panic_str(err.as_ref()),
        Some("unseat reports panic"),
        "unseat must resume the first panic while containing _stop"
    );
    assert!(reports_waker.ran.load(Ordering::SeqCst));
    assert!(stop.waker.ran.load(Ordering::SeqCst));
    assert!(
        link.shared.state().seated.is_none(),
        "seated session must be cleared"
    );
    assert_eq!(poll(next_frame.as_mut()), Poll::Ready(None));
    assert!(matches!(poll_dyn(stop.wait.as_mut()), Poll::Ready(Err(_))));
}

#[tokio::test]
async fn unseat_during_unwind_contains_panicking_waker() {
    let link = Link::idle();
    let (report, reports) = mpsc::channel(FRAME_QUEUE);
    let (request_tx, request_rx) = mpsc::unbounded_channel();
    let (seat, floor) = link.shared.seat(
        stub(Endpoint::from_static(NOWHERE)),
        LEADER_TERM,
        report,
        request_tx,
    );
    let first = link.shared.hello(GATEWAY, floor, 0);
    let _frames = Box::pin(link.shared.session_frames(seat.session(), first, reports));
    let mut requests = Box::pin(link.shared.decide_requests(seat.session(), request_rx));

    let (requests_waker, w_req) = panic_waker("unseat unwind requests panic");
    let mut next_req = pin!(requests.next());
    assert!(
        next_req
            .as_mut()
            .poll(&mut Context::from_waker(&w_req))
            .is_pending(),
        "decide_requests must register its panicking waker"
    );
    let mut stop = arm_stop(&link, "unseat unwind stop panic");

    let err = catch_unwind(AssertUnwindSafe(move || {
        let _seat = seat;
        panic_any("outer dial panic");
    }))
    .expect_err("outer panic must unwind cleanly without aborting in unseat");

    assert_eq!(
        panic_str(err.as_ref()),
        Some("outer dial panic"),
        "unwinding drop must contain waker panics and preserve the outer panic"
    );
    assert!(requests_waker.ran.load(Ordering::SeqCst));
    assert!(stop.waker.ran.load(Ordering::SeqCst));
    assert!(link.shared.state().seated.is_none());
    assert_eq!(poll(next_req.as_mut()), Poll::Ready(None));
    assert!(matches!(poll_dyn(stop.wait.as_mut()), Poll::Ready(Err(_))));
}

#[tokio::test]
async fn veto_full_queue_on_standing_session_contains_pending_and_stop_panics() {
    let mut peer = Peer::patient(4);
    peer.read_hello().await;
    let link = peer.link.clone();
    fill_report_queue(&link);

    let mut ask = arm_pending_ask(&link, 1, "veto open ask panic");
    let mut stop = arm_stop(&link, "veto open stop panic");

    let err = catch_unwind(AssertUnwindSafe(|| {
        let _ = link.veto(WorkerId(7), BREAKER, HALF_MINUTE);
    }))
    .expect_err("first waker panic from full-queue veto must resume");

    assert_eq!(
        panic_str(err.as_ref()),
        Some("veto open ask panic"),
        "veto must resume the first panic while containing _stop"
    );
    assert!(ask.waker.ran.load(Ordering::SeqCst));
    assert!(stop.waker.ran.load(Ordering::SeqCst));
    assert!(!link.stands());
    assert!(matches!(
        link.ended().as_deref(),
        Some(Error::FrameQueueFull)
    ));
    assert!(matches!(poll_dyn(ask.wait.as_mut()), Poll::Ready(Err(_))));
    assert!(matches!(poll_dyn(stop.wait.as_mut()), Poll::Ready(Err(_))));

    drop(peer.redial(1));
    let stand: Vec<_> = listed(within(peer.reports.next()).await)
        .into_iter()
        .map(|(worker, kind, _)| (worker, kind))
        .collect();
    assert_eq!(
        stand,
        [(7, BREAKER)],
        "the veto recorded before the full-queue close must appear in the next Hello"
    );
}

#[tokio::test]
async fn veto_full_queue_on_seated_session_contains_requests_and_stop_panics() {
    let link = Link::idle();
    let (report, reports) = mpsc::channel(FRAME_QUEUE);
    let (request_tx, request_rx) = mpsc::unbounded_channel();
    let (seat, floor) = link.shared.seat(
        stub(Endpoint::from_static(NOWHERE)),
        LEADER_TERM,
        report,
        request_tx,
    );
    let first = link.shared.hello(GATEWAY, floor, 0);
    let _frames = Box::pin(link.shared.session_frames(seat.session(), first, reports));
    let mut requests = Box::pin(link.shared.decide_requests(seat.session(), request_rx));

    for _ in 0..FRAME_QUEUE - LINE {
        link.veto(WorkerId(7), BREAKER, HALF_MINUTE)
            .expect("veto fits within the seated session's non-line spare");
    }

    let (requests_waker, w_req) = panic_waker("veto seated requests panic");
    let mut next_req = pin!(requests.next());
    assert!(
        next_req
            .as_mut()
            .poll(&mut Context::from_waker(&w_req))
            .is_pending(),
        "decide_requests must register its panicking waker"
    );
    let mut stop = arm_stop(&link, "veto seated stop panic");

    let err = catch_unwind(AssertUnwindSafe(|| {
        let _ = link.veto(WorkerId(7), BREAKER, HALF_MINUTE);
    }))
    .expect_err("first waker panic from seated full-queue veto must resume");

    assert_eq!(
        panic_str(err.as_ref()),
        Some("veto seated requests panic"),
        "seated full-queue veto must resume the first panic while containing _stop"
    );
    assert!(requests_waker.ran.load(Ordering::SeqCst));
    assert!(stop.waker.ran.load(Ordering::SeqCst));
    assert!(link.shared.state().seated.is_none());
    assert!(matches!(
        link.shared.unstarted(seat.session()),
        Error::FrameQueueFull
    ));
    assert_eq!(poll(next_req.as_mut()), Poll::Ready(None));
    assert!(matches!(poll_dyn(stop.wait.as_mut()), Poll::Ready(Err(_))));
    drop(seat);
}

#[tokio::test]
async fn veto_full_queue_contains_panics_across_both_open_and_seated() {
    let mut peer = Peer::patient(4);
    peer.read_hello().await;
    let link = peer.link.clone();
    fill_report_queue(&link);

    let mut open_ask = arm_pending_ask(&link, 1, "veto pair open ask panic");
    let mut open_stop = arm_stop(&link, "veto pair open stop panic");
    let mut extra = make_extra_seated("veto pair seated req panic", "veto pair seated stop panic");
    link.shared.state().seated = Some(extra.open);

    let err = catch_unwind(AssertUnwindSafe(|| {
        let _ = link.veto(WorkerId(7), BREAKER, HALF_MINUTE);
    }))
    .expect_err("first panic across open and seated sessions must resume");

    assert_eq!(
        panic_str(err.as_ref()),
        Some("veto pair open ask panic"),
        "veto must isolate panics across both halves of gone"
    );
    assert!(open_ask.waker.ran.load(Ordering::SeqCst));
    assert!(open_stop.waker.ran.load(Ordering::SeqCst));
    assert!(extra.requests_waker.ran.load(Ordering::SeqCst));
    assert!(extra.stop_waker.ran.load(Ordering::SeqCst));
    assert!(link.shared.state().open.is_none());
    assert!(link.shared.state().seated.is_none());
    assert!(matches!(
        poll_dyn(open_ask.wait.as_mut()),
        Poll::Ready(Err(_))
    ));
    assert!(matches!(
        poll_dyn(open_stop.wait.as_mut()),
        Poll::Ready(Err(_))
    ));
    assert_eq!(poll_dyn(extra.requests_wait.as_mut()), Poll::Ready(None));
    assert!(matches!(
        poll_dyn(extra.stop_wait.as_mut()),
        Poll::Ready(Err(_))
    ));
}

#[tokio::test]
async fn spec_ack_full_queue_contains_pending_and_stop_panics() {
    let mut peer = Peer::patient(4);
    peer.read_hello().await;
    let link = peer.link.clone();
    fill_report_queue(&link);

    let mut ask = arm_pending_ask(&link, 1, "spec_ack ask panic");
    let mut stop = arm_stop(&link, "spec_ack stop panic");

    let err = catch_unwind(AssertUnwindSafe(|| {
        link.spec_ack(7, Ok(()));
    }))
    .expect_err("first waker panic from full-queue spec_ack must resume");

    assert_eq!(
        panic_str(err.as_ref()),
        Some("spec_ack ask panic"),
        "spec_ack must resume the first panic while containing _stop"
    );
    assert!(ask.waker.ran.load(Ordering::SeqCst));
    assert!(stop.waker.ran.load(Ordering::SeqCst));
    assert!(!link.stands());
    assert!(matches!(
        link.ended().as_deref(),
        Some(Error::FrameQueueFull)
    ));
    assert_eq!(
        link.shared.state().generation,
        7,
        "accepted generation must stay recorded despite full-queue close"
    );
    assert!(matches!(poll_dyn(ask.wait.as_mut()), Poll::Ready(Err(_))));
    assert!(matches!(poll_dyn(stop.wait.as_mut()), Poll::Ready(Err(_))));
}

#[tokio::test]
async fn report_full_queue_contains_pending_and_stop_panics() {
    let mut peer = Peer::patient(4);
    peer.read_hello().await;
    let link = peer.link.clone();
    fill_report_queue(&link);

    let mut ask = arm_pending_ask(&link, 1, "report ask panic");
    let mut stop = arm_stop(&link, "report stop panic");

    let err = catch_unwind(AssertUnwindSafe(|| {
        link.queue_frame(gone(8));
    }))
    .expect_err("first waker panic from full-queue report must resume");

    assert_eq!(
        panic_str(err.as_ref()),
        Some("report ask panic"),
        "report_locked must resume the first panic while containing _stop"
    );
    assert!(ask.waker.ran.load(Ordering::SeqCst));
    assert!(stop.waker.ran.load(Ordering::SeqCst));
    assert!(!link.stands());
    assert!(matches!(
        link.ended().as_deref(),
        Some(Error::FrameQueueFull)
    ));
    assert!(matches!(poll_dyn(ask.wait.as_mut()), Poll::Ready(Err(_))));
    assert!(matches!(poll_dyn(stop.wait.as_mut()), Poll::Ready(Err(_))));

    drop(peer.redial(1));
    peer.read_hello().await;
    let first = within(peer.reports.next()).await.expect("queued report");
    assert_eq!(
        first.frame,
        Some(gone(8)),
        "the report that met the full queue must wait for the next session"
    );
}

#[tokio::test]
async fn pending_drop_during_unwind_on_full_queue_contains_open_panic() {
    let mut peer = Peer::patient(4);
    peer.read_hello().await;
    let link = peer.link.clone();
    let session = link.session().expect("session stands");

    let pending = link
        .shared
        .begin_kept(request(1), None, 0)
        .expect("ask queued");
    let _ = within(peer.requests.next()).await.expect("ask sent");
    link.shared.read_decide(
        session,
        DecideAnswer {
            request_id: vec![1],
            term: WELCOME_TERM,
            answer: Some(decision(91, &[Side::Single])),
            encode: None,
        },
    );

    fill_report_queue(&link);
    let mut stop = arm_stop(&link, "unwind report stop panic");

    let err = catch_unwind(AssertUnwindSafe(move || {
        let _pending = pending;
        panic_any("outer caller unwind");
    }))
    .expect_err("outer panic must unwind cleanly without aborting in report_locked");

    assert_eq!(
        panic_str(err.as_ref()),
        Some("outer caller unwind"),
        "report_locked during Pending::drop unwind must contain Open waker panics"
    );
    assert!(stop.waker.ran.load(Ordering::SeqCst));
    assert!(!link.stands());
    assert!(matches!(
        link.ended().as_deref(),
        Some(Error::FrameQueueFull)
    ));
    assert!(matches!(poll_dyn(stop.wait.as_mut()), Poll::Ready(Err(_))));

    drop(peer.redial(1));
    peer.read_hello().await;
    let first = within(peer.reports.next())
        .await
        .expect("late-decision release queued across redial");
    assert_eq!(
        first.frame,
        Some(release(91, Side::Single, released::Reason::LateDecision)),
        "late-decision release from unwinding Pending::drop must replay on the next session"
    );
}
