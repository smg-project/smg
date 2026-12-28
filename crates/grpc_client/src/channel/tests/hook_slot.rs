use std::{
    panic::{catch_unwind, panic_any, AssertUnwindSafe},
    sync::mpsc,
    thread::{self, JoinHandle, ThreadId},
};

use tokio::sync::oneshot;

use super::{
    super::{connect_channel_with, TransportNotice, INSTANCE_ID_METADATA_KEY},
    *,
};

const PATIENCE: Duration = Duration::from_secs(10);

pub(super) async fn within<T>(what: &str, future: impl Future<Output = T>) -> T {
    tokio::time::timeout(PATIENCE, future)
        .await
        .unwrap_or_else(|_| panic!("timed out: {what}"))
}

pub(super) async fn until(what: &str, mut holds: impl FnMut() -> bool) {
    within(what, async {
        while !holds() {
            tokio::task::yield_now().await;
        }
    })
    .await;
}

#[derive(Default)]
struct Recording {
    calls: Vec<(TransportState, ThreadId)>,
    stall: Option<(oneshot::Sender<()>, mpsc::Receiver<()>)>,
}

/// A transport hook that records its calls and can be made to stop inside the next one.
#[derive(Clone, Default)]
pub(super) struct Recorder(Arc<Mutex<Recording>>);

/// Holds a hook call open until it is dropped. A hook call that is held for too long panics.
pub(super) struct Stall {
    entered: oneshot::Receiver<()>,
    _release: mpsc::Sender<()>,
}

impl Stall {
    pub(super) async fn entered(&mut self) {
        within("the stalled hook call", &mut self.entered)
            .await
            .expect("hook");
    }
}

impl Recorder {
    pub(super) fn record(&self, state: TransportState) {
        let stall = {
            let mut recording = self.0.lock().expect("recording");
            recording.calls.push((state, thread::current().id()));
            recording.stall.take()
        };
        if let Some((entered, release)) = stall {
            let _ = entered.send(());
            let released = release.recv_timeout(PATIENCE);
            assert_eq!(released, Err(mpsc::RecvTimeoutError::Disconnected));
        }
    }

    pub(super) fn dial(&self) -> EngineDial {
        let recorder = self.clone();
        EngineDial::default().with_transport_hook(Some(Arc::new(move |state| {
            recorder.record(state);
        })))
    }

    pub(super) fn stall_next(&self) -> Stall {
        let (entered_tx, entered) = oneshot::channel();
        let (release, release_rx) = mpsc::channel();
        self.0.lock().expect("recording").stall = Some((entered_tx, release_rx));
        Stall {
            entered,
            _release: release,
        }
    }

    pub(super) fn take_calls(&self) -> Vec<(TransportState, ThreadId)> {
        std::mem::take(&mut self.0.lock().expect("recording").calls)
    }

    pub(super) fn states(&self) -> Vec<TransportState> {
        let recording = self.0.lock().expect("recording");
        recording.calls.iter().map(|(state, _)| *state).collect()
    }
}

pub(super) fn unconnected(dial: &EngineDial) -> Channel {
    Channel::unconnected_with("http://127.0.0.1:1", DEFAULT_CONNECT_TIMEOUT, dial).expect("channel")
}

pub(super) async fn connected(peer: &OkPeer, dial: &EngineDial) -> (Channel, Arc<End>) {
    let ch = connect_channel_with(&peer.url, DEFAULT_CONNECT_TIMEOUT, dial)
        .await
        .expect("connect");
    let end = ch.shared.live().expect("live").end;
    (ch, end)
}

pub(super) fn fail_dial(ch: &Channel) -> JoinHandle<()> {
    let shared = Arc::clone(&ch.shared);
    thread::spawn(move || shared.notify(TransportNotice::DialFailed))
}

pub(super) fn confirm(ch: &Channel, end: &Arc<End>) -> JoinHandle<()> {
    let (shared, end) = (Arc::clone(&ch.shared), Arc::clone(end));
    let epoch = end.unconfirmed_epoch().expect("unconfirmed");
    thread::spawn(move || shared.notify(TransportNotice::ConnectionConfirmed { end: &end, epoch }))
}

/// Waits until the notice that `caller` stored is the pending one.
pub(super) async fn until_pending<T>(ch: &Channel, caller: &JoinHandle<T>) {
    let id = caller.thread().id();
    until("the caller's notice is pending", || {
        let slot = ch.shared.hook_slot.lock().expect("slot");
        slot.failed == Some(id) || slot.confirmed.as_ref().is_some_and(|at| at.thread == id)
    })
    .await;
}

pub(super) fn assert_idle(ch: &Channel) {
    let slot = ch.shared.hook_slot.lock().expect("slot");
    assert!(slot.failed.is_none(), "a failure was left undelivered");
    assert!(slot.confirmed.is_none(), "a confirmation was left");
    assert!(slot.running.is_none(), "the slot still names a hook thread");
}

/// Reads a reply to its end, which must be one empty message and OK trailers.
pub(super) async fn read_ok(mut body: RecvBody) {
    let (mut message, mut status) = (Vec::new(), None);
    while let Some(frame) = poll_fn(|cx| Pin::new(&mut body).poll_frame(cx)).await {
        match frame.expect("frame").into_data() {
            Ok(data) => message.extend_from_slice(&data),
            Err(frame) => {
                let mut trailers = frame.into_trailers().expect("trailers");
                status = trailers.remove("grpc-status");
            }
        }
    }
    assert_eq!(message, [0; 5]);
    assert_eq!(status.expect("a status"), "0");
}

pub(super) async fn rpc(ch: &Channel) {
    let response = call(&mut ch.clone(), request("/s/m", tonic::body::Body::empty()))
        .await
        .expect("rpc");
    read_ok(response.into_body()).await;
}

#[test]
fn a_notice_from_inside_the_hook_returns_and_is_delivered_after_it() {
    let recorder = Recorder::default();
    let watched = Arc::new(Mutex::new(None::<Channel>));
    let (hook_recorder, hook_watched) = (recorder.clone(), Arc::clone(&watched));
    let dial = EngineDial::default().with_transport_hook(Some(Arc::new(move |state| {
        hook_recorder.record(state);
        if let Some(ch) = hook_watched.lock().expect("watched").take() {
            ch.shared.notify(TransportNotice::DialFailed);
            ch.shared.notify(TransportNotice::DialFailed);
            assert_eq!(hook_recorder.states().len(), 1, "delivered inside the hook");
        }
    })));
    let ch = unconnected(&dial);
    *watched.lock().expect("watched") = Some(ch.clone());

    let (done_tx, done_rx) = mpsc::channel();
    let shared = Arc::clone(&ch.shared);
    thread::spawn(move || {
        shared.notify(TransportNotice::DialFailed);
        let _ = done_tx.send(());
    });
    done_rx
        .recv_timeout(PATIENCE)
        .expect("a hook that notifies its own channel must not deadlock");
    assert_eq!(recorder.states(), [TransportState::Failed; 2]);
    assert_idle(&ch);
}

#[cfg(feature = "test-util")]
#[test]
fn a_hook_may_call_the_channel_whose_connection_just_ended() {
    use futures::FutureExt as _;

    let (states_tx, states_rx) = mpsc::channel();
    // On a thread of its own: a deadlocked hook would also block the runtime's shutdown.
    thread::spawn(move || {
        let rt = tokio::runtime::Runtime::new().expect("runtime");
        rt.block_on(async {
            let recorder = Recorder::default();
            let watched = Arc::new(Mutex::new(None::<Channel>));
            let (hook_recorder, hook_watched) = (recorder.clone(), Arc::clone(&watched));
            let dial = EngineDial::default().with_transport_hook(Some(Arc::new(move |state| {
                hook_recorder.record(state);
                let reentered = hook_watched.lock().expect("watched").take();
                if let Some(mut ch) = reentered {
                    let again = call(&mut ch, request("/s/m", tonic::body::Body::empty()));
                    assert!(again.now_or_never().is_some_and(|result| result.is_err()));
                }
            })));
            let peer = OkPeer::start("127.0.0.1:0").await;
            let mut ch = Channel::unconnected_with(&peer.url, DEFAULT_CONNECT_TIMEOUT, &dial)
                .expect("channel");
            let origin = ch.shared.origin.clone();
            let dials = AtomicUsize::new(0);
            Arc::get_mut(&mut ch.shared).expect("unshared").custom_dial =
                Some(Arc::new(move |deadline, owner| {
                    let refused = dials.fetch_add(1, Ordering::AcqRel) > 0;
                    let origin = origin.clone();
                    Box::pin(async move {
                        if refused {
                            return Err(io::Error::from(io::ErrorKind::ConnectionRefused).into());
                        }
                        super::super::connection::connect(&origin, deadline, None, None, owner)
                            .await
                    })
                }));
            rpc(&ch).await;
            *watched.lock().expect("watched") = Some(ch.clone());
            peer.stop().await;
            until("both failures", || recorder.states().len() == 3).await;
            let _ = states_tx.send(recorder.states());
        });
    });
    assert_eq!(
        states_rx
            .recv_timeout(2 * PATIENCE)
            .expect("the driver's hook must be able to call the channel"),
        [
            TransportState::Connected,
            TransportState::Failed,
            TransportState::Failed,
        ]
    );
}

#[test]
fn an_epoch_confirms_once_and_a_failed_dial_opens_the_next() {
    let end = Arc::new(End::default());
    assert_eq!(end.unconfirmed_epoch(), Some(0));
    assert!(!end.try_confirm(2));
    assert!(end.try_confirm(0));
    assert!(end.is_at_epoch(1));
    assert_eq!(end.unconfirmed_epoch(), None);
    assert!(!end.try_confirm(0));
    assert!(!end.try_confirm(1), "a confirmed epoch confirms nothing");

    end.advance_unconfirmed_epoch();
    assert!(!end.is_at_epoch(1));
    assert_eq!(end.unconfirmed_epoch(), Some(2));
    end.advance_unconfirmed_epoch();
    assert_eq!(end.unconfirmed_epoch(), Some(4));

    thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| (0..250).for_each(|_| end.advance_unconfirmed_epoch()));
        }
    });
    assert_eq!(end.unconfirmed_epoch(), Some(4 + 4 * 250 * 2));
}

#[tokio::test]
async fn after_a_failed_dial_only_a_later_call_confirms_the_connection() {
    let peer = OkPeer::start("127.0.0.1:0").await;
    let recorder = Recorder::default();
    let (ch, _) = connected(&peer, &recorder.dial()).await;
    let earlier = call(&mut ch.clone(), request("/s/m", tonic::body::Body::empty()))
        .await
        .expect("earlier call");

    ch.shared.notify(TransportNotice::DialFailed);
    drain_recv_body(earlier.into_body()).await;
    assert_eq!(recorder.states(), [TransportState::Failed]);

    rpc(&ch).await;
    assert_eq!(
        recorder.states(),
        [TransportState::Failed, TransportState::Connected]
    );
    peer.stop().await;
}

#[tokio::test]
async fn a_head_that_follows_a_failed_dial_drops_the_calls_confirmation() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let url = format!("http://{}", listener.local_addr().expect("addr"));
    let (accepted_tx, accepted) = oneshot::channel::<()>();
    let (reply_tx, reply) = oneshot::channel::<()>();
    #[expect(clippy::disallowed_methods, reason = "test-only gated peer")]
    let server = tokio::spawn(async move {
        let (io, _) = listener.accept().await.expect("accept");
        let mut h2 = h2::server::handshake(io).await.expect("h2");
        if let Some(Ok((_request, mut respond))) = h2.accept().await {
            let _ = accepted_tx.send(());
            let _ = reply.await;
            let head = http::Response::builder()
                .status(200)
                .header("content-type", "application/grpc")
                .body(())
                .expect("head");
            let _body = respond.send_response(head, false).expect("send head");
            let _ = poll_fn(|cx| h2.poll_closed(cx)).await;
        }
    });
    let recorder = Recorder::default();
    let ch = connect_channel_with(&url, DEFAULT_CONNECT_TIMEOUT, &recorder.dial())
        .await
        .expect("connect");

    let mut caller = ch.clone();
    let mut pending = Box::pin(call(
        &mut caller,
        request("/s/m", tonic::body::Body::empty()),
    ));
    within("the peer has the request", async {
        tokio::select! {
            accepted = accepted => accepted.expect("peer"),
            done = &mut pending => panic!("the call ended before the peer had it: {:?}", done.err()),
        }
    })
    .await;
    ch.shared.notify(TransportNotice::DialFailed);
    let _ = reply_tx.send(());
    let response = within("the head", pending).await.expect("head");
    assert!(response.body().confirm.is_none());
    server.abort();
}

#[tokio::test]
async fn a_recovered_redial_confirms_the_new_connection() {
    let peer = OkPeer::start("127.0.0.1:0").await;
    let recorder = Recorder::default();
    let (ch, _) = connected(&peer, &recorder.dial()).await;
    rpc(&ch).await;
    let addr = peer.stop().await;
    until("the driver's failure", || recorder.states().len() == 2).await;
    assert!(
        call(&mut ch.clone(), request("/s/m", tonic::body::Body::empty()))
            .await
            .is_err()
    );

    let restarted = OkPeer::start(addr.trim_start_matches("http://")).await;
    rpc(&ch).await;
    assert_eq!(
        recorder.states(),
        [
            TransportState::Connected,
            TransportState::Failed,
            TransportState::Failed,
            TransportState::Connected,
        ]
    );
    restarted.stop().await;
}

#[tokio::test]
async fn a_probe_stays_on_its_connection_and_never_reaches_the_hook() {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let url = format!("http://{}", listener.local_addr().expect("addr"));
    let (entered_tx, entered) = oneshot::channel::<()>();
    let (release_tx, release) = oneshot::channel::<()>();
    #[expect(clippy::disallowed_methods, reason = "test-only instance-id peer")]
    let server = tokio::spawn(async move {
        let mut gate = Some((entered_tx, release));
        for id in 1..=2 {
            let (io, _) = listener.accept().await.expect("accept");
            let mut gate = gate.take();
            #[expect(clippy::disallowed_methods, reason = "test-only connection")]
            tokio::spawn(async move {
                let mut h2 = h2::server::handshake(io).await.expect("h2");
                while let Some(Ok((_request, mut respond))) = h2.accept().await {
                    if let Some((entered, release)) = gate.take() {
                        let _ = entered.send(());
                        let _ = release.await;
                    }
                    let head = http::Response::builder()
                        .status(200)
                        .header("content-type", "application/grpc")
                        .header(INSTANCE_ID_METADATA_KEY, format!("instance-{id}"))
                        .body(())
                        .expect("head");
                    let mut body = respond.send_response(head, false).expect("send head");
                    let _ = body.send_data(Bytes::from_static(&[0; 5]), false);
                    let mut trailers = http::HeaderMap::new();
                    trailers.insert("grpc-status", http::HeaderValue::from_static("0"));
                    let _ = body.send_trailers(trailers);
                }
            });
        }
    });
    let recorder = Recorder::default();
    let ch = connect_channel_with(&url, DEFAULT_CONNECT_TIMEOUT, &recorder.dial())
        .await
        .expect("connect");

    let mut first = Box::pin(ch.probe_instance_id());
    within("the first probe is at the peer", async {
        tokio::select! {
            entered = entered => entered.expect("peer"),
            done = &mut first => panic!("the probe ended before the peer had it: {done:?}"),
        }
    })
    .await;
    ch.shared.dial().await.expect("reconnect");
    let mut stall = recorder.stall_next();
    let busy = fail_dial(&ch);
    stall.entered().await;
    let second = within("a probe beside a busy hook", ch.probe_instance_id()).await;
    assert_eq!(second.expect("probe").as_deref(), Some("instance-2"));
    drop(stall);
    busy.join().expect("busy caller");

    let _ = release_tx.send(());
    let first = within("the first probe", first).await.expect("probe");
    assert_eq!(first.as_deref(), Some("instance-1"));
    let end = ch.shared.live().expect("live").end;
    assert_eq!(end.unconfirmed_epoch(), Some(2), "a probe confirms nothing");
    assert_eq!(recorder.states(), [TransportState::Failed]);
    server.abort();
}

#[tokio::test]
async fn a_waiting_confirmation_is_dropped_once_it_no_longer_stands() {
    let peer = OkPeer::start("127.0.0.1:0").await;
    for invalidated_by in ["replaced", "closed", "reported failed", "next epoch"] {
        let recorder = Recorder::default();
        let (ch, end) = connected(&peer, &recorder.dial()).await;
        let mut stall = recorder.stall_next();
        let busy = fail_dial(&ch);
        stall.entered().await;
        let confirming = confirm(&ch, &end);
        until_pending(&ch, &confirming).await;

        match invalidated_by {
            "replaced" => drop(ch.shared.dial().await.expect("replacement")),
            "closed" => end.closed.store(true, Ordering::Release),
            "reported failed" => end.failed_reported.store(true, Ordering::Release),
            _ => end.advance_unconfirmed_epoch(),
        }
        drop(stall);
        busy.join().expect("busy caller");
        confirming.join().expect("confirming caller");
        assert_eq!(
            recorder.states(),
            [TransportState::Failed],
            "{invalidated_by}"
        );
        assert_idle(&ch);
    }
    peer.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 6)]
#[expect(clippy::disallowed_methods, reason = "test-only concurrent callers")]
async fn an_unconfirmed_replacement_keeps_the_pending_failure() {
    for refused_redial in [false, true] {
        let peer = OkPeer::start("127.0.0.1:0").await;
        let recorder = Recorder::default();
        let (ch, _) = connected(&peer, &recorder.dial()).await;
        let mut stall = recorder.stall_next();
        let caller = ch.clone();
        let confirming = tokio::spawn(async move { rpc(&caller).await });
        stall.entered().await;

        let addr = peer.stop().await;
        let pending = || ch.shared.hook_slot.lock().expect("slot").failed;
        until("the driver's failure is pending", || pending().is_some()).await;
        let mut redial = None;
        if refused_redial {
            let by_driver = pending();
            let shared = Arc::clone(&ch.shared);
            redial = Some(tokio::spawn(async move { shared.dial().await.is_err() }));
            until("the redial's failure is pending", || pending() != by_driver).await;
        }
        let restarted = OkPeer::start(addr.trim_start_matches("http://")).await;
        ch.shared.dial().await.expect("replacement");
        assert_eq!(recorder.states(), [TransportState::Connected]);

        drop(stall);
        within("the confirming call", confirming)
            .await
            .expect("confirming call");
        if let Some(redial) = redial {
            assert!(within("the refused redial", redial).await.expect("redial"));
        }
        until("the failure", || recorder.states().len() > 1).await;
        assert_eq!(
            recorder.states(),
            [TransportState::Connected, TransportState::Failed],
            "refused_redial={refused_redial}"
        );
        restarted.stop().await;
    }
}

#[tokio::test]
async fn a_confirmed_replacement_settles_the_pending_failure() {
    let peer = OkPeer::start("127.0.0.1:0").await;
    let recorder = Recorder::default();
    let (ch, mut live) = connected(&peer, &recorder.dial()).await;
    for _ in 0..50 {
        let mut stall = recorder.stall_next();
        let busy = fail_dial(&ch);
        stall.entered().await;
        let shared = Arc::clone(&ch.shared);
        let failing =
            thread::spawn(move || shared.notify(TransportNotice::ConnectionFailed(&live)));
        until_pending(&ch, &failing).await;
        live = ch.shared.dial().await.expect("replacement").end;
        let confirming = confirm(&ch, &live);
        until_pending(&ch, &confirming).await;

        drop(stall);
        for caller in [busy, failing, confirming] {
            caller.join().expect("caller");
        }
        let states: Vec<_> = recorder.take_calls().iter().map(|call| call.0).collect();
        // The failure may have its turn before the confirmation, never after it.
        let (failed, connected) = (TransportState::Failed, TransportState::Connected);
        assert!(
            states == [failed, connected] || states == [failed, failed, connected],
            "{states:?}"
        );
        assert_idle(&ch);
    }
    peer.stop().await;
}

#[tokio::test]
async fn a_confirmation_from_inside_the_hook_settles_a_waiting_failure_while_it_stands() {
    let peer = OkPeer::start("127.0.0.1:0").await;
    for stands in [true, false] {
        let recorder = Recorder::default();
        let watched = Arc::new(Mutex::new(None::<(Channel, Arc<End>)>));
        let (hook_recorder, hook_watched) = (recorder.clone(), Arc::clone(&watched));
        let dial = EngineDial::default().with_transport_hook(Some(Arc::new(move |state| {
            hook_recorder.record(state);
            let live = hook_watched.lock().expect("watched").take();
            if let Some((ch, end)) = live {
                let epoch = end.unconfirmed_epoch().expect("unconfirmed");
                ch.shared
                    .notify(TransportNotice::ConnectionConfirmed { end: &end, epoch });
                end.closed.store(!stands, Ordering::Release);
            }
        })));
        let (ch, end) = connected(&peer, &dial).await;
        *watched.lock().expect("watched") = Some((ch.clone(), end));
        let mut stall = recorder.stall_next();
        let confirming = fail_dial(&ch);
        stall.entered().await;
        let failing = fail_dial(&ch);
        until_pending(&ch, &failing).await;

        drop(stall);
        let (confirming_id, failing_id) = (confirming.thread().id(), failing.thread().id());
        confirming.join().expect("confirming caller");
        failing.join().expect("failing caller");
        let last = if stands {
            (TransportState::Connected, confirming_id)
        } else {
            (TransportState::Failed, failing_id)
        };
        assert_eq!(
            recorder.take_calls(),
            [(TransportState::Failed, confirming_id), last]
        );
        assert_idle(&ch);
    }
    peer.stop().await;
}

#[tokio::test]
async fn notices_about_another_connection_and_repeats_are_ignored() {
    let peer = OkPeer::start("127.0.0.1:0").await;
    let recorder = Recorder::default();
    let (ch, live) = connected(&peer, &recorder.dial()).await;
    let other = Arc::new(End::default());
    let confirmed = |end: &Arc<End>, epoch| {
        ch.shared
            .notify(TransportNotice::ConnectionConfirmed { end, epoch });
    };

    ch.shared.notify(TransportNotice::ConnectionFailed(&other));
    assert!(!other.failed_reported.load(Ordering::Acquire));
    confirmed(&other, 0);
    assert_eq!(other.unconfirmed_epoch(), Some(0));
    confirmed(&live, 2);
    live.closed.store(true, Ordering::Release);
    confirmed(&live, 0);
    assert_eq!(live.unconfirmed_epoch(), Some(0), "it had ended");
    live.closed.store(false, Ordering::Release);
    assert_eq!(recorder.states(), []);

    confirmed(&live, 0);
    confirmed(&live, 0);
    ch.shared.notify(TransportNotice::ConnectionFailed(&live));
    ch.shared.notify(TransportNotice::ConnectionFailed(&live));
    assert_eq!(
        recorder.states(),
        [TransportState::Connected, TransportState::Failed]
    );
    peer.stop().await;
}

/// A panic payload whose drop panics with another one, `more` times over.
struct PanicsOnDrop {
    more: usize,
    held: Arc<()>,
}

impl Drop for PanicsOnDrop {
    fn drop(&mut self) {
        if let Some(more) = self.more.checked_sub(1) {
            let held = Arc::clone(&self.held);
            panic_any(Self { more, held });
        }
    }
}

#[test]
fn a_panicking_hook_gets_its_own_notices_first_and_unwinds_with_the_first_panic() {
    for (more, kept) in [(0, 0), (3, 0), (usize::MAX, 1)] {
        let recorder = Recorder::default();
        let held = Arc::new(());
        let watched = Arc::new(Mutex::new(None::<Channel>));
        let (hook_recorder, hook_watched) = (recorder.clone(), Arc::clone(&watched));
        let hook_held = Arc::downgrade(&held);
        let dial = EngineDial::default().with_transport_hook(Some(Arc::new(move |state| {
            hook_recorder.record(state);
            let calls = hook_recorder.states().len();
            if calls <= 2 {
                let ch = hook_watched.lock().expect("watched").clone();
                ch.expect("channel")
                    .shared
                    .notify(TransportNotice::DialFailed);
            }
            match calls {
                1 => panic_any("first"),
                2 => panic_any(PanicsOnDrop {
                    more,
                    held: hook_held.upgrade().expect("held"),
                }),
                _ => {}
            }
        })));
        let ch = unconnected(&dial);
        *watched.lock().expect("watched") = Some(ch.clone());

        let unwound = catch_unwind(AssertUnwindSafe(|| {
            ch.shared.notify(TransportNotice::DialFailed);
        }))
        .expect_err("the hook's panic reaches its caller");
        assert_eq!(unwound.downcast_ref(), Some(&"first"));
        assert_eq!(recorder.states(), [TransportState::Failed; 3]);
        assert_idle(&ch);
        assert_eq!(Arc::strong_count(&held), 1 + kept, "more={more}");

        ch.shared.notify(TransportNotice::DialFailed);
        assert_eq!(recorder.states().len(), 4, "the panic released the hook");
        *watched.lock().expect("watched") = None;
    }
}

#[tokio::test]
async fn notices_that_alternate_during_one_call_leave_one_to_deliver() {
    const CALLS: usize = 50;
    const NOTICES: usize = 200;

    let recorder = Recorder::default();
    let inside = Arc::new(Mutex::new(
        None::<(Channel, mpsc::Receiver<()>, mpsc::Sender<()>)>,
    ));
    let (hook_recorder, hook_inside) = (recorder.clone(), Arc::clone(&inside));
    let dial = EngineDial::default().with_transport_hook(Some(Arc::new(move |state| {
        hook_recorder.record(state);
        let commands = hook_inside.lock().expect("inside").take();
        if let Some((ch, notify, notified)) = commands {
            while notify.recv().is_ok() {
                ch.shared.notify(TransportNotice::DialFailed);
                let _ = notified.send(());
            }
        }
    })));
    let ch = unconnected(&dial);
    for _ in 0..CALLS {
        let (notify, notify_rx) = mpsc::channel();
        let (notified_tx, notified) = mpsc::channel();
        *inside.lock().expect("inside") = Some((ch.clone(), notify_rx, notified_tx));
        let running = fail_dial(&ch);
        let mut waiting = Vec::new();
        for _ in 0..NOTICES / 2 {
            notify.send(()).expect("the hook runs");
            notified.recv_timeout(PATIENCE).expect("re-entrant notice");
            let caller = fail_dial(&ch);
            until_pending(&ch, &caller).await;
            waiting.push(caller);
        }
        let last = waiting.last().expect("a waiting caller").thread().id();
        drop(notify);
        running.join().expect("running caller");
        for caller in waiting {
            caller.join().expect("waiting caller");
        }
        let calls = recorder.take_calls();
        assert_eq!(
            calls.len(),
            2,
            "{NOTICES} notices came during the first call"
        );
        assert_eq!(calls[1], (TransportState::Failed, last));
        assert_idle(&ch);
    }
}
