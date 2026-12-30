use std::{
    panic::AssertUnwindSafe,
    sync::{mpsc, OnceLock, TryLockError, Weak},
    thread::{self, JoinHandle, ThreadId},
};

use futures::FutureExt as _;
use tokio::{
    runtime::{Builder, Handle, Runtime},
    sync::oneshot,
};

use super::{
    super::{connect_channel_with, Shared},
    *,
};

const PATIENCE: Duration = Duration::from_secs(10);
pub(super) const CONNECTED: TransportState = TransportState::Connected;
pub(super) const FAILED: TransportState = TransportState::Failed;

pub(super) async fn until(what: &str, mut holds: impl FnMut() -> bool) {
    let holding = async {
        while !holds() {
            tokio::task::yield_now().await;
        }
    };
    let held = tokio::time::timeout(PATIENCE, holding).await;
    assert!(held.is_ok(), "timed out: {what}");
}

/// Runs `test` on a thread of its own under a deadline, so a report that waits for good fails it.
pub(super) fn in_time<T: Send + 'static>(test: impl Future<Output = T> + Send + 'static) -> T {
    let (done, result) = mpsc::channel();
    thread::spawn(move || {
        let runtime = Runtime::new().expect("runtime");
        let _ = done.send(runtime.block_on(test));
    });
    match result.recv_timeout(3 * PATIENCE) {
        Ok(result) => result,
        Err(mpsc::RecvTimeoutError::Timeout) => panic!("the test waits for good"),
        Err(mpsc::RecvTimeoutError::Disconnected) => panic!("the test failed on its thread"),
    }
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
        let entered = tokio::time::timeout(PATIENCE, &mut self.entered).await;
        entered.expect("a hook call in time").expect("a hook call");
    }
}

impl Recorder {
    pub(super) fn record(&self, state: TransportState) -> usize {
        let (calls, stall) = {
            let mut recording = self.0.lock().expect("recording");
            recording.calls.push((state, thread::current().id()));
            (recording.calls.len(), recording.stall.take())
        };
        if let Some((entered, release)) = stall {
            let _ = entered.send(());
            let released = release.recv_timeout(PATIENCE);
            assert_eq!(released, Err(mpsc::RecvTimeoutError::Disconnected));
        }
        calls
    }

    fn dial(&self) -> EngineDial {
        self.dial_and(|_| {})
    }

    fn dial_and(&self, also: impl Fn(usize) + Send + Sync + 'static) -> EngineDial {
        let recorder = self.clone();
        EngineDial::default().with_transport_hook(Some(Arc::new(move |state| {
            also(recorder.record(state));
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

#[derive(Clone, Default)]
struct Own(Arc<OnceLock<Weak<Shared>>>);

impl Own {
    fn set(&self, ch: &Channel) {
        assert!(self.0.set(Arc::downgrade(&ch.shared)).is_ok());
    }

    fn channel(&self) -> Option<Channel> {
        let shared = self.0.get()?.upgrade()?;
        Some(Channel {
            shared,
            policy: None,
        })
    }
}

async fn connected(peer: &OkPeer, dial: &EngineDial) -> Channel {
    let ch = connect_channel_with(&peer.url, DEFAULT_CONNECT_TIMEOUT, dial)
        .await
        .expect("connect");
    health_check(&ch).await;
    ch
}

/// Reads `reply` on a thread of its own, which waits there for the hook if the reply reports.
pub(super) fn reader(reply: RecvBody) -> JoinHandle<()> {
    let runtime = Handle::current();
    thread::spawn(move || runtime.block_on(read_ok(reply)))
}

/// How many hold the channel's state. A connection's task and a reply do so just before they report.
pub(super) fn holders(ch: &Channel) -> usize {
    Arc::strong_count(&ch.shared)
}

fn is_reporting(ch: &Channel) -> bool {
    let turn = ch.shared.notify_lock.try_lock();
    matches!(turn, Err(TryLockError::WouldBlock))
}

/// Returns once `count` hold the channel's state. The hook is busy, so those that came to report wait.
pub(super) async fn until_holders(ch: &Channel, count: usize) {
    until("a caller that waits", || holders(ch) >= count).await;
    assert_eq!(holders(ch), count);
    assert!(is_reporting(ch), "the hook is not busy");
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

/// Makes a call whose reply will report, and returns the reply once all of it has arrived.
pub(super) async fn arrived_reply(ch: &Channel) -> RecvBody {
    let business = request("/s/m", tonic::body::Body::empty());
    let reply = call(&mut ch.clone(), business).await.expect("reply");
    assert!(reply.body().confirm.is_some(), "it reports nothing");
    health_check(ch).await;
    reply.into_body()
}

/// Makes a call that the hook never hears of. What the peer sent before is here when it ends.
pub(super) async fn health_check(ch: &Channel) {
    let check = request("/grpc.health.v1.Health/Check", tonic::body::Body::empty());
    let reply = call(&mut ch.clone(), check).await.expect("health check");
    read_ok(reply.into_body()).await;
}

pub(super) async fn end_connection(peer: &OkPeer) {
    until("the peer keeps the connection", || peer.connections() > 0).await;
    let connection = peer.connections.lock().expect("connections").pop();
    connection.expect("the peer's connection").abort();
}

/// A runtime with one worker for the tasks of connections, which block it while they wait for the hook.
pub(super) struct Tasks(Runtime);

impl Tasks {
    pub(super) fn new() -> Self {
        let runtime = Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build();
        Self(runtime.expect("runtime"))
    }

    pub(super) async fn run<T: Send + 'static>(
        &self,
        work: impl Future<Output = T> + Send + 'static,
    ) -> T {
        self.0.spawn(work).await.expect("a task")
    }

    async fn connected(&self, peer: &OkPeer, dial: EngineDial) -> Channel {
        let url = peer.url.clone();
        let connect =
            async move { connect_channel_with(&url, DEFAULT_CONNECT_TIMEOUT, &dial).await };
        let ch = self.run(connect).await.expect("connect");
        health_check(&ch).await;
        ch
    }

    pub(super) fn stop(self) {
        self.0.shutdown_background();
    }
}

#[test]
fn the_hook_runs_under_the_report_lock_and_for_a_failed_dial_under_the_dial_lock_too() {
    let heard = in_time(async {
        let heard = Arc::new(Mutex::new(Vec::new()));
        let watching = |own: &Own| {
            let (own, heard) = (own.clone(), Arc::clone(&heard));
            EngineDial::default().with_transport_hook(Some(Arc::new(move |state| {
                let ch = own.channel().expect("channel");
                let is_dialing = ch.shared.dial.try_lock().is_err();
                let locks = (is_reporting(&ch), is_dialing);
                heard.lock().expect("heard").push((state, locks));
            })))
        };
        let peer = OkPeer::start("127.0.0.1:0").await;
        let own = Own::default();
        let ch = connected(&peer, &watching(&own)).await;
        own.set(&ch);
        read_ok(arrived_reply(&ch).await).await;
        end_connection(&peer).await;
        until("the end", || heard.lock().expect("heard").len() == 2).await;

        let (refused, own) = (testing::refused_endpoint(), Own::default());
        let mut ch =
            Channel::unconnected_with(&refused.url, DEFAULT_CONNECT_TIMEOUT, &watching(&own))
                .expect("channel");
        own.set(&ch);
        let refused = call(&mut ch, request("/s/m", tonic::body::Body::empty())).await;
        assert!(refused.is_err());
        let heard = heard.lock().expect("heard").clone();
        heard
    });
    assert_eq!(
        heard,
        [
            (CONNECTED, (true, false)),
            (FAILED, (true, false)),
            (FAILED, (true, true))
        ]
    );
}

/// The hook is busy with the first connection's confirmation. That connection ends, a call redials, and
/// its reply, which would confirm the second connection, is read before the hook is free.
#[test]
fn a_confirmation_that_waited_is_told_unless_its_connection_has_ended() {
    in_time(async {
        let (first, second) = (Tasks::new(), Tasks::new());
        for meanwhile in ["nothing", "read, then ended", "ended, then read"].repeat(7) {
            let peer = OkPeer::start("127.0.0.1:0").await;
            let recorder = Recorder::default();
            let ch = first.connected(&peer, recorder.dial()).await;
            let reply = arrived_reply(&ch).await;
            let mut stall = recorder.stall_next();
            let busy = reader(reply);
            stall.entered().await;
            let count = holders(&ch) + 1;
            end_connection(&peer).await;
            until_holders(&ch, count).await;

            let caller = ch.clone();
            let redial = async move { (arrived_reply(&caller).await, thread::current().id()) };
            let (reply, second_id) = second.run(redial).await;
            let reading = if meanwhile == "ended, then read" {
                end_connection(&peer).await;
                until_holders(&ch, count + 1).await;
                reader(reply)
            } else {
                let reading = reader(reply);
                until_holders(&ch, count + 1).await;
                if meanwhile == "read, then ended" {
                    end_connection(&peer).await;
                }
                reading
            };
            let waiting = count + if meanwhile == "nothing" { 1 } else { 2 };
            until_holders(&ch, waiting).await;

            let (busy_id, reading_id) = (busy.thread().id(), reading.thread().id());
            drop(stall);
            busy.join().expect("busy reader");
            reading.join().expect("second reader");
            until("every report", || holders(&ch) == 1).await;
            let calls = recorder.take_calls();
            assert_eq!(calls.len(), 2, "{meanwhile}");
            assert_eq!(calls[0], (CONNECTED, busy_id));
            if meanwhile == "nothing" {
                assert_eq!(calls[1], (CONNECTED, reading_id));
            } else {
                // The second connection's end, told by its task. The first one's is told in no case.
                assert_eq!(calls[1], (FAILED, second_id));
            }
        }
        first.stop();
        second.stop();
    });
}

/// The dial is refused, so the hook runs in the poll of the call.
#[test]
fn a_panic_of_the_hook_unwinds_the_call_that_reported_and_the_channel_goes_on() {
    in_time(async {
        let refused = testing::refused_endpoint();
        let recorder = Recorder::default();
        let dial = recorder.dial_and(|calls| assert_ne!(calls, 1, "a hook that panics"));
        let mut ch = Channel::unconnected_with(&refused.url, DEFAULT_CONNECT_TIMEOUT, &dial)
            .expect("channel");
        for unwinds in [true, false] {
            let refused = call(&mut ch, request("/s/m", tonic::body::Body::empty()));
            match AssertUnwindSafe(refused).catch_unwind().await {
                Ok(answer) => assert!(!unwinds && answer.is_err()),
                Err(_) => assert!(unwinds),
            }
        }
        assert_eq!(recorder.states(), [FAILED, FAILED]);
    });
}

const WATCHED: Duration = Duration::from_millis(300);

/// The hook hears of the connection's end. One poll is enough, as the whole reply is here. The reply of
/// another channel shows that. The thread that runs the hook is left behind stuck.
#[test]
fn a_hook_that_reads_a_reply_of_its_own_channel_never_returns() {
    for is_own in [false, true] {
        in_time(async move {
            let tasks = Tasks::new();
            let peer = OkPeer::start("127.0.0.1:0").await;
            let reply = Arc::new(Mutex::new(None::<RecvBody>));
            let (told, outcome) = mpsc::channel();
            let taken = Arc::clone(&reply);
            let dial = Recorder::default().dial_and(move |_| {
                let reply = taken.lock().expect("reply").take().expect("one hook call");
                let _ = told.send(read_ok(reply).now_or_never().is_some());
            });
            let ch = tasks.connected(&peer, dial).await;
            let other_peer = OkPeer::start("127.0.0.1:0").await;
            let other = connected(&other_peer, &Recorder::default().dial()).await;
            let read = arrived_reply(if is_own { &ch } else { &other }).await;
            *reply.lock().expect("reply") = Some(read);
            end_connection(&peer).await;
            let is_taken = || reply.lock().expect("reply").is_none();
            until("the hook's read", is_taken).await;
            if is_own {
                assert_eq!(
                    outcome.recv_timeout(WATCHED),
                    Err(mpsc::RecvTimeoutError::Timeout)
                );
                assert!(is_reporting(&ch));
            } else {
                assert_eq!(outcome.recv_timeout(PATIENCE), Ok(true));
            }
            tasks.stop();
        });
    }
}

/// Two replies would confirm the connection. The hook hears of the first and waits for a health check,
/// which reports nothing; the second reply's report blocks the one worker that carries the connection.
/// The check is answered as soon as the hook gives up.
#[test]
fn a_hook_that_waits_for_a_call_hangs_while_another_report_blocks_the_worker() {
    for other_reports in [false, true] {
        in_time(async move {
            let tasks = Tasks::new();
            let peer = OkPeer::start("127.0.0.1:0").await;
            let (recorder, own) = (Recorder::default(), Own::default());
            let (wake, woken) = mpsc::channel();
            let (answered, woken) = (wake.clone(), Arc::new(Mutex::new(woken)));
            let ((told, outcome), (asked, is_asked)) = (mpsc::channel(), mpsc::channel());
            let (hooked, waiting, runtime) = (own.clone(), Arc::clone(&woken), Handle::current());
            let dial = recorder.dial_and(move |_| {
                let (ch, answered) = (hooked.channel().expect("channel"), answered.clone());
                let asked = asked.clone();
                drop(runtime.spawn(async move {
                    let mut check = Box::pin(health_check(&ch));
                    let is_answered = check.as_mut().now_or_never().is_some();
                    let _ = asked.send(());
                    if !is_answered {
                        check.await;
                    }
                    let _ = answered.send("answered");
                }));
                let _ = told.send(waiting.lock().expect("woken").recv_timeout(PATIENCE));
            });
            let ch = tasks.connected(&peer, dial).await;
            own.set(&ch);
            let (first, second) = (arrived_reply(&ch).await, arrived_reply(&ch).await);
            let mut stall = recorder.stall_next();
            let caller = reader(first);
            stall.entered().await;
            let mut reading = None;
            if other_reports {
                let count = holders(&ch) + 1;
                reading = Some(tasks.0.spawn(read_ok(second)));
                until_holders(&ch, count).await;
            }
            drop(stall);
            if other_reports {
                assert_eq!(is_asked.recv_timeout(PATIENCE), Ok(()));
                let hangs = Err(mpsc::RecvTimeoutError::Timeout);
                assert_eq!(outcome.recv_timeout(WATCHED), hangs);
                wake.send("gave up").expect("the hook waits");
                assert_eq!(outcome.recv_timeout(PATIENCE), Ok(Ok("gave up")));
                let woken = woken.lock().expect("woken");
                assert_eq!(woken.recv_timeout(PATIENCE), Ok("answered"));
            } else {
                assert_eq!(outcome.recv_timeout(PATIENCE), Ok(Ok("answered")));
            }
            caller.join().expect("first reader");
            if let Some(reading) = reading {
                let read = tokio::time::timeout(PATIENCE, reading).await;
                read.expect("the second reader in time")
                    .expect("the second reader");
            }
            until("the hook's call", || holders(&ch) == 1).await;
            // The first reply has confirmed the connection.
            assert_eq!(recorder.states(), [CONNECTED]);
            tasks.stop();
        });
    }
}
