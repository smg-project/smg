use std::{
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
const CALLERS: usize = 4;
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

/// Runs `test` on a thread of its own under a deadline: a report that waits for good fails the test, and
/// does not hang it.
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

    /// Runs `also` in each hook call with the number of calls so far.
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

fn calls_of(calls: &[(TransportState, ThreadId)], thread: ThreadId) -> usize {
    calls.iter().filter(|call| call.1 == thread).count()
}

/// The channel that a hook belongs to, for the hook.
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

fn unconnected(dial: &EngineDial) -> Channel {
    Channel::unconnected_with("http://127.0.0.1:1", DEFAULT_CONNECT_TIMEOUT, dial).expect("channel")
}

async fn connected(peer: &OkPeer, dial: &EngineDial) -> (Channel, Arc<End>) {
    let ch = connect_channel_with(&peer.url, DEFAULT_CONNECT_TIMEOUT, dial)
        .await
        .expect("connect");
    health_check(&ch).await;
    let end = ch.shared.live().expect("live").end;
    (ch, end)
}

/// Makes `next`'s connection the live one, as a redial does, and returns the connection before it. While
/// that is held, its task has no end to report.
fn replace_live(ch: &Channel, next: &Channel) -> Option<Connection> {
    let next = next.shared.live();
    std::mem::replace(&mut *ch.shared.live.lock().expect("live"), next)
}

/// Reports on a thread of its own. As a connection's task or a reply does, it takes hold of the
/// channel's state just before it reports, so `holders` counts it from then on.
pub(super) fn report(
    ch: &Channel,
    end: Option<&Arc<End>>,
    state: TransportState,
) -> JoinHandle<()> {
    let (shared, end) = (Arc::downgrade(&ch.shared), end.cloned());
    thread::spawn(move || {
        let shared = shared.upgrade().expect("channel");
        shared.notify(end.as_ref(), state);
    })
}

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

async fn report_waiting(
    ch: &Channel,
    end: Option<&Arc<End>>,
    state: TransportState,
) -> JoinHandle<()> {
    let count = holders(ch) + 1;
    let caller = report(ch, end, state);
    until_holders(ch, count).await;
    caller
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
async fn arrived_reply(ch: &Channel) -> RecvBody {
    let business = request("/s/m", tonic::body::Body::empty());
    let reply = call(&mut ch.clone(), business).await.expect("reply");
    assert!(reply.body().confirm.is_some(), "it reports nothing");
    health_check(ch).await;
    reply.into_body()
}

/// Makes a call that the hook never hears of. What the peer sent before is here when it ends, and a new
/// connection has its task running.
pub(super) async fn health_check(ch: &Channel) {
    let check = request("/grpc.health.v1.Health/Check", tonic::body::Body::empty());
    let reply = call(&mut ch.clone(), check).await.expect("health check");
    read_ok(reply.into_body()).await;
}

/// Ends the connection that `peer` accepted last from the peer's side.
pub(super) async fn end_connection(peer: &OkPeer) {
    until("the peer keeps the connection", || peer.connections() > 0).await;
    let connection = peer.connections.lock().expect("connections").pop();
    connection.expect("the peer's connection").abort();
}

#[test]
fn reports_about_another_connection_and_repeats_are_ignored() {
    in_time(async {
        let peer = OkPeer::start("127.0.0.1:0").await;
        let recorder = Recorder::default();
        let (ch, live) = connected(&peer, &recorder.dial()).await;
        let other = Arc::new(End::default());
        ch.shared.notify(Some(&other), FAILED);
        ch.shared.notify(Some(&other), CONNECTED);
        assert_eq!(recorder.states(), []);
        ch.shared.notify(Some(&live), CONNECTED);
        ch.shared.notify(Some(&live), CONNECTED);
        ch.shared.notify(Some(&live), FAILED);
        ch.shared.notify(Some(&live), FAILED);
        assert_eq!(recorder.states(), [CONNECTED, FAILED]);
        ch.shared.notify(None, FAILED);
        ch.shared.notify(None, FAILED);
        assert_eq!(recorder.states(), [CONNECTED, FAILED, FAILED, FAILED]);
    });
}

#[test]
fn a_confirmation_that_waited_is_told_only_while_it_stands() {
    in_time(async {
        let peer = OkPeer::start("127.0.0.1:0").await;
        for meanwhile in [
            "nothing",
            "replaced",
            "closed",
            "reported failed",
            "dial failed",
        ] {
            let recorder = Recorder::default();
            let (ch, end) = connected(&peer, &recorder.dial()).await;
            let (next, _) = connected(&peer, &EngineDial::default()).await;
            let mut stall = recorder.stall_next();
            // The first report is about the connection's end, which each case then takes back.
            let busy = report(&ch, Some(&end), FAILED);
            stall.entered().await;
            end.failed_reported.store(false, Ordering::Release);
            let confirming = report_waiting(&ch, Some(&end), CONNECTED).await;
            let mut replaced = None;
            match meanwhile {
                "replaced" => replaced = replace_live(&ch, &next),
                "closed" => end.closed.store(true, Ordering::Release),
                "reported failed" => end.failed_reported.store(true, Ordering::Release),
                "dial failed" => end.confirmed.store(true, Ordering::Release),
                _ => {}
            }
            drop(stall);
            busy.join().expect("busy caller");
            confirming.join().expect("confirming caller");
            let expected: &[_] = if meanwhile == "nothing" {
                &[FAILED, CONNECTED]
            } else {
                &[FAILED]
            };
            assert_eq!(recorder.states(), expected, "{meanwhile}");
            drop(replaced);
        }
    });
}

#[test]
fn a_failure_that_waited_is_dropped_once_another_connection_is_live() {
    in_time(async {
        let peer = OkPeer::start("127.0.0.1:0").await;
        let recorder = Recorder::default();
        let (ch, mut live) = connected(&peer, &recorder.dial()).await;
        for _ in 0..20 {
            let (next, next_live) = connected(&peer, &EngineDial::default()).await;
            let mut stall = recorder.stall_next();
            let busy = report(&ch, None, FAILED);
            stall.entered().await;
            let failing = report_waiting(&ch, Some(&live), FAILED).await;
            let replaced = replace_live(&ch, &next);
            live = next_live;
            let confirming = report_waiting(&ch, Some(&live), CONNECTED).await;

            let told = [
                (FAILED, busy.thread().id()),
                (CONNECTED, confirming.thread().id()),
            ];
            drop(stall);
            for caller in [busy, failing, confirming] {
                caller.join().expect("caller");
            }
            assert_eq!(recorder.take_calls(), told);
            drop(replaced);
        }
    });
}

#[test]
fn a_failed_dial_that_waited_is_told_and_counts_for_the_connection_live_at_its_turn() {
    in_time(async {
        let peer = OkPeer::start("127.0.0.1:0").await;
        for run in 0..20 {
            let live_before = run % 2 == 0;
            let recorder = Recorder::default();
            let ch = if live_before {
                connected(&peer, &recorder.dial()).await.0
            } else {
                unconnected(&recorder.dial())
            };
            let (next, next_live) = connected(&peer, &EngineDial::default()).await;
            let mut stall = recorder.stall_next();
            let busy = report(&ch, None, FAILED);
            stall.entered().await;
            let failing = report_waiting(&ch, None, FAILED).await;
            let replaced = replace_live(&ch, &next);
            assert_eq!(replaced.is_some(), live_before);

            let told = [
                (FAILED, busy.thread().id()),
                (FAILED, failing.thread().id()),
            ];
            drop(stall);
            busy.join().expect("busy caller");
            failing.join().expect("failing caller");
            assert_eq!(recorder.take_calls(), told, "live_before={live_before}");
            ch.shared.notify(Some(&next_live), CONNECTED);
            assert_eq!(recorder.states(), [], "an earlier reply confirms it");
            drop(replaced);
        }
    });
}

/// The whole answer arrives, and while the hook is busy, it is read and the connection ends, in either
/// order. The hook panics when it hears of the end.
#[test]
fn a_reply_whose_connection_ends_before_its_turn_is_not_told_and_does_not_unwind() {
    in_time(async {
        let tasks = Tasks::new();
        let peer = OkPeer::start("127.0.0.1:0").await;
        for read_first in [true, false].repeat(10) {
            let recorder = Recorder::default();
            let dial = recorder.dial_and(|calls| assert_ne!(calls, 2, "a hook that panics"));
            let (ch, end) = tasks.connected(&peer, dial).await;
            let reply = arrived_reply(&ch).await;
            let mut stall = recorder.stall_next();
            let busy = report(&ch, None, FAILED);
            stall.entered().await;
            // Only the connection's end is to stand against the reply, not this failed dial.
            end.confirmed.store(false, Ordering::Release);
            let before = holders(&ch);
            let runtime = Handle::current();
            let read = || thread::spawn(move || runtime.block_on(read_ok(reply)));
            let reading = if read_first {
                let reading = read();
                until_holders(&ch, before + 1).await;
                end_connection(&peer).await;
                reading
            } else {
                end_connection(&peer).await;
                until_holders(&ch, before + 1).await;
                read()
            };
            until_holders(&ch, before + 2).await;
            assert!(end.closed.load(Ordering::Acquire));

            let reading_id = reading.thread().id();
            drop(stall);
            busy.join().expect("busy caller");
            reading.join().expect("reading caller");
            until("both reports", || holders(&ch) == 1).await;
            let calls = recorder.take_calls();
            assert_eq!(calls.len(), 2);
            assert_eq!(calls[1].0, FAILED);
            assert_eq!(calls_of(&calls, reading_id), 0);
        }
        tasks.stop();
    });
}

#[test]
fn racing_callers_each_tell_their_own_reports_one_at_a_time() {
    const REPORTS: usize = 500;

    in_time(async {
        let recorder = Recorder::default();
        let running = AtomicBool::new(false);
        let ch = unconnected(&recorder.dial_and(move |_| {
            assert!(!running.swap(true, Ordering::AcqRel), "two calls overlap");
            thread::yield_now();
            running.store(false, Ordering::Release);
        }));
        let mut stall = recorder.stall_next();
        let caller = |_| {
            let shared = Arc::downgrade(&ch.shared);
            thread::spawn(move || {
                for _ in 0..REPORTS {
                    shared.upgrade().expect("channel").notify(None, FAILED);
                }
            })
        };
        let callers: Vec<_> = (0..CALLERS).map(caller).collect();
        stall.entered().await;
        until_holders(&ch, 1 + CALLERS).await;
        drop(stall);
        let caller_ids: Vec<_> = callers.iter().map(|c| c.thread().id()).collect();
        for caller in callers {
            caller.join().expect("caller");
        }
        let calls = recorder.take_calls();
        assert_eq!(calls.len(), CALLERS * REPORTS);
        for caller in caller_ids {
            assert_eq!(calls_of(&calls, caller), REPORTS);
        }
    });
}

#[test]
fn a_confirmation_that_races_failed_dials_is_told_before_them_or_never() {
    const RUNS: usize = 40;

    in_time(async {
        let peer = OkPeer::start("127.0.0.1:0").await;
        let recorder = Recorder::default();
        let (ch, end) = connected(&peer, &recorder.dial()).await;
        let mut told = 0;
        for run in 0..RUNS {
            let mut stall = recorder.stall_next();
            let mut callers = vec![report(&ch, None, FAILED)];
            stall.entered().await;
            end.confirmed.store(false, Ordering::Release);
            for caller in 0..CALLERS {
                let (end, state) = if caller == run % CALLERS {
                    (Some(&end), CONNECTED)
                } else {
                    (None, FAILED)
                };
                callers.push(report_waiting(&ch, end, state).await);
            }
            drop(stall);
            for caller in callers {
                caller.join().expect("caller");
            }
            let states: Vec<_> = recorder.take_calls().iter().map(|call| call.0).collect();
            let first = usize::from(states[1] == CONNECTED);
            assert_eq!(states[0], FAILED);
            assert_eq!(states[1 + first..], [FAILED; CALLERS - 1]);
            told += first;
        }
        assert!(0 < told && told < RUNS, "one order only: {told} of {RUNS}");
    });
}

#[test]
fn a_panic_among_racing_callers_unwinds_only_the_caller_whose_report_it_was() {
    in_time(async {
        let recorder = Recorder::default();
        let dial = recorder.dial_and(|calls| assert_ne!(calls, 1, "a hook that panics"));
        let ch = unconnected(&dial);
        for _ in 0..20 {
            let mut stall = recorder.stall_next();
            let callers: Vec<_> = (0..CALLERS).map(|_| report(&ch, None, FAILED)).collect();
            stall.entered().await;
            until_holders(&ch, 1 + CALLERS).await;
            drop(stall);
            let mut unwound = Vec::new();
            for caller in callers {
                let id = caller.thread().id();
                if caller.join().is_err() {
                    unwound.push(id);
                }
            }
            let calls = recorder.take_calls();
            assert_eq!(calls.len(), CALLERS);
            assert_eq!(unwound, [calls[0].1]);
        }
    });
}

#[test]
fn sustained_failures_leave_a_successful_call_its_own_report_only() {
    in_time(async {
        let peer = OkPeer::start("127.0.0.1:0").await;
        let recorder = Recorder::default();
        let (ch, end) = connected(&peer, &recorder.dial()).await;
        for _ in 0..20 {
            end.confirmed.store(false, Ordering::Release);
            let (reply, runtime) = (arrived_reply(&ch).await, Handle::current());
            let mut stall = recorder.stall_next();
            let succeeding = thread::spawn(move || runtime.block_on(read_ok(reply)));
            let succeeding_id = succeeding.thread().id();
            stall.entered().await;
            let mut failing = Vec::new();
            for _ in 0..CALLERS {
                failing.push(report_waiting(&ch, None, FAILED).await);
            }
            drop(stall);
            succeeding.join().expect("succeeding caller");
            for caller in failing {
                caller.join().expect("failing caller");
            }
            let calls = recorder.take_calls();
            assert_eq!(calls[0], (CONNECTED, succeeding_id));
            assert_eq!(calls_of(&calls, succeeding_id), 1);
            assert_eq!(calls.len(), 1 + CALLERS);
        }
    });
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

    /// Runs `work` on this runtime and waits for it from another.
    pub(super) async fn run<T: Send + 'static>(
        &self,
        work: impl Future<Output = T> + Send + 'static,
    ) -> T {
        self.0.spawn(work).await.expect("a task")
    }

    async fn connected(&self, peer: &OkPeer, dial: EngineDial) -> (Channel, Arc<End>) {
        let url = peer.url.clone();
        let connect =
            async move { connect_channel_with(&url, DEFAULT_CONNECT_TIMEOUT, &dial).await };
        let ch = self.run(connect).await.expect("connect");
        health_check(&ch).await;
        let end = ch.shared.live().expect("live").end;
        (ch, end)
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
        let (ch, _) = connected(&peer, &watching(&own)).await;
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

/// How long a hook that must be stuck is watched.
const WATCHED: Duration = Duration::from_millis(300);

/// One poll is enough, as the whole reply is here. The reply of another channel shows that. The hook's
/// thread and its report are left behind stuck.
#[test]
fn a_hook_that_reads_a_reply_of_its_own_channel_never_returns() {
    for is_own in [false, true] {
        in_time(async move {
            let peer = OkPeer::start("127.0.0.1:0").await;
            let (recorder, reply) = (Recorder::default(), Arc::new(Mutex::new(None::<RecvBody>)));
            let (told, outcome) = mpsc::channel();
            let taken = Arc::clone(&reply);
            let dial = recorder.dial_and(move |_| {
                let reply = taken.lock().expect("reply").take().expect("one hook call");
                let _ = told.send(read_ok(reply).now_or_never().is_some());
            });
            let (ch, _) = connected(&peer, &dial).await;
            let (other, _) = connected(&peer, &Recorder::default().dial()).await;
            let read = arrived_reply(if is_own { &ch } else { &other }).await;
            *reply.lock().expect("reply") = Some(read);
            let mut stall = recorder.stall_next();
            let caller = report(&ch, None, FAILED);
            stall.entered().await;
            drop(stall);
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
                caller.join().expect("caller");
            }
        });
    }
}

/// The call reports nothing, but its connection's one worker waits for the hook. It is answered as soon
/// as the hook gives up.
#[test]
fn a_hook_that_waits_for_a_call_hangs_while_another_report_blocks_the_worker() {
    for other_reports in [false, true] {
        in_time(async move {
            let tasks = Tasks::new();
            let peer = OkPeer::start("127.0.0.1:0").await;
            let (recorder, own) = (Recorder::default(), Own::default());
            let (wake, woken) = mpsc::channel();
            let (answered, woken) = (wake.clone(), Arc::new(Mutex::new(woken)));
            let (told, outcome) = mpsc::channel();
            let (hooked, waiting, runtime) = (own.clone(), Arc::clone(&woken), Handle::current());
            let dial = recorder.dial_and(move |_| {
                let (ch, answered) = (hooked.channel().expect("channel"), answered.clone());
                drop(runtime.spawn(async move {
                    health_check(&ch).await;
                    let _ = answered.send("answered");
                }));
                let _ = told.send(waiting.lock().expect("woken").recv_timeout(PATIENCE));
            });
            let (ch, _) = tasks.connected(&peer, dial).await;
            own.set(&ch);
            let reply = arrived_reply(&ch).await;
            let mut stall = recorder.stall_next();
            let caller = report(&ch, None, FAILED);
            stall.entered().await;
            if other_reports {
                let count = holders(&ch) + 1;
                drop(tasks.0.spawn(read_ok(reply)));
                until_holders(&ch, count).await;
            }
            drop(stall);
            if other_reports {
                let hangs = Err(mpsc::RecvTimeoutError::Timeout);
                assert_eq!(outcome.recv_timeout(WATCHED), hangs);
                wake.send("gave up").expect("the hook waits");
                assert_eq!(outcome.recv_timeout(PATIENCE), Ok(Ok("gave up")));
                let woken = woken.lock().expect("woken");
                assert_eq!(woken.recv_timeout(PATIENCE), Ok("answered"));
            } else {
                assert_eq!(outcome.recv_timeout(PATIENCE), Ok(Ok("answered")));
            }
            caller.join().expect("caller");
            until("the other report", || holders(&ch) == 1).await;
            // The reply is from before the failed dial, so it confirms nothing.
            assert_eq!(recorder.states(), [FAILED]);
            tasks.stop();
        });
    }
}
