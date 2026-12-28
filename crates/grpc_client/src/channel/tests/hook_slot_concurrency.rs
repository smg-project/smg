use std::{
    collections::HashMap,
    panic::{catch_unwind, AssertUnwindSafe},
    sync::Barrier,
    thread::{self, ThreadId},
};

use super::{
    super::TransportNotice,
    hook_slot::{
        assert_idle, confirm, connected, fail_dial, unconnected, until, until_pending, Recorder,
    },
    *,
};

const THREADS: usize = 4;

/// The last call must have given the state of the last accepted notice, which the epoch's parity
/// tells: a confirmation leaves it odd, a failed dial even.
fn assert_latest(calls: &[(TransportState, ThreadId)], end: &End) {
    let latest = if end.unconfirmed_epoch().is_none() {
        TransportState::Connected
    } else {
        TransportState::Failed
    };
    assert_eq!(calls.last().map(|(state, _)| *state), Some(latest));
}

fn calls_by_thread(calls: &[(TransportState, ThreadId)]) -> HashMap<ThreadId, usize> {
    let mut by_thread = HashMap::new();
    for (_, thread) in calls {
        *by_thread.entry(*thread).or_default() += 1;
    }
    by_thread
}

/// A hook that fails the test when two calls overlap.
fn exclusive(recorder: &Recorder, also: impl Fn() + Send + Sync + 'static) -> EngineDial {
    let recorder = recorder.clone();
    let running = AtomicBool::new(false);
    EngineDial::default().with_transport_hook(Some(Arc::new(move |state| {
        assert!(
            !running.swap(true, Ordering::AcqRel),
            "two hook calls overlap"
        );
        thread::yield_now();
        also();
        recorder.record(state);
        running.store(false, Ordering::Release);
    })))
}

#[tokio::test]
async fn racing_callers_run_the_hook_at_most_once_each_and_end_on_the_latest_state() {
    let peer = OkPeer::start("127.0.0.1:0").await;
    let recorder = Recorder::default();
    let (ch, end) = connected(&peer, &exclusive(&recorder, || {})).await;
    for run in 0..250 {
        end.advance_unconfirmed_epoch();
        let epoch = end.unconfirmed_epoch().expect("unconfirmed");
        let barrier = Barrier::new(THREADS);
        thread::scope(|scope| {
            for caller in 0..THREADS {
                let (ch, end, barrier) = (&ch, &end, &barrier);
                scope.spawn(move || {
                    barrier.wait();
                    ch.shared.notify(if caller == run % THREADS {
                        TransportNotice::ConnectionConfirmed { end, epoch }
                    } else {
                        TransportNotice::DialFailed
                    });
                });
            }
        });
        let calls = recorder.take_calls();
        assert_latest(&calls, &end);
        assert!(calls_by_thread(&calls).values().all(|&count| count == 1));
        assert_idle(&ch);
    }
    peer.stop().await;
}

#[tokio::test]
async fn a_hundred_thousand_racing_notices_end_on_the_latest_state() {
    const NOTICES: usize = 25_000;

    let peer = OkPeer::start("127.0.0.1:0").await;
    let recorder = Recorder::default();
    let watched = Arc::new(Mutex::new(None::<Channel>));
    let hook_watched = Arc::clone(&watched);
    let calls = AtomicUsize::new(0);
    let reentrant = Arc::new(AtomicUsize::new(0));
    let hook_reentrant = Arc::clone(&reentrant);
    let dial = exclusive(&recorder, move || {
        if calls.fetch_add(1, Ordering::AcqRel).is_multiple_of(16) {
            if let Some(ch) = &*hook_watched.lock().expect("watched") {
                hook_reentrant.fetch_add(1, Ordering::AcqRel);
                ch.shared.notify(TransportNotice::DialFailed);
            }
        }
    });
    let (ch, end) = connected(&peer, &dial).await;
    *watched.lock().expect("watched") = Some(ch.clone());
    thread::scope(|scope| {
        for caller in 0..THREADS {
            let (ch, end) = (&ch, &end);
            scope.spawn(move || {
                for _ in 0..NOTICES {
                    ch.shared.notify(match end.unconfirmed_epoch() {
                        Some(epoch) if caller == 0 => {
                            TransportNotice::ConnectionConfirmed { end, epoch }
                        }
                        _ => TransportNotice::DialFailed,
                    });
                }
            });
        }
    });
    let calls = recorder.take_calls();
    assert_latest(&calls, &end);
    assert!(calls.len() <= THREADS * NOTICES + reentrant.load(Ordering::Acquire));
    assert_idle(&ch);
    *watched.lock().expect("watched") = None;
    peer.stop().await;
}

#[tokio::test]
async fn a_panic_unwinds_only_the_caller_whose_notice_the_hook_ran_for() {
    let peer = OkPeer::start("127.0.0.1:0").await;
    let recorder = Recorder::default();
    let hook_recorder = recorder.clone();
    let dial = EngineDial::default().with_transport_hook(Some(Arc::new(move |state| {
        hook_recorder.record(state);
        assert_ne!(state, TransportState::Connected, "a hook that panics");
    })));
    let (ch, end) = connected(&peer, &dial).await;
    for _ in 0..200 {
        let mut stall = recorder.stall_next();
        let busy = fail_dial(&ch);
        stall.entered().await;
        let mut replaced = Vec::new();
        for _ in 0..THREADS - 2 {
            let caller = fail_dial(&ch);
            until_pending(&ch, &caller).await;
            replaced.push(caller);
        }
        let panicking = confirm(&ch, &end);
        until_pending(&ch, &panicking).await;
        let panicking_id = panicking.thread().id();
        drop(stall);
        busy.join().expect("busy caller");
        for caller in replaced {
            caller.join().expect("a replaced caller must not unwind");
        }
        assert!(
            panicking.join().is_err(),
            "the panic reaches its own caller"
        );
        assert_eq!(
            recorder.take_calls().last(),
            Some(&(TransportState::Connected, panicking_id))
        );
        assert_idle(&ch);
    }
    peer.stop().await;
}

#[test]
fn a_panic_among_racing_callers_unwinds_where_the_hook_ran_and_frees_the_hook() {
    let recorder = Recorder::default();
    let panicked = Arc::new(Mutex::new(None::<ThreadId>));
    let (hook_recorder, hook_panicked) = (recorder.clone(), Arc::clone(&panicked));
    let dial = EngineDial::default().with_transport_hook(Some(Arc::new(move |state| {
        hook_recorder.record(state);
        let first = hook_recorder.states().len() == 1;
        if first {
            *hook_panicked.lock().expect("panicked") = Some(thread::current().id());
        }
        assert!(!first, "a hook that panics");
    })));
    let ch = unconnected(&dial);
    for _ in 0..250 {
        let barrier = Barrier::new(THREADS);
        let unwound = Mutex::new(Vec::new());
        thread::scope(|scope| {
            for _ in 0..THREADS {
                scope.spawn(|| {
                    barrier.wait();
                    let notify = || ch.shared.notify(TransportNotice::DialFailed);
                    if catch_unwind(AssertUnwindSafe(notify)).is_err() {
                        let mut unwound = unwound.lock().expect("unwound");
                        unwound.push(thread::current().id());
                    }
                });
            }
        });
        let panicked = panicked.lock().expect("panicked").take();
        let unwound = unwound.into_inner().expect("unwound");
        assert_eq!(unwound, [panicked.expect("one call panics")]);
        assert_idle(&ch);

        let before = recorder.states().len();
        ch.shared.notify(TransportNotice::DialFailed);
        assert_eq!(recorder.take_calls().len(), before + 1);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn sustained_failures_leave_a_successful_call_its_own_callback_only() {
    const FAILURES: usize = 50;

    let peer = OkPeer::start("127.0.0.1:0").await;
    let recorder = Recorder::default();
    let (ch, end) = connected(&peer, &recorder.dial()).await;
    let runtime = tokio::runtime::Handle::current();
    for _ in 0..200 {
        end.advance_unconfirmed_epoch();
        let mut stall = recorder.stall_next();
        let (mut caller, runtime) = (ch.clone(), runtime.clone());
        let succeeding = thread::spawn(move || {
            runtime.block_on(async {
                let call = call(&mut caller, request("/s/m", tonic::body::Body::empty()));
                drain_recv_body(call.await.expect("rpc").into_body()).await;
            });
        });
        let succeeding_id = succeeding.thread().id();
        stall.entered().await;

        let failing: Vec<_> = (0..THREADS)
            .map(|_| {
                let shared = Arc::clone(&ch.shared);
                thread::spawn(move || {
                    for _ in 0..FAILURES {
                        shared.notify(TransportNotice::DialFailed);
                    }
                })
            })
            .collect();
        until("a failure is pending", || {
            ch.shared.hook_slot.lock().expect("slot").pending.is_some()
        })
        .await;
        drop(stall);
        succeeding.join().expect("succeeding caller");
        for caller in failing {
            caller.join().expect("failing caller");
        }
        let calls = recorder.take_calls();
        assert_eq!(calls_by_thread(&calls)[&succeeding_id], 1);
        assert_eq!(calls[0], (TransportState::Connected, succeeding_id));
        assert_latest(&calls, &end);
        assert_idle(&ch);
    }
    peer.stop().await;
}

#[tokio::test]
async fn a_confirmation_that_falls_leaves_the_failure_it_replaced() {
    let peer = OkPeer::start("127.0.0.1:0").await;
    let recorder = Recorder::default();
    let (ch, mut end) = connected(&peer, &recorder.dial()).await;
    for _ in 0..200 {
        let mut stall = recorder.stall_next();
        let busy = confirm(&ch, &end);
        stall.entered().await;
        let failing = fail_dial(&ch);
        until_pending(&ch, &failing).await;
        let confirming = confirm(&ch, &end);
        until_pending(&ch, &confirming).await;
        end = ch.shared.dial().await.expect("replacement").end;

        drop(stall);
        for caller in [busy, failing, confirming] {
            caller.join().expect("caller");
        }
        let states: Vec<_> = recorder.take_calls().iter().map(|call| call.0).collect();
        assert_eq!(states, [TransportState::Connected, TransportState::Failed]);
        assert_idle(&ch);
    }
    peer.stop().await;
}
