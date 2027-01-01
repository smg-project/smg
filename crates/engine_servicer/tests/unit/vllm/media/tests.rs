use std::{
    future::Future,
    hint::spin_loop,
    pin::Pin,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Barrier,
    },
    task::{Context, Poll, Waker},
    thread,
    time::Duration,
};

use tonic::Code;

use super::{
    BoxFuture, MediaError, MediaGate, MediaProcessor, MediaRequest, ProcessedMedia,
    PIXEL_MODALITIES,
};

struct StubProcessor {
    max_inflight: usize,
}

impl MediaProcessor for StubProcessor {
    fn name(&self) -> &str {
        "stub"
    }

    fn schemes(&self) -> String {
        "https".to_string()
    }

    fn source(&self) -> &str {
        "test"
    }

    fn max_inflight(&self) -> usize {
        self.max_inflight
    }

    fn modalities(&self) -> &'static [&'static str] {
        PIXEL_MODALITIES
    }

    fn applies_item_hints(&self) -> bool {
        false
    }

    fn probe(&self) -> BoxFuture<bool> {
        Box::pin(async { true })
    }

    fn process(&self, _request: MediaRequest) -> BoxFuture<Result<ProcessedMedia, MediaError>> {
        Box::pin(async { Ok(ProcessedMedia::default()) })
    }
}

fn gate_with(max_inflight: usize) -> MediaGate {
    MediaGate::new(Arc::new(StubProcessor { max_inflight }))
}

fn poll_once<F: Future + Unpin>(fut: &mut F) -> Poll<F::Output> {
    let mut cx = Context::from_waker(Waker::noop());
    Pin::new(fut).poll(&mut cx)
}

#[test]
fn a_free_slot_is_taken_whatever_the_waiter_count() {
    for limit in [1usize, 2] {
        let gate = gate_with(limit);
        gate.waiting.store(limit, Ordering::Release);
        let mut held = Vec::with_capacity(limit);
        for _ in 0..limit {
            match poll_once(&mut Box::pin(gate.acquire())) {
                Poll::Ready(Ok(permit)) => held.push(permit),
                other => panic!("a free slot was refused with waiting={limit}: {other:?}"),
            }
            assert_eq!(
                gate.waiting.load(Ordering::Acquire),
                limit,
                "taking a free permit must not modify waiting"
            );
        }
        gate.waiting.store(0, Ordering::Release);
        drop(held);
        assert_eq!(gate.inflight.available_permits(), limit);
    }
}

#[test]
fn concurrent_acquire_with_free_slot_never_sheds() {
    const ROUNDS: usize = 20_000;
    for limit in [1usize, 2] {
        let callers = limit * 2;
        let gate = Arc::new(gate_with(limit));
        let start = Arc::new(Barrier::new(callers));
        let finish = Arc::new(Barrier::new(callers));
        let stop = Arc::new(AtomicBool::new(false));
        let runtimes: Vec<_> = (0..callers)
            .map(|_| {
                tokio::runtime::Builder::new_current_thread()
                    .enable_time()
                    .build()
                    .expect("runtime")
            })
            .collect();

        let all_failures: Vec<Vec<(usize, String)>> = thread::scope(|s| {
            let handles: Vec<_> = runtimes
                .into_iter()
                .map(|rt| {
                    let gate = Arc::clone(&gate);
                    let start = Arc::clone(&start);
                    let finish = Arc::clone(&finish);
                    let stop = Arc::clone(&stop);
                    s.spawn(move || {
                        let mut failures = Vec::new();
                        for round in 0..ROUNDS {
                            start.wait();
                            let res = rt.block_on(async {
                                tokio::time::timeout(Duration::from_secs(5), gate.acquire()).await
                            });
                            match res {
                                Ok(Ok(permit)) => {
                                    if round % 64 == 0 && gate.waiting.load(Ordering::Acquire) == 0
                                    {
                                        thread::yield_now();
                                    }
                                    for _ in 0..128 {
                                        if gate.waiting.load(Ordering::Acquire) > 0 {
                                            break;
                                        }
                                        spin_loop();
                                    }
                                    drop(permit);
                                }
                                Ok(Err(status)) => {
                                    failures.push((round, status.to_string()));
                                    stop.store(true, Ordering::Release);
                                }
                                Err(_) => {
                                    failures.push((round, "timed out".to_string()));
                                    stop.store(true, Ordering::Release);
                                }
                            }
                            finish.wait();
                            if stop.load(Ordering::Acquire) {
                                break;
                            }
                        }
                        failures
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("worker thread"))
                .collect()
        });

        let total_failures: usize = all_failures.iter().map(Vec::len).sum();
        assert_eq!(
            total_failures,
            0,
            "spurious refusals with max_inflight={limit} and {callers} callers: first={:?}",
            all_failures.iter().find_map(|f| f.first())
        );
        assert_eq!(gate.waiting.load(Ordering::Acquire), 0);
        assert_eq!(gate.inflight.available_permits(), limit);
    }
}

#[tokio::test]
async fn saturated_gate_rejects_beyond_inflight_and_waiter_cap() {
    for limit in [1usize, 2] {
        let gate = gate_with(limit);
        let mut held = Vec::with_capacity(limit);
        for _ in 0..limit {
            held.push(gate.acquire().await.expect("free inflight permit"));
        }
        assert_eq!(gate.inflight.available_permits(), 0);
        assert_eq!(gate.waiting.load(Ordering::Acquire), 0);

        let mut waiters = Vec::with_capacity(limit);
        for _ in 0..limit {
            let mut fut = Box::pin(gate.acquire());
            assert!(matches!(poll_once(&mut fut), Poll::Pending));
            waiters.push(fut);
        }
        assert_eq!(gate.waiting.load(Ordering::Acquire), limit);

        let expected_msg = format!(
            "worker is saturated: {limit} multimodal requests in flight and as many waiting"
        );
        let status = tokio::time::timeout(Duration::from_millis(200), gate.acquire())
            .await
            .expect("saturated acquire must reject immediately")
            .expect_err("caller past inflight+waiter cap must be rejected");
        assert_eq!(status.code(), Code::Unavailable);
        assert_eq!(status.message(), expected_msg);

        drop(waiters.pop());
        assert_eq!(gate.waiting.load(Ordering::Acquire), limit - 1);
        let mut replacement = Box::pin(gate.acquire());
        assert!(matches!(poll_once(&mut replacement), Poll::Pending));
        waiters.push(replacement);
        assert_eq!(gate.waiting.load(Ordering::Acquire), limit);

        let status = tokio::time::timeout(Duration::from_millis(200), gate.acquire())
            .await
            .expect("saturated acquire after replacement must reject immediately")
            .expect_err("extra caller after replacement must be rejected");
        assert_eq!(status.code(), Code::Unavailable);
        assert_eq!(status.message(), expected_msg);

        drop(held);
        let mut acquired = Vec::with_capacity(limit);
        for mut fut in waiters {
            match poll_once(&mut fut) {
                Poll::Ready(Ok(permit)) => acquired.push(permit),
                Poll::Ready(Err(err)) => panic!("queued waiter failed: {err}"),
                Poll::Pending => panic!("queued waiter did not receive released permit"),
            }
        }
        assert_eq!(gate.waiting.load(Ordering::Acquire), 0);
        drop(acquired);
        assert_eq!(gate.inflight.available_permits(), limit);
    }
}

#[tokio::test]
async fn try_acquire_does_not_bypass_queued_waiter() {
    let gate = gate_with(2);
    let p1 = gate.acquire().await.expect("first permit");
    let p2 = gate.acquire().await.expect("second permit");

    let mut queued = Box::pin(gate.acquire());
    assert!(matches!(poll_once(&mut queued), Poll::Pending));
    assert_eq!(gate.waiting.load(Ordering::Acquire), 1);

    drop(p1);
    assert_eq!(gate.inflight.available_permits(), 0);

    let mut newcomer = Box::pin(gate.acquire());
    assert!(matches!(poll_once(&mut newcomer), Poll::Pending));
    assert_eq!(gate.waiting.load(Ordering::Acquire), 2);

    let p_queued = match poll_once(&mut queued) {
        Poll::Ready(Ok(permit)) => permit,
        Poll::Ready(Err(err)) => panic!("queued waiter failed: {err}"),
        Poll::Pending => panic!("queued waiter did not receive released permit"),
    };
    assert_eq!(gate.waiting.load(Ordering::Acquire), 1);

    drop(p2);
    let p_newcomer = match poll_once(&mut newcomer) {
        Poll::Ready(Ok(permit)) => permit,
        Poll::Ready(Err(err)) => panic!("newcomer waiter failed: {err}"),
        Poll::Pending => panic!("newcomer did not receive second released permit"),
    };
    assert_eq!(gate.waiting.load(Ordering::Acquire), 0);

    drop(p_queued);
    drop(p_newcomer);
    assert_eq!(gate.inflight.available_permits(), 2);

    let single = gate_with(1);
    let s1 = single.acquire().await.expect("single permit");
    let mut single_queued = Box::pin(single.acquire());
    assert!(matches!(poll_once(&mut single_queued), Poll::Pending));
    drop(s1);
    assert_eq!(single.inflight.available_permits(), 0);
    let mut single_newcomer = Box::pin(single.acquire());
    assert!(matches!(
        poll_once(&mut single_newcomer),
        Poll::Ready(Err(status)) if status.code() == Code::Unavailable
    ));
    let s_queued = match poll_once(&mut single_queued) {
        Poll::Ready(Ok(permit)) => permit,
        Poll::Ready(Err(err)) => panic!("queued single waiter failed: {err}"),
        Poll::Pending => panic!("queued single waiter did not receive released permit"),
    };
    drop(s_queued);
    assert_eq!(single.waiting.load(Ordering::Acquire), 0);
    assert_eq!(single.inflight.available_permits(), 1);
}

#[tokio::test]
async fn closed_semaphore_returns_shutting_down_status() {
    let gate = gate_with(1);
    gate.inflight.close();
    let status = gate
        .acquire()
        .await
        .expect_err("closed semaphore must fail acquire");
    assert_eq!(status.code(), Code::Unavailable);
    assert_eq!(status.message(), "media processing is shutting down");
    assert_eq!(gate.waiting.load(Ordering::Acquire), 0);
}
