use std::{
    future::pending,
    pin::pin,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    task::{Context, Poll, Wake, Waker},
};

use axum::http::StatusCode;
use tokio::sync::oneshot;

use super::*;

#[tokio::test]
async fn guard_returns_inner_response_when_not_cancelled() {
    let guard = PreemptionGuard(Some(CancellationToken::new()));
    let resp = guard.guard(async { StatusCode::OK.into_response() }).await;
    assert_eq!(resp.status(), StatusCode::OK);
}

#[tokio::test]
async fn without_an_admission_token_the_inner_response_passes_through() {
    // Legacy mode: the extractor yields no token, and the guard runs the
    // work as it is; it must never short-circuit to Preempted.
    let guard = PreemptionGuard::default();
    let resp = guard.guard(async { StatusCode::OK.into_response() }).await;
    assert_eq!(resp.status(), StatusCode::OK);
}

#[tokio::test]
async fn guard_returns_preempted_when_token_cancelled() {
    let token = CancellationToken::new();
    token.cancel();
    let guard = PreemptionGuard(Some(token));
    // The work future never completes, so only the cancel arm can win.
    let resp = guard.guard(pending::<Response>()).await;
    assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
}

#[tokio::test]
async fn from_extensions_reads_the_admission_token_or_holds_none() {
    let mut extensions = Extensions::new();
    let resp = PreemptionGuard::from_extensions(&extensions)
        .guard(async { StatusCode::OK.into_response() })
        .await;
    assert_eq!(resp.status(), StatusCode::OK);

    let token = CancellationToken::new();
    extensions.insert(token.clone());
    token.cancel();
    let resp = PreemptionGuard::from_extensions(&extensions)
        .guard(pending::<Response>())
        .await;
    assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
}

/// The guard adds the wait for its token to the work, not a second copy of it.
#[test]
fn a_guard_holds_its_work_once() {
    let work = async {
        let held = [7u8; 4096];
        tokio::task::yield_now().await;
        held.to_vec().into_response()
    };
    let alone = size_of_val(&work);
    let guarded = size_of_val(&PreemptionGuard(Some(CancellationToken::new())).guard(work));
    assert!(
        guarded < alone + 256,
        "work of {alone} bytes takes {guarded} under the guard"
    );
}

/// Work that never answers and holds `held` until it is dropped.
fn waiting_work(held: &Arc<()>) -> impl Future<Output = Response> {
    let held = Arc::clone(held);
    async move {
        let _held = held;
        pending().await
    }
}

/// The guard's own future is still held when the work is seen dropped.
#[test]
fn a_preemption_while_the_work_waits_wakes_the_guard_to_drop_the_work_and_answer_preempted() {
    struct Woken(AtomicBool);
    impl Wake for Woken {
        fn wake(self: Arc<Self>) {
            self.0.store(true, Ordering::Release);
        }
    }

    let token = CancellationToken::new();
    let held = Arc::new(());
    let mut guarded = pin!(PreemptionGuard(Some(token.clone())).guard(waiting_work(&held)));
    let woken = Arc::new(Woken(AtomicBool::new(false)));
    let waker = Waker::from(Arc::clone(&woken));
    let mut cx = Context::from_waker(&waker);

    assert!(guarded.as_mut().poll(&mut cx).is_pending());
    token.cancel();
    assert!(woken.0.load(Ordering::Acquire), "the cancel woke nobody");
    let Poll::Ready(resp) = guarded.as_mut().poll(&mut cx) else {
        panic!("a preempted guard still waits");
    };
    assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(Arc::strong_count(&held), 1, "the work outlived the answer");
}

/// The edge ends a preempted request's body, so an answer its work has ready is not returned.
#[tokio::test]
async fn a_preempted_request_is_answered_preempted_without_a_poll_of_its_work() {
    // Sixty-four requests: an order drawn at each poll would run the work of some.
    for _ in 0..64 {
        let token = CancellationToken::new();
        token.cancel();
        let ran = AtomicBool::new(false);
        let work = async {
            ran.store(true, Ordering::Release);
            StatusCode::OK.into_response()
        };
        let resp = PreemptionGuard(Some(token)).guard(work).await;
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert!(
            !ran.load(Ordering::Acquire),
            "a preempted request's work ran"
        );
    }
}

/// Both land while the work waits; with no preemption, the answer is returned.
#[test]
fn an_answer_that_lands_with_the_preemption_is_not_returned() {
    for preempt in [true, false] {
        let token = CancellationToken::new();
        let (answer, receiver) = oneshot::channel::<Response>();
        let work = async move {
            receiver
                .await
                .unwrap_or_else(|_| StatusCode::GONE.into_response())
        };
        let mut guarded = pin!(PreemptionGuard(Some(token.clone())).guard(work));
        let mut cx = Context::from_waker(Waker::noop());

        assert!(guarded.as_mut().poll(&mut cx).is_pending());
        assert!(answer.send(StatusCode::OK.into_response()).is_ok());
        if preempt {
            token.cancel();
        }
        let Poll::Ready(resp) = guarded.as_mut().poll(&mut cx) else {
            panic!("the guard still waits");
        };
        let expected = if preempt {
            StatusCode::SERVICE_UNAVAILABLE
        } else {
            StatusCode::OK
        };
        assert_eq!(resp.status(), expected);
    }
}

/// A client that leaves drops the guard's future, and the work goes with it.
#[test]
fn a_guard_dropped_while_its_work_waits_drops_the_work() {
    let held = Arc::new(());
    let guard = PreemptionGuard(Some(CancellationToken::new()));
    let mut guarded = Box::pin(guard.guard(waiting_work(&held)));
    let mut cx = Context::from_waker(Waker::noop());

    assert!(guarded.as_mut().poll(&mut cx).is_pending());
    assert_eq!(Arc::strong_count(&held), 2, "the waiting work is held");
    drop(guarded);
    assert_eq!(Arc::strong_count(&held), 1, "the work outlived its guard");
}
