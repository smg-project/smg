use std::{
    future,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
};

use tokio::sync::oneshot;
use tonic::Code;

use super::*;
use crate::{
    metrics::{Identity, ServicerMetrics},
    requests::SHUTDOWN_MESSAGE,
    servicer::{Shared, WireState},
};

struct FakeState(Shared);

impl WireState for FakeState {
    fn shared(&self) -> &Shared {
        &self.0
    }
}

fn fake_state() -> Arc<FakeState> {
    let metrics = ServicerMetrics::new(
        &Identity {
            model: "embed-model".to_string(),
            wire: "test",
            ranks: 1,
            max_model_len: 100,
            matches_string_stops: false,
            processes_media: false,
            reports_cache_hits: false,
            serves_realtime: false,
        },
        true,
    )
    .expect("metrics recorder");
    Arc::new(FakeState(Shared::new(None, metrics, None, None)))
}

#[tokio::test]
async fn shutdown_cancellation_returns_unavailable_with_shutdown_message() {
    let state = fake_state();
    let (entered_tx, entered_rx) = oneshot::channel();
    let (result, ()) = tokio::join!(
        guarded(
            &state,
            "embed-shutdown".to_string(),
            false,
            "not supported",
            || async move {
                let _ = entered_tx.send(());
                future::pending::<Result<u32, Status>>().await
            },
        ),
        async {
            entered_rx.await.expect("call entered select");
            state.shared().registry.cancel_all().unwrap();
        }
    );

    let status = result.expect_err("shutdown must fail in-flight embed");
    assert_eq!(status.code(), Code::Unavailable);
    assert_eq!(status.message(), SHUTDOWN_MESSAGE);
    assert_eq!(state.shared().registry.active(), 0);
}

#[tokio::test]
async fn explicit_abort_returns_aborted_with_request_id() {
    let state = fake_state();
    let (entered_tx, entered_rx) = oneshot::channel();
    let (result, ()) = tokio::join!(
        guarded(
            &state,
            "embed-abort".to_string(),
            false,
            "not supported",
            || async move {
                let _ = entered_tx.send(());
                future::pending::<Result<u32, Status>>().await
            },
        ),
        async {
            entered_rx.await.expect("call entered select");
            assert_eq!(
                state
                    .shared()
                    .registry
                    .abort(&["embed-abort".to_string()])
                    .unwrap(),
                1
            );
        }
    );

    let status = result.expect_err("abort must fail in-flight embed");
    assert_eq!(status.code(), Code::Aborted);
    assert_eq!(status.message(), "embed request embed-abort was aborted");
    assert_eq!(state.shared().registry.active(), 0);
}

#[tokio::test]
async fn dropped_cancel_sender_maps_to_aborted_status() {
    let (tx, rx) = oneshot::channel::<CancelReason>();
    drop(tx);
    let status = cancelled_status(rx.await, "embed-dropped");
    assert_eq!(status.code(), Code::Aborted);
    assert_eq!(status.message(), "embed request embed-dropped was aborted");
}

#[tokio::test]
async fn guarded_validates_inputs_and_forwards_completed_result() {
    let state = fake_state();

    let empty_called = AtomicBool::new(false);
    let empty_err = guarded(&state, String::new(), false, "refused", || {
        empty_called.store(true, Ordering::Relaxed);
        async { Ok::<u32, Status>(0) }
    })
    .await
    .expect_err("empty request_id must be rejected");
    assert_eq!(empty_err.code(), Code::InvalidArgument);
    assert!(!empty_called.load(Ordering::Relaxed));

    let gen_called = AtomicBool::new(false);
    let gen_err = guarded(&state, "gen-1".to_string(), true, "no pooling", || {
        gen_called.store(true, Ordering::Relaxed);
        async { Ok::<u32, Status>(0) }
    })
    .await
    .expect_err("generation model must be rejected");
    assert_eq!(gen_err.code(), Code::InvalidArgument);
    assert_eq!(gen_err.message(), "no pooling");
    assert!(!gen_called.load(Ordering::Relaxed));

    let value = guarded(&state, "ok-1".to_string(), false, "no pooling", || async {
        Ok::<u32, Status>(42)
    })
    .await
    .expect("completed call must return Ok");
    assert_eq!(value, 42);
    assert_eq!(state.shared().registry.active(), 0);
}
