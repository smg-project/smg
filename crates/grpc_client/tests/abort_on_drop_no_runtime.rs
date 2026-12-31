//! Dropping or releasing an `AbortOnDropStream` outside a Tokio runtime must not panic, while
//! dropping inside a runtime still dispatches the detached abort RPC.

use std::{
    pin::Pin,
    task::{Context, Poll},
    time::Duration,
};

use futures::{task::noop_waker_ref, Stream};
use smg_grpc_client::{RequestDeadline, VllmEngineClient};

mod common;
use common::{generate_request, spawn_mock, wait_for_abort};

#[test]
fn dropping_unfinished_stream_outside_tokio_runtime_does_not_panic() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();

    let (stream, state) = rt.block_on(async {
        let (endpoint, state) = spawn_mock().await.unwrap();
        let client = VllmEngineClient::connect(&endpoint).await.unwrap();
        let stream = client.generate(generate_request("no-rt-1")).await.unwrap();
        (stream, state)
    });

    // Drop on a plain OS thread with no Tokio runtime context entered.
    std::thread::spawn(move || drop(stream))
        .join()
        .expect("dropping AbortOnDropStream outside a Tokio runtime must not panic");

    rt.block_on(async {
        let tx = state.lock_tx().clone().unwrap();
        tokio::time::timeout(Duration::from_secs(2), tx.closed())
            .await
            .expect("backend stream must close when dropped without a runtime");
        assert!(
            state.aborted_ids().is_empty(),
            "no detached abort RPC can be spawned without a runtime"
        );
    });
}

#[test]
fn dropping_unfinished_stream_during_unwind_outside_tokio_runtime_does_not_double_panic() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();

    let stream = rt.block_on(async {
        let (endpoint, _state) = spawn_mock().await.unwrap();
        let client = VllmEngineClient::connect(&endpoint).await.unwrap();
        client.generate(generate_request("unwind-1")).await.unwrap()
    });

    let caught = std::thread::spawn(move || {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            let _held = stream;
            panic!("intentional unwind");
        }))
    })
    .join()
    .expect("plain thread must not abort on drop during unwind");
    assert!(caught.is_err());
}

#[test]
fn dropping_unfinished_stream_after_runtime_shutdown_does_not_panic() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();

    let stream = rt.block_on(async {
        let (endpoint, _state) = spawn_mock().await.unwrap();
        let client = VllmEngineClient::connect(&endpoint).await.unwrap();
        client
            .generate(generate_request("shutdown-1"))
            .await
            .unwrap()
    });

    drop(rt);
    drop(stream);
}

#[tokio::test]
async fn dropping_unfinished_stream_inside_tokio_runtime_still_sends_abort() {
    let (endpoint, state) = spawn_mock().await.unwrap();
    let client = VllmEngineClient::connect(&endpoint).await.unwrap();

    let stream = client.generate(generate_request("in-rt-1")).await.unwrap();
    drop(stream);

    assert_eq!(wait_for_abort(&state).await, ["in-rt-1"]);
}

#[test]
fn dropping_completed_stream_inside_and_outside_tokio_runtime_skips_abort() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();

    let (client, outside_stream, state) = rt.block_on(async {
        let (endpoint, state) = spawn_mock().await.unwrap();
        let client = VllmEngineClient::connect(&endpoint).await.unwrap();

        let inside_stream = client
            .generate(generate_request("done-in-rt"))
            .await
            .unwrap();
        inside_stream.mark_completed();
        drop(inside_stream);

        let outside_stream = client
            .generate(generate_request("done-no-rt"))
            .await
            .unwrap();
        outside_stream.mark_completed();
        (client, outside_stream, state)
    });

    std::thread::spawn(move || drop(outside_stream))
        .join()
        .expect("dropping a completed stream outside a runtime must not panic");

    // Drop an uncompleted canary stream on the same client to wait for an abort round-trip.
    rt.block_on(async {
        let canary = client
            .generate(generate_request("canary-abort"))
            .await
            .unwrap();
        drop(canary);
        assert_eq!(wait_for_abort(&state).await, ["canary-abort"]);
    });
}

#[test]
fn deadline_release_outside_tokio_runtime_closes_stream_without_panicking() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();

    let stream = rt.block_on(async {
        let (endpoint, _state) = spawn_mock().await.unwrap();
        let client = VllmEngineClient::connect(&endpoint).await.unwrap();
        let stream = client
            .generate(generate_request("deadline-no-rt"))
            .await
            .unwrap();
        tokio::time::pause();
        let stream = stream.with_deadline(RequestDeadline::after(Duration::from_millis(10)));
        tokio::time::advance(Duration::from_millis(25)).await;
        stream
    });

    // Polling an expired stream outside a Tokio runtime triggers `StreamState::release()`.
    std::thread::spawn(move || {
        let mut stream = stream;
        let mut cx = Context::from_waker(noop_waker_ref());
        let first = Pin::new(&mut stream).poll_next(&mut cx);
        match first {
            Poll::Ready(Some(Err(status))) => {
                assert_eq!(status.code(), tonic::Code::DeadlineExceeded);
            }
            other => panic!("expected DeadlineExceeded, got {other:?}"),
        }
        // `inner` must have been taken before returning on missing runtime.
        assert!(matches!(
            Pin::new(&mut stream).poll_next(&mut cx),
            Poll::Ready(None)
        ));
    })
    .join()
    .expect("deadline release outside a Tokio runtime must not panic");
}
