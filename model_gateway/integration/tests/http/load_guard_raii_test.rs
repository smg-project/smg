//! `GuardedStream` keeps each `WorkerLoadGuard` alive even after the response head drops.
//! When the body drops after consumption or on disconnect, each guard decrements its worker's
//! load. A prefill/decode pair shares one body.

use std::{convert::Infallible, sync::Arc};

use axum::{body::Body, response::Response};
use bytes::Bytes;
use futures_util::{stream, StreamExt};
use http_body_util::BodyExt;
use smg::routers::{common::stream::GuardedStream, grpc::backend_client::BasicWorkerBuilder};
use smg_worker::identity::basic::{Worker, WorkerLoadGuard};
use tokio::sync::mpsc;
use tokio_stream::wrappers::UnboundedReceiverStream;

fn guarded_response<G: Send + Unpin + 'static>(frames: Vec<Bytes>, guard: G) -> Response {
    let stream = stream::iter(frames.into_iter().map(Ok::<_, Infallible>));
    Response::new(Body::from_stream(GuardedStream::new(stream, guard)))
}

fn guarded_sse_response<G: Send + Unpin + 'static>(
    rx: mpsc::UnboundedReceiver<Bytes>,
    guard: G,
) -> Response {
    let stream = UnboundedReceiverStream::new(rx).map(Ok::<_, std::io::Error>);
    Response::new(Body::from_stream(GuardedStream::new(stream, guard)))
}

fn create_test_worker() -> Arc<dyn Worker> {
    Arc::new(
        BasicWorkerBuilder::new("http://localhost:8000")
            .health_config(openai_protocol::worker::HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build(),
    )
}

#[tokio::test]
async fn test_guard_dropped_when_response_body_consumed() {
    let worker = create_test_worker();
    assert_eq!(worker.load(), 0);

    let guard = WorkerLoadGuard::with_key(worker.clone(), None);
    assert_eq!(worker.load(), 1);

    let guarded_response = guarded_response(vec![Bytes::from("Hello, World!")], guard);

    assert_eq!(worker.load(), 1);

    let body = guarded_response.into_body();
    let bytes = body.collect().await.unwrap().to_bytes();
    assert_eq!(&bytes[..], b"Hello, World!");

    assert_eq!(worker.load(), 0);
}

#[tokio::test]
async fn test_guard_dropped_when_response_dropped_without_consumption() {
    let worker = create_test_worker();
    assert_eq!(worker.load(), 0);

    {
        let guard = WorkerLoadGuard::with_key(worker.clone(), None);
        assert_eq!(worker.load(), 1);

        let _guarded_response = guarded_response(vec![Bytes::from("Hello, World!")], guard);

        assert_eq!(worker.load(), 1);

        // Leave the body unread to isolate release on response drop.
    }

    assert_eq!(worker.load(), 0);
}

#[expect(clippy::disallowed_methods, reason = "test infrastructure")]
#[tokio::test]
async fn test_streaming_guard_dropped_when_stream_ends() {
    let worker = create_test_worker();
    assert_eq!(worker.load(), 0);

    let (tx, rx) = mpsc::unbounded_channel::<Bytes>();

    let guard = WorkerLoadGuard::with_key(worker.clone(), None);
    assert_eq!(worker.load(), 1);

    let guarded_response = guarded_sse_response(rx, guard);

    let worker_clone = worker.clone();
    let consume_task = tokio::spawn(async move {
        {
            let mut body = guarded_response.into_body();
            while let Some(result) = body.frame().await {
                if result.is_err() {
                    break;
                }
            }
            // Reaching the end of the stream still leaves the guard in the body.
        }
        assert_eq!(worker_clone.load(), 0);
    });

    tx.send(Bytes::from("data: chunk1\n\n")).unwrap();
    tx.send(Bytes::from("data: chunk2\n\n")).unwrap();

    tokio::time::sleep(tokio::time::Duration::from_millis(10)).await;
    assert_eq!(worker.load(), 1);

    drop(tx);

    consume_task.await.unwrap();

    assert_eq!(worker.load(), 0);
}

#[tokio::test]
async fn test_streaming_guard_dropped_on_client_disconnect() {
    let worker = create_test_worker();
    assert_eq!(worker.load(), 0);

    let (tx, rx) = mpsc::unbounded_channel::<Bytes>();

    let guard = WorkerLoadGuard::with_key(worker.clone(), None);
    assert_eq!(worker.load(), 1);

    let guarded_response = guarded_sse_response(rx, guard);

    {
        let mut body = guarded_response.into_body();

        tx.send(Bytes::from("data: chunk1\n\n")).unwrap();
        let _ = body.frame().await;

        assert_eq!(worker.load(), 1);

        // Drop the body while the sender is still open to isolate the disconnect.
    }

    assert_eq!(worker.load(), 0);

    drop(tx);
}

#[tokio::test]
async fn test_guard_rides_in_the_body_not_the_head() {
    let worker = create_test_worker();
    let (tx, rx) = mpsc::unbounded_channel::<Bytes>();

    let guard = WorkerLoadGuard::with_key(worker.clone(), None);
    let (parts, mut body) = guarded_sse_response(rx, guard).into_parts();
    drop(parts);
    assert_eq!(worker.load(), 1, "the head is gone, the body is not");

    tx.send(Bytes::from("data: chunk1\n\n")).unwrap();
    assert!(body.frame().await.is_some());
    assert_eq!(worker.load(), 1);

    drop(body);
    assert_eq!(worker.load(), 0);
}

#[tokio::test]
async fn test_multiple_guards_all_dropped() {
    let worker1 = create_test_worker();
    let worker2 = create_test_worker();
    assert_eq!(worker1.load(), 0);
    assert_eq!(worker2.load(), 0);

    {
        let guard1 = WorkerLoadGuard::with_key(worker1.clone(), None);
        let guard2 = WorkerLoadGuard::with_key(worker2.clone(), None);
        assert_eq!(worker1.load(), 1);
        assert_eq!(worker2.load(), 1);

        let _response = guarded_response(vec![Bytes::from("Hello")], vec![guard1, guard2]);

        assert_eq!(worker1.load(), 1);
        assert_eq!(worker2.load(), 1);
    }

    assert_eq!(worker1.load(), 0);
    assert_eq!(worker2.load(), 0);
}

#[tokio::test]
async fn test_guard_with_empty_body() {
    let worker = create_test_worker();
    assert_eq!(worker.load(), 0);

    {
        let guard = WorkerLoadGuard::with_key(worker.clone(), None);
        assert_eq!(worker.load(), 1);

        let guarded_response = guarded_response(Vec::new(), guard);

        let body = guarded_response.into_body();
        let bytes = body.collect().await.unwrap().to_bytes();
        assert!(bytes.is_empty());
    }

    assert_eq!(worker.load(), 0);
}
