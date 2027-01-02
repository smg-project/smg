use std::{
    convert::Infallible,
    sync::{Arc, Mutex},
    time::Duration,
};

use axum::{
    http::{header::CONTENT_TYPE, Request, StatusCode},
    routing::get,
    Router,
};
use futures_util::FutureExt;
use http_body_util::BodyExt;
use smg_worker::{
    dispatch::{
        DispatchGate, DispatchPermit,
        DrainState::{Drained, Stopped},
    },
    test_support::{ready_worker, tracked_http_gate},
};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tower::ServiceExt;
use tracing::Level;

use super::*;
use crate::{
    middleware::{create_logging_layer, AccessLogFields, HttpMetricsLayer, SseKeepAlive},
    observability::logging::test_support::{test_subscriber, ResponseLines},
    routers::common::snapshot::{WorkerRegistry, WorkerRegistryExt},
};

// Isolate the response owner: no outstanding upload, live registration or transport.
pub(crate) fn fenced_response_permit() -> (Arc<DispatchGate>, DispatchPermit) {
    let registry = WorkerRegistry::new();
    let worker = ready_worker("http://127.0.0.1:9000", "m");
    registry.register(Arc::clone(&worker)).unwrap();
    let snapshot = registry.get_routing_snapshot("m");
    let gate = Arc::clone(tracked_http_gate(snapshot.routing(), &worker));
    let permit = Arc::clone(&gate).try_reserve().unwrap().first_polled();
    smg_worker::test_support::fence_http(&registry, worker.url());
    registry.remove_by_url(worker.url()).unwrap();
    assert_eq!(gate.state(), Stopped);
    (gate, permit)
}

pub(crate) fn attach_worker_drain(response: &mut Response) -> Arc<DispatchGate> {
    let (gate, permit) = fenced_response_permit();
    BodyDuties::hold_for_delivery(response, permit.into());
    gate
}

pub(crate) fn read_buffered_at_edge(response: Response, gate: &DispatchGate) -> Bytes {
    assert_eq!(
        gate.state(),
        Stopped,
        "replacement response owns the permit"
    );
    let mut body = at_the_edge(response).into_body();
    assert_eq!(gate.state(), Stopped, "the head is not the last byte");
    let frame = body
        .frame()
        .now_or_never()
        .expect("buffered")
        .unwrap()
        .unwrap();
    assert!(body.is_end_stream());
    assert_eq!(gate.state(), Drained, "no extra EOF poll or drop required");
    frame.into_data().unwrap()
}

struct TestPermit {
    released: Arc<Mutex<bool>>,
    lets_first_frame_pass: bool,
}

impl Permit for TestPermit {
    fn first_data_frame(&mut self) -> bool {
        self.lets_first_frame_pass
    }
}

impl Drop for TestPermit {
    fn drop(&mut self) {
        *self.released.lock().expect("released") = true;
    }
}

fn app(
    body: Body,
    permit: TestPermit,
    tracker: Arc<InFlightRequestTracker>,
) -> (Router, Arc<DispatchGate>) {
    let mut response = Response::builder()
        .header(CONTENT_TYPE, "text/event-stream")
        .body(body)
        .expect("response");
    BodyDuties::hand(&mut response, |duties| {
        duties.permit = Some(Box::new(permit));
    });
    let gate = attach_worker_drain(&mut response);
    let slot = Arc::new(Mutex::new(Some(response)));
    let app = Router::new()
        .route(
            "/v1/chat/completions",
            get(move || {
                let response = slot
                    .lock()
                    .expect("slot")
                    .take()
                    .expect("handler called once");
                async move { response }
            }),
        )
        .route_layer(SseKeepAlive::every_secs(15).layer())
        .layer(create_logging_layer(AccessLogFields::NONE))
        .layer(HttpMetricsLayer::new(tracker));
    (app, gate)
}

fn request() -> Request<Body> {
    Request::builder()
        .uri("/v1/chat/completions")
        .body(Body::empty())
        .expect("request")
}

fn permit(released: &Arc<Mutex<bool>>, lets_first_frame_pass: bool) -> TestPermit {
    TestPermit {
        released: released.clone(),
        lets_first_frame_pass,
    }
}

fn line(level: Level, message: &str) -> (Level, String) {
    (level, message.to_owned())
}

#[tokio::test(start_paused = true)]
async fn every_duty_ends_with_the_body() {
    let sink = ResponseLines::default();
    let _subscriber = test_subscriber(sink.clone());
    let tracker = InFlightRequestTracker::new();
    let released = Arc::new(Mutex::new(false));
    let (tx, rx) = mpsc::channel::<Result<Bytes, Infallible>>(4);
    let (app, gate) = app(
        Body::from_stream(ReceiverStream::new(rx)),
        permit(&released, true),
        tracker.clone(),
    );
    let response = app.oneshot(request()).await.expect("response");
    assert_eq!(response.status(), StatusCode::OK);
    let mut body = response.into_body();

    assert_eq!(tracker.len(), 1);
    assert_eq!(gate.state(), Stopped);
    assert!(!*released.lock().expect("released"));
    tx.send(Ok(Bytes::from_static(b"data: x\n\n")))
        .await
        .expect("send");
    let frame = body.frame().await.expect("a frame").expect("frame ok");
    assert_eq!(
        frame.data_ref().map(|data| &data[..]),
        Some(&b"data: x\n\n"[..])
    );
    assert_eq!(tracker.len(), 1);
    assert_eq!(gate.state(), Stopped);
    assert!(!*released.lock().expect("released"));

    let next = tokio::time::timeout(Duration::from_secs(16), body.frame())
        .await
        .expect("a keep-alive within the interval")
        .expect("a frame")
        .expect("frame ok");
    assert_eq!(
        next.data_ref().map(|data| &data[..]),
        Some(&b": ping\n\n"[..])
    );
    assert_eq!(gate.state(), Stopped);

    drop(tx);
    assert!(body.frame().await.is_none());
    assert_eq!(gate.state(), Drained);
    assert_eq!(tracker.len(), 0);
    assert!(*released.lock().expect("released"));
    assert_eq!(
        sink.lines(),
        vec![line(Level::INFO, "finished processing request")]
    );
}

#[tokio::test]
async fn a_body_the_client_dropped_mid_stream_releases_every_duty_and_logs_the_close_once() {
    let sink = ResponseLines::default();
    let _subscriber = test_subscriber(sink.clone());
    let tracker = InFlightRequestTracker::new();
    let released = Arc::new(Mutex::new(false));
    let (tx, rx) = mpsc::channel::<Result<Bytes, Infallible>>(4);
    let (app, gate) = app(
        Body::from_stream(ReceiverStream::new(rx)),
        permit(&released, true),
        tracker.clone(),
    );
    let response = app.oneshot(request()).await.expect("response");
    tx.send(Ok(Bytes::from_static(b"data: x\n\n")))
        .await
        .expect("send");
    let mut body = response.into_body();
    body.frame().await.expect("a frame").expect("frame ok");
    assert_eq!(gate.state(), Stopped);
    assert!(body.frame().now_or_never().is_none());
    assert_eq!(gate.state(), Stopped);
    drop(body);
    assert_eq!(gate.state(), Drained);
    assert_eq!(tracker.len(), 0);
    assert!(*released.lock().expect("released"));
    assert_eq!(
        sink.lines(),
        vec![
            line(Level::INFO, "finished processing request"),
            line(
                Level::INFO,
                "client closed the connection before the response stream ended"
            ),
        ]
    );
}

#[tokio::test]
async fn a_permit_that_refuses_the_first_frame_ends_the_body_without_it() {
    // The refusal must finish the answer even when the producer stays open.
    let (tx, rx) = mpsc::channel::<Result<Bytes, Infallible>>(1);
    tx.try_send(Ok(Bytes::from_static(b"withheld"))).unwrap();
    for body in [
        Body::from("data: never\n\n"),
        Body::from_stream(ReceiverStream::new(rx)),
    ] {
        let tracker = InFlightRequestTracker::new();
        let released = Arc::new(Mutex::new(false));
        let (app, gate) = app(body, permit(&released, false), tracker.clone());
        let response = app.oneshot(request()).await.expect("response");
        let mut body = response.into_body();
        assert!(!body.is_end_stream());
        assert_eq!(gate.state(), Stopped);
        assert!(
            tokio::time::timeout(Duration::from_secs(1), body.frame())
                .await
                .unwrap()
                .is_none(),
            "the refused frame is not sent"
        );
        assert_eq!(gate.state(), Drained);
        assert_eq!(tracker.len(), 0);
        assert!(*released.lock().expect("released"));
        assert!(body.is_end_stream(), "the body stays ended");
        assert!(body.frame().await.is_none());
    }
}

#[tokio::test]
async fn preemption_closes_the_relay_while_the_ended_body_is_retained() {
    let (tx, rx) = mpsc::channel::<Result<Bytes, Infallible>>(1);
    tx.try_send(Ok(Bytes::from_static(b"withheld"))).unwrap();
    let (gate, response_owner) = fenced_response_permit();
    let producer = response_owner.fork();
    let mut response = Response::new(Body::from_stream(ReceiverStream::new(rx)));
    BodyDuties::hold_for_delivery(&mut response, response_owner.into());
    BodyDuties::hand(&mut response, |duties| {
        duties.permit = Some(Box::new(permit(&Arc::new(Mutex::new(false)), false)));
    });
    let mut body = at_the_edge(response).into_body();
    assert!(!tx.is_closed());
    assert!(body.frame().now_or_never().expect("queued frame").is_none());
    assert!(tx.is_closed(), "preemption must wake the relay producer");
    assert_eq!(gate.state(), Stopped, "the producer still owns its work");
    drop(producer);
    assert_eq!(gate.state(), Drained);
    assert!(body.is_end_stream());
    assert_eq!(body.size_hint().exact(), Some(0));
}

#[tokio::test]
async fn an_already_complete_body_is_finished_at_the_edge() {
    let tracker = InFlightRequestTracker::new();
    let released = Arc::new(Mutex::new(false));
    let (app, gate) = app(Body::empty(), permit(&released, true), tracker.clone());
    let response = app.oneshot(request()).await.expect("response");
    assert_eq!(gate.state(), Drained);
    assert!(response.body().is_end_stream());
    assert_eq!(tracker.len(), 0);
    assert!(*released.lock().expect("released"));
    drop(response);
}

#[tokio::test]
async fn edge_unpolled_drop_and_declared_length() {
    let (_tx, rx) = mpsc::channel::<Result<Bytes, Infallible>>(1);
    let mut response = Response::new(Body::from_stream(ReceiverStream::new(rx)));
    let gate = attach_worker_drain(&mut response);
    let body = at_the_edge(response).into_body();
    assert_eq!(gate.state(), Stopped);
    drop(body);
    assert_eq!(gate.state(), Drained);

    let (tx, rx) = mpsc::channel::<Result<Bytes, Infallible>>(1);
    let mut response = Response::builder()
        .header(http::header::CONTENT_LENGTH, 3)
        .body(Body::from_stream(ReceiverStream::new(rx)))
        .unwrap();
    let gate = attach_worker_drain(&mut response);
    let mut body = at_the_edge(response).into_body();
    for (bytes, state) in [("a", Stopped), ("bc", Drained)] {
        tx.try_send(Ok(Bytes::from_static(bytes.as_bytes())))
            .unwrap();
        let frame = body.frame().now_or_never().unwrap().unwrap().unwrap();
        assert_eq!(frame.into_data().unwrap(), bytes);
        assert!(!body.is_end_stream());
        assert_eq!(gate.state(), state);
    }
}

#[tokio::test]
async fn edge_body_error_releases_the_worker_without_another_poll() {
    let (tx, rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(2);
    tx.try_send(Ok(Bytes::from_static(b"first"))).unwrap();
    let mut response = Response::new(Body::from_stream(ReceiverStream::new(rx)));
    let gate = attach_worker_drain(&mut response);
    let mut body = at_the_edge(response).into_body();
    let first = body.frame().now_or_never().unwrap().unwrap().unwrap();
    assert_eq!(first.into_data().unwrap(), "first");
    assert_eq!(gate.state(), Stopped);
    assert!(body.frame().now_or_never().is_none());
    assert_eq!(gate.state(), Stopped);
    tx.try_send(Err(std::io::Error::other("broken stream")))
        .unwrap();
    assert!(body.frame().now_or_never().unwrap().unwrap().is_err());
    assert_eq!(gate.state(), Drained, "the error itself is terminal");
}

#[tokio::test]
async fn duties_nobody_took_keep_the_access_log_quiet() {
    let sink = ResponseLines::default();
    let _subscriber = test_subscriber(sink.clone());
    let (_tx, rx) = mpsc::channel::<Result<Bytes, Infallible>>(1);
    let slot = Arc::new(Mutex::new(Some(Body::from_stream(ReceiverStream::new(rx)))));
    let app = Router::new()
        .route(
            "/stream",
            get(move || {
                let body = slot.lock().expect("slot").take().expect("once");
                async move { Response::new(body) }
            }),
        )
        .layer(create_logging_layer(AccessLogFields::NONE));
    let response = app
        .oneshot(
            Request::builder()
                .uri("/stream")
                .body(Body::empty())
                .expect("request"),
        )
        .await
        .expect("response");
    let (parts, body) = response.into_parts();
    drop(parts);
    assert_eq!(
        sink.lines(),
        vec![line(Level::INFO, "finished processing request")]
    );
    drop(body);
}

#[tokio::test]
async fn replacement_moves_only_the_worker_duty() {
    let mut old = Response::new(Body::from("original"));
    let released = Arc::new(Mutex::new(false));
    BodyDuties::hand(&mut old, |duties| {
        duties.permit = Some(Box::new(permit(&released, false)));
    });
    let failure = BodyFailure::default();
    failure.carry(&mut old);
    let gate = attach_worker_drain(&mut old);
    failure.tell();

    let (parts, body) = old.into_parts();
    let mut retained = Response::new(body);
    *retained.extensions_mut() = parts.extensions.clone();
    let replacement = BodyDuties::replace(parts, Response::new(Body::from("replacement")));
    let duties = BodyDuties::take(&mut retained);
    assert!(duties.failure.as_ref().is_some_and(BodyFailure::told));
    assert!(duties.permit.is_some());
    assert!(duties.delivery.is_none());
    assert_eq!(read_buffered_at_edge(replacement, &gate), "replacement");
    assert!(!*released.lock().unwrap());
    drop(duties);
    assert!(*released.lock().unwrap());

    let mut independent = BodyDuties::replace(
        retained.into_parts().0,
        Response::new(Body::from("independent")),
    );
    assert!(BodyDuties::take(&mut independent).delivery.is_none());
    let body = axum::body::to_bytes(independent.into_body(), usize::MAX)
        .await
        .unwrap();
    assert_eq!(body, "independent");
}

#[test]
fn the_producers_word_and_the_duties_share_one_cell() {
    for duty_first in [true, false] {
        let mut response = Response::new(Body::empty());
        let head_at = Instant::now();
        let word = BodyFailure::default();
        if duty_first {
            BodyDuties::hand(&mut response, |duties| duties.head_at = Some(head_at));
            word.carry(&mut response);
        } else {
            word.carry(&mut response);
            BodyDuties::hand(&mut response, |duties| duties.head_at = Some(head_at));
        }
        let mut duties = BodyDuties::take(&mut response);
        assert_eq!(duties.head_at, Some(head_at), "duty first: {duty_first}");
        let edge = duties.failure.take().expect("the cell comes along");
        assert!(!edge.told(), "duty first: {duty_first}");
        word.tell();
        assert!(edge.told(), "duty first: {duty_first}");
    }
}

#[test]
fn a_response_without_a_producers_word_hands_the_edge_no_cell() {
    let mut response = Response::new(Body::empty());
    let head_at = Instant::now();
    BodyDuties::hand(&mut response, |duties| duties.head_at = Some(head_at));
    let duties = BodyDuties::take(&mut response);
    assert_eq!(duties.head_at, Some(head_at));
    assert!(duties.failure.is_none());
}

#[test]
fn a_producer_failure_told_before_edge_take_is_not_lost() {
    let mut response = Response::new(Body::empty());
    let word = BodyFailure::default();
    word.carry(&mut response);
    word.tell();
    drop(word);
    let duties = BodyDuties::take(&mut response);
    assert!(
        duties.failure.as_ref().is_some_and(BodyFailure::told),
        "a told failure stays marked even after the producer handle drops"
    );
}
