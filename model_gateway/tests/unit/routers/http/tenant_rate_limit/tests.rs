use std::{sync::Arc, time::Duration};

use serde_json::Value;

use super::*;
use crate::{
    middleware::edge_body::{at_the_edge, attach_worker_drain, read_buffered_at_edge},
    rate_limit::{test_support::RecordingBackend, UsageSettlement},
    routers::common::rate_limit_cell::RateLimitOutcome,
};

fn admitted_reservation() -> (TenantReservation, Arc<RecordingBackend>) {
    let (handle, backend) = RecordingBackend::reservation();
    let reservation = TenantReservation {
        cell: RateLimitCell::new(),
        samples_per_prompt: 1,
    };
    reservation
        .cell
        .set_for_test(RateLimitOutcome::Admitted(handle));
    (reservation, backend)
}

#[tokio::test]
async fn quota_resolution_keeps_the_worker_on_success_and_read_error() {
    use axum::http::StatusCode;

    let payload = r#"{"usage":{"prompt_tokens":7,"completion_tokens":3}}"#;
    for limit in [payload.len(), payload.len() - 1] {
        let (reservation, backend) = admitted_reservation();
        let mut response = Response::new(Body::from(payload));
        let gate = attach_worker_drain(&mut response);
        let response = tokio::time::timeout(
            Duration::from_secs(10),
            resolve(
                Some(&reservation),
                "/v1/chat/completions",
                false,
                response,
                limit,
            ),
        )
        .await
        .unwrap();
        let status = response.status();
        let bytes = read_buffered_at_edge(response, &gate);
        if limit == payload.len() {
            assert_eq!(status, StatusCode::OK);
            assert_eq!(bytes, payload);
            assert_eq!(
                backend.settlements(),
                vec![UsageSettlement {
                    actual_input_tokens: 7,
                    completion_tokens: 3,
                    ..UsageSettlement::default()
                }]
            );
            assert_eq!(backend.closes(), 0);
        } else {
            assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
            let envelope: Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(envelope["error"]["code"], "read_response_body_failed");
            assert!(backend.settlements().is_empty());
            assert_eq!(backend.closes(), 1);
        }
    }
}

#[tokio::test]
async fn streaming_quota_drop_releases_the_worker() {
    use std::convert::Infallible;

    use bytes::Bytes;
    use http_body_util::BodyExt;
    use smg_worker::http_dispatch::HttpDrainState::{Drained, Stopped};
    use tokio::sync::mpsc;
    use tokio_stream::wrappers::ReceiverStream;

    let (reservation, backend) = admitted_reservation();
    let (tx, rx) = mpsc::channel::<Result<Bytes, Infallible>>(1);
    tx.try_send(Ok(Bytes::from_static(b"data: a\n\n"))).unwrap();
    let mut response = Response::new(Body::from_stream(ReceiverStream::new(rx)));
    let gate = attach_worker_drain(&mut response);
    tokio::time::timeout(Duration::from_secs(10), async {
        let answer = resolve(
            Some(&reservation),
            "/v1/chat/completions",
            true,
            response,
            1024,
        )
        .await;
        let mut body = at_the_edge(answer).into_body();
        let frame = body.frame().await.unwrap().unwrap();
        assert_eq!(frame.into_data().unwrap(), "data: a\n\n");
        assert_eq!(gate.state(), Stopped);
        assert_eq!(backend.closes(), 0);
        drop(body);
        assert_eq!(gate.state(), Drained);
        while backend.closes() == 0 {
            tokio::task::yield_now().await;
        }
        assert_eq!(backend.closes(), 1);
        assert!(backend.settlements().is_empty());
    })
    .await
    .expect("dropping the stream abandons its reservation");
}
