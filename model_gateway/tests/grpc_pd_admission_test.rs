//! PD admission against mock gRPC workers. Discovery reports the decode
//! window through `max_num_seqs`. A missing label leaves admission to the engine.

use std::{sync::Arc, time::Duration};

use common::{
    grpc_harness::{
        build_grpc_router, grpc_router_config, grpc_worker, serve_canned_worker, Canned,
    },
    test_app::read_body,
};
use http::{header::RETRY_AFTER, StatusCode};
use openai_protocol::{completion::CompletionRequest, model_card::ModelCard};
use serde::Serialize;
use smg::{
    middleware::TenantRequestMeta,
    routers::{common::pd_admission, RouterTrait},
    tenant::TenantKey,
};
use smg_test_harness as common;
use smg_worker::identity::basic::{RuntimeType, Worker, WorkerType};

const MODEL: &str = "pd-admission-test-model";
/// How long the canned mock holds each request before answering, so that a
/// second request lands while the first still holds its decode room.
const HOLD: Duration = Duration::from_secs(2);
/// Head start the first request gets before the second is sent.
const HEAD_START: Duration = Duration::from_millis(200);

async fn build_pd_router(
    decode_windows: &[Option<u16>],
    gen_delay: Duration,
) -> (Box<dyn RouterTrait>, Vec<Arc<dyn Worker>>) {
    // The test context skips the start-up path that latches the config's
    // wait, so latch it here: a full window answers at once.
    pd_admission::set_pd_admission_wait_secs(0);
    let start_worker = || {
        serve_canned_worker(Canned {
            model: MODEL,
            gen_delay,
            output_tokens: 3,
        })
    };
    let prefill = grpc_worker(
        start_worker().await,
        WorkerType::Prefill,
        RuntimeType::TokenSpeed,
        ModelCard::new(MODEL),
    );
    let mut decodes: Vec<Arc<dyn Worker>> = Vec::new();
    for &window in decode_windows {
        let mut decode = grpc_worker(
            start_worker().await,
            WorkerType::Decode,
            RuntimeType::TokenSpeed,
            ModelCard::new(MODEL),
        );
        if let Some(window) = window {
            decode = decode.label("max_num_seqs", window.to_string());
        }
        decodes.push(Arc::new(decode.build()));
    }
    let config = grpc_router_config()
        .prefill_decode_mode(vec![], vec![])
        .round_robin_policy()
        .pd_admission_wait_secs(0)
        .build_unchecked();
    let mut workers: Vec<Arc<dyn Worker>> = vec![Arc::new(prefill.build())];
    workers.extend(decodes.iter().cloned());
    (build_grpc_router(config, MODEL, workers).await, decodes)
}

#[expect(
    clippy::expect_used,
    reason = "the completion fixture must be a valid request"
)]
fn completion_request(prompt: impl Serialize, n: u32) -> CompletionRequest {
    serde_json::from_value(serde_json::json!({
        "model": MODEL,
        "prompt": prompt,
        "n": n,
        "max_tokens": 8,
    }))
    .expect("valid completion request")
}

fn tenant() -> TenantRequestMeta {
    TenantRequestMeta::new(TenantKey::new("pd-admission-test-tenant"))
}

/// Results in send order, even if the second request finishes first.
async fn two_overlapping_requests(router: &dyn RouterTrait) -> [(StatusCode, String); 2] {
    let tenant = tenant();
    let request = || completion_request("Hello world", 1);
    let first = router.route_completion(None, &tenant, request(), MODEL);
    let second = async {
        tokio::time::sleep(HEAD_START).await;
        router
            .route_completion(None, &tenant, request(), MODEL)
            .await
    };
    let (first, second) = tokio::join!(first, second);
    let mut out = Vec::with_capacity(2);
    for response in [first, second] {
        let status = response.status();
        out.push((status, read_body(response).await));
    }
    [out.swap_remove(0), out.swap_remove(0)]
}

/// The first request releases the only room when it completes.
#[tokio::test]
async fn a_reported_window_of_one_sheds_the_overlapping_request() {
    let (router, _) = build_pd_router(&[Some(1)], HOLD).await;

    let outcomes = two_overlapping_requests(router.as_ref()).await;
    let shed: Vec<_> = outcomes
        .iter()
        .filter(|(status, _)| *status == StatusCode::SERVICE_UNAVAILABLE)
        .collect();
    assert_eq!(shed.len(), 1, "exactly one request is shed: {outcomes:?}");
    assert!(
        shed[0].1.contains("worker_overload_protection_shed"),
        "the shed is the overload guard's answer: {}",
        shed[0].1
    );
    assert!(
        outcomes.iter().any(|(status, _)| *status == StatusCode::OK),
        "the request that holds the room completes: {outcomes:?}"
    );

    let request = completion_request("Hello world", 1);
    let response = router
        .route_completion(None, &tenant(), request, MODEL)
        .await;
    let status = response.status();
    let body = read_body(response).await;
    assert_eq!(status, StatusCode::OK, "the room is released: {body}");
}

/// Without a reported window the engine owns admission.
#[tokio::test]
async fn an_unreported_window_admits_overlapping_requests() {
    let (router, _) = build_pd_router(&[None], HOLD).await;

    let outcomes = two_overlapping_requests(router.as_ref()).await;
    for (status, body) in &outcomes {
        assert_eq!(*status, StatusCode::OK, "{body}");
    }
}

#[tokio::test]
async fn a_batch_that_fits_both_windows_keeps_both_decodes_in_rotation() {
    let (router, decodes) = build_pd_router(&[Some(4), Some(8)], Duration::ZERO).await;
    for (prompts, n) in [(1, 1), (4, 1), (2, 2)] {
        let mut routed = Vec::new();
        for _ in 0..2 {
            let request = completion_request(vec!["Hello"; prompts], n);
            let response = router
                .route_completion(None, &tenant(), request, MODEL)
                .await;
            assert_eq!(response.status(), StatusCode::OK);
            routed.push(response.headers()["x-smg-routed-worker-id"].clone());
            read_body(response).await;
        }
        for decode in &decodes {
            assert!(
                routed.iter().any(|id| id == decode.redacted_url()),
                "{prompts} prompts, n={n}: {routed:?}"
            );
        }
    }
}

/// Round robin sends one request to each decode; only a plan wider than both is a 400.
#[tokio::test]
async fn a_plan_must_exceed_every_decode_window_to_get_a_400() {
    use StatusCode as S;
    let cases = [
        (Some(8), 5, 1, [S::OK, S::SERVICE_UNAVAILABLE]),
        (Some(8), 1, 8, [S::OK, S::SERVICE_UNAVAILABLE]),
        (Some(8), 9, 1, [S::BAD_REQUEST, S::BAD_REQUEST]),
        (Some(8), 3, 3, [S::BAD_REQUEST, S::BAD_REQUEST]),
        (None, 9, 1, [S::OK, S::SERVICE_UNAVAILABLE]),
    ];
    for (second, prompts, n, expected) in cases {
        let (router, decodes) = build_pd_router(&[Some(4), second], Duration::ZERO).await;
        let mut outcomes = Vec::new();
        for _ in 0..2 {
            let request = completion_request(vec!["Hello"; prompts], n);
            let response = router
                .route_completion(None, &tenant(), request, MODEL)
                .await;
            let status = response.status();
            let retry = response.headers().contains_key(RETRY_AFTER);
            let body = read_body(response).await;
            let case = format!("{second:?}, {prompts} prompts, n={n}: {body}");
            assert_eq!(retry, status == S::SERVICE_UNAVAILABLE, "{case}");
            if status == S::BAD_REQUEST {
                let width = prompts * n as usize;
                assert!(
                    body.contains(&format!("{width} concurrent requests")),
                    "{case}"
                );
                assert!(body.contains("at most 8 "), "{case}");
            }
            outcomes.push(status);
        }
        outcomes.sort_by_key(StatusCode::as_u16);
        assert_eq!(outcomes, expected, "{second:?}, {prompts} prompts, n={n}");
        for decode in &decodes {
            assert_eq!(decode.pd_admitted(), 0);
            assert_eq!(decode.pd_waiting_rooms(), 0);
        }
    }
}
