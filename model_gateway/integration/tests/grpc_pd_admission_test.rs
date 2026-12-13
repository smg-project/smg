//! PD admission against mock gRPC workers. Discovery reports the decode
//! window through `max_num_seqs`. A missing label leaves admission to the engine.

use std::{num::NonZeroU32, sync::Arc, time::Duration};

use common::{
    grpc_harness::{
        build_grpc_router, grpc_router, grpc_router_config, grpc_test_context, grpc_worker,
        health_checks_off, serve_canned_worker, serve_mock_worker_with, Canned,
    },
    test_app::read_body,
};
use http::{header::RETRY_AFTER, StatusCode};
use mock_worker::config::{Config, SchedulerWire};
use openai_protocol::{completion::CompletionRequest, model_card::ModelCard};
use serde::Serialize;
use smg::{
    middleware::TenantRequestMeta,
    routers::{common::pd_admission, grpc::backend_client::BasicWorkerBuilder, RouterTrait},
    tenant::TenantKey,
};
use smg_test_harness as common;
use smg_worker::identity::basic::{ConnectionMode, RuntimeType, Worker, WorkerType};

const MODEL: &str = "pd-admission-test-model";
/// How long the canned mock holds each request before answering, so that a
/// second request lands while the first still holds its decode room.
const HOLD: Duration = Duration::from_secs(2);
/// Head start the first request gets before the second is sent.
const HEAD_START: Duration = Duration::from_millis(200);

async fn pd_router(workers: Vec<Arc<dyn Worker>>) -> Box<dyn RouterTrait> {
    // The test context skips the startup path that sets the admission wait.
    pd_admission::set_pd_admission_wait_secs(0);
    let config = grpc_router_config()
        .prefill_decode_mode(vec![], vec![])
        .round_robin_policy()
        .pd_admission_wait_secs(0)
        .build_unchecked();
    build_grpc_router(config, MODEL, workers).await
}

async fn tokenspeed_router(
    decode_windows: &[Option<u16>],
    gen_delay: Duration,
    other_workers: impl IntoIterator<Item = Arc<dyn Worker>>,
) -> (Box<dyn RouterTrait>, Vec<Arc<dyn Worker>>) {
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
    let mut workers: Vec<Arc<dyn Worker>> = vec![Arc::new(prefill.build())];
    workers.extend(decodes.iter().cloned());
    workers.extend(other_workers);
    (pd_router(workers).await, decodes)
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
    let (router, _) = tokenspeed_router(&[Some(1)], HOLD, []).await;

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
    let (router, _) = tokenspeed_router(&[None], HOLD, []).await;

    let outcomes = two_overlapping_requests(router.as_ref()).await;
    for (status, body) in &outcomes {
        assert_eq!(*status, StatusCode::OK, "{body}");
    }
}

#[tokio::test]
async fn a_batch_that_fits_both_windows_keeps_both_decodes_in_rotation() {
    let (router, decodes) = tokenspeed_router(&[Some(4), Some(8)], Duration::ZERO, []).await;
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

async fn assert_admission(
    router: &dyn RouterTrait,
    request: CompletionRequest,
    expected: StatusCode,
    rooms: usize,
    reported_window: u16,
    case: &str,
) {
    let response = router
        .route_completion(None, &tenant(), request, MODEL)
        .await;
    let status = response.status();
    let retry = response.headers().get(RETRY_AFTER).cloned();
    let body = read_body(response).await;
    assert_eq!(status, expected, "{case}, expected {rooms} rooms: {body}");
    if expected == StatusCode::SERVICE_UNAVAILABLE {
        assert!(
            retry
                .as_ref()
                .and_then(|hint| hint.to_str().ok())
                .and_then(|secs| secs.parse::<u64>().ok())
                .is_some_and(|secs| secs > 0),
            "{case}, Retry-After {retry:?}: {body}"
        );
        assert!(
            body.contains("worker_overload_protection_shed")
                && body.contains(&format!("admit {rooms} request(s)"))
                && body.contains(&format!("running window of {reported_window}")),
            "{case}: {body}"
        );
    } else {
        assert!(retry.is_none(), "{case}, Retry-After {retry:?}: {body}");
    }
    if expected == StatusCode::BAD_REQUEST {
        assert!(
            body.contains("pd_request_wider_than_decode_window")
                && body.contains(&format!("needs {rooms} concurrent requests"))
                && body.contains(&format!("at most {reported_window} concurrent requests")),
            "{case}: {body}"
        );
    }
}

async fn grpc_pair(runtime: RuntimeType, window: Option<u16>) -> [Arc<dyn Worker>; 2] {
    grpc_pair_shaped(runtime, |decode| match window {
        Some(window) => decode.label("max_num_seqs", window.to_string()),
        None => decode,
    })
    .await
}

/// A gRPC pair whose decode `shape` finishes.
async fn grpc_pair_shaped(
    runtime: RuntimeType,
    shape: impl FnOnce(BasicWorkerBuilder) -> BasicWorkerBuilder,
) -> [Arc<dyn Worker>; 2] {
    let wire = match runtime {
        RuntimeType::Sglang => SchedulerWire::Sglang,
        RuntimeType::Vllm => SchedulerWire::Vllm,
        _ => SchedulerWire::TokenSpeed,
    };
    let engine = || {
        serve_mock_worker_with(move |port| Config {
            grpc_base_port: port,
            grpc_count: 1,
            grpc_wire: wire,
            model_id: MODEL.to_string(),
            tokenizer_path: MODEL.to_string(),
            ..Config::default()
        })
    };
    let worker = |port, role| grpc_worker(port, role, runtime, ModelCard::new(MODEL));
    let prefill = worker(engine().await, WorkerType::Prefill);
    let decode = shape(worker(engine().await, WorkerType::Decode));
    [Arc::new(prefill.build()), Arc::new(decode.build())]
}

fn worker_on(mode: ConnectionMode, url: &str, role: WorkerType) -> Arc<dyn Worker> {
    Arc::new(
        BasicWorkerBuilder::new(url)
            .model(ModelCard::new(MODEL))
            .worker_type(role)
            .connection_mode(mode)
            .runtime_type(RuntimeType::Sglang)
            .health_config(health_checks_off())
            .label("max_running_requests", "8")
            .build(),
    )
}

/// The second member of a fleet whose selected pair has a decode window of four.
#[derive(Debug, Clone, Copy)]
enum Other {
    Nothing,
    Grpc(RuntimeType, Option<u16>),
    HttpPair,
    HttpDecodeAlone,
    /// A regular worker on this transport.
    Regular(ConnectionMode),
}

/// A plan wider than the selected decode's window is a 400 when no decode the
/// request can pair with could ever hold it on its runtime, else a 503 with a
/// retry hint. The other member is never ready, so the selected pair is picked.
#[tokio::test]
async fn a_plan_no_pairable_decode_can_hold_is_a_400_and_any_other_a_503() {
    use openai_protocol::worker::WorkerStatus::NotReady;
    use ConnectionMode::Http;
    use Other::{Grpc, HttpDecodeAlone, HttpPair, Nothing, Regular};
    use RuntimeType::{Sglang, TokenSpeed, Vllm};
    use StatusCode as S;

    // (selected runtime, other member, LoRA, prompts, n, status, rooms, window named)
    for (selected, other, lora, prompts, n, expected, rooms, window) in [
        // gRPC only, one pair: TokenSpeed posts a room per sample, vLLM one per prompt.
        (TokenSpeed, Nothing, false, 4, 1, S::OK, 4, 4),
        (TokenSpeed, Nothing, false, 5, 1, S::BAD_REQUEST, 5, 4),
        (TokenSpeed, Nothing, false, 2, 3, S::BAD_REQUEST, 6, 4),
        (Vllm, Nothing, false, 1, 5, S::OK, 1, 4),
        (Vllm, Nothing, false, 5, 1, S::BAD_REQUEST, 5, 4),
        // A wider decode of the same runtime.
        (
            TokenSpeed,
            Grpc(TokenSpeed, Some(8)),
            false,
            5,
            1,
            S::SERVICE_UNAVAILABLE,
            5,
            4,
        ),
        (
            TokenSpeed,
            Grpc(TokenSpeed, Some(8)),
            false,
            3,
            3,
            S::BAD_REQUEST,
            9,
            8,
        ),
        (
            TokenSpeed,
            Grpc(TokenSpeed, None),
            false,
            9,
            1,
            S::SERVICE_UNAVAILABLE,
            9,
            4,
        ),
        // A pair of another runtime, sized by that runtime's count.
        (
            TokenSpeed,
            Grpc(Vllm, Some(4)),
            false,
            1,
            5,
            S::SERVICE_UNAVAILABLE,
            5,
            4,
        ),
        (
            TokenSpeed,
            Grpc(Vllm, Some(4)),
            false,
            5,
            1,
            S::BAD_REQUEST,
            5,
            4,
        ),
        (
            Vllm,
            Grpc(TokenSpeed, Some(8)),
            false,
            5,
            1,
            S::SERVICE_UNAVAILABLE,
            5,
            4,
        ),
        // The 400 names the widest decode's window and what the plan needs there.
        (
            Vllm,
            Grpc(TokenSpeed, Some(8)),
            false,
            5,
            2,
            S::BAD_REQUEST,
            10,
            8,
        ),
        (
            TokenSpeed,
            Grpc(Sglang, Some(8)),
            false,
            2,
            4,
            S::SERVICE_UNAVAILABLE,
            8,
            4,
        ),
        (
            TokenSpeed,
            Grpc(Sglang, Some(8)),
            false,
            9,
            1,
            S::BAD_REQUEST,
            9,
            8,
        ),
        // A LoRA request pins SGLang, so the vLLM pair cannot hold it.
        (
            Sglang,
            Grpc(Vllm, Some(8)),
            false,
            1,
            5,
            S::SERVICE_UNAVAILABLE,
            5,
            4,
        ),
        (
            Sglang,
            Grpc(Vllm, Some(8)),
            true,
            1,
            5,
            S::BAD_REQUEST,
            5,
            4,
        ),
        // gRPC and HTTP, or a regular worker on either: those routers claim no
        // rooms, so they hold any plan.
        (
            TokenSpeed,
            HttpPair,
            false,
            9,
            1,
            S::SERVICE_UNAVAILABLE,
            9,
            4,
        ),
        (
            TokenSpeed,
            Regular(ConnectionMode::Grpc),
            false,
            9,
            1,
            S::SERVICE_UNAVAILABLE,
            9,
            4,
        ),
        (
            TokenSpeed,
            Regular(Http),
            false,
            9,
            1,
            S::SERVICE_UNAVAILABLE,
            9,
            4,
        ),
        (
            TokenSpeed,
            HttpDecodeAlone,
            false,
            5,
            1,
            S::BAD_REQUEST,
            5,
            4,
        ),
    ] {
        let mut workers = grpc_pair(selected, Some(4)).await.to_vec();
        let others = match other {
            Nothing => vec![],
            Grpc(runtime, window) => grpc_pair(runtime, window).await.to_vec(),
            HttpPair => vec![
                worker_on(Http, "http://prefill:8080", WorkerType::Prefill),
                worker_on(Http, "http://decode:8080", WorkerType::Decode),
            ],
            HttpDecodeAlone => vec![worker_on(Http, "http://decode:8080", WorkerType::Decode)],
            Regular(Http) => vec![worker_on(Http, "http://regular:8080", WorkerType::Regular)],
            Regular(mode) => vec![worker_on(mode, "grpc://regular:50051", WorkerType::Regular)],
        };
        for worker in &others {
            worker.set_status(NotReady);
        }
        workers.extend(others);
        let router = pd_router(workers).await;
        let mut request = completion_request(vec!["Hello"; prompts], n);
        if lora {
            request.lora_path = Some("adapter".into());
        }
        let case = format!("{selected} 4, {other:?}, LoRA {lora}, {prompts} prompts, n={n}");
        assert_admission(router.as_ref(), request, expected, rooms, window, &case).await;
    }
}

/// A window a later rank can still correct may grow, so a plan wider than it
/// is a 503 with a retry hint until the count settles, never a 400. Once the
/// count is confirmed, the same plan is the 400.
#[tokio::test]
async fn a_plan_wider_than_a_provisional_window_waits_for_the_count_to_settle() {
    for (provisional, expected) in [
        (true, StatusCode::SERVICE_UNAVAILABLE),
        (false, StatusCode::BAD_REQUEST),
    ] {
        let workers = grpc_pair(RuntimeType::TokenSpeed, Some(4)).await;
        if provisional {
            workers[1]
                .runtime_state()
                .expect("runtime")
                .report_provisional_window_for_test(NonZeroU32::new(4).expect("positive"));
        }
        let router = pd_router(workers.to_vec()).await;
        let request = completion_request(vec!["Hello"; 5], 1);
        let case = format!("provisional {provisional}");
        assert_admission(router.as_ref(), request, expected, 5, 4, &case).await;
    }
}

/// A gateway that follows a controller was told each window as a plain
/// count, which the controller may still hold as provisional. A plan wider
/// than a told count is a 503 with a retry hint there, never the 400. A
/// registration label does not grow, so a plan wider than it is the 400 on
/// every gateway, as is a told count on a gateway that holds it itself.
/// A follower reads the label from the worker it routes to, so a live window
/// that already carries a replacement's count of four does not turn a plan
/// the label of eight holds into the 400. A live window that differs from the
/// label is such a replacement in flight, whose count may be wider, so a
/// follower sheds there rather than refuse on the label of four.
#[tokio::test]
async fn a_follower_sheds_a_plan_wider_than_a_told_window() {
    // (told, label, live window replaced by this count, status)
    for (told, label, replaced, expected) in [
        (true, None, None, StatusCode::SERVICE_UNAVAILABLE),
        (true, Some("4"), None, StatusCode::BAD_REQUEST),
        (true, Some("8"), Some(4), StatusCode::SERVICE_UNAVAILABLE),
        (true, Some("4"), Some(2), StatusCode::SERVICE_UNAVAILABLE),
        (false, None, None, StatusCode::BAD_REQUEST),
        (false, Some("4"), None, StatusCode::BAD_REQUEST),
        (false, Some("8"), Some(4), StatusCode::BAD_REQUEST),
        (false, Some("4"), Some(2), StatusCode::BAD_REQUEST),
    ] {
        let workers = grpc_pair_shaped(RuntimeType::TokenSpeed, |decode| match label {
            Some(label) => decode.label("max_num_seqs", label),
            None => decode.reported_window(Some(4)),
        })
        .await;
        if let Some(count) = replaced {
            workers[1]
                .runtime_state()
                .expect("runtime")
                .report_window_for_test(NonZeroU32::new(count).expect("positive"));
            assert_eq!(workers[1].max_running_requests(), Some(count as u16));
            assert_eq!(
                workers[1].metadata().running_window,
                label.and_then(|label| label.parse().ok())
            );
        }
        pd_admission::set_pd_admission_wait_secs(0);
        let config = grpc_router_config()
            .prefill_decode_mode(vec![], vec![])
            .round_robin_policy()
            .pd_admission_wait_secs(0)
            .build_unchecked();
        let context = grpc_test_context(config, MODEL).await;
        context.worker_registry.set_windows_told(told);
        let router = grpc_router(&context, workers.to_vec()).await;
        let request = completion_request(vec!["Hello"; 5], 1);
        let case = format!("told {told}, label {label:?}, replaced {replaced:?}");
        let window = replaced.map_or(4, |count| count as u16);
        assert_admission(router.as_ref(), request, expected, 5, window, &case).await;
    }
}

/// On a follower, a decode whose live window grew past its label of four may
/// hold a plan of five, so the plan routed to an unchanged decode labelled
/// four sheds with a retry hint. With both decodes unchanged, it is the 400.
#[tokio::test]
async fn a_follower_sheds_when_another_decode_grew_past_its_label() {
    use openai_protocol::worker::WorkerStatus::NotReady;

    for (grown, expected) in [
        (false, StatusCode::BAD_REQUEST),
        (true, StatusCode::SERVICE_UNAVAILABLE),
    ] {
        let mut workers = grpc_pair(RuntimeType::TokenSpeed, Some(4)).await.to_vec();
        let others = grpc_pair(RuntimeType::TokenSpeed, Some(4)).await;
        if grown {
            others[1]
                .runtime_state()
                .expect("runtime")
                .report_window_for_test(NonZeroU32::new(8).expect("positive"));
            assert_eq!(others[1].max_running_requests(), Some(8));
        }
        // The other pair is never ready, so the unchanged pair is picked.
        for worker in &others {
            worker.set_status(NotReady);
        }
        workers.extend(others);
        pd_admission::set_pd_admission_wait_secs(0);
        let config = grpc_router_config()
            .prefill_decode_mode(vec![], vec![])
            .round_robin_policy()
            .pd_admission_wait_secs(0)
            .build_unchecked();
        let context = grpc_test_context(config, MODEL).await;
        context.worker_registry.set_windows_told(true);
        let router = grpc_router(&context, workers).await;
        let request = completion_request(vec!["Hello"; 5], 1);
        let case = format!("other decode grown {grown}");
        assert_admission(router.as_ref(), request, expected, 5, 4, &case).await;
    }
}
