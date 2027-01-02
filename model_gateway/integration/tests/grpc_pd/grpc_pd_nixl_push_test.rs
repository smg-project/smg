use std::{
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::Duration,
};

use common::{
    decode_stream::{chunk, complete},
    engine_answers::{VllmAnswers, VllmGenerateStream},
    grpc_harness::{build_grpc_router, grpc_router_config, grpc_worker, serve_engine},
};
use openai_protocol::{completion::CompletionRequest, model_card::ModelCard};
use smg::{
    config::RoutingMode, middleware::TenantRequestMeta, routers::RouterTrait, tenant::TenantKey,
};
use smg_grpc_client::vllm_proto as proto;
use smg_worker::{
    health::circuit_breaker::CircuitBreakerConfig,
    identity::basic::{RuntimeType, Worker, WorkerType},
};
use tokio::sync::{mpsc, Barrier, Notify};
use tokio_stream::wrappers::ReceiverStream;
use tonic::{Request, Response, Status};

use crate::common;

const MODEL: &str = "nixl-push";

struct PendingCall(Arc<Notify>);

impl Drop for PendingCall {
    fn drop(&mut self) {
        self.0.notify_one();
    }
}

#[derive(Clone)]
enum Reply {
    Complete,
    Abort,
    EngineError,
    EmptyThenAbort,
    HoldTrailers,
    Hold(Arc<Barrier>),
    RetryOnce(Arc<AtomicBool>),
    Fail,
    StreamFailure,
    Empty,
    DelayedEmpty,
    FailAfterDecodeOpens(Arc<Notify>),
    Open {
        started: Arc<Notify>,
        aborted: Arc<Notify>,
    },
    Wait(Arc<Notify>),
}

#[derive(Clone)]
struct Engine {
    reply: Reply,
    both: Arc<Barrier>,
    seen: mpsc::Sender<proto::GenerateRequest>,
}

#[tonic::async_trait]
impl VllmAnswers for Engine {
    async fn generate(
        &self,
        request: Request<proto::GenerateRequest>,
    ) -> Result<Response<VllmGenerateStream>, Status> {
        let streaming = request.get_ref().stream;
        self.seen
            .send(request.into_inner())
            .await
            .map_err(|_| Status::cancelled("test ended"))?;
        if let Reply::Wait(cancelled) = &self.reply {
            let _pending = PendingCall(Arc::clone(cancelled));
            self.both.wait().await;
            return std::future::pending().await;
        }
        self.both.wait().await;
        if let Reply::Hold(release) = &self.reply {
            release.wait().await;
        }
        if let Reply::RetryOnce(first) = &self.reply {
            if first.swap(false, Ordering::Relaxed) {
                return Err(Status::unavailable("first attempt failed"));
            }
        }
        if matches!(self.reply, Reply::Fail) {
            return Err(Status::internal("failed before response headers"));
        }
        if let Reply::Open { started, .. } = &self.reply {
            let started = Arc::clone(started);
            return Ok(Response::new(Box::pin(futures::stream::once(async move {
                started.notify_one();
                std::future::pending().await
            }))));
        }
        if let Reply::FailAfterDecodeOpens(started) = &self.reply {
            started.notified().await;
            tokio::time::sleep(Duration::from_millis(100)).await;
            return Err(Status::internal("prefill failed after decode opened"));
        }
        if matches!(self.reply, Reply::StreamFailure) {
            return Ok(Response::new(Box::pin(futures::stream::once(async {
                tokio::task::yield_now().await;
                Err(Status::internal("failed after response headers"))
            }))));
        }
        if matches!(self.reply, Reply::HoldTrailers) {
            let stream = futures::StreamExt::chain(
                futures::stream::iter([Ok(complete("length", 1))]),
                futures::stream::pending(),
            );
            return Ok(Response::new(Box::pin(stream)));
        }
        if matches!(self.reply, Reply::DelayedEmpty) {
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        let (tx, rx) = mpsc::channel(2);
        if matches!(self.reply, Reply::EmptyThenAbort) {
            let empty = proto::GenerateResponse {
                response: Some(proto::generate_response::Response::Chunk(
                    proto::GenerateStreamChunk::default(),
                )),
            };
            let _ = tx.send(Ok(empty)).await;
        }
        if matches!(self.reply, Reply::EngineError) {
            let _ = tx.send(Ok(complete("error", 0))).await;
        } else if matches!(self.reply, Reply::Abort | Reply::EmptyThenAbort) {
            let _ = tx.send(Ok(complete("abort", 0))).await;
        } else if !matches!(self.reply, Reply::Empty | Reply::DelayedEmpty) {
            if streaming {
                let _ = tx.send(Ok(chunk(1))).await;
            }
            let _ = tx.send(Ok(complete("length", 1))).await;
        }
        Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
    }

    async fn abort(
        &self,
        _: Request<proto::AbortRequest>,
    ) -> Result<Response<proto::AbortResponse>, Status> {
        if let Reply::Open { aborted, .. } = &self.reply {
            aborted.notify_one();
        }
        Ok(Response::new(proto::AbortResponse::default()))
    }
}

async fn pair(
    replies: [Reply; 2],
) -> (
    Box<dyn RouterTrait>,
    Vec<mpsc::Receiver<proto::GenerateRequest>>,
) {
    let (router, observed, _) = pair_with_workers(replies).await;
    (router, observed)
}

async fn pair_with_workers(
    replies: [Reply; 2],
) -> (
    Box<dyn RouterTrait>,
    Vec<mpsc::Receiver<proto::GenerateRequest>>,
    Vec<Arc<dyn Worker>>,
) {
    let retry = replies
        .iter()
        .any(|reply| matches!(reply, Reply::RetryOnce(_)));
    let limit = matches!(replies[1], Reply::Hold(_));
    let both = Arc::new(Barrier::new(2));
    let mut workers = Vec::new();
    let mut observed = Vec::new();
    for ((name, side, role), reply) in [
        ("prefill", WorkerType::Prefill, "kv_producer"),
        ("decode", WorkerType::Decode, "kv_consumer"),
    ]
    .into_iter()
    .zip(replies)
    {
        let (seen, rx) = mpsc::channel(2);
        let report = matches!(reply, Reply::EngineError);
        let engine = Engine {
            reply,
            both: Arc::clone(&both),
            seen,
        };
        let port = serve_engine(engine.into_server()).await;
        let mut builder = grpc_worker(
            port,
            side,
            RuntimeType::Vllm,
            ModelCard::new(MODEL).with_context_length(8192),
        );
        if report {
            builder = builder.circuit_breaker_config(CircuitBreakerConfig {
                failure_threshold: 1,
                ..Default::default()
            });
        }
        let worker = builder
            .kv_connector("NixlPushConnector")
            .kv_role(role)
            .kv_engine_id(name)
            .label("nixl_side_channel_host", name)
            .label("nixl_side_channel_port", "25600")
            .label("nixl_tp_size", "8")
            .label("nixl_pp_size", "1")
            .build();
        workers.push(Arc::new(worker) as Arc<dyn Worker>);
        observed.push(rx);
    }
    let mut config = grpc_router_config()
        .prefill_decode_mode(vec![], vec![])
        .random_policy()
        .build_unchecked();
    config.disable_retries = !retry;
    if retry {
        config.retry.max_retries = 2;
        config.retry.initial_backoff_ms = 1;
        config.retry.max_backoff_ms = 2;
    }
    if limit {
        config.prefill_max_inflight_requests_per_worker = 1;
    }
    (
        build_grpc_router(config, MODEL, workers.clone()).await,
        observed,
        workers,
    )
}

#[expect(clippy::expect_used, reason = "assert the test deadline")]
async fn send(router: &dyn RouterTrait, request: CompletionRequest) -> axum::response::Response {
    let tenant = TenantRequestMeta::new(TenantKey::new("nixl-test"));
    let mut headers = http::HeaderMap::new();
    headers.insert("x-smg-cache-trace", http::HeaderValue::from_static("1"));
    tokio::time::timeout(
        Duration::from_secs(10),
        router.route_completion(Some(&headers), &tenant, request, MODEL),
    )
    .await
    .expect("the Push pair must answer within the deadline")
}

async fn dispatch(
    request: CompletionRequest,
) -> (
    axum::response::Response,
    Vec<mpsc::Receiver<proto::GenerateRequest>>,
) {
    let (router, observed) = pair([Reply::Complete, Reply::Complete]).await;
    (send(router.as_ref(), request).await, observed)
}

#[expect(clippy::expect_used, reason = "assert prompt cancellation in the test")]
async fn expect_cancelled(cancelled: &Notify) {
    tokio::time::timeout(Duration::from_secs(2), cancelled.notified())
        .await
        .expect("the other RPC must close promptly on a confirmed failure");
}

#[tokio::test]
async fn nixl_push_cancels_a_pending_peer_when_either_worker_fails() {
    for failed in [WorkerType::Prefill, WorkerType::Decode] {
        for reply in [
            Reply::Fail,
            Reply::StreamFailure,
            Reply::Empty,
            Reply::Abort,
        ] {
            let cancelled = Arc::new(Notify::new());
            let peer = Reply::Wait(Arc::clone(&cancelled));
            let replies = if failed == WorkerType::Prefill {
                [reply, peer]
            } else {
                [peer, reply]
            };
            let (router, _observed) = pair(replies).await;
            let response = send(router.as_ref(), super::completion_request(MODEL, 4)).await;
            expect_cancelled(&cancelled).await;
            assert!(
                response.status().is_server_error(),
                "{failed:?} returned {}",
                response.status()
            );
        }
    }
}

#[tokio::test]
async fn nixl_push_charges_engine_finish_errors_only_for_streamed_answers() {
    for streaming in [false, true] {
        for failed in [0, 1] {
            let mut replies = [Reply::Complete, Reply::Complete];
            replies[failed] = Reply::EngineError;
            let (router, _observed, workers) = pair_with_workers(replies).await;
            let mut request = super::completion_request(MODEL, 4);
            request.stream = streaming;
            let response = send(router.as_ref(), request).await;
            assert!(response.status().is_server_error());
            assert_eq!(
                workers[failed].circuit_breaker_can_execute(),
                !streaming,
                "side {failed} streaming={streaming}"
            );
        }
    }
}

#[tokio::test]
async fn nixl_push_ignores_an_empty_delta_before_decode_aborts() {
    let cancelled = Arc::new(Notify::new());
    let (router, _observed) =
        pair([Reply::Wait(Arc::clone(&cancelled)), Reply::EmptyThenAbort]).await;
    let mut request = super::completion_request(MODEL, 4);
    request.stream = true;
    let response = send(router.as_ref(), request).await;
    expect_cancelled(&cancelled).await;
    assert!(response.status().is_server_error());
}

#[tokio::test]
async fn nixl_push_finishes_without_waiting_for_prefill_trailers() {
    for streaming in [false, true] {
        let (router, _observed) = pair([Reply::HoldTrailers, Reply::Complete]).await;
        let mut request = super::completion_request(MODEL, 4);
        request.stream = streaming;
        tokio::time::timeout(Duration::from_secs(4), async {
            let response = send(router.as_ref(), request).await;
            assert_eq!(response.status(), http::StatusCode::OK);
            let body = common::test_app::read_body(response).await;
            assert!(body.contains("length"), "{body}");
        })
        .await
        .expect("prefill trailers cannot hold the response");
    }
}

#[tokio::test]
async fn nixl_push_rejects_an_empty_decode_after_prefill_succeeds() {
    let mut request = super::completion_request(MODEL, 4);
    request.stream = true;
    let (router, _observed) = pair([Reply::Complete, Reply::DelayedEmpty]).await;
    let response = send(router.as_ref(), request).await;
    assert!(response.status().is_server_error());
}

#[tokio::test]
async fn nixl_push_aborts_an_open_decode_on_confirmed_prefill_failure() {
    let started = Arc::new(Notify::new());
    let cancelled = Arc::new(Notify::new());
    let (router, _observed) = pair([
        Reply::FailAfterDecodeOpens(Arc::clone(&started)),
        Reply::Open {
            started,
            aborted: Arc::clone(&cancelled),
        },
    ])
    .await;
    let response = send(router.as_ref(), super::completion_request(MODEL, 4)).await;
    expect_cancelled(&cancelled).await;
    assert!(response.status().is_server_error());
}

#[tokio::test]
async fn nixl_push_streaming_decode_has_one_deadline_after_prefill() {
    for reply in [
        Reply::Wait(Arc::new(Notify::new())),
        Reply::Open {
            started: Arc::new(Notify::new()),
            aborted: Arc::new(Notify::new()),
        },
    ] {
        let (router, _observed) = pair([Reply::Complete, reply]).await;
        let mut request = super::completion_request(MODEL, 4);
        request.stream = true;
        let response = send(router.as_ref(), request).await;
        assert_eq!(response.status(), http::StatusCode::GATEWAY_TIMEOUT);
        assert!(common::test_app::read_body(response)
            .await
            .contains("decode"));
    }
}

#[tokio::test]
async fn nixl_push_releases_prefill_before_plain_decode_finishes() {
    let release = Arc::new(Barrier::new(3));
    let (router, mut observed) = pair([Reply::Complete, Reply::Hold(Arc::clone(&release))]).await;
    let route = || send(router.as_ref(), super::completion_request(MODEL, 4));
    let both_prefilled = async {
        for _ in 0..2 {
            tokio::time::timeout(Duration::from_secs(3), observed[0].recv())
                .await
                .expect("the second prefill must not wait for decode")
                .expect("prefill");
        }
        release.wait().await;
    };
    let (first, second, ()) = tokio::join!(route(), route(), both_prefilled);
    assert_eq!(first.status(), http::StatusCode::OK);
    assert_eq!(second.status(), http::StatusCode::OK);
}

#[tokio::test]
async fn nixl_push_refuses_batches_before_dispatch() {
    let request = serde_json::from_value(serde_json::json!({
        "model": MODEL, "prompt": ["one", "two"]
    }))
    .expect("completion batch");
    let (response, mut observed) = dispatch(request).await;
    assert_eq!(response.status(), http::StatusCode::BAD_REQUEST);
    assert!(observed.iter_mut().all(|worker| worker.try_recv().is_err()));
}

#[expect(
    clippy::expect_used,
    reason = "the test requires JSON transfer parameters"
)]
fn params(value: Option<String>) -> serde_json::Value {
    serde_json::from_str(&value.expect("transfer parameters")).expect("valid JSON")
}

#[tokio::test]
async fn nixl_push_retries_the_pair_with_fresh_ids_and_delivers_one_token() {
    for failed in [0, 1] {
        let mut replies = [Reply::Complete, Reply::Complete];
        replies[failed] = Reply::RetryOnce(Arc::new(AtomicBool::new(true)));
        let (router, mut observed) = pair(replies).await;
        let mut request = super::completion_request(MODEL, 4);
        request.stream = true;
        let response = send(router.as_ref(), request).await;
        let status = response.status();
        let body = common::test_app::read_body(response).await;
        assert_eq!(status, http::StatusCode::OK, "{body}");
        let mut previous = None;
        let mut previous_transfer = None;
        for _ in 0..2 {
            let p = observed[0].try_recv().expect("prefill");
            let d = observed[1].try_recv().expect("decode");
            assert_eq!(p.request_id, d.request_id);
            assert_ne!(previous.as_ref(), Some(&p.request_id));
            let send = params(p.kv_transfer_params_json);
            let recv = params(d.kv_transfer_params_json);
            assert_eq!(send["transfer_id"], recv["transfer_id"]);
            let transfer = send["transfer_id"].as_str().expect("transfer ID");
            assert_ne!(previous_transfer.as_deref(), Some(transfer));
            assert_eq!(recv["remote_request_id"], p.request_id);
            previous_transfer = Some(transfer.to_owned());
            previous = Some(p.request_id);
        }
        let tokens = body
            .lines()
            .filter_map(|line| {
                let data = line.strip_prefix("data: ")?;
                serde_json::from_str::<serde_json::Value>(data).ok()
            })
            .filter(|event| {
                event["choices"][0]["text"]
                    .as_str()
                    .is_some_and(|text| !text.is_empty())
            })
            .count();
        assert_eq!(tokens, 1, "{body}");
        assert_eq!(body.matches("[DONE]").count(), 1, "{body}");
    }
}

#[tokio::test]
async fn nixl_push_refuses_client_transfer_parameters_before_dispatch() {
    let request = serde_json::from_value(serde_json::json!({
        "model": MODEL, "prompt": "test", "kv_transfer_params": {"transfer_id":"client"}
    }))
    .expect("completion request");
    let (response, mut observed) = dispatch(request).await;
    assert_eq!(response.status(), http::StatusCode::BAD_REQUEST);
    assert!(observed.iter_mut().all(|worker| worker.try_recv().is_err()));
}

#[tokio::test]
async fn nixl_push_refuses_client_kv_fields_on_messages_before_dispatch() {
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let _guard = metrics::set_default_local_recorder(&recorder);
    let (router, mut observed) = pair([Reply::Complete, Reply::Complete]).await;
    let tenant = TenantRequestMeta::new(TenantKey::new("nixl-test"));
    for (key, value) in [
        (
            "kv_transfer_params",
            serde_json::json!({"transfer_id": "client"}),
        ),
        ("prompt_embeds", serde_json::json!("AAAA")),
    ] {
        let request = serde_json::from_value(serde_json::json!({
            "model": MODEL, "max_tokens": 4,
            "messages": [{"role": "user", "content": "hi"}],
            (key): value,
        }))
        .expect("messages request");
        let response = router
            .route_messages(None, &tenant, Arc::new(request), MODEL)
            .await;
        assert_eq!(response.status(), http::StatusCode::BAD_REQUEST, "{key}");
        assert!(observed.iter_mut().all(|worker| worker.try_recv().is_err()));
    }
    assert!(!recorder
        .handle()
        .render()
        .contains("smg_pd_kv_connector_mode_total"));
}

#[tokio::test]
async fn nixl_push_yields_to_pull_for_multiple_samples_on_the_first_attempt() {
    check_mixed_pool(false).await;
}

#[tokio::test]
async fn nixl_push_epd_yields_to_pull_for_multiple_samples_on_the_first_attempt() {
    check_mixed_pool(true).await;
}

enum MixedPool {
    Healthy,
    PullFailure,
    PullFailureWithLonePushDecode,
}

async fn mixed_pool(
    epd: bool,
    pool: MixedPool,
) -> (
    Box<dyn RouterTrait>,
    Vec<mpsc::Receiver<proto::GenerateRequest>>,
    Vec<mpsc::Receiver<proto::GenerateRequest>>,
) {
    let (_, push, mut workers) = pair_with_workers([Reply::Complete, Reply::Complete]).await;
    if matches!(pool, MixedPool::PullFailureWithLonePushDecode) {
        workers.retain(|worker| *worker.worker_type() == WorkerType::Decode);
    }
    let fail_decode = !matches!(pool, MixedPool::Healthy);
    let mut pull = Vec::new();
    for (side, role) in [
        (WorkerType::Prefill, "kv_producer"),
        (WorkerType::Decode, "kv_consumer"),
    ] {
        let (seen, rx) = mpsc::channel(2);
        let engine = Engine {
            reply: if fail_decode && side == WorkerType::Decode {
                Reply::Fail
            } else {
                Reply::Complete
            },
            both: Arc::new(Barrier::new(1)),
            seen,
        };
        let port = serve_engine(engine.into_server()).await;
        let worker = grpc_worker(
            port,
            side,
            RuntimeType::Vllm,
            ModelCard::new(MODEL).with_context_length(2048),
        )
        .kv_connector("NixlConnector")
        .label("max_num_seqs", "1")
        .kv_role(role)
        .build();
        workers.push(Arc::new(worker));
        pull.push(rx);
    }
    let mut config = grpc_router_config()
        .prefill_decode_mode(vec![], vec![])
        .round_robin_policy()
        .build_unchecked();
    if epd {
        config.mode = RoutingMode::EncodePrefillDecode {
            encode_urls: vec![],
            prefill_urls: vec![],
            decode_urls: vec![],
            encode_policy: None,
            prefill_policy: None,
            decode_policy: None,
        };
    }
    config.disable_retries = !fail_decode;
    config.retry.max_retries = 2;
    config.retry.initial_backoff_ms = 1;
    config.retry.max_backoff_ms = 2;
    let router = build_grpc_router(config, MODEL, workers).await;
    (router, push, pull)
}

#[tokio::test]
async fn nixl_push_excluded_pairs_do_not_extend_the_decode_window() {
    let (router, mut push, mut pull) = mixed_pool(false, MixedPool::Healthy).await;
    let request = serde_json::from_value(serde_json::json!({
        "model": MODEL, "prompt": ["one", "two"]
    }))
    .expect("completion batch");
    let response = send(router.as_ref(), request).await;
    let status = response.status();
    let body = common::test_app::read_body(response).await;
    assert_eq!(status, http::StatusCode::BAD_REQUEST, "{body}");
    assert!(
        body.contains("pd_request_wider_than_decode_window"),
        "{body}"
    );
    assert!(push
        .iter_mut()
        .chain(&mut pull)
        .all(|w| w.try_recv().is_err()));
}

#[tokio::test]
async fn nixl_push_excluded_pairs_do_not_extend_the_context_window() {
    let (router, mut push, mut pull) = mixed_pool(false, MixedPool::Healthy).await;
    let mut request = super::completion_request(MODEL, 4);
    request.n = Some(2);
    request.max_tokens = Some(4096);
    let response = send(router.as_ref(), request).await;
    assert_eq!(response.status(), http::StatusCode::BAD_REQUEST);
    let body = axum::body::to_bytes(response.into_body(), 65536)
        .await
        .expect("context error body");
    assert!(String::from_utf8_lossy(&body).contains("context_length_exceeded"));
    assert!(push
        .iter_mut()
        .chain(&mut pull)
        .all(|worker| worker.try_recv().is_err()));
}

#[tokio::test]
async fn nixl_push_an_unmatched_decoder_cannot_replace_the_workers_error() {
    let (_, mut seen, mut workers) = pair_with_workers([Reply::Complete, Reply::Fail]).await;
    let (sender, mut unused) = mpsc::channel(2);
    let extra = Engine {
        reply: Reply::Complete,
        both: Arc::new(Barrier::new(1)),
        seen: sender,
    };
    let port = serve_engine(extra.into_server()).await;
    let decoder = grpc_worker(
        port,
        WorkerType::Decode,
        RuntimeType::Vllm,
        ModelCard::new(MODEL),
    )
    .kv_connector("NixlPushConnector")
    .kv_role("kv_consumer")
    .kv_engine_id("unmatched")
    .label("nixl_side_channel_host", "unmatched")
    .label("nixl_side_channel_port", "25600")
    .label("nixl_tp_size", "1")
    .label("nixl_pp_size", "1")
    .build();
    workers.push(Arc::new(decoder));
    let mut config = grpc_router_config()
        .prefill_decode_mode(vec![], vec![])
        .build_unchecked();
    config.disable_retries = false;
    config.retry.max_retries = 2;
    config.retry.initial_backoff_ms = 1;
    let router = build_grpc_router(config, MODEL, workers).await;
    let response = send(router.as_ref(), super::completion_request(MODEL, 4)).await;
    let status = response.status();
    let body = common::test_app::read_body(response).await;
    assert_eq!(status, http::StatusCode::INTERNAL_SERVER_ERROR, "{body}");
    assert!(unused.try_recv().is_err());
    for worker in &mut seen {
        assert!(worker.try_recv().is_ok());
        assert!(worker.try_recv().is_err());
    }
}

#[tokio::test]
async fn nixl_push_retry_keeps_the_only_eligible_decoders_error() {
    for (n, pool) in [
        (1, MixedPool::PullFailureWithLonePushDecode),
        (2, MixedPool::PullFailure),
    ] {
        let (router, mut push, mut pull) = mixed_pool(false, pool).await;
        let mut request = super::completion_request(MODEL, 4);
        request.n = Some(n);
        let response = send(router.as_ref(), request).await;
        assert_eq!(response.status(), http::StatusCode::INTERNAL_SERVER_ERROR);
        assert!(push.iter_mut().all(|worker| worker.try_recv().is_err()));
        assert!(pull[1].try_recv().is_ok());
        assert!(pull[1].try_recv().is_err());
    }
}

async fn check_mixed_pool(epd: bool) {
    let (router, mut push, mut pull) = mixed_pool(epd, MixedPool::Healthy).await;
    for _ in 0..2 {
        let mut request = super::completion_request(MODEL, 4);
        request.n = Some(2);
        let response = send(router.as_ref(), request).await;
        assert_eq!(response.status(), http::StatusCode::OK);
        assert!(pull.iter_mut().all(|worker| worker.try_recv().is_ok()));
        assert!(push.iter_mut().all(|worker| worker.try_recv().is_err()));
    }
}

#[tokio::test]
async fn nixl_push_dispatches_matching_requests_before_either_engine_answers() {
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let _guard = metrics::set_default_local_recorder(&recorder);
    let (response, mut observed) = dispatch(super::completion_request(MODEL, 4)).await;
    assert_eq!(response.status(), http::StatusCode::OK);
    assert!(recorder
        .handle()
        .render()
        .lines()
        .any(|line| line == r#"smg_pd_kv_connector_mode_total{mode="nixl_push"} 1"#));
    let p = observed[0].try_recv().expect("prefill");
    let d = observed[1].try_recv().expect("decode");
    let trace: serde_json::Value =
        serde_json::from_slice(response.headers()["x-smg-cache-trace"].as_bytes())
            .expect("cache trace");
    assert_eq!(trace["engine_ids_complete"], true);
    assert_eq!(trace["engine_ids"], serde_json::json!([p.request_id]));
    assert_eq!(p.request_id, d.request_id);
    assert!(!p.request_id.is_empty());
    assert_eq!(
        p.sampling_params.expect("prefill sampling").max_tokens,
        Some(1)
    );
    assert_eq!(
        d.sampling_params.expect("decode sampling").max_tokens,
        Some(8)
    );
    let send = params(p.kv_transfer_params_json);
    let recv = params(d.kv_transfer_params_json);
    assert_eq!(send["do_remote_decode"], true);
    assert_eq!(recv["do_remote_prefill"], true);
    assert_eq!(send["transfer_id"], recv["transfer_id"]);
    assert!(send["transfer_id"].is_string());
    assert_eq!(recv["remote_host"], "prefill");
    assert_eq!(recv["remote_request_id"], d.request_id);
    assert_eq!(recv["tp_size"], 8);
}
