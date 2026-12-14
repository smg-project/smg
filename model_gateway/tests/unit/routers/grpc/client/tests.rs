use smg_worker::{identity::basic::Worker, worker::ConnectionMode};

use super::*;
use crate::routers::{
    common::retry::is_retryable_response,
    grpc::{
        backend_client::{get_backend_client, BackendClient, BasicWorkerBuilder},
        common::stages::request_execution::start_failure_response,
        test_engine::{mock_engine, mock_engine_asking},
        utils::tonic_ext::TonicStatusExt,
    },
};

async fn tokenspeed_client(worker: &dyn Worker) -> TokenSpeedSchedulerClient {
    let client = get_backend_client(worker)
        .await
        .expect("dial")
        .expect("gRPC");
    let BackendClient::Grpc(GrpcClient::TokenSpeed(client)) = client.as_ref() else {
        panic!("expected TokenSpeed");
    };
    client.clone()
}

fn assert_generation_failure(status: &tonic::Status, http: u16, retry: bool, sample: Option<u16>) {
    let response = start_failure_response(
        status,
        "execute_single",
        "Failed to start generation",
        "start_generation_failed",
    );
    assert_eq!(response.status().as_u16(), http, "{status}");
    assert_eq!(is_retryable_response(&response), retry, "{status}");
    assert_eq!(status.is_no_answer(), sample.is_none(), "{status}");
    assert_eq!(status.breaker_status(), sample, "{status}");
    assert_eq!(status.end_status(), sample.map(|code| (code, true)));
}

#[tokio::test]
async fn refused_worker_credentials_are_retryable_upstream_failures() {
    let (url, engine) = mock_engine_asking("m", "expected").await;
    let worker = BasicWorkerBuilder::new(url.replacen("http://", "grpc://", 1))
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::TokenSpeed)
        .api_key("rejected")
        .build();
    let client = tokenspeed_client(&worker).await;
    let Err(refused) = client
        .generate_framed(tokenspeed_proto::GenerateRequest::default())
        .await
    else {
        panic!("the engine accepted the wrong key");
    };
    assert_eq!(refused.code(), tonic::Code::Unauthenticated);
    let denied = tonic::Status::permission_denied("rejected bearer");
    let invalid = tonic::Status::invalid_argument("bad input");
    let refusal = "the worker refused the gateway's credentials";
    for (status, http, failure, message) in [
        (refused, 502, true, refusal),
        (denied, 502, true, refusal),
        (invalid, 400, false, "bad input"),
    ] {
        assert_generation_failure(&status, http, failure, Some(http));
        assert_eq!(worker.is_breaker_failure(http), failure);
        assert_eq!(status.client_message(), message);
    }
    engine.abort();
}

#[tokio::test]
async fn a_retained_grpc_client_cannot_abort_after_its_pool_revokes_plaintext() {
    use std::collections::{HashMap, HashSet};

    use smg_grpc_client::AbortOnDropClient;
    use smg_worker::{
        connection::{
            backend_tls::{PoolBackendTlsRegistry, PoolTlsPolicyGuard},
            http_client::STALE_POOL_TLS_POLICY,
        },
        inference_pool::InferencePoolKey,
    };

    for key in [Some("worker-key"), None] {
        let (url, engine) = match key {
            Some(key) => mock_engine_asking("m", key).await,
            None => mock_engine("m").await,
        };
        let registry = Arc::new(PoolBackendTlsRegistry::new());
        let pool = InferencePoolKey::new("ml", "engines").expect("a pool");
        registry.replace_snapshot(HashMap::new(), HashSet::from([pool.clone()]));
        let guard = PoolTlsPolicyGuard::plaintext(Arc::clone(&registry), pool);
        let mut builder = BasicWorkerBuilder::new(url.replacen("http://", "grpc://", 1))
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .http_client_policy_guard(guard);
        if let Some(key) = key {
            builder = builder.api_key(key);
        }
        let worker = builder.build();
        let client = tokenspeed_client(&worker).await;
        let abort = || client.clone().abort_for_drop("dropped".to_owned());
        abort().await.expect("the engine accepts the abort");
        registry.replace(HashMap::new());
        let error = abort()
            .await
            .expect_err("the retained client sent an abort");
        assert_eq!(error.message(), STALE_POOL_TLS_POLICY);
        let Err(refusal) = client
            .generate_framed(tokenspeed_proto::GenerateRequest::default())
            .await
        else {
            panic!("the retained client sent a generation");
        };
        assert_eq!(refusal.message(), STALE_POOL_TLS_POLICY);
        let unavailable = tonic::Status::unavailable(STALE_POOL_TLS_POLICY);
        let rejected = tonic::Status::failed_precondition(STALE_POOL_TLS_POLICY);
        for (status, http, retry, sample) in [
            (&refusal, 503, true, None),
            (&error, 503, true, None),
            (&unavailable, 503, true, Some(503)),
            (&rejected, 400, false, Some(400)),
        ] {
            assert_generation_failure(status, http, retry, sample);
        }
        assert_eq!(error.code(), tonic::Code::Unavailable);
        engine.abort();
    }
}

/// The predicate and the connect name the same runtimes. A connect
/// with a wire dials, and nothing listens here. A connect with none
/// refuses the name ahead of the dial.
#[tokio::test]
async fn the_client_has_a_wire_for_each_runtime_its_connect_takes() {
    let all = [
        RuntimeType::Unspecified,
        RuntimeType::Sglang,
        RuntimeType::Vllm,
        RuntimeType::Trtllm,
        RuntimeType::Mlx,
        RuntimeType::TokenSpeed,
        RuntimeType::Generic,
        RuntimeType::External,
    ];
    for runtime in all {
        let refused = GrpcClient::connect("grpc://127.0.0.1:1", &runtime.to_string()).await;
        let refused = refused.err().map(|error| error.to_string());
        let refused = refused.expect("nothing listens");
        let takes_the_name = !refused.starts_with("Unknown runtime type");
        assert_eq!(
            GrpcClient::has_wire(runtime),
            takes_the_name,
            "{runtime}: {refused}"
        );
    }
}

/// On the gRPC SGLang lane, `first_token_grammar` clears `require_reasoning`
/// at build time (mirroring the ZMQ SGLang lane in `backend_client.rs`), while
/// leaving `require_reasoning` intact when the grammar is not led from the
/// first token.
#[tokio::test]
async fn sglang_grpc_build_clears_require_reasoning_for_first_token_grammar() {
    let (url, server) = mock_engine("test-model").await;
    let client = GrpcClient::connect(&url, "sglang")
        .await
        .expect("connect mock sglang engine");
    let body: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": "hi"}]
    }))
    .expect("chat request");

    for (require_reasoning, first_token_grammar, expected) in [
        (true, true, false),
        (true, false, true),
        (false, true, false),
        (false, false, false),
    ] {
        let built = client
            .build_chat_request(
                "req-1".to_string(),
                &body,
                "hi".to_string(),
                vec![1, 2],
                GenerateRequestBuildOptions {
                    require_reasoning,
                    first_token_grammar,
                    ..Default::default()
                },
            )
            .expect("build sglang chat request");
        let ProtoGenerateRequest::Sglang(req) = built else {
            panic!("expected SGLang request");
        };
        assert_eq!(
            req.require_reasoning, expected,
            "require_reasoning={require_reasoning}, first_token_grammar={first_token_grammar}"
        );
    }

    server.abort();
}
