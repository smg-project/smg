//! The count of a request the router placed in its controller's stead
//! (`smg_policy_placed_without_controller_total`): one where the request
//! is handed to its worker's transport, and none where it returns ahead of
//! that, on the typed, the streamed, the transcription and the realtime
//! paths. Each
//! case's gateway asks a controller whose address nothing listens at, so
//! each ask comes back with no session.

use axum::http::header::AUTHORIZATION;
use bytes::Bytes;
use openai_protocol::{
    chat::ChatCompletionRequest,
    model_card::ModelCard,
    transcription::{AudioFile, TranscriptionRequest},
};
use serde_json::json;
use smg_grand_central::{
    document::{AppliedSpec, PolicySpec},
    service::worker_follower::{LinkKeeper, WorkerFollowerSettings},
    store::MemoryStore,
    worker_host::Objects,
};
use smg_worker::test_support::{no_health_check, RefusedAddress};

use super::{
    tests::{plain_worker, streamed_request, streaming_router},
    *,
};
use crate::{
    config::types::PolicyConfig,
    routers::{common::placement::tests::engine_on, grpc::backend_client::BasicWorkerBuilder},
    tenant::TenantKey,
};

/// The way a case's request goes out.
#[derive(Clone, Copy, Debug)]
enum Path {
    Typed,
    Streamed,
    Transcription,
}

/// A worker that answers every route with an empty JSON object.
#[expect(
    clippy::disallowed_methods,
    reason = "the worker serves for the length of the test"
)]
async fn answering_worker() -> String {
    let app =
        axum::Router::new().fallback(|| async { ([(CONTENT_TYPE, "application/json")], "{}") });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a loopback port");
    let address = listener.local_addr().expect("the bound address");
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    format!("http://{address}")
}

/// A router of `worker` whose engine places for a controller that gives
/// no answer.
fn under_no_session(worker: BasicWorker) -> (Router, LinkKeeper, RefusedAddress) {
    let router = streaming_router(PolicyConfig::RoundRobin, 1024 * 1024, vec![worker]);
    let policies = &router.policy_registry;
    let document = PolicySpec::preset("round_robin").expect("a stock preset");
    engine_on(policies, AppliedSpec::validate(&document).expect("valid"));
    let unserved = RefusedAddress::reserve();
    let settings = WorkerFollowerSettings::of(unserved.addr().to_string(), None, "gateway".into());
    let objects = Arc::new(Objects::new(Arc::clone(&router.worker_registry)));
    let store = Arc::new(MemoryStore::new());
    let mut keeper = LinkKeeper::start(settings, store, Arc::clone(&objects), || {});
    policies.set_controller(keeper.under_controller(objects));
    (router, keeper, unserved)
}

/// The count the router's page reads under `no-session`: 0 where it
/// writes none.
fn counted(router: &Router) -> u64 {
    let mut page = String::new();
    let engine = router.policy_registry.engine().expect("an engine");
    engine.render_series(&mut page);
    let row = "smg_policy_placed_without_controller_total{reason=\"no-session\"} ";
    let count = page.lines().find_map(|line| line.strip_prefix(row));
    count.map_or(0, |count| count.parse().expect("a count"))
}

/// One request of `path` through `router`, its audio of `content_type` on
/// the transcription path.
async fn send(router: &Router, path: Path, content_type: &str) -> StatusCode {
    match path {
        Path::Typed => {
            let tenant = TenantRequestMeta::new(TenantKey::new("tenant"));
            let chat: ChatCompletionRequest = serde_json::from_value(json!({
                "model": "m",
                "messages": [{"role": "user", "content": "hi"}],
            }))
            .expect("a chat request");
            let response = router
                .route_chat(None, &tenant, Arc::new(chat), UNKNOWN_MODEL_ID)
                .await;
            response.status()
        }
        Path::Streamed => {
            let request = streamed_request(&[b"{\"text\":\"hi\"}"]);
            let routed = router.route_streaming_request(request, "/generate", false);
            match routed.await {
                Ok(response) => response.status(),
                Err(_) => panic!("the streamed path takes the request"),
            }
        }
        Path::Transcription => {
            let body = TranscriptionRequest {
                model: "m".to_owned(),
                ..Default::default()
            };
            let audio = AudioFile {
                bytes: Bytes::from_static(b"RIFF-clip"),
                file_name: "clip.wav".to_owned(),
                content_type: Some(content_type.to_owned()),
            };
            let route = "/v1/audio/transcriptions";
            let response = router
                .route_multipart_transcription(None, None, &body, audio, route, UNKNOWN_MODEL_ID)
                .await;
            response.status()
        }
    }
}

/// Each path counts its request where it is sent to a worker that
/// answers, and a transcription whose form cannot be built counts nothing.
#[tokio::test]
async fn a_request_counts_where_it_is_sent_and_not_where_its_form_fails() {
    for (path, content_type, expected) in [
        (Path::Typed, "audio/wav", 1),
        (Path::Streamed, "audio/wav", 1),
        (Path::Transcription, "audio/wav", 1),
        (Path::Transcription, "not a type", 0),
    ] {
        let url = answering_worker().await;
        let (router, keeper, _unserved) = under_no_session(plain_worker(&url));
        let status = send(&router, path, content_type).await;
        assert_eq!(
            counted(&router),
            expected,
            "{path:?} {content_type}: {status}"
        );
        keeper.stop().await;
    }
}

/// A worker whose pool's TLS policy turned after its client was built:
/// the router refuses to send it anything.
#[cfg(feature = "gateway-api")]
fn under_a_stale_tls_policy(url: &str) -> BasicWorker {
    use std::collections::HashMap;

    use smg_worker::{
        connection::backend_tls::{
            BackendTlsPolicyConfig, PoolBackendTlsRegistry, PoolTlsPolicyGuard,
        },
        inference_pool::InferencePoolKey,
        test_support::no_health_check,
    };

    use crate::routers::grpc::backend_client::BasicWorkerBuilder;

    let policies = Arc::new(PoolBackendTlsRegistry::new());
    let pool = InferencePoolKey::new("ml", "llama").expect("a pool key");
    let policy = |ca: &[u8]| {
        Arc::new(BackendTlsPolicyConfig {
            ca_certificates: vec![ca.to_vec()],
            ..BackendTlsPolicyConfig::default()
        })
    };
    let first = policy(b"ca-v1");
    policies.replace(HashMap::from([(pool.clone(), Arc::clone(&first))]));
    let guard = PoolTlsPolicyGuard::new(Arc::clone(&policies), pool.clone(), first.digest());
    let worker = BasicWorkerBuilder::new(url)
        .worker_type(WorkerType::Regular)
        .health_config(no_health_check())
        .http_client(Arc::new(crate::server::http_client()))
        .http_client_policy_guard(guard)
        .build();
    policies.replace(HashMap::from([(pool, policy(b"ca-v2"))]));
    worker
}

/// A request whose worker's transport the router refuses past its
/// placement counts nothing, on each path.
#[cfg(feature = "gateway-api")]
#[tokio::test]
async fn a_request_its_transport_refuses_counts_nothing() {
    for path in [Path::Typed, Path::Streamed, Path::Transcription] {
        let url = answering_worker().await;
        let (router, keeper, _unserved) = under_no_session(under_a_stale_tls_policy(&url));
        let status = send(&router, path, "audio/wav").await;
        assert_eq!(
            status,
            StatusCode::BAD_GATEWAY,
            "{path:?}: the TLS check refuses it"
        );
        assert_eq!(counted(&router), 0, "{path:?}");
        keeper.stop().await;
    }
}

/// A realtime session counts where its call goes to its worker, and not
/// where the router refuses it for want of a credential ahead of that call.
#[tokio::test]
async fn a_realtime_session_counts_at_its_upstream_call_and_not_at_its_selection() {
    for (credential, expected) in [(Some("Bearer k"), 1), (None, 0)] {
        let url = answering_worker().await;
        let worker = BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .health_config(no_health_check())
            .model(ModelCard::new("m"))
            .label("realtime", "true")
            .build();
        let (router, keeper, _unserved) = under_no_session(worker);
        let mut headers = HeaderMap::new();
        if let Some(credential) = credential {
            headers.insert(AUTHORIZATION, HeaderValue::from_static(credential));
        }
        let body: RealtimeSessionCreateRequest =
            serde_json::from_value(json!({"type": "realtime", "model": "m"}))
                .expect("a session request");
        let route = "/v1/realtime/sessions";
        let label = metrics_labels::ENDPOINT_REALTIME_SESSIONS;
        let routed = router.route_realtime_rest(Some(&headers), None, &body, route, label);
        let status = routed.await.status();
        assert_eq!(counted(&router), expected, "{credential:?}: {status}");
        keeper.stop().await;
    }
}
