use async_trait::async_trait;
use axum::{
    body::Body,
    extract::Request,
    http::{header::CONTENT_TYPE, StatusCode},
    response::Response,
};
use openai_protocol::{model_card::ModelCard, worker::WorkerSpec};
use smg_worker::{
    identity::basic::{ConnectionMode, RuntimeType, WorkerType},
    realtime::{
        NativeRealtimeCapabilities, RealtimeAudioEncoding, RealtimeAudioFormat, RealtimeOperation,
        RealtimeSessionLimits, RealtimeTurnDetection, REALTIME_NATIVE_CAPABILITIES_LABEL,
        REALTIME_PROTOCOL_VERSION,
    },
    test_support::no_health_check,
};

use super::*;
use crate::routers::{
    common::{realtime_placement::RealtimeRouteFilter, snapshot::WorkerRegistry},
    factory::router_ids,
    grpc::backend_client::BasicWorkerBuilder,
    RouterTrait,
};

const MODEL: &str = "Qwen/Qwen3-ASR-1.7B";

#[derive(Debug)]
struct NamedStub(&'static str);

#[async_trait]
impl RouterTrait for NamedStub {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn router_type(&self) -> &'static str {
        self.0
    }

    async fn route_realtime_webrtc(&self, _req: Request<Body>, _model: &str) -> Response {
        Response::builder()
            .status(StatusCode::ACCEPTED)
            .header("x-router", self.0)
            .body(Body::empty())
            .expect("valid stub response")
    }
}

fn native_caps(model: &str, dp_size: u32, ranks: Vec<u32>) -> String {
    let pcm16k = RealtimeAudioFormat {
        encoding: RealtimeAudioEncoding::PcmS16le,
        sample_rate_hz: 16_000,
        channels: 1,
    };
    NativeRealtimeCapabilities {
        protocol_version: REALTIME_PROTOCOL_VERSION,
        min_protocol_version: REALTIME_PROTOCOL_VERSION,
        max_protocol_version: REALTIME_PROTOCOL_VERSION,
        engine: "vllm".to_owned(),
        model_id: model.to_owned(),
        model_revision: String::new(),
        operations: vec![RealtimeOperation::Transcription],
        supported_input_formats: vec![pcm16k],
        native_input_format: pcm16k,
        supported_turn_detection: vec![RealtimeTurnDetection::Manual],
        max_sessions: 4,
        data_parallel_size: dp_size,
        available_dp_ranks: ranks,
        limits: RealtimeSessionLimits::default(),
        emits_provisional_partials: false,
        supports_language_hint: false,
        supports_prompt_hint: false,
        emits_pre_commit_partials: false,
        segment_duration_ms: None,
    }
    .encode_label()
    .expect("valid native capabilities")
}

fn igw_gateway(registry: Arc<WorkerRegistry>) -> Gateway {
    let mut gw = Gateway::new(registry);
    gw.enable_igw = true;
    gw.register_router(router_ids::HTTP_REGULAR, Arc::new(NamedStub("http")));
    gw.register_router(router_ids::GRPC_REGULAR, Arc::new(NamedStub("grpc")));
    gw.register_router(router_ids::GRPC_PD, Arc::new(NamedStub("grpc_pd")));
    gw.register_router(router_ids::GRPC_EPD, Arc::new(NamedStub("grpc_epd")));
    gw.register_router(router_ids::HTTP_PD, Arc::new(NamedStub("http_pd")));
    gw.register_router(router_ids::HTTP_OPENAI, Arc::new(NamedStub("openai")));
    gw
}

fn register_worker(registry: &WorkerRegistry, builder: BasicWorkerBuilder) {
    registry.register_or_replace(Arc::new(builder.health_config(no_health_check()).build()));
}

#[test]
fn select_realtime_router_isolates_transports_for_the_same_model() {
    let registry = Arc::new(WorkerRegistry::new());
    register_worker(
        &registry,
        BasicWorkerBuilder::new("http://plain:8000")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .model(ModelCard::new(MODEL)),
    );
    register_worker(
        &registry,
        BasicWorkerBuilder::new("http://relay:8001")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .model(ModelCard::new(MODEL).with_alias("asr-live"))
            .label("realtime", "true"),
    );
    register_worker(
        &registry,
        BasicWorkerBuilder::new("grpc://plain:50051")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new(MODEL)),
    );
    register_worker(
        &registry,
        BasicWorkerBuilder::new("ipc://zmq-worker")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Zmq)
            .model(ModelCard::new(MODEL))
            .label(
                REALTIME_NATIVE_CAPABILITIES_LABEL,
                native_caps(MODEL, 1, vec![0]),
            ),
    );
    register_worker(
        &registry,
        BasicWorkerBuilder::new("grpc://native:50052")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Vllm)
            .model(ModelCard::new(MODEL).with_alias("asr-live"))
            .label(
                REALTIME_NATIVE_CAPABILITIES_LABEL,
                native_caps(MODEL, 2, vec![1]),
            ),
    );
    register_worker(
        &registry,
        BasicWorkerBuilder::new("grpc://prefill:50053")
            .worker_type(WorkerType::Prefill)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new(MODEL)),
    );
    register_worker(
        &registry,
        BasicWorkerBuilder::new("grpc://decode:50054")
            .worker_type(WorkerType::Decode)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new(MODEL)),
    );

    let gw = igw_gateway(registry);
    let http_filter = RealtimeRouteFilter::http_relay();
    let native_filter = RealtimeRouteFilter::native_grpc(RealtimeOperation::Transcription);
    for _ in 0..16 {
        assert_eq!(
            gw.select_realtime_router(Some("asr-live"), &http_filter)
                .map(|r| r.router_type()),
            Some("http")
        );
        assert_eq!(
            gw.select_realtime_router(Some("asr-live"), &native_filter)
                .map(|r| r.router_type()),
            Some("grpc")
        );
    }

    let rank0 = RealtimeRouteFilter {
        dp_rank: Some(0),
        ..native_filter
    };
    let rank1 = RealtimeRouteFilter {
        dp_rank: Some(1),
        ..native_filter
    };
    let bad_version = RealtimeRouteFilter {
        protocol_version: REALTIME_PROTOCOL_VERSION + 1,
        ..native_filter
    };
    assert!(gw.select_realtime_router(Some(MODEL), &rank0).is_none());
    assert_eq!(
        gw.select_realtime_router(Some(MODEL), &rank1)
            .map(|r| r.router_type()),
        Some("grpc")
    );
    assert!(gw
        .select_realtime_router(Some(MODEL), &bad_version)
        .is_none());
}

#[test]
fn zmq_and_plain_workers_are_never_selected_for_realtime() {
    let registry = Arc::new(WorkerRegistry::new());
    register_worker(
        &registry,
        BasicWorkerBuilder::new("ipc://zmq-only")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Zmq)
            .model(ModelCard::new(MODEL))
            .label(
                REALTIME_NATIVE_CAPABILITIES_LABEL,
                native_caps(MODEL, 1, vec![0]),
            ),
    );
    register_worker(
        &registry,
        BasicWorkerBuilder::new("grpc://plain-only:50051")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new(MODEL)),
    );
    register_worker(
        &registry,
        BasicWorkerBuilder::new("http://plain-only:8000")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .model(ModelCard::new(MODEL)),
    );

    let gw = igw_gateway(registry);
    assert!(gw
        .select_realtime_router(Some(MODEL), &RealtimeRouteFilter::http_relay())
        .is_none());
    assert!(gw
        .select_realtime_router(
            Some(MODEL),
            &RealtimeRouteFilter::native_grpc(RealtimeOperation::Transcription),
        )
        .is_none());
}

#[test]
fn external_provider_stays_on_http_relay_and_never_blocks_native_grpc() {
    let registry = Arc::new(WorkerRegistry::new());
    let spec: WorkerSpec = serde_json::from_value(serde_json::json!({
        "url": "https://api.openai.com/v1",
        "runtime_type": "external",
        "provider": "openai",
        "models": [{"id": MODEL}],
    }))
    .expect("external spec");
    register_worker(&registry, BasicWorkerBuilder::from_spec(spec));
    register_worker(
        &registry,
        BasicWorkerBuilder::new("grpc://native:50052")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Vllm)
            .model(ModelCard::new(MODEL))
            .label(
                REALTIME_NATIVE_CAPABILITIES_LABEL,
                native_caps(MODEL, 1, vec![0]),
            ),
    );

    let gw = igw_gateway(registry);
    assert_eq!(
        gw.select_realtime_router(Some(MODEL), &RealtimeRouteFilter::http_relay())
            .map(|r| r.router_type()),
        Some("openai")
    );
    assert_eq!(
        gw.select_realtime_router(
            Some(MODEL),
            &RealtimeRouteFilter::native_grpc(RealtimeOperation::Transcription),
        )
        .map(|r| r.router_type()),
        Some("grpc")
    );
}

#[tokio::test]
async fn rest_and_webrtc_stay_off_grpc_regular_while_ws_prefers_http_then_native() {
    let registry = Arc::new(WorkerRegistry::new());
    register_worker(
        &registry,
        BasicWorkerBuilder::new("grpc://native-only:50052")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Vllm)
            .model(ModelCard::new("native-only"))
            .label(
                REALTIME_NATIVE_CAPABILITIES_LABEL,
                native_caps("native-only", 1, vec![0]),
            ),
    );
    register_worker(
        &registry,
        BasicWorkerBuilder::new("http://relay:8001")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .model(ModelCard::new("both"))
            .label("realtime", "true"),
    );
    register_worker(
        &registry,
        BasicWorkerBuilder::new("grpc://native-both:50053")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Vllm)
            .model(ModelCard::new("both"))
            .label(
                REALTIME_NATIVE_CAPABILITIES_LABEL,
                native_caps("both", 1, vec![0]),
            ),
    );

    let gw = igw_gateway(registry);
    let session: RealtimeSessionCreateRequest =
        serde_json::from_value(serde_json::json!({"type": "realtime", "model": "native-only"}))
            .expect("session request");
    let resp = gw.route_realtime_session(None, None, &session).await;
    assert_eq!(resp.status(), StatusCode::NOT_FOUND);

    assert_eq!(
        gw.select_realtime_ws_router("native-only")
            .map(|r| r.router_type()),
        Some("grpc")
    );
    assert_eq!(
        gw.select_realtime_ws_router("both")
            .map(|r| r.router_type()),
        Some("http")
    );
}

#[test]
fn named_http_relay_miss_reaches_http_regular_for_external_refresh() {
    let registry = Arc::new(WorkerRegistry::new());
    let spec: WorkerSpec = serde_json::from_value(serde_json::json!({
        "url": "https://api.openai.com/v1",
        "runtime_type": "external",
        "provider": "openai",
        "models": [{"id": "gpt-realtime"}],
    }))
    .expect("external spec");
    register_worker(&registry, BasicWorkerBuilder::from_spec(spec));
    register_worker(
        &registry,
        BasicWorkerBuilder::new("grpc://native-only:50052")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Vllm)
            .model(ModelCard::new("native-only"))
            .label(
                REALTIME_NATIVE_CAPABILITIES_LABEL,
                native_caps("native-only", 1, vec![0]),
            ),
    );

    register_worker(
        &registry,
        BasicWorkerBuilder::new("http://plain-wildcard:8009")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http),
    );

    let gw = igw_gateway(registry);
    let http = RealtimeRouteFilter::http_relay();
    let native = RealtimeRouteFilter::native_grpc(RealtimeOperation::Transcription);
    assert_eq!(
        gw.select_realtime_router(Some("new-model"), &http)
            .map(|r| r.router_type()),
        Some("http")
    );
    assert_eq!(
        gw.select_realtime_ws_router("new-model")
            .map(|r| r.router_type()),
        Some("http")
    );
    assert!(gw
        .select_realtime_router(Some("new-model"), &native)
        .is_none());
    assert!(gw
        .select_realtime_router(Some("native-only"), &http)
        .is_none());
    assert_eq!(
        gw.select_realtime_ws_router("native-only")
            .map(|r| r.router_type()),
        Some("grpc")
    );

    // An external worker whose provider router is absent must return None, not fall back.
    let missing_provider = Arc::new(WorkerRegistry::new());
    let ext_spec: WorkerSpec = serde_json::from_value(serde_json::json!({
        "url": "https://api.openai.com/v1",
        "runtime_type": "external",
        "provider": "openai",
        "models": [{"id": "gpt-realtime"}],
    }))
    .expect("external spec");
    register_worker(&missing_provider, BasicWorkerBuilder::from_spec(ext_spec));
    register_worker(
        &missing_provider,
        BasicWorkerBuilder::new("http://relay:8001")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .label("realtime", "true"),
    );
    let mut gw_no_provider = Gateway::new(missing_provider);
    gw_no_provider.enable_igw = true;
    gw_no_provider.register_router(router_ids::HTTP_REGULAR, Arc::new(NamedStub("http")));
    assert!(gw_no_provider
        .select_realtime_router(Some("gpt-realtime"), &http)
        .is_none());

    let no_external = Arc::new(WorkerRegistry::new());
    register_worker(
        &no_external,
        BasicWorkerBuilder::new("http://relay:8001")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .model(ModelCard::new("known"))
            .label("realtime", "true"),
    );
    let gw_local = igw_gateway(no_external);
    assert!(gw_local
        .select_realtime_router(Some("new-model"), &http)
        .is_none());
}

#[tokio::test]
async fn multipart_webrtc_ignores_query_model_while_sdp_keeps_filtering() {
    let webrtc_req = |content_type: &str| {
        Request::builder()
            .header(CONTENT_TYPE, content_type)
            .body(Body::empty())
            .expect("valid request")
    };

    let registry = Arc::new(WorkerRegistry::new());
    register_worker(
        &registry,
        BasicWorkerBuilder::new("http://relay:8001")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .model(ModelCard::new("asr"))
            .label("realtime", "true"),
    );
    let gw = igw_gateway(registry);

    for ct in [
        "multipart/form-data; boundary=---abc",
        "MULTIPART/FORM-DATA ; boundary=xyz",
    ] {
        let resp = gw.route_realtime_webrtc(webrtc_req(ct), "unused").await;
        assert_eq!(resp.status(), StatusCode::ACCEPTED, "{ct}");
        assert_eq!(
            resp.headers().get("x-router").and_then(|v| v.to_str().ok()),
            Some("http")
        );
    }

    let sdp_miss = gw
        .route_realtime_webrtc(webrtc_req("application/sdp"), "unused")
        .await;
    assert_eq!(sdp_miss.status(), StatusCode::NOT_FOUND);

    let sdp_hit = gw
        .route_realtime_webrtc(webrtc_req("application/sdp"), "asr")
        .await;
    assert_eq!(sdp_hit.status(), StatusCode::ACCEPTED);

    let native_only = Arc::new(WorkerRegistry::new());
    register_worker(
        &native_only,
        BasicWorkerBuilder::new("grpc://native:50052")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Vllm)
            .model(ModelCard::new("asr"))
            .label(
                REALTIME_NATIVE_CAPABILITIES_LABEL,
                native_caps("asr", 1, vec![0]),
            ),
    );
    let gw_native = igw_gateway(native_only);
    let resp = gw_native
        .route_realtime_webrtc(webrtc_req("multipart/form-data; boundary=---abc"), "unused")
        .await;
    assert_eq!(resp.status(), StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn wildcard_http_relay_serves_named_requests_without_stealing_native_only() {
    let registry = Arc::new(WorkerRegistry::new());
    register_worker(
        &registry,
        BasicWorkerBuilder::new("http://wildcard:8000")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .label("realtime", "true"),
    );
    register_worker(
        &registry,
        BasicWorkerBuilder::new("grpc://native-only:50052")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Vllm)
            .model(ModelCard::new("native-only"))
            .label(
                REALTIME_NATIVE_CAPABILITIES_LABEL,
                native_caps("native-only", 1, vec![0]),
            ),
    );
    let gw = igw_gateway(registry);
    let http = RealtimeRouteFilter::http_relay();
    assert_eq!(
        gw.select_realtime_router(Some("unlisted-model"), &http)
            .map(|r| r.router_type()),
        Some("http")
    );
    assert_eq!(
        gw.select_realtime_ws_router("unlisted-model")
            .map(|r| r.router_type()),
        Some("http")
    );
    assert_eq!(
        gw.select_realtime_ws_router("native-only")
            .map(|r| r.router_type()),
        Some("grpc")
    );
    let session: RealtimeSessionCreateRequest =
        serde_json::from_value(serde_json::json!({"type": "realtime", "model": "native-only"}))
            .expect("session request");
    assert_eq!(
        gw.route_realtime_session(None, None, &session)
            .await
            .status(),
        StatusCode::NOT_FOUND
    );
    let sdp = Request::builder()
        .header(CONTENT_TYPE, "application/sdp")
        .body(Body::empty())
        .expect("sdp request");
    assert_eq!(
        gw.route_realtime_webrtc(sdp, "native-only").await.status(),
        StatusCode::NOT_FOUND
    );
}
