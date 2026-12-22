use super::*;
use crate::routers::error::error_type_for_status;

#[test]
fn a_429_counts_as_the_rate_limit_error_the_client_reads() {
    let status = StatusCode::TOO_MANY_REQUESTS;
    assert_eq!(error_type_from_status(status), "rate_limit_error");
    assert_eq!(
        error_type_from_status(status),
        error_type_for_status(status)
    );
    for (status, error_type) in [
        (StatusCode::BAD_REQUEST, "validation_error"),
        (StatusCode::NOT_FOUND, "no_workers"),
        (StatusCode::REQUEST_TIMEOUT, "timeout"),
        (StatusCode::GATEWAY_TIMEOUT, "timeout"),
        (StatusCode::INTERNAL_SERVER_ERROR, "backend_error"),
        (StatusCode::SERVICE_UNAVAILABLE, "backend_error"),
        (StatusCode::CONFLICT, "internal_error"),
    ] {
        assert_eq!(error_type_from_status(status), error_type, "{status}");
    }
}

#[test]
fn a_refusal_block_changes_the_status_but_keeps_the_admission_metrics() {
    use crate::routers::error;

    for (status, code) in [
        (StatusCode::FORBIDDEN, "policy_rate_limit_exceeded"),
        (StatusCode::BAD_GATEWAY, "policy_hold_full"),
        (StatusCode::SERVICE_UNAVAILABLE, "policy_hold_timeout"),
    ] {
        let response = error::create_error(status, code, "busy");
        assert_eq!(
            error_type_for_response(&response),
            "rate_limit_error",
            "{code}"
        );
        assert_eq!(
            error_reason_for_response(&response),
            "overload_shed",
            "{code}"
        );
    }
}

#[test]
fn a_constraint_failure_counts_as_a_constraint_error() {
    use smg_grpc_client::constraint_failed_status;

    use crate::routers::{error, grpc::utils::tonic_ext::TonicStatusExt};

    let response = constraint_failed_status("the scheduler aborted the request: Aborted")
        .constraint_failure_response()
        .expect("the report is answered");
    assert_eq!(response.status(), StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(error_type_for_response(&response), "constraint_error");
    let other = error::create_error(StatusCode::UNPROCESSABLE_ENTITY, "other", "other");
    assert_eq!(error_type_for_response(&other), "internal_error");
}

/// A 502 of another making keeps the status's class.
#[test]
fn a_failure_of_the_requests_media_counts_as_the_requests_error_whatever_its_status() {
    use std::time::Duration;

    use llm_multimodal::{MediaConnectorError, MultiModalError};

    use crate::routers::{
        error,
        grpc::{multimodal::processing_failed_response, utils::tonic_ext::TonicStatusExt},
    };

    for (media, status) in [
        (
            MediaConnectorError::Timeout {
                url: "https://media.example/clip.mp4".to_string(),
                budget: Duration::from_secs(30),
            },
            StatusCode::BAD_GATEWAY,
        ),
        (
            MediaConnectorError::UnsupportedScheme("ftp".to_string()),
            StatusCode::BAD_REQUEST,
        ),
    ] {
        let failed = anyhow::Error::new(MultiModalError::Media(media))
            .context("Failed to finalize multimodal tracker");
        let response = processing_failed_response(&failed);
        assert_eq!(response.status(), status);
        assert_eq!(error_type_for_response(&response), "validation_error");
    }
    let report = tonic::Status::unavailable(
        "media fetch of https://media.example/a.png timed out after 10s",
    );
    let response = report.to_http_error(report.media_code().as_str(), report.message().into());
    assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
    assert_eq!(error_type_for_response(&response), "validation_error");
    let other = error::bad_gateway("upstream_failed", "the worker's connection reset");
    assert_eq!(error_type_for_response(&other), "backend_error");
}

#[test]
fn a_response_names_the_reason_behind_its_class() {
    use std::num::NonZeroU16;

    use metrics_labels::*;
    use smg_grpc_client::constraint_failed_status;

    use crate::{
        rate_limit::rejection_response,
        routers::{
            common::{overload, placement},
            error,
            grpc::{common::responses::background, utils::tonic_ext::TonicStatusExt},
            prefill_queue_full, prefill_queue_timeout,
        },
    };

    let from_status = |status: tonic::Status| {
        status.to_http_error("start_generation_failed", "failed".to_string())
    };
    for (response, reason) in [
        (
            from_status(tonic::Status::unavailable("draining")),
            REASON_ENGINE_UNAVAILABLE,
        ),
        (
            from_status(tonic::Status::internal("boom")),
            REASON_ENGINE_INTERNAL,
        ),
        (
            from_status(tonic::Status::cancelled("reset")),
            REASON_TRANSPORT_DISCONNECT,
        ),
        (
            from_status(tonic::Status::resource_exhausted("full")),
            REASON_OVERLOADED,
        ),
        (
            constraint_failed_status("the scheduler aborted the request: Aborted")
                .constraint_failure_response()
                .expect("answered"),
            REASON_CONSTRAINT_FAILED,
        ),
    ] {
        assert_eq!(
            error_reason_for_response(&response),
            reason,
            "{}",
            extract_error_code_from_response(&response)
        );
    }
    for (response, reason) in [
        (
            placement::no_available_workers("every worker is down"),
            REASON_NO_AVAILABLE_WORKERS,
        ),
        (
            error::service_unavailable("no_workers", "No available workers"),
            REASON_NO_AVAILABLE_WORKERS,
        ),
        (
            error::service_unavailable("no_prefill_servers", "none"),
            REASON_NO_AVAILABLE_WORKERS,
        ),
        (
            overload::shed_pd_admission("decode-1", "m", 4, 2),
            REASON_OVERLOAD_SHED,
        ),
        (
            placement::preempted(Some(NonZeroU16::MIN)),
            REASON_OVERLOAD_SHED,
        ),
        (
            overload::refuse_wider_than_decode_window("m", 4, 5),
            REASON_INVALID_REQUEST,
        ),
        (prefill_queue_full(), REASON_OVERLOAD_SHED),
        (
            error::service_unavailable(SELECTION_QUEUE_TIMEOUT_ERROR_CODE, "waited too long"),
            REASON_SELECTION_QUEUE_TIMEOUT,
        ),
        (prefill_queue_timeout(), REASON_SELECTION_QUEUE_TIMEOUT),
        (
            error::too_many_requests("multimodal_inflight_budget", "busy"),
            REASON_OVERLOAD_SHED,
        ),
        (background::limit_reached(4), REASON_OVERLOAD_SHED),
        (error::model_not_found("m"), REASON_MODEL_NOT_FOUND),
        (rejection_response(3), REASON_RATE_LIMITED),
        (
            placement::no_media_ref_capable_worker("no vision worker"),
            REASON_NO_CAPABLE_WORKER,
        ),
        (
            error::service_unavailable("no_compatible_pd_pair", "no pair"),
            REASON_NO_CAPABLE_WORKER,
        ),
        // A spec that binds no plan of the request's kind is a configuration verdict too: its 501
        // alone would read as the gateway's own processing.
        (
            placement::no_plan_bound("m", "pair"),
            REASON_NO_CAPABLE_WORKER,
        ),
        (
            smg_external_router::retry::request_timeout_response("upstream timed out"),
            REASON_DEADLINE,
        ),
        (
            error::bad_gateway("call_upstream_connection_failed", "refused"),
            REASON_TRANSPORT_DISCONNECT,
        ),
        (
            error::bad_gateway("call_upstream_request_error", "reset"),
            REASON_TRANSPORT_DISCONNECT,
        ),
        (
            error::internal_error("call_upstream_body_error", "cut"),
            REASON_TRANSPORT_DISCONNECT,
        ),
        (
            error::bad_gateway("read_response_body_failed", "cut"),
            REASON_TRANSPORT_DISCONNECT,
        ),
        (
            error::bad_gateway("upstream_response_too_large", "big"),
            REASON_BAD_RESPONSE,
        ),
        (
            error::bad_gateway("invalid_decisions_response", "unreadable"),
            REASON_BAD_RESPONSE,
        ),
        (
            error::internal_error("call_upstream_decode_error", "garbled"),
            REASON_BAD_RESPONSE,
        ),
        (
            error::internal_error("call_upstream_builder_error", "bad url"),
            REASON_INTERNAL,
        ),
        (
            error::bad_request("invalid_request", "bad"),
            REASON_INVALID_REQUEST,
        ),
        (
            error::create_error(StatusCode::GATEWAY_TIMEOUT, "decode_worker_silent", "quiet"),
            REASON_DEADLINE,
        ),
        (
            error::internal_error("no_response_produced", "none"),
            REASON_INTERNAL,
        ),
        (placement::decision_failed("m"), REASON_INTERNAL),
        (
            error::service_unavailable("tokenizer_not_ready", "loading"),
            REASON_INTERNAL,
        ),
    ] {
        assert_eq!(
            error_reason_for_response(&response),
            reason,
            "{}",
            extract_error_code_from_response(&response)
        );
    }
    for (status, reason) in [
        (StatusCode::INTERNAL_SERVER_ERROR, REASON_ENGINE_INTERNAL),
        (StatusCode::BAD_GATEWAY, REASON_TRANSPORT_DISCONNECT),
        (StatusCode::SERVICE_UNAVAILABLE, REASON_ENGINE_UNAVAILABLE),
        (StatusCode::GATEWAY_TIMEOUT, REASON_DEADLINE),
    ] {
        let relayed = Response::builder()
            .status(status)
            .body(axum::body::Body::empty())
            .expect("a response");
        assert_eq!(error_reason_for_response(&relayed), reason, "{status}");
    }
}

#[test]
fn a_gateway_capacity_refusal_counts_as_unavailable() {
    use std::num::NonZeroU16;

    use crate::routers::{
        common::{overload, placement},
        error,
    };

    let refusals = [
        placement::no_available_workers("every worker is down"),
        overload::shed_pd_admission("decode-1", "m", 4, 2),
        error::service_unavailable(SELECTION_QUEUE_TIMEOUT_ERROR_CODE, "waited too long"),
        placement::preempted(Some(NonZeroU16::MIN)),
    ];
    for refusal in &refusals {
        let code = extract_error_code_from_response(refusal);
        assert_eq!(refusal.status(), StatusCode::SERVICE_UNAVAILABLE, "{code}");
        assert_eq!(error_type_for_response(refusal), "unavailable", "{code}");
        assert_eq!(
            error_type_for_status(refusal.status()),
            "server_error",
            "the client reads the status's type, as before"
        );
    }
    for (response, error_type) in [
        (
            error::service_unavailable("engine_unavailable", "the worker is overloaded"),
            "backend_error",
        ),
        (
            error::internal_error("engine_failed", "the worker failed"),
            "backend_error",
        ),
        (
            error::too_many_requests("engine_busy", "kv cache full"),
            "rate_limit_error",
        ),
        (error::model_not_found("m"), "no_workers"),
        (
            error::bad_request("invalid_request", "bad"),
            "validation_error",
        ),
    ] {
        assert_eq!(
            error_type_for_response(&response),
            error_type,
            "{}",
            extract_error_code_from_response(&response)
        );
    }
    for (response, error_type) in [
        (
            placement::no_plan_bound("m", "single-request"),
            "backend_error",
        ),
        (placement::decision_failed("m"), "backend_error"),
        (
            overload::refuse_wider_than_decode_window("m", 4, 5),
            "validation_error",
        ),
    ] {
        assert_eq!(
            error_type_for_response(&response),
            error_type,
            "{}",
            extract_error_code_from_response(&response)
        );
    }
}

#[test]
fn a_policy_preempted_response_counts_as_unavailable_and_overload_shed() {
    use std::num::NonZeroU16;

    use crate::routers::common::placement;

    for retry_after in [Some(NonZeroU16::MIN), None] {
        let response = placement::preempted(retry_after);
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(extract_error_code_from_response(&response), PREEMPTED_CODE);
        assert_eq!(
            error_type_for_response(&response),
            metrics_labels::ERROR_UNAVAILABLE
        );
        assert_eq!(
            error_reason_for_response(&response),
            metrics_labels::REASON_OVERLOAD_SHED
        );
        assert_eq!(error_type_for_status(response.status()), "server_error");
    }
}

#[tokio::test]
async fn responses_client_faults_classify_as_validation_error_while_preserving_infra_failures() {
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };

    use openai_protocol::responses::{ResponseTool, ResponsesRequest};
    use serde_json::json;
    use smg_data_connector::{
        MemoryConversationItemStorage, MemoryConversationStorage, MemoryResponseStorage,
        ResponseStorage,
    };
    use smg_mcp::{core::config::McpProxyConfig, McpConfig, McpOrchestrator};
    use tokio::net::TcpListener;

    use crate::routers::{
        common::openai_bridge::FormatRegistry,
        error,
        grpc::common::responses::{
            ensure_mcp_connection,
            history::{HistoryStores, CONVERSATION_NOT_FOUND_CODE, ITEM_NOT_FOUND_CODE},
            load_history, previous_response_chain,
            utils::PREVIOUS_RESPONSE_NOT_FOUND_CODE,
        },
    };

    let storage: Arc<dyn ResponseStorage> = Arc::new(MemoryResponseStorage::new());
    let missing_prev = previous_response_chain(&storage, "resp_missing", None)
        .await
        .expect_err("missing previous response returns 404");
    assert_eq!(missing_prev.status(), StatusCode::NOT_FOUND);
    assert_eq!(
        extract_error_code_from_response(&missing_prev),
        PREVIOUS_RESPONSE_NOT_FOUND_CODE
    );
    assert_eq!(
        error_type_for_response(&missing_prev),
        metrics_labels::ERROR_VALIDATION
    );
    assert_eq!(
        error_reason_for_response(&missing_prev),
        metrics_labels::REASON_INVALID_REQUEST
    );

    let conversations = MemoryConversationStorage::new();
    let conversation_items = MemoryConversationItemStorage::new();
    let stores = HistoryStores {
        responses: &storage,
        conversations: &conversations,
        conversation_items: &conversation_items,
    };
    let missing_conv_req: ResponsesRequest = serde_json::from_value(json!({
        "model": "m",
        "input": "hi",
        "conversation": "conv_missing"
    }))
    .expect("request naming missing conversation");
    let missing_item_req: ResponsesRequest = serde_json::from_value(json!({
        "model": "m",
        "input": [{"type": "item_reference", "id": "item_missing"}]
    }))
    .expect("request naming missing item_reference");
    for (req, expected_code) in [
        (&missing_conv_req, CONVERSATION_NOT_FOUND_CODE),
        (&missing_item_req, ITEM_NOT_FOUND_CODE),
    ] {
        let resp = load_history(stores, req, None)
            .await
            .expect_err("missing history resource returns 404");
        assert_eq!(resp.status(), StatusCode::NOT_FOUND, "{expected_code}");
        assert_eq!(extract_error_code_from_response(&resp), expected_code);
        assert_eq!(
            error_type_for_response(&resp),
            metrics_labels::ERROR_VALIDATION,
            "{expected_code}"
        );
        assert_eq!(
            error_reason_for_response(&resp),
            metrics_labels::REASON_INVALID_REQUEST,
            "{expected_code}"
        );
    }

    let config = McpConfig {
        servers: vec![],
        pool: Default::default(),
        proxy: None,
        warmup: Vec::new(),
        inventory: Default::default(),
        policy: Default::default(),
    };
    let orchestrator = Arc::new(
        McpOrchestrator::new(config)
            .await
            .expect("mcp orchestrator"),
    );
    let format_registry = FormatRegistry::new();

    let unknown_label: ResponseTool =
        serde_json::from_value(json!({"type": "mcp", "server_label": "typo"}))
            .expect("mcp tool without server_url");
    let unknown_resp =
        ensure_mcp_connection(&orchestrator, &format_registry, Some(&[unknown_label]))
            .await
            .expect_err("unknown mcp server_label returns 424");
    assert_eq!(unknown_resp.status(), StatusCode::FAILED_DEPENDENCY);
    assert_eq!(
        extract_error_code_from_response(&unknown_resp),
        "connect_mcp_server_failed"
    );
    assert_eq!(
        error_type_for_response(&unknown_resp),
        metrics_labels::ERROR_VALIDATION
    );
    assert_eq!(
        error_reason_for_response(&unknown_resp),
        metrics_labels::REASON_INVALID_REQUEST
    );

    for (label, url) in [
        ("ws", "wss://example.com/mcp"),
        ("sse", "https://example.com/sse"),
    ] {
        let bad_url: ResponseTool = serde_json::from_value(json!({
            "type": "mcp",
            "server_label": label,
            "server_url": url
        }))
        .expect("mcp tool with undialed server_url");
        let url_resp = ensure_mcp_connection(&orchestrator, &format_registry, Some(&[bad_url]))
            .await
            .expect_err("undialed server_url returns 424");
        assert_eq!(url_resp.status(), StatusCode::FAILED_DEPENDENCY, "{url}");
        assert_eq!(
            error_type_for_response(&url_resp),
            metrics_labels::ERROR_VALIDATION,
            "{url}"
        );
    }

    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind loopback listener");
    let port = listener.local_addr().expect("listener addr").port();
    let unreachable_tool: ResponseTool = serde_json::from_value(json!({
        "type": "mcp",
        "server_label": "remote",
        "server_url": format!("http://127.0.0.1:{port}/mcp")
    }))
    .expect("mcp tool with http server_url");
    let unreachable_tools = [unreachable_tool];
    let accept = async {
        while let Ok((stream, _)) = listener.accept().await {
            drop(stream);
        }
        std::future::pending().await
    };
    let dep_resp = tokio::select! {
        res = ensure_mcp_connection(&orchestrator, &format_registry, Some(&unreachable_tools)) => res,
        res = accept => res,
    }
    .expect_err("failed dynamic server_url connection returns 424");
    assert_eq!(dep_resp.status(), StatusCode::FAILED_DEPENDENCY);
    assert_eq!(
        extract_error_code_from_response(&dep_resp),
        "connect_mcp_server_failed"
    );
    assert_eq!(
        error_type_for_response(&dep_resp),
        metrics_labels::ERROR_INTERNAL
    );

    let proxy_listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind loopback proxy listener");
    let proxy_port = proxy_listener
        .local_addr()
        .expect("proxy listener addr")
        .port();
    let proxy_url = format!("http://127.0.0.1:{proxy_port}");
    let proxy_orchestrator = Arc::new(
        McpOrchestrator::new(McpConfig {
            servers: vec![],
            pool: Default::default(),
            proxy: Some(McpProxyConfig {
                http: Some(proxy_url.clone()),
                https: Some(proxy_url),
                no_proxy: None,
                username: None,
                password: None,
            }),
            warmup: Vec::new(),
            inventory: Default::default(),
            policy: Default::default(),
        })
        .await
        .expect("proxy mcp orchestrator"),
    );
    let dials = AtomicUsize::new(0);
    for url in [
        "https://example.com:65536/sse",
        "https://my server/mcp",
        "https://",
    ] {
        dials.store(0, Ordering::SeqCst);
        let tool: ResponseTool = serde_json::from_value(json!({
            "type": "mcp",
            "server_label": "malformed",
            "server_url": url
        }))
        .expect("mcp tool with malformed server_url");
        let tools = [tool];
        let accept = async {
            while let Ok((stream, _)) = proxy_listener.accept().await {
                dials.fetch_add(1, Ordering::SeqCst);
                drop(stream);
            }
            std::future::pending().await
        };
        let resp = tokio::select! {
            res = ensure_mcp_connection(&proxy_orchestrator, &format_registry, Some(&tools)) => res,
            res = accept => res,
        }
        .expect_err("malformed server_url returns 424");
        assert_eq!(resp.status(), StatusCode::FAILED_DEPENDENCY, "{url}");
        assert_eq!(
            error_type_for_response(&resp),
            metrics_labels::ERROR_VALIDATION,
            "{url}"
        );
        assert_eq!(
            error_reason_for_response(&resp),
            metrics_labels::REASON_INVALID_REQUEST,
            "{url}"
        );
        assert_eq!(
            dials.load(Ordering::SeqCst),
            0,
            "malformed URL must not open a network connection ({url})"
        );
    }
    for url in [
        "https://sse.example.com/mcp",
        "https://example.com/mcp?redirect=/sse",
    ] {
        dials.store(0, Ordering::SeqCst);
        let tool: ResponseTool = serde_json::from_value(json!({
            "type": "mcp",
            "server_label": "remote",
            "server_url": url
        }))
        .expect("mcp tool with streamable server_url");
        let tools = [tool];
        let accept = async {
            while let Ok((stream, _)) = proxy_listener.accept().await {
                dials.fetch_add(1, Ordering::SeqCst);
                drop(stream);
            }
            std::future::pending().await
        };
        let resp = tokio::select! {
            res = ensure_mcp_connection(&proxy_orchestrator, &format_registry, Some(&tools)) => res,
            res = accept => res,
        }
        .expect_err("failed streamable server_url connection returns 424");
        assert_eq!(resp.status(), StatusCode::FAILED_DEPENDENCY, "{url}");
        assert_eq!(
            error_type_for_response(&resp),
            metrics_labels::ERROR_INTERNAL,
            "{url}"
        );
        assert!(
            dials.load(Ordering::SeqCst) > 0,
            "streamable HTTP URL must be dialed ({url})"
        );
    }

    let optional_listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind optional mcp listener");
    let optional_port = optional_listener
        .local_addr()
        .expect("optional listener addr")
        .port();
    let optional_cfg = McpConfig {
        servers: vec![smg_mcp::McpServerConfig {
            name: "optional-down".to_string(),
            transport: smg_mcp::McpTransport::Streamable {
                url: format!("http://127.0.0.1:{optional_port}/mcp"),
                token: None,
                headers: Default::default(),
            },
            proxy: None,
            required: false,
            tools: None,
            builtin_type: None,
            builtin_tool_name: None,
            internal: false,
        }],
        pool: Default::default(),
        proxy: None,
        warmup: Vec::new(),
        inventory: Default::default(),
        policy: Default::default(),
    };
    let optional_accept = async {
        while let Ok((stream, _)) = optional_listener.accept().await {
            drop(stream);
        }
        std::future::pending().await
    };
    let optional_orchestrator = Arc::new(
        tokio::select! {
            res = McpOrchestrator::new(optional_cfg) => res,
            res = optional_accept => res,
        }
        .expect("orchestrator with failed optional server"),
    );
    optional_orchestrator.note_configured_static_servers(["retrying-static".to_string()]);
    for label in ["optional-down", "retrying-static"] {
        let configured_label: ResponseTool =
            serde_json::from_value(json!({"type": "mcp", "server_label": label}))
                .expect("mcp tool naming configured unconnected server");
        let configured_resp = ensure_mcp_connection(
            &optional_orchestrator,
            &format_registry,
            Some(&[configured_label]),
        )
        .await
        .expect_err("unconnected configured server returns 424");
        assert_eq!(
            configured_resp.status(),
            StatusCode::FAILED_DEPENDENCY,
            "{label}"
        );
        assert_eq!(
            extract_error_code_from_response(&configured_resp),
            "connect_mcp_server_failed"
        );
        assert_eq!(
            error_type_for_response(&configured_resp),
            metrics_labels::ERROR_INTERNAL,
            "{label}"
        );
    }

    let model_miss = error::model_not_found("missing-model");
    assert_eq!(model_miss.status(), StatusCode::NOT_FOUND);
    assert_eq!(
        error_type_for_response(&model_miss),
        metrics_labels::ERROR_NO_WORKERS
    );
    assert_eq!(
        error_reason_for_response(&model_miss),
        metrics_labels::REASON_MODEL_NOT_FOUND
    );

    let backend_500 = error::internal_error("backend_failure", "boom");
    assert_eq!(backend_500.status(), StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(
        error_type_for_response(&backend_500),
        metrics_labels::ERROR_BACKEND
    );
    assert_eq!(
        error_reason_for_response(&backend_500),
        metrics_labels::REASON_INTERNAL
    );
}
