use std::sync::Arc;

use super::*;
use crate::{
    test_support::{labels_of, RefusedAddress, ScriptedAnswers, ScriptedConnector},
    workflow::{
        host::testing::{serve_json_routes, serve_router, worker_client},
        runtimes::HTTP_RUNTIMES,
    },
};

const ROW_PATH: &str = "/version";

async fn info_routes_labels(
    client: &Client,
    url: &str,
    api_key: Option<&str>,
) -> HashMap<String, String> {
    read_info_routes(client, url, api_key, false)
        .await
        .unwrap_or_default()
}

async fn model_list_labels(
    client: &Client,
    url: &str,
    api_key: Option<&str>,
) -> HashMap<String, String> {
    read_model_list_and_path(client, url, api_key, false, ROW_PATH)
        .await
        .unwrap_or_default()
}

#[test]
fn normalize_grpc_keys_canonicalises_every_parallelism_spelling() {
    let mut labels = labels_of(&[
        ("attn_tp_size", "2"),
        ("pipeline_parallel_size", "1"),
        ("data_parallel_size", "4"),
        ("context_parallel_size", "1"),
        ("block_size", "16"),
        ("uptime_seconds", "12.5"),
    ]);
    normalize_grpc_keys(&mut labels);
    assert_eq!(labels.get("tp_size").map(String::as_str), Some("2"));
    assert_eq!(labels.get("pp_size").map(String::as_str), Some("1"));
    assert_eq!(labels.get("dp_size").map(String::as_str), Some("4"));
    assert_eq!(labels.get("cp_size").map(String::as_str), Some("1"));
    assert!(!labels.contains_key("attn_tp_size"));
    assert_eq!(labels.get("page_size").map(String::as_str), Some("16"));
    assert!(!labels.contains_key("block_size"));
    assert!(!labels.contains_key("uptime_seconds"));

    let mut attn = labels_of(&[("tp_size", "8"), ("attn_tp_size", "2")]);
    normalize_grpc_keys(&mut attn);
    assert_eq!(attn.get("tp_size").map(String::as_str), Some("8"));
    assert!(!attn.contains_key("attn_tp_size"));

    let mut both = labels_of(&[("tp_size", "8"), ("tensor_parallel_size", "2")]);
    normalize_grpc_keys(&mut both);
    assert_eq!(both.get("tp_size").map(String::as_str), Some("8"));
}

fn label<'a>(labels: &'a HashMap<String, String>, key: &str) -> Option<&'a str> {
    labels.get(key).map(String::as_str)
}

#[tokio::test]
async fn registration_and_refresh_keep_the_query_on_info_routes_and_fallbacks() {
    use http::{StatusCode, Uri};

    let answer = |uri: Uri| async move {
        if uri.query() != Some("token=v") {
            return Err(StatusCode::UNAUTHORIZED);
        }
        match uri.path() {
            "/prefix/server_info" => Ok(r#"{"dp_size":2}"#),
            "/prefix/get_model_info" => Ok(r#"{"tokenizer_path":"org/tokenizer"}"#),
            "/prefix/v1/models" => Ok(r#"{"data":[{"id":"served"}]}"#),
            _ => Err(StatusCode::NOT_FOUND),
        }
    };
    let base = serve_router(axum::Router::new().fallback(answer)).await;
    let url = format!("{base}/prefix?token=v");
    let client = worker_client();
    for strict in [false, true] {
        let labels = read_info_routes(&client, &url, None, strict)
            .await
            .expect("the engine serves all three routes");
        assert_eq!(label(&labels, "dp_size"), Some("2"));
        assert_eq!(label(&labels, "tokenizer_path"), Some("org/tokenizer"));
        assert_eq!(label(&labels, "served_model_name"), Some("served"));
    }
}

#[tokio::test]
async fn the_info_routes_read_combines_the_three_endpoints_with_the_engines_own_labels_first() {
    use http::StatusCode;

    let base = serve_json_routes(vec![
        (
            "/server_info",
            StatusCode::OK,
            serde_json::json!({
                "model_path": "org/model-a", "tp_size": 4, "dp_size": 1,
                "max_running_requests": 256, "version": "0.5.0",
            }),
        ),
        (
            "/model_info",
            StatusCode::OK,
            serde_json::json!({
                "model_path": "org/model-a", "tokenizer_path": "org/model-a-tokenizer",
                "is_generation": true,
            }),
        ),
        (
            "/v1/models",
            StatusCode::OK,
            serde_json::json!({"data": [
                {"id": "served-a", "root": "org/model-a-root", "max_model_len": 32768}
            ]}),
        ),
    ])
    .await;

    let labels = info_routes_labels(&worker_client(), &base, None).await;
    assert_eq!(
        label(&labels, "model_path"),
        Some("org/model-a"),
        "the engine's own model path, not the model list's root: {labels:?}"
    );
    assert_eq!(
        label(&labels, "tokenizer_path"),
        Some("org/model-a-tokenizer")
    );
    assert_eq!(label(&labels, "tp_size"), Some("4"));
    assert_eq!(label(&labels, "max_running_requests"), Some("256"));
    assert_eq!(label(&labels, "version"), Some("0.5.0"));
    assert_eq!(label(&labels, "is_generation"), Some("true"));
    assert_eq!(
        label(&labels, "served_model_name"),
        Some("served-a"),
        "the model list fills in the served name the engine's info left out"
    );
    assert_eq!(label(&labels, "max_model_len"), Some("32768"));
}

#[tokio::test]
async fn the_info_routes_read_takes_the_older_spelling_and_tolerates_an_endpoint_not_offered() {
    use http::StatusCode;

    let base = serve_json_routes(vec![
        (
            "/get_server_info",
            StatusCode::OK,
            serde_json::json!({"model_path": "org/model-b", "tp_size": 2}),
        ),
        (
            "/v1/models",
            StatusCode::OK,
            serde_json::json!({"data": [{"id": "served-b"}]}),
        ),
    ])
    .await;
    let client = worker_client();

    let tolerant = info_routes_labels(&client, &base, None).await;
    assert_eq!(label(&tolerant, "model_path"), Some("org/model-b"));
    assert_eq!(label(&tolerant, "tp_size"), Some("2"));
    assert_eq!(label(&tolerant, "served_model_name"), Some("served-b"));
    assert_eq!(
        label(&tolerant, "tokenizer_path"),
        None,
        "an endpoint not offered leaves no label: {tolerant:?}"
    );

    let strict = read_info_routes(&client, &base, None, true)
        .await
        .expect("an endpoint the engine does not offer fails no read");
    assert_eq!(strict, tolerant);
}

#[tokio::test]
async fn an_endpoint_that_fails_leaves_a_gap_for_registration_and_fails_a_strict_read_by_name() {
    use http::StatusCode;

    let base = serve_json_routes(vec![
        (
            "/server_info",
            StatusCode::OK,
            serde_json::json!({"model_path": "org/model-c"}),
        ),
        (
            "/model_info",
            StatusCode::INTERNAL_SERVER_ERROR,
            serde_json::json!({"error": "down"}),
        ),
        (
            "/v1/models",
            StatusCode::OK,
            serde_json::json!({"data": []}),
        ),
    ])
    .await;
    let client = worker_client();

    let tolerant = info_routes_labels(&client, &base, None).await;
    assert_eq!(label(&tolerant, "model_path"), Some("org/model-c"));
    assert_eq!(label(&tolerant, "tokenizer_path"), None, "{tolerant:?}");

    let error = read_info_routes(&client, &base, None, true)
        .await
        .expect_err("a strict read fails on a failing endpoint");
    assert!(
        error.starts_with("model_info: status 500"),
        "the error names the endpoint and its answer: {error}"
    );
}

#[tokio::test]
async fn the_model_list_read_takes_the_model_list_and_the_rows_path() {
    use http::StatusCode;

    let models = serde_json::json!({"data": [
        {"id": "served-d", "root": "org/model-d", "max_model_len": 8192}
    ]});
    let client = worker_client();

    let base = serve_json_routes(vec![
        ("/v1/models", StatusCode::OK, models.clone()),
        (
            "/version",
            StatusCode::OK,
            serde_json::json!({"version": "0.31.0"}),
        ),
    ])
    .await;
    let labels = model_list_labels(&client, &base, None).await;
    assert_eq!(label(&labels, "model_path"), Some("org/model-d"));
    assert_eq!(label(&labels, "served_model_name"), Some("served-d"));
    assert_eq!(label(&labels, "max_model_len"), Some("8192"));
    assert_eq!(label(&labels, "version"), Some("0.31.0"));

    let without_version = serve_json_routes(vec![("/v1/models", StatusCode::OK, models)]).await;
    let labels = read_model_list_and_path(&client, &without_version, None, true, ROW_PATH)
        .await
        .expect("a version endpoint the engine does not offer fails no read");
    assert_eq!(label(&labels, "model_path"), Some("org/model-d"));
    assert_eq!(label(&labels, "version"), None, "{labels:?}");
}

#[tokio::test]
async fn an_engine_that_refuses_the_connection_leaves_registration_empty_and_fails_a_strict_read() {
    let refused = RefusedAddress::reserve();
    let base = refused.http_url();
    let client = worker_client();

    assert!(model_list_labels(&client, &base, None).await.is_empty());
    assert!(info_routes_labels(&client, &base, None).await.is_empty());

    let error = read_model_list_and_path(&client, &base, None, true, ROW_PATH)
        .await
        .expect_err("a strict read fails on an engine it cannot reach");
    assert!(error.starts_with("/v1/models: "), "{error}");
    let error = read_info_routes(&client, &base, None, true)
        .await
        .expect_err("a strict read fails on an engine it cannot reach");
    assert!(error.starts_with("server_info: "), "{error}");
}

#[test]
fn the_server_info_surfaces_max_running_requests_as_a_label() {
    for (dp_size, attn_dp_size) in [(4, None), (1, Some(4))] {
        let body = serde_json::json!({
            "model_path": "Qwen/Qwen3-8B",
            "tp_size": 4,
            "dp_size": dp_size,
            "attn_dp_size": attn_dp_size,
            "max_running_requests": 256,
            "context_length": 32768,
        });
        let info: ServerInfo = serde_json::from_value(body).expect("deserialize ServerInfo");
        assert_eq!(info.max_running_requests, Some(256));
        assert_eq!(info.attn_dp_size, attn_dp_size);

        let labels = flat_labels(&info);
        assert_eq!(
            labels.get("max_running_requests").map(String::as_str),
            Some("256")
        );
    }
}

#[test]
fn the_server_info_surfaces_the_attention_dp_split() {
    let body = serde_json::json!({
        "model_path": "Qwen/Qwen3-8B",
        "tp_size": 16,
        "dp_size": 8,
        "enable_dp_attention": true,
        "attn_dp_size": 8,
        "max_running_requests": 16384,
    });
    let info: ServerInfo = serde_json::from_value(body).expect("deserialize ServerInfo");
    let labels = flat_labels(&info);
    assert_eq!(
        labels.get("enable_dp_attention").map(String::as_str),
        Some("true")
    );
    assert_eq!(labels.get("attn_dp_size").map(String::as_str), Some("8"));

    let plain: ServerInfo = serde_json::from_value(serde_json::json!({
        "model_path": "Qwen/Qwen3-8B",
        "tp_size": 1,
        "dp_size": 1,
        "max_running_requests": 256,
    }))
    .expect("deserialize ServerInfo");
    let labels = flat_labels(&plain);
    assert!(
        !labels.contains_key("enable_dp_attention") && !labels.contains_key("attn_dp_size"),
        "{labels:?}"
    );
}

#[test]
fn the_server_infos_max_running_requests_is_optional() {
    let body = serde_json::json!({
        "model_path": "Qwen/Qwen3-8B",
        "tp_size": 1,
    });
    let info: ServerInfo = serde_json::from_value(body).expect("deserialize ServerInfo");
    assert_eq!(info.max_running_requests, None);

    let labels = flat_labels(&info);
    assert!(!labels.contains_key("max_running_requests"));
}

#[test]
fn the_server_info_surfaces_pd_pairing_metadata() {
    let body = serde_json::json!({
        "model_path": "org/model",
        "disaggregation_mode": "prefill",
        "disaggregation_transfer_backend": "mooncake",
        "disaggregation_bootstrap_port": 8999,
        "kv_cache_dtype": "fp8_e4m3",
        "page_size": 256,
        "attention_backend": null,
        "dsv4_attn_backend": "flashmla_mega",
        "dtype": "bfloat16",
        "pairing_protocol": "v2",
    });
    let info: ServerInfo = serde_json::from_value(body).expect("deserialize ServerInfo");
    let labels = flat_labels(&info);
    assert_eq!(
        labels
            .get("disaggregation_transfer_backend")
            .map(String::as_str),
        Some("mooncake")
    );
    assert_eq!(
        labels
            .get("disaggregation_bootstrap_port")
            .map(String::as_str),
        Some("8999")
    );
    assert_eq!(
        labels.get("kv_cache_dtype").map(String::as_str),
        Some("fp8_e4m3")
    );
    assert_eq!(labels.get("page_size").map(String::as_str), Some("256"));
    assert!(!labels.contains_key("attention_backend"));
    assert_eq!(
        labels.get("dsv4_attn_backend").map(String::as_str),
        Some("flashmla_mega")
    );
    assert_eq!(labels.get("dtype").map(String::as_str), Some("bfloat16"));
    assert_eq!(
        labels.get("pairing_protocol").map(String::as_str),
        Some("v2")
    );
}

#[tokio::test]
async fn the_info_routes_read_uses_the_model_lists_identity() {
    use http::StatusCode;
    use serde_json::json;

    let base = serve_json_routes(vec![(
        "/v1/models",
        StatusCode::OK,
        json!({
            "data": [{
                "id": "test-model",
                "max_model_len": 4096,
                "object": "model",
                "owned_by": "nvidia",
                "root": "test-root"
            }],
            "object": "list"
        }),
    )])
    .await;

    let labels = info_routes_labels(&worker_client(), &base, None).await;

    assert_eq!(
        labels.get("served_model_name").map(String::as_str),
        Some("test-model")
    );
    assert_eq!(
        labels.get("model_path").map(String::as_str),
        Some("test-root")
    );
    assert_eq!(
        labels.get("max_model_len").map(String::as_str),
        Some("4096")
    );
}

#[tokio::test]
#[tracing_test::traced_test]
async fn a_tolerant_read_says_a_server_info_that_failed_to_read() {
    let said = "the labels are read without it";
    let not_offered = serve_json_routes(vec![(
        "/model_info",
        http::StatusCode::OK,
        serde_json::json!({"model_path": "org/model-a"}),
    )])
    .await;
    let labels = info_routes_labels(&worker_client(), &not_offered, None).await;
    assert_eq!(
        labels.get("model_path").map(String::as_str),
        Some("org/model-a")
    );
    assert!(!logs_contain(said));

    let failing = serve_json_routes(vec![
        (
            "/server_info",
            http::StatusCode::INTERNAL_SERVER_ERROR,
            serde_json::json!({"dp_size": 4}),
        ),
        (
            "/model_info",
            http::StatusCode::OK,
            serde_json::json!({"model_path": "org/model-a"}),
        ),
    ])
    .await;
    let labels = info_routes_labels(&worker_client(), &failing, None).await;
    assert_eq!(labels.get("dp_size"), None);
    assert_eq!(
        labels.get("model_path").map(String::as_str),
        Some("org/model-a")
    );
    assert!(logs_contain("server_info: status 500"));
    assert!(logs_contain(said));
}

#[tokio::test]
async fn a_status_error_names_the_address_masked() {
    use axum::{http::StatusCode, Router};
    use tokio::net::TcpListener;

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    #[expect(
        clippy::disallowed_methods,
        reason = "test-only server answering 401; handle is aborted at test end"
    )]
    let server = tokio::spawn(async move {
        axum::serve(
            listener,
            Router::new().fallback(|| async { (StatusCode::UNAUTHORIZED, "no") }),
        )
        .await
        .unwrap();
    });

    let err = read_info_routes(
        &worker_client(),
        &format!("http://user:secret@127.0.0.1:{port}"),
        None,
        true,
    )
    .await
    .expect_err("401 is a failure");
    server.abort();

    assert!(!err.contains("secret"), "{err}");
    assert!(!err.contains("user:"), "{err}");
    assert!(
        err.contains(&format!(
            "401 Unauthorized from http://***@127.0.0.1:{port}/server_info"
        )),
        "{err}"
    );
}

#[tokio::test]
async fn a_refused_connection_goes_without_the_clients_url() {
    let refused = RefusedAddress::reserve();
    let url = format!("{}?token=s3cret", refused.http_url());

    let err = read_info_routes(&worker_client(), &url, None, true)
        .await
        .expect_err("nothing listens at the address");

    assert!(!err.contains("s3cret"), "{err}");
}

#[tokio::test]
async fn an_unparsed_answer_goes_without_the_clients_url() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    #[expect(
        clippy::disallowed_methods,
        reason = "test-only server answering no JSON; handle is aborted at test end"
    )]
    let server = tokio::spawn(async move {
        axum::serve(
            listener,
            axum::Router::new().fallback(|| async { "not json" }),
        )
        .await
        .unwrap();
    });

    let err = read_info_routes(
        &worker_client(),
        &format!("http://127.0.0.1:{port}?token=s3cret"),
        None,
        true,
    )
    .await
    .expect_err("a body that is no JSON is a failure");
    server.abort();

    assert!(err.contains("Failed to parse"), "{err}");
    assert!(!err.contains("s3cret"), "{err}");
}

#[tokio::test]
async fn the_row_of_the_runtime_says_how_its_metadata_is_read() {
    use http::StatusCode;

    let base = serve_json_routes(vec![
        (
            "/server_info",
            StatusCode::OK,
            serde_json::json!({"model_path": "org/by-the-info-routes"}),
        ),
        (
            "/v1/models",
            StatusCode::OK,
            serde_json::json!({"data": [{"id": "served-a", "root": "org/by-the-model-list"}]}),
        ),
        (
            ROW_PATH,
            StatusCode::OK,
            serde_json::json!({"version": "9.9"}),
        ),
    ])
    .await;
    let client = worker_client();
    let connector = ScriptedConnector::default();
    let rows = [
        (HTTP_RUNTIMES[0].runtime.as_str(), "org/by-the-model-list"),
        (HTTP_RUNTIMES[1].runtime.as_str(), "org/by-the-info-routes"),
        ("a-runtime-with-no-row", "org/by-the-info-routes"),
    ];
    for (runtime, model_path) in rows {
        let (labels, detected) = discover_engine_labels(
            &client,
            &connector,
            &base,
            ConnectionMode::Http,
            runtime,
            None,
            true,
        )
        .await
        .unwrap();
        assert_eq!(label(&labels, "model_path"), Some(model_path), "{runtime}");
        assert_eq!(detected, None, "an HTTP read confirms no runtime");
    }
    assert_eq!(connector.connects(), 0);
}

fn describing(
    model: Result<&[(&str, &str)], tonic::Code>,
    server: Result<&[(&str, &str)], tonic::Code>,
) -> ScriptedConnector {
    ScriptedConnector::default().with_engine(
        GRPC_RUNTIME,
        Arc::new(ScriptedAnswers::describing(model, server)),
    )
}

const GRPC_RUNTIME: RuntimeType = HTTP_RUNTIMES[0].runtime;
const GRPC_URL: &str = "grpc://worker-a:9000";

#[tokio::test]
async fn a_keyed_grpc_label_refresh_requires_a_grpc_url_before_dialing() {
    let connector = describing(Ok(&[("model_path", "org/model-a")]), Ok(&[]));
    let client = worker_client();
    let port = RefusedAddress::reserve();
    let grpc = format!("grpc://{}", port.addr());
    let grpcs = format!("GRPCS://{}", port.addr());
    for (url, mode, reason) in [
        (
            "http://worker-a:9000",
            ConnectionMode::Grpc,
            "explicit grpc:// URL",
        ),
        (
            "worker-a:9000",
            ConnectionMode::Grpc,
            "explicit grpc:// URL",
        ),
        (grpc.as_str(), ConnectionMode::Http, "requires gRPC"),
        (grpcs.as_str(), ConnectionMode::Http, "authenticated TLS"),
        (
            "https://worker-a:9000",
            ConnectionMode::Grpc,
            "authenticated TLS",
        ),
    ] {
        let error = discover_engine_labels(
            &client,
            &connector,
            url,
            mode,
            GRPC_RUNTIME.as_str(),
            Some("worker-secret"),
            true,
        )
        .await
        .expect_err("the requested transport is refused");
        assert!(error.contains(reason), "{url} {mode}: {error}");
        assert!(!error.contains("worker-secret"));
        assert_eq!(connector.connects(), 0);
    }
}

#[tokio::test]
async fn the_grpc_read_joins_the_model_and_the_server_labels_under_canonical_keys() {
    let connector = describing(
        Ok(&[("model_path", "org/model-a"), ("tensor_parallel_size", "4")]),
        Ok(&[("version", "1.2"), ("active_requests", "3")]),
    );

    let (labels, runtime) = fetch_grpc_metadata(&connector, GRPC_URL, GRPC_RUNTIME.as_str(), true)
        .await
        .unwrap();

    assert_eq!(runtime, GRPC_RUNTIME.as_str());
    assert_eq!(label(&labels, "model_path"), Some("org/model-a"));
    assert_eq!(label(&labels, "tp_size"), Some("4"));
    assert_eq!(label(&labels, "tensor_parallel_size"), None);
    assert_eq!(label(&labels, "version"), Some("1.2"));
    assert_eq!(label(&labels, "active_requests"), None);
}

#[tokio::test]
async fn an_engine_without_server_labels_keeps_its_model_labels_on_both_reads() {
    let connector = describing(
        Ok(&[("model_path", "org/model-a")]),
        Err(tonic::Code::Unimplemented),
    );

    for strict in [false, true] {
        let (labels, _) = fetch_grpc_metadata(&connector, GRPC_URL, GRPC_RUNTIME.as_str(), strict)
            .await
            .unwrap();
        assert_eq!(
            label(&labels, "model_path"),
            Some("org/model-a"),
            "{strict}"
        );
    }
}

#[tokio::test]
async fn a_failing_read_is_a_gap_or_a_failure_by_name() {
    let connector = describing(
        Ok(&[("model_path", "org/model-a")]),
        Err(tonic::Code::Unavailable),
    );
    let (labels, _) = fetch_grpc_metadata(&connector, GRPC_URL, GRPC_RUNTIME.as_str(), false)
        .await
        .unwrap();
    assert_eq!(label(&labels, "model_path"), Some("org/model-a"));
    let error = fetch_grpc_metadata(&connector, GRPC_URL, GRPC_RUNTIME.as_str(), true)
        .await
        .unwrap_err();
    assert!(
        error.starts_with("Failed to fetch gRPC server info: "),
        "{error}"
    );

    let connector = describing(Err(tonic::Code::Unavailable), Ok(&[("version", "1.2")]));
    for strict in [false, true] {
        let error = fetch_grpc_metadata(&connector, GRPC_URL, GRPC_RUNTIME.as_str(), strict)
            .await
            .unwrap_err();
        assert!(
            error.starts_with("Failed to fetch gRPC model info: "),
            "{strict}: {error}"
        );
    }
}

#[tokio::test]
async fn a_text_that_names_no_runtime_is_refused_before_a_connect() {
    let connector = ScriptedConnector::default();

    let error = fetch_grpc_metadata(&connector, GRPC_URL, "no-such-runtime", false)
        .await
        .unwrap_err();

    assert_eq!(
        error,
        "Failed to connect to gRPC: Unknown runtime type: no-such-runtime"
    );
    assert_eq!(connector.connects(), 0);
}

#[tokio::test]
async fn keyed_grpcs_label_refresh_honors_connector_tls_for_grpc_mode_only() {
    use crate::identity::metadata::{KEYED_GRPC_NEEDS_EXPLICIT_TLS_URL, KEYED_GRPC_NEEDS_TLS};

    let client = worker_client();
    let tls = describing(Ok(&[("model_path", "org/model-a")]), Ok(&[])).with_tls();
    let (labels, detected) = discover_engine_labels(
        &client,
        &tls,
        "grpcs://worker-a:9000",
        ConnectionMode::Grpc,
        GRPC_RUNTIME.as_str(),
        Some("worker-secret"),
        true,
    )
    .await
    .expect("TLS-capable connector accepts keyed grpcs:// in gRPC mode");
    assert_eq!(label(&labels, "model_path"), Some("org/model-a"));
    assert_eq!(detected.as_deref(), Some(GRPC_RUNTIME.as_str()));
    assert_eq!(
        tls.dials(),
        [(
            "grpcs://worker-a:9000".to_owned(),
            Some("worker-secret".to_owned())
        )]
    );

    let plain = describing(Ok(&[("model_path", "org/model-a")]), Ok(&[]));
    let plain_err = discover_engine_labels(
        &client,
        &plain,
        "grpcs://worker-a:9000",
        ConnectionMode::Grpc,
        GRPC_RUNTIME.as_str(),
        Some("worker-secret"),
        true,
    )
    .await
    .expect_err("plaintext connector refuses keyed grpcs://");
    assert_eq!(plain_err, KEYED_GRPC_NEEDS_TLS);
    assert_eq!(plain.connects(), 0);

    let tls_refused = describing(Ok(&[("model_path", "org/model-a")]), Ok(&[])).with_tls();
    for (url, mode, reason) in [
        (
            "grpcs://worker-a:9000",
            ConnectionMode::Http,
            "requires gRPC",
        ),
        (
            "grpcs://worker-a:9000",
            ConnectionMode::Zmq,
            "requires gRPC",
        ),
        (
            "GRPCS://worker-a:9000",
            ConnectionMode::Grpc,
            KEYED_GRPC_NEEDS_EXPLICIT_TLS_URL,
        ),
        (
            "https://worker-a:9000",
            ConnectionMode::Grpc,
            KEYED_GRPC_NEEDS_EXPLICIT_TLS_URL,
        ),
    ] {
        let err = discover_engine_labels(
            &client,
            &tls_refused,
            url,
            mode,
            GRPC_RUNTIME.as_str(),
            Some("worker-secret"),
            true,
        )
        .await
        .expect_err("refused");
        assert!(err.contains(reason), "{url} {mode}: {err}");
    }
    assert_eq!(tls_refused.connects(), 0);
}

#[tokio::test]
async fn fetch_grpc_metadata_records_realtime_capabilities_and_handles_absence_or_error() {
    use async_trait::async_trait;

    use crate::{
        connection::engine::{
            AdminAnswer, EngineConnection, HealthAnswer, LoadRecordStream, ZmqLink,
        },
        realtime::{
            NativeRealtimeCapabilities, RealtimeAudioEncoding, RealtimeAudioFormat,
            RealtimeOperation, RealtimeSessionLimits, RealtimeTurnDetection,
            REALTIME_NATIVE_CAPABILITIES_LABEL, REALTIME_PROTOCOL_VERSION,
        },
        worker::{ProfileOptions, WorkerLoadResponse},
    };

    struct RealtimeConn {
        inner: ScriptedAnswers,
        realtime: Result<Option<NativeRealtimeCapabilities>, tonic::Code>,
        stall: bool,
    }

    #[async_trait]
    impl EngineConnection for RealtimeConn {
        fn carries_admin_calls(&self) -> bool {
            false
        }
        fn is_alive(&self) -> bool {
            true
        }
        async fn health_answer(&self) -> Result<HealthAnswer, tonic::Status> {
            self.inner.health_answer().await
        }
        async fn get_loads(&self) -> Result<WorkerLoadResponse, tonic::Status> {
            self.inner.get_loads().await
        }
        async fn flush_cache(&self, t: f32) -> Result<AdminAnswer, tonic::Status> {
            self.inner.flush_cache(t).await
        }
        async fn start_profile(&self, o: &ProfileOptions) -> Result<AdminAnswer, tonic::Status> {
            self.inner.start_profile(o).await
        }
        async fn stop_profile(&self) -> Result<AdminAnswer, tonic::Status> {
            self.inner.stop_profile().await
        }
        async fn model_labels(&self) -> Result<HashMap<String, String>, tonic::Status> {
            self.inner.model_labels().await
        }
        async fn server_labels(&self) -> Result<HashMap<String, String>, tonic::Status> {
            self.inner.server_labels().await
        }
        async fn realtime_capabilities(
            &self,
        ) -> Result<Option<NativeRealtimeCapabilities>, tonic::Status> {
            if self.stall {
                std::future::pending::<()>().await;
            }
            self.realtime
                .clone()
                .map_err(|code| tonic::Status::new(code, "scripted"))
        }
        async fn subscribe_kv_events(
            &self,
            s: u64,
        ) -> Result<tonic::Streaming<crate::common_proto::KvEventBatch>, tonic::Status> {
            self.inner.subscribe_kv_events(s).await
        }
        async fn subscribe_load_records(&self) -> Result<LoadRecordStream, tonic::Status> {
            self.inner.subscribe_load_records().await
        }
    }

    let pcm16k = RealtimeAudioFormat {
        encoding: RealtimeAudioEncoding::PcmS16le,
        sample_rate_hz: 16_000,
        channels: 1,
    };
    let caps = NativeRealtimeCapabilities {
        protocol_version: REALTIME_PROTOCOL_VERSION,
        min_protocol_version: 1,
        max_protocol_version: 1,
        engine: "vllm".to_string(),
        model_id: "Qwen/Qwen3-ASR-1.7B".to_string(),
        model_revision: "rev1".to_string(),
        operations: vec![RealtimeOperation::Transcription],
        supported_input_formats: vec![pcm16k],
        native_input_format: pcm16k,
        supported_turn_detection: vec![RealtimeTurnDetection::Manual],
        max_sessions: 4,
        data_parallel_size: 1,
        available_dp_ranks: vec![0],
        limits: RealtimeSessionLimits::default(),
        emits_provisional_partials: false,
        supports_language_hint: false,
        supports_prompt_hint: false,
        emits_pre_commit_partials: true,
        segment_duration_ms: Some(5_000),
    };
    struct SingleConn(Arc<dyn EngineConnection>);

    impl std::fmt::Debug for SingleConn {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("SingleConn")
        }
    }

    #[async_trait]
    impl EngineConnector for SingleConn {
        async fn connect_grpc(
            &self,
            _base_url: &str,
            _runtime: RuntimeType,
        ) -> Result<Arc<dyn EngineConnection>, crate::worker::EngineConnectError> {
            Ok(Arc::clone(&self.0))
        }
        async fn connect_zmq(&self, _link: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
            Err("unused".to_string())
        }
        async fn dial_grpc(&self, _base_url: &str, _timeout: Duration) -> Result<(), String> {
            Ok(())
        }
    }

    let make = |rt, stall| {
        SingleConn(Arc::new(RealtimeConn {
            inner: ScriptedAnswers::describing(
                Ok(&[("model_path", "org/asr")]),
                Ok(&[("version", "0.35.0")]),
            ),
            realtime: rt,
            stall,
        }))
    };

    let (labels, _) = fetch_grpc_metadata(
        &make(Ok(Some(caps.clone())), false),
        GRPC_URL,
        GRPC_RUNTIME.as_str(),
        true,
    )
    .await
    .expect("supported");
    assert_eq!(
        NativeRealtimeCapabilities::from_labels(&labels),
        Some(caps.clone())
    );

    // Invalid capabilities fail in strict mode and are ignored in non-strict mode.
    let mut invalid = caps;
    invalid.max_sessions = 0;
    let (labels, _) = fetch_grpc_metadata(
        &make(Ok(Some(invalid.clone())), false),
        GRPC_URL,
        GRPC_RUNTIME.as_str(),
        false,
    )
    .await
    .expect("non-strict ignores invalid capabilities");
    assert!(!labels.contains_key(REALTIME_NATIVE_CAPABILITIES_LABEL));
    assert_eq!(label(&labels, "model_path"), Some("org/asr"));
    assert!(fetch_grpc_metadata(
        &make(Ok(Some(invalid)), false),
        GRPC_URL,
        GRPC_RUNTIME.as_str(),
        true,
    )
    .await
    .is_err());

    let (labels, _) = fetch_grpc_metadata(
        &make(Ok(None), false),
        GRPC_URL,
        GRPC_RUNTIME.as_str(),
        true,
    )
    .await
    .expect("unsupported");
    assert!(!labels.contains_key(REALTIME_NATIVE_CAPABILITIES_LABEL));

    let (labels, _) = fetch_grpc_metadata(
        &make(Err(tonic::Code::Unimplemented), false),
        GRPC_URL,
        GRPC_RUNTIME.as_str(),
        true,
    )
    .await
    .expect("old worker unimplemented");
    assert!(!labels.contains_key(REALTIME_NATIVE_CAPABILITIES_LABEL));

    let (labels, _) = fetch_grpc_metadata(
        &make(Err(tonic::Code::Unavailable), false),
        GRPC_URL,
        GRPC_RUNTIME.as_str(),
        false,
    )
    .await
    .expect("non-strict tolerates unavailable");
    assert!(!labels.contains_key(REALTIME_NATIVE_CAPABILITIES_LABEL));

    assert!(fetch_grpc_metadata(
        &make(Err(tonic::Code::Unavailable), false),
        GRPC_URL,
        GRPC_RUNTIME.as_str(),
        true,
    )
    .await
    .is_err());

    // Stalled probe times out well inside the 10 s step budget and preserves fetched labels.
    tokio::time::pause();
    let (labels, _) = fetch_grpc_metadata(
        &make(Ok(None), true),
        GRPC_URL,
        GRPC_RUNTIME.as_str(),
        false,
    )
    .await
    .expect("non-strict preserves labels on timeout");
    assert_eq!(label(&labels, "model_path"), Some("org/asr"));
    assert_eq!(label(&labels, "version"), Some("0.35.0"));
    assert!(!labels.contains_key(REALTIME_NATIVE_CAPABILITIES_LABEL));

    let err = fetch_grpc_metadata(&make(Ok(None), true), GRPC_URL, GRPC_RUNTIME.as_str(), true)
        .await
        .expect_err("strict fails on timeout");
    assert!(err.contains("timed out"), "{err}");
}

#[tokio::test]
async fn vllm_multi_frontend_discovery_records_managed_dp_rank_count() {
    use async_trait::async_trait;

    use crate::{
        connection::engine::{
            AdminAnswer, EngineConnection, EngineConnector, HealthAnswer, LoadRecordStream, ZmqLink,
        },
        identity::basic::{ConnectionMode, WorkerType},
        load::capacity::effective_running_window,
        test_support::BasicWorkerBuilder,
        worker::{EngineConnectError, ProfileOptions, WorkerLoadResponse},
    };

    struct LoadsConn {
        inner: ScriptedAnswers,
        loads: Result<WorkerLoadResponse, tonic::Code>,
    }

    #[async_trait]
    impl EngineConnection for LoadsConn {
        fn carries_admin_calls(&self) -> bool {
            false
        }
        fn is_alive(&self) -> bool {
            true
        }
        async fn health_answer(&self) -> Result<HealthAnswer, tonic::Status> {
            self.inner.health_answer().await
        }
        async fn get_loads(&self) -> Result<WorkerLoadResponse, tonic::Status> {
            self.loads
                .clone()
                .map_err(|code| tonic::Status::new(code, "scripted"))
        }
        async fn flush_cache(&self, t: f32) -> Result<AdminAnswer, tonic::Status> {
            self.inner.flush_cache(t).await
        }
        async fn start_profile(&self, o: &ProfileOptions) -> Result<AdminAnswer, tonic::Status> {
            self.inner.start_profile(o).await
        }
        async fn stop_profile(&self) -> Result<AdminAnswer, tonic::Status> {
            self.inner.stop_profile().await
        }
        async fn model_labels(&self) -> Result<HashMap<String, String>, tonic::Status> {
            self.inner.model_labels().await
        }
        async fn server_labels(&self) -> Result<HashMap<String, String>, tonic::Status> {
            self.inner.server_labels().await
        }
        async fn subscribe_kv_events(
            &self,
            s: u64,
        ) -> Result<tonic::Streaming<crate::common_proto::KvEventBatch>, tonic::Status> {
            self.inner.subscribe_kv_events(s).await
        }
        async fn subscribe_load_records(&self) -> Result<LoadRecordStream, tonic::Status> {
            self.inner.subscribe_load_records().await
        }
    }

    struct SingleConn(Arc<dyn EngineConnection>);

    impl std::fmt::Debug for SingleConn {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("SingleConn")
        }
    }

    #[async_trait]
    impl EngineConnector for SingleConn {
        async fn connect_grpc(
            &self,
            _base_url: &str,
            _runtime: RuntimeType,
        ) -> Result<Arc<dyn EngineConnection>, EngineConnectError> {
            Ok(Arc::clone(&self.0))
        }
        async fn connect_zmq(&self, _link: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
            Err("unused".to_string())
        }
        async fn dial_grpc(&self, _base_url: &str, _timeout: Duration) -> Result<(), String> {
            Ok(())
        }
    }

    let make = |loads: Result<WorkerLoadResponse, tonic::Code>| {
        SingleConn(Arc::new(LoadsConn {
            inner: ScriptedAnswers::describing(
                Ok(&[("model_path", "org/model-a")]),
                Ok(&[("data_parallel_size", "4"), ("max_num_seqs", "64")]),
            ),
            loads,
        }))
    };
    let build = |labels: HashMap<String, String>| {
        BasicWorkerBuilder::new(GRPC_URL)
            .worker_type(WorkerType::Decode)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Vllm)
            .labels(labels.clone())
            .discovered_labels(labels)
            .build()
    };

    let (labels, _) = fetch_grpc_metadata(
        &make(Ok(WorkerLoadResponse {
            dp_rank_count: 2,
            ..Default::default()
        })),
        GRPC_URL,
        "vllm",
        false,
    )
    .await
    .unwrap();
    assert_eq!(label(&labels, "dp_size"), Some("4"));
    assert_eq!(label(&labels, "dp_size_local"), Some("2"));
    assert_eq!(effective_running_window(&build(labels)), Some(128));

    let (one_rank, _) = fetch_grpc_metadata(
        &make(Ok(WorkerLoadResponse {
            dp_rank_count: 1,
            ..Default::default()
        })),
        GRPC_URL,
        "vllm",
        false,
    )
    .await
    .unwrap();
    assert_eq!(label(&one_rank, "dp_size_local"), Some("1"));
    assert_eq!(effective_running_window(&build(one_rank)), Some(64));

    let (full, _) = fetch_grpc_metadata(
        &make(Ok(WorkerLoadResponse {
            dp_rank_count: 4,
            ..Default::default()
        })),
        GRPC_URL,
        "vllm",
        false,
    )
    .await
    .unwrap();
    assert_eq!(label(&full, "dp_size_local"), None);
    assert_eq!(effective_running_window(&build(full)), Some(256));

    let (unverified, _) = fetch_grpc_metadata(
        &make(Ok(WorkerLoadResponse {
            dp_rank_count: 2,
            dp_rank_count_unverified: true,
            ..Default::default()
        })),
        GRPC_URL,
        "vllm",
        false,
    )
    .await
    .unwrap();
    assert_eq!(label(&unverified, "dp_size_local"), Some("1"));
    assert_eq!(effective_running_window(&build(unverified)), Some(64));

    let (tolerated, _) = fetch_grpc_metadata(
        &make(Err(tonic::Code::Unavailable)),
        GRPC_URL,
        "vllm",
        false,
    )
    .await
    .unwrap();
    assert_eq!(label(&tolerated, "dp_size"), Some("4"));
    assert!(
        fetch_grpc_metadata(&make(Err(tonic::Code::Unavailable)), GRPC_URL, "vllm", true,)
            .await
            .is_err()
    );
    assert!(fetch_grpc_metadata(
        &make(Err(tonic::Code::Unimplemented)),
        GRPC_URL,
        "vllm",
        true,
    )
    .await
    .is_ok());
}

#[tokio::test]
async fn vllm_stalled_or_inconclusive_get_loads_preserves_metadata_and_avoids_over_admission() {
    use std::sync::Arc;

    use async_trait::async_trait;
    use wfaas::{StepExecutor, StepResult, WorkflowContext, WorkflowInstanceId};

    use crate::{
        connection::{
            engine::{
                AdminAnswer, EngineConnection, EngineConnector, HealthAnswer, LoadRecordStream,
                ZmqLink,
            },
            http_client::WorkerHttpClientCache,
        },
        identity::basic::{ConnectionMode, Worker, WorkerType},
        jobs::{WorkerJobAsker, WorkerRegistrationMode},
        load::capacity::effective_running_window,
        settings::RegistrationSettings,
        test_support::{BasicWorkerBuilder, Members, WorkerRegistry},
        worker::{
            EngineConnectError, ProfileOptions, SchedulerLoadSnapshot, WorkerLoadResponse,
            WorkerSpec,
        },
        workflow::{
            data::{WorkerKind, WorkerRegistrationWorkflowData},
            discover_metadata::DiscoverMetadataStep,
            host::{
                testing::{registration_settings, RegistryHost},
                WorkflowHost,
            },
        },
    };

    struct ProbeConn {
        inner: ScriptedAnswers,
        loads: Option<Result<WorkerLoadResponse, tonic::Code>>,
    }

    #[async_trait]
    impl EngineConnection for ProbeConn {
        fn carries_admin_calls(&self) -> bool {
            false
        }
        fn is_alive(&self) -> bool {
            true
        }
        async fn health_answer(&self) -> Result<HealthAnswer, tonic::Status> {
            self.inner.health_answer().await
        }
        async fn get_loads(&self) -> Result<WorkerLoadResponse, tonic::Status> {
            match &self.loads {
                None => std::future::pending().await,
                Some(res) => res
                    .clone()
                    .map_err(|code| tonic::Status::new(code, "scripted")),
            }
        }
        async fn flush_cache(&self, t: f32) -> Result<AdminAnswer, tonic::Status> {
            self.inner.flush_cache(t).await
        }
        async fn start_profile(&self, o: &ProfileOptions) -> Result<AdminAnswer, tonic::Status> {
            self.inner.start_profile(o).await
        }
        async fn stop_profile(&self) -> Result<AdminAnswer, tonic::Status> {
            self.inner.stop_profile().await
        }
        async fn model_labels(&self) -> Result<HashMap<String, String>, tonic::Status> {
            self.inner.model_labels().await
        }
        async fn server_labels(&self) -> Result<HashMap<String, String>, tonic::Status> {
            self.inner.server_labels().await
        }
        async fn subscribe_kv_events(
            &self,
            s: u64,
        ) -> Result<tonic::Streaming<crate::common_proto::KvEventBatch>, tonic::Status> {
            self.inner.subscribe_kv_events(s).await
        }
        async fn subscribe_load_records(&self) -> Result<LoadRecordStream, tonic::Status> {
            self.inner.subscribe_load_records().await
        }
    }

    struct ConnConnector(Arc<dyn EngineConnection>);

    impl std::fmt::Debug for ConnConnector {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("ConnConnector")
        }
    }

    #[async_trait]
    impl EngineConnector for ConnConnector {
        async fn connect_grpc(
            &self,
            _base_url: &str,
            _runtime: RuntimeType,
        ) -> Result<Arc<dyn EngineConnection>, EngineConnectError> {
            Ok(Arc::clone(&self.0))
        }
        async fn connect_zmq(&self, _link: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
            Err("unused".to_string())
        }
        async fn dial_grpc(&self, _base_url: &str, _timeout: Duration) -> Result<(), String> {
            Ok(())
        }
    }

    struct StalledHost {
        base: RegistryHost,
        settings: RegistrationSettings,
        connector: Arc<dyn EngineConnector>,
    }

    impl WorkflowHost for StalledHost {
        type Generation = Members;
        type RegistrationNotes = ();

        fn worker_registry(&self) -> &Arc<WorkerRegistry> {
            self.base.worker_registry()
        }
        fn worker_client_cache(&self) -> &WorkerHttpClientCache {
            self.base.worker_client_cache()
        }
        fn registration_settings(&self) -> &RegistrationSettings {
            &self.settings
        }
        fn engine_connector(&self) -> Arc<dyn EngineConnector> {
            Arc::clone(&self.connector)
        }
    }

    let make_conn = |loads: Option<Result<WorkerLoadResponse, tonic::Code>>| {
        Arc::new(ConnConnector(Arc::new(ProbeConn {
            inner: ScriptedAnswers::describing(
                Ok(&[("model_path", "org/model-a")]),
                Ok(&[("data_parallel_size", "4"), ("max_num_seqs", "64")]),
            ),
            loads,
        })))
    };
    let build = |labels: HashMap<String, String>| {
        BasicWorkerBuilder::new(GRPC_URL)
            .worker_type(WorkerType::Decode)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Vllm)
            .labels(labels.clone())
            .discovered_labels(labels)
            .build()
    };

    tokio::time::pause();

    // Registration step (10 s budget) with a stalled GetLoads RPC must preserve model & server labels.
    let host = Arc::new(StalledHost {
        base: RegistryHost {
            worker_registry: Arc::new(WorkerRegistry::new()),
        },
        settings: registration_settings(),
        connector: make_conn(None),
    });
    let mut data = WorkerRegistrationWorkflowData::new(
        WorkerSpec::new(GRPC_URL),
        WorkerRegistrationMode::Upsert,
        host,
        WorkerJobAsker::Api,
    );
    data.worker_kind = Some(WorkerKind::Local);
    data.connection_mode = Some(ConnectionMode::Grpc);
    data.detected_runtime_type = Some("vllm".to_string());
    let mut ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);
    let step = tokio::time::timeout(
        Duration::from_secs(10),
        DiscoverMetadataStep.execute(&mut ctx),
    )
    .await
    .expect("stalled GetLoads must not exhaust the 10 s DiscoverMetadataStep timeout")
    .expect("DiscoverMetadataStep succeeds on stalled GetLoads");
    assert_eq!(step, StepResult::Success);
    assert_eq!(
        label(&ctx.data.discovered_labels, "model_path"),
        Some("org/model-a")
    );
    assert_eq!(label(&ctx.data.discovered_labels, "dp_size"), Some("4"));
    assert_eq!(
        label(&ctx.data.discovered_labels, "max_num_seqs"),
        Some("64")
    );
    assert_eq!(
        label(&ctx.data.discovered_labels, "dp_size_local"),
        Some("1")
    );

    let worker = build(ctx.data.discovered_labels);
    assert_eq!(effective_running_window(&worker), Some(64));
    worker.record_running_window(&WorkerLoadResponse {
        dp_rank_count: 2,
        loads: vec![
            SchedulerLoadSnapshot {
                dp_rank: 2,
                max_running_requests: 64,
                ..Default::default()
            },
            SchedulerLoadSnapshot {
                dp_rank: 3,
                max_running_requests: 64,
                ..Default::default()
            },
        ],
        ..Default::default()
    });
    assert_eq!(effective_running_window(&worker), Some(128));

    let err = fetch_grpc_metadata(make_conn(None).as_ref(), GRPC_URL, "vllm", true)
        .await
        .expect_err("strict refresh fails on stalled GetLoads");
    assert!(err.contains("timed out"), "{err}");

    for probe in [
        Ok(WorkerLoadResponse {
            dp_rank_count: 2,
            dp_rank_count_unverified: true,
            ..Default::default()
        }),
        Err(tonic::Code::Unavailable),
        Err(tonic::Code::Unimplemented),
    ] {
        let (labels, _) =
            fetch_grpc_metadata(make_conn(Some(probe)).as_ref(), GRPC_URL, "vllm", false)
                .await
                .expect("non-strict preserves metadata");
        assert_eq!(label(&labels, "dp_size_local"), Some("1"));
        let w = build(labels);
        assert_eq!(effective_running_window(&w), Some(64));
        w.record_running_window(&WorkerLoadResponse {
            dp_rank_count: 4,
            loads: (0..4)
                .map(|dp_rank| SchedulerLoadSnapshot {
                    dp_rank,
                    max_running_requests: 64,
                    ..Default::default()
                })
                .collect(),
            ..Default::default()
        });
        assert_eq!(effective_running_window(&w), Some(256));
    }
}
