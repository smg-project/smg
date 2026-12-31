#![expect(clippy::expect_used, reason = "test failures should panic")]

use std::{
    sync::Arc,
    time::{Duration, Instant},
};

use common::{
    grpc_harness::{
        grpc_router, grpc_router_config, serve_mock_worker_with, serve_mock_worker_with_bootstrap,
    },
    metrics_capture::sample,
};
use llm_tokenizer::{
    chat_template::ChatTemplateContentFormat, traits::Tokenizer, MockTokenizer, TokenizerRegistry,
};
use mock_worker::{
    admin_ops::AdminOps,
    config::{Config, Role, SchedulerWire},
    engine::EngineParams,
};
use serde_json::{json, Value};
use smg::{
    config::{PolicyConfig, RoutingMode},
    middleware::TenantRequestMeta,
    routers::RouterTrait,
    tenant::TenantKey,
    workflow::Job,
};
use smg_worker::identity::basic::{RuntimeType, WorkerType};
use tokio::net::TcpListener;

use crate::common;

const MODEL: &str = "pd-prepared-input-test-model";
const OUTPUT_TOKENS: u32 = 3;
const ANSWER: [u32; OUTPUT_TOKENS as usize] = [1, 2, 6];
const IMAGE: &str = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";
const IMAGE_SECOND: &str = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==";
const CHAT_TEMPLATE: &str = "{% for message in messages %}{% if message['content'] is string %}{{ message['content'] }}{% else %}{% for content in message['content'] %}{% if content['type'] == 'image' or content['type'] == 'image_url' %}<image>{% elif content['type'] == 'text' %}{{ content['text'] }}{% endif %}{% endfor %}{% endif %}{% endfor %}";
const REGISTRATION_BOUND: Duration = Duration::from_secs(30);

const ROLES: [(Role, &str, WorkerType); 3] = [
    (Role::Encode, "encoder", WorkerType::Encode),
    (Role::Prefill, "prefill", WorkerType::Prefill),
    (Role::Decode, "decode", WorkerType::Decode),
];

fn capability(role: &str, bootstrap_port: Option<u16>, port: u16) -> String {
    let mut capability = json!({
        "version": 1,
        "role": role,
        "model_revision": "prepared-input-test-weights",
        "processor_contract": "prepared-input-test-processor",
        "layout_contract": "sglang_native_manifest_v1",
        "embedding_dtype": "bfloat16",
        "kv_backend": "mooncake",
        "embedding_backend": "mooncake",
        "topology_contract": "single-host-tp1",
        "tp_size": 1,
        "ready": true,
    });
    if role == "encoder" {
        capability["receive_endpoint"] = json!(format!("http://127.0.0.1:{port}"));
    }
    if let Some(port) = bootstrap_port {
        capability["bootstrap_host"] = json!("127.0.0.1");
        capability["bootstrap_port"] = json!(port);
    }
    capability.to_string()
}

async fn worker(role: Role, name: &str, bootstrap: Option<TcpListener>, realistic: bool) -> u16 {
    let bootstrap_port = bootstrap.as_ref().map(|listener| {
        listener
            .local_addr()
            .expect("the bootstrap listener's address")
            .port()
    });
    let configure = |port| Config {
        http_count: 0,
        grpc_base_port: port,
        grpc_count: 1,
        grpc_wire: SchedulerWire::Sglang,
        role: Some(role),
        bootstrap_base_port: bootstrap_port,
        model_id: MODEL.to_string(),
        tokenizer_path: MODEL.to_string(),
        gen_delay: Duration::ZERO,
        output_tokens: OUTPUT_TOKENS,
        engine: EngineParams {
            output_prefix: ANSWER.to_vec(),
            ..EngineParams::default()
        },
        realistic,
        encode_ms_per_item: if realistic && role == Role::Prefill {
            150
        } else {
            0
        },
        supports_vision: Some(true),
        ..Config::default()
    };
    let port = match bootstrap {
        Some(bootstrap) => serve_mock_worker_with_bootstrap(bootstrap, configure).await,
        None => serve_mock_worker_with(configure).await,
    };
    let mut info = serde_json::Map::new();
    info.insert(
        "sglang_prepared".to_owned(),
        Value::String(capability(name, bootstrap_port, port)),
    );
    if role == Role::Encode {
        info.insert("mm_processor".to_owned(), json!("smg"));
        info.insert("mm_media_ref_schemes".to_owned(), json!("http,https,data"));
    } else {
        info.insert(
            "sglang_prepared_key".to_owned(),
            json!("prepared-input-test-contract"),
        );
    }
    mock_worker::overrides::for_port(port).patch_info(&info);
    port
}

/// The record outlives its worker, so a port the system hands out again starts from what another
/// test's finished worker left under it.
fn counted(port: u16) -> [u64; 2] {
    AdminOps::find(&format!("grpc:{port}")).map_or([0, 0], |ops| {
        let status = ops.status();
        ["requests", "encodes"].map(|count| status[count].as_u64().expect("a count"))
    })
}

fn counted_since(ports: [u16; 3], before: [[u64; 2]; 3]) -> [[u64; 2]; 3] {
    let mut counts = ports.map(counted);
    for (count, start) in counts
        .iter_mut()
        .flatten()
        .zip(before.into_iter().flatten())
    {
        *count -= start;
    }
    counts
}

async fn chat(router: &dyn RouterTrait, content: Value) -> (http::StatusCode, Value) {
    chat_naming(router, content, None).await
}

async fn chat_naming(
    router: &dyn RouterTrait,
    content: Value,
    adapter: Option<&str>,
) -> (http::StatusCode, Value) {
    let tenant = TenantRequestMeta::new(TenantKey::new("pd-prepared-input-test-tenant"));
    let mut request = json!({
        "model": MODEL,
        "messages": [{"role": "user", "content": content}],
        "max_completion_tokens": 8,
        "stream": false,
    });
    if let Some(adapter) = adapter {
        request["lora_path"] = json!(adapter);
    }
    let request = serde_json::from_value(request).expect("a chat request");
    let response = router
        .route_chat(None, &tenant, Arc::new(request), MODEL)
        .await;
    let status = response.status();
    let bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
        .await
        .expect("the response body");
    (status, serde_json::from_slice(&bytes).unwrap_or_default())
}

async fn streamed_chat(router: &dyn RouterTrait, content: Value) -> (http::StatusCode, String) {
    let tenant = TenantRequestMeta::new(TenantKey::new("pd-prepared-input-test-tenant"));
    let request = serde_json::from_value(json!({
        "model": MODEL,
        "messages": [{"role": "user", "content": content}],
        "max_completion_tokens": 8,
        "stream": true,
        "stream_options": {"include_usage": true},
    }))
    .expect("a chat request");
    let response = router
        .route_chat(None, &tenant, Arc::new(request), MODEL)
        .await;
    let status = response.status();
    let bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
        .await
        .expect("the response body");
    (
        status,
        String::from_utf8(bytes.to_vec()).expect("a UTF-8 body"),
    )
}

/// A worker's registered address, also used as its metric label.
fn url(port: u16) -> String {
    format!("grpc://127.0.0.1:{port}")
}

/// Start one prepared-input fleet with an optional second encoder for failover.
async fn prepared_context(
    backup: Option<u16>,
) -> (
    Arc<smg::app_context::AppContext>,
    tempfile::TempDir,
    [u16; 3],
) {
    // The bootstrap port is bound ahead of every worker and handed over still bound: a number read
    // from a released listener could go to another worker's own port.
    let bootstrap_listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind the bootstrap port");
    let bootstrap = bootstrap_listener
        .local_addr()
        .expect("the bootstrap listener's address")
        .port();
    let mut bootstrap_listener = Some(bootstrap_listener);
    let mut ports = [0_u16; 3];
    for (port, (role, name, _)) in ports.iter_mut().zip(ROLES) {
        let handed = if role == Role::Prefill {
            bootstrap_listener.take()
        } else {
            None
        };
        *port = worker(role, name, handed, backup.is_some()).await;
    }
    let [encode, prefill, decode] = ports;
    let mut encode_urls = vec![(url(encode), None)];
    if let Some(port) = backup {
        encode_urls.push((url(port), None));
    }
    let mut config = grpc_router_config()
        .mode(RoutingMode::EncodePrefillDecode {
            encode_urls,
            prefill_urls: vec![(url(prefill), Some(bootstrap))],
            decode_urls: vec![url(decode)],
            encode_policy: backup.map(|_| PolicyConfig::ConsistentHashing),
            prefill_policy: None,
            decode_policy: None,
        })
        .round_robin_policy()
        .startup_worker_runtime_type(Some(RuntimeType::Sglang))
        .worker_startup_timeout_secs(60)
        .worker_startup_check_interval_secs(1)
        .build_unchecked();
    if backup.is_some() {
        config.retry.max_retries = 3;
        config.retry.initial_backoff_ms = 5;
        config.retry.max_backoff_ms = 10;
        config.circuit_breaker.failure_threshold = 10;
    }
    let source = tempfile::tempdir().expect("a directory for the model's configuration");
    std::fs::write(source.path().join("config.json"), "{}")
        .expect("write the model's configuration");
    let tokenizers = Arc::new(TokenizerRegistry::new());
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(
        MockTokenizer::new()
            .with_content_format(ChatTemplateContentFormat::OpenAI)
            .with_chat_template(CHAT_TEMPLATE)
            .expect("the chat template"),
    );
    tokenizers
        .load(
            "prepared-input-test-tokenizer",
            MODEL,
            &source.path().to_string_lossy(),
            || async move { Ok(tokenizer) },
        )
        .await
        .expect("load the mock tokenizer");
    let mut context_config = config.clone();
    context_config.health_check.disable_health_check = true;
    let app_context =
        common::create_test_context_with_tokenizer_registry(context_config, tokenizers).await;
    app_context
        .worker_job_queue
        .get()
        .expect("the job queue")
        .submit(Job::InitializeWorkersFromConfig {
            router_config: Box::new(config),
        })
        .await
        .expect("submit the startup registration");
    let registry = app_context.worker_registry.clone();
    let started = Instant::now();
    while registry
        .get_all()
        .iter()
        .filter(|worker| worker.is_healthy())
        .count()
        < ROLES.len() + usize::from(backup.is_some())
    {
        assert!(
            started.elapsed() < REGISTRATION_BOUND,
            "the workers did not register within {REGISTRATION_BOUND:?}"
        );
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    (app_context, source, ports)
}

#[tokio::test]
async fn an_image_turn_takes_the_prepared_input_road_and_a_text_turn_the_pair_alone() {
    let (app_context, _source, ports) = prepared_context(None).await;
    let registry = app_context.worker_registry.clone();
    let [encode, _, _] = ports;
    // A port the system hands out again may carry counts from another test's finished worker; one
    // encode is recorded under the encode port to model that.
    AdminOps::register(&format!("grpc:{encode}")).record_encode();
    let before = ports.map(counted);
    let registered = registry.get_all();
    for (port, (_, name, worker_type)) in ports.into_iter().zip(ROLES) {
        let worker = registered
            .iter()
            .find(|worker| worker.url() == url(port))
            .expect("the worker registered under its URL");
        assert_eq!(worker.worker_type(), &worker_type, "{name}");
        let reported: Value = worker
            .metadata()
            .spec
            .labels
            .get("sglang_prepared")
            .and_then(|capability| serde_json::from_str(capability).ok())
            .expect("the worker carries the capability its server info reports");
        assert_eq!(reported["role"], name, "{reported}");
    }
    let router = grpc_router(&app_context, Vec::new()).await;

    let (status, body) = chat(router.as_ref(), json!("Say hello.")).await;
    assert_eq!(status, http::StatusCode::OK, "a text turn: {body}");
    assert_eq!(
        body["usage"]["completion_tokens"], OUTPUT_TOKENS,
        "a text turn: {body}"
    );
    assert_eq!(
        counted_since(ports, before),
        [[0, 0], [1, 0], [1, 0]],
        "a text turn is one request of the prefill and of the decode worker and asks nothing \
         of the encode worker"
    );

    let (status, body) = chat(
        router.as_ref(),
        json!([
            {"type": "text", "text": "What is in this picture?"},
            {"type": "image_url", "image_url": {"url": IMAGE}},
        ]),
    )
    .await;
    assert_eq!(status, http::StatusCode::OK, "a turn with an image: {body}");
    assert_eq!(
        body["usage"]["completion_tokens"], OUTPUT_TOKENS,
        "a turn with an image: {body}"
    );
    assert_eq!(
        counted_since(ports, before),
        [[0, 1], [2, 0], [2, 0]],
        "the image is one encode request of the encode worker, and the turn one more request \
         of the prefill and of the decode worker"
    );
    let image_turn = body.clone();

    let (status, body) = chat_naming(
        router.as_ref(),
        json!([
            {"type": "text", "text": "What is in this picture?"},
            {"type": "image_url", "image_url": {"url": IMAGE}},
        ]),
        Some("adapter"),
    )
    .await;
    assert_eq!(
        status,
        http::StatusCode::BAD_REQUEST,
        "a turn with an image and a LoRA adapter: {body}"
    );
    assert_eq!(
        body["error"]["code"], "sglang_epd_capability",
        "a turn with an image and a LoRA adapter: {body}"
    );
    assert_eq!(
        counted_since(ports, before),
        [[0, 1], [2, 0], [2, 0]],
        "a prepared request holds no LoRA adapter: the turn is refused before the encode, the \
         prefill or the decode worker is asked"
    );

    let (status, body) = chat(
        router.as_ref(),
        json!([
            {"type": "text", "text": "What is in these pictures?"},
            {"type": "image_url", "image_url": {"url": IMAGE}},
            {"type": "image_url", "image_url": {"url": IMAGE}},
        ]),
    )
    .await;
    assert_eq!(
        status,
        http::StatusCode::OK,
        "a turn with two images: {body}"
    );
    assert_eq!(
        body["usage"]["completion_tokens"], OUTPUT_TOKENS,
        "a turn with two images: {body}"
    );
    assert_eq!(
        counted_since(ports, before),
        [[0, 2], [3, 0], [3, 0]],
        "the two images are one encode request of the one encode worker, and the turn one more \
         request of the prefill and of the decode worker"
    );

    let (status, stream) = streamed_chat(
        router.as_ref(),
        json!([
            {"type": "text", "text": "What is in this picture?"},
            {"type": "image_url", "image_url": {"url": IMAGE}},
        ]),
    )
    .await;
    assert_eq!(
        status,
        http::StatusCode::OK,
        "a streamed turn with an image: {stream}"
    );
    let events: Vec<&str> = stream
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .collect();
    let (end, events) = events.split_last().expect("a streamed event");
    assert_eq!(
        *end, "[DONE]",
        "a streamed turn with an image ends on its marker: {stream}"
    );
    let chunks: Vec<Value> = events
        .iter()
        .map(|event| serde_json::from_str(event).expect("a chunk"))
        .collect();
    let text: String = chunks
        .iter()
        .filter_map(|chunk| chunk["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(
        text, image_turn["choices"][0]["message"]["content"],
        "the streamed deltas join to the text of the turn with an image: {stream}"
    );
    let finishes: Vec<&Value> = chunks
        .iter()
        .map(|chunk| &chunk["choices"][0]["finish_reason"])
        .filter(|reason| !reason.is_null())
        .collect();
    assert_eq!(
        finishes,
        [&image_turn["choices"][0]["finish_reason"]],
        "one chunk finishes as the turn with an image did: {stream}"
    );
    let usage = chunks.last().map(|chunk| &chunk["usage"]);
    assert_eq!(
        usage.map(|usage| [&usage["prompt_tokens"], &usage["completion_tokens"]]),
        Some([&image_turn["usage"]["prompt_tokens"], &json!(OUTPUT_TOKENS)]),
        "the usage chunk counts the prompt of the turn with an image and the decode worker's \
         tokens: {stream}"
    );
    assert_eq!(
        counted_since(ports, before),
        [[0, 3], [4, 0], [4, 0]],
        "the streamed image is one more encode request of the encode worker, and the turn one \
         more request of the prefill and of the decode worker"
    );

    // An encoder outage leaves the same router serving text on PD. A
    // media turn must fail until the original encoder comes back.
    let encoder = registry.get_by_url(&url(encode)).unwrap();
    use smg::server::health::ProbeState;
    let probe = ProbeState::new(app_context.inflight_tracker.clone());
    let image = json!([{"type": "image_url", "image_url": {"url": IMAGE}}]);
    for healthy in [false, true] {
        use smg_worker::worker::WorkerStatus;
        encoder.set_status(if healthy {
            WorkerStatus::Ready
        } else {
            WorkerStatus::NotReady
        });
        probe.recompute(
            &registry,
            &app_context.tokenizer_registry,
            &app_context.router_config,
        );
        assert_eq!(probe.readiness_response().status(), http::StatusCode::OK);
        assert_eq!(probe.readiness().text_only, !healthy);
        let (status, body) = chat(router.as_ref(), json!("Say hello.")).await;
        assert_eq!(status, http::StatusCode::OK, "{body}");
        assert_eq!(body["usage"]["completion_tokens"], OUTPUT_TOKENS);
        let (status, body) = chat(router.as_ref(), image.clone()).await;
        let expected = if healthy {
            http::StatusCode::OK
        } else {
            http::StatusCode::SERVICE_UNAVAILABLE
        };
        assert_eq!(status, expected, "{body}");
    }
}

#[tokio::test]
async fn prepared_input_replaces_only_a_refusing_encoder() {
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _recorder = metrics::set_default_local_recorder(&recorder);
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let admin = listener.local_addr().unwrap();
    #[expect(
        clippy::disallowed_methods,
        reason = "the test owns the mock admin server"
    )]
    let server = tokio::spawn(mock_worker::admin::serve_with_listener(
        Arc::new(Config::default()),
        listener,
    ));
    let spare = worker(Role::Encode, "encoder", None, true).await;
    let (ctx, _source, [first, prefill, decode]) = prepared_context(Some(spare)).await;
    let router = grpc_router(&ctx, Vec::new()).await;
    let fault = |port| format!("http://{admin}/admin/fault/grpc:{port}");
    let arm = async |port, query: &str| {
        let response = ctx
            .client
            .post(format!("{}/fail?{query}", fault(port)))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), http::StatusCode::OK);
    };
    let pending = async |port| {
        let state = ctx
            .client
            .get(fault(port))
            .send()
            .await
            .unwrap()
            .json::<Value>()
            .await
            .unwrap();
        state["workers"][0]["fail_pending"].as_u64().unwrap()
    };
    let received = |port| {
        AdminOps::find(&format!("grpc:{port}")).unwrap().status()["encode_references"]["image"]
            .as_u64()
            .unwrap()
    };
    let failures = |port| {
        let label = format!("worker=\"{}\"", url(port));
        sample(
            &handle.render(),
            "smg_worker_cb_outcomes",
            "total",
            &[&label, "outcome=\"failure\""],
        )
        .unwrap_or_default()
    };
    let image = json!({"type": "image_url", "image_url": {"url": IMAGE}});
    let one = json!([image]);
    let two = json!([image, {"type": "image_url", "image_url": {"url": IMAGE_SECOND}}]);
    let before = counted(first)[1];
    let ok = http::StatusCode::OK;
    assert_eq!(chat(router.as_ref(), one.clone()).await.0, ok);
    let (primary, backup) = if counted(first)[1] > before {
        (first, spare)
    } else {
        (spare, first)
    };

    for (code, content, expected) in [
        (503, &one, ok),
        (499, &one, ok),
        (429, &two, ok),
        (400, &one, http::StatusCode::BAD_REQUEST),
    ] {
        arm(primary, &format!("status={code}&count=10")).await;
        let (calls, images) = (counted(backup)[1], received(backup));
        let decodes = counted(decode)[0];
        let (status, body) = chat(router.as_ref(), content.clone()).await;
        assert_eq!(status, expected, "{code}: {body}");
        assert_eq!(pending(primary).await, 9, "{code}");
        let retries = u64::from(expected == ok);
        assert_eq!(counted(decode)[0], decodes + retries);
        // A split first attempt can send one image to the backup. The retry sends both.
        assert_eq!(
            received(backup) - images,
            counted(backup)[1] - calls + u64::from(code == 429)
        );
        if code == 429 {
            assert!(received(backup) - images >= 2);
        } else {
            assert_eq!(counted(backup)[1] - calls, retries);
        }
    }
    assert_eq!([failures(prefill), failures(decode)], [0.0, 0.0]);
    arm(primary, "status=0").await;
    for (port, query) in [
        (decode, "status=503&after_tokens=1&count=10"),
        (prefill, "status=503&count=10"),
    ] {
        arm(port, query).await;
        let (status, body) = chat(router.as_ref(), one.clone()).await;
        assert_ne!(status, ok, "{body}");
        assert_eq!(pending(port).await, 9);
        arm(port, "status=0").await;
    }
    assert_eq!(failures(prefill), 1.0);
    for port in [primary, backup] {
        arm(port, "status=503&count=10").await;
    }
    assert_eq!(
        chat(router.as_ref(), one).await.0,
        http::StatusCode::SERVICE_UNAVAILABLE
    );
    assert_eq!([pending(primary).await, pending(backup).await], [9, 9]);
    server.abort();
}
