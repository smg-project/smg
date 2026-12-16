//! A chat turn with an image, sent to an encode, a prefill and a decode
//! worker of the SGLang wire, takes the prepared-input road: the gateway
//! hands the image reference to the encode worker, the prefill worker answers
//! the layout of the prompt before any output, and the decode worker
//! generates from that layout. A text turn of the same workers is served by
//! the pair alone. The workers are the mock engine in its three roles,
//! registered by the startup job from the router configuration, each
//! reporting in its server info the capability the road reads, as its engine
//! does. The mock refuses what the road must not send: an encode request
//! with no request id, no media reference, a modality other than image or
//! video or a part beyond its parts; a prepared prefill request under
//! another id than its control names, with a layout, with raw media or with
//! counted media and no endpoint of the encoder; and a prepared decode
//! request with no layout or with the layout of another request.
#![expect(clippy::expect_used, reason = "test failures should panic")]

use std::{
    sync::Arc,
    time::{Duration, Instant},
};

use common::grpc_harness::{
    grpc_router, grpc_router_config, serve_mock_worker_with, serve_mock_worker_with_bootstrap,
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
    config::RoutingMode, middleware::TenantRequestMeta, routers::RouterTrait, tenant::TenantKey,
    workflow::Job,
};
use smg_worker::identity::basic::{RuntimeType, WorkerType};
use tokio::net::TcpListener;

use crate::common;

const MODEL: &str = "pd-prepared-input-test-model";
/// The tokens every worker answers a request with.
const OUTPUT_TOKENS: u32 = 3;
/// The ids of those tokens, words the test's tokenizer decodes: a turn's
/// text is "Hello world .".
const ANSWER: [u32; OUTPUT_TOKENS as usize] = [1, 2, 6];
/// A one-pixel PNG as a data URL: the reference the gateway hands on.
const IMAGE: &str = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";
/// A chat template that walks a turn's content parts and writes a marker
/// for an image, as a vision model's template does.
const CHAT_TEMPLATE: &str = "{% for message in messages %}{% if message['content'] is string %}{{ message['content'] }}{% else %}{% for content in message['content'] %}{% if content['type'] == 'image' or content['type'] == 'image_url' %}<image>{% elif content['type'] == 'text' %}{{ content['text'] }}{% endif %}{% endfor %}{% endif %}{% endfor %}";
/// How long the startup job may take to register the three workers.
const REGISTRATION_BOUND: Duration = Duration::from_secs(30);

/// The three roles: the mock's, the name the capability gives it, and the
/// worker type the gateway registers it as.
const ROLES: [(Role, &str, WorkerType); 3] = [
    (Role::Encode, "encoder", WorkerType::Encode),
    (Role::Prefill, "prefill", WorkerType::Prefill),
    (Role::Decode, "decode", WorkerType::Decode),
];

/// The capability a worker reports in its server info under the name `role`,
/// the JSON text its engine writes there: the three share every contract,
/// the encode worker names where it receives, and the prefill worker names
/// where its partner meets it.
fn capability(role: &str, bootstrap_port: Option<u16>) -> String {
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
        capability["receive_endpoint"] = json!("http://127.0.0.1:9000");
    }
    if let Some(port) = bootstrap_port {
        capability["bootstrap_host"] = json!("127.0.0.1");
        capability["bootstrap_port"] = json!(port);
    }
    capability.to_string()
}

/// One canned mock engine of `role` on the SGLang wire, reporting in its
/// server info what its engine reports in that role; returns its port. The
/// encode worker reports that it processes media references itself and the
/// URL schemes it fetches; the prefill and the decode worker report the key
/// they pair by, and the prefill worker answers the `bootstrap` listener
/// its caller bound and advertises its port.
async fn worker(role: Role, name: &str, bootstrap: Option<TcpListener>) -> u16 {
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
        realistic: false,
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
        Value::String(capability(name, bootstrap_port)),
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

/// The requests and the encode requests the process counted under the mock
/// worker's `port`, read from its admin status: none where no worker served
/// on the port yet. The record outlives its worker, so a port the system
/// hands out again starts from what another test's finished worker left
/// under it.
fn counted(port: u16) -> [u64; 2] {
    AdminOps::find(&format!("grpc:{port}")).map_or([0, 0], |ops| {
        let status = ops.status();
        ["requests", "encodes"].map(|count| status[count].as_u64().expect("a count"))
    })
}

/// What the workers on `ports` counted since they counted `before`.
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

/// One non-streaming chat turn of `content` through `router`: the status
/// and the body.
async fn chat(router: &dyn RouterTrait, content: Value) -> (http::StatusCode, Value) {
    chat_naming(router, content, None).await
}

/// One non-streaming chat turn of `content` through `router`, naming
/// `adapter` as its LoRA adapter where one is given: the status and the
/// body.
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

/// One streaming chat turn of `content` through `router`, its usage asked
/// for in a last chunk: the status and the whole body.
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

/// The three workers register from the router configuration, the encode
/// list's as an encode worker, each with the capability its server info
/// reports. A text turn is then answered with the decode worker's tokens
/// and the encode worker counts no request. A turn with an image is
/// answered the same way and the encode worker counts its one encode
/// request: the prefill worker answered the layout first and the decode
/// worker took it, or the turn had been refused. A turn with two images is
/// answered so too: the one encode worker takes both. The gateway runs with its
/// media processing mode unset: it hands the image's reference on because
/// the encode worker reports that it processes references itself. A turn
/// with an image that names a LoRA adapter is refused before any worker is
/// asked: a prepared request holds no adapter.
///
/// A streamed turn with an image, last, is answered as the turn with an image
/// was: its deltas join to that turn's text, one chunk finishes as it did, the
/// usage chunk counts its prompt and the decode worker's tokens, the stream
/// ends on its marker, and the encode worker counts one more encode request.
#[tokio::test]
async fn an_image_turn_takes_the_prepared_input_road_and_a_text_turn_the_pair_alone() {
    // The prefill worker's bootstrap port, bound ahead of every worker and
    // of the gateway and handed over as it stands: a number read from a
    // listener that was released could go to another worker's own port
    // before the prefill worker bound it.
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
        *port = worker(role, name, handed).await;
    }
    let [encode, prefill, decode] = ports;
    // A port the system hands out again carries what another test's
    // finished worker counted under it: one encode stands under the encode
    // worker's port here as such a count would. The test reads what its
    // registration and its turns add to the counts its workers start with.
    AdminOps::register(&format!("grpc:{encode}")).record_encode();
    let before = ports.map(counted);
    let url = |port: u16| format!("grpc://127.0.0.1:{port}");

    let config = grpc_router_config()
        .mode(RoutingMode::EncodePrefillDecode {
            encode_urls: vec![(url(encode), None)],
            prefill_urls: vec![(url(prefill), Some(bootstrap))],
            decode_urls: vec![url(decode)],
            encode_policy: None,
            prefill_policy: None,
            decode_policy: None,
        })
        .round_robin_policy()
        .startup_worker_runtime_type(Some(RuntimeType::Sglang))
        .worker_startup_timeout_secs(60)
        .worker_startup_check_interval_secs(1)
        .build_unchecked();
    // The gateway reads the model's media configuration from the source of
    // its tokenizer: a directory here, holding the one file that read needs.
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
        < ROLES.len()
    {
        assert!(
            started.elapsed() < REGISTRATION_BOUND,
            "the three workers did not register within {REGISTRATION_BOUND:?}"
        );
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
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
}

/// Verify an SSE text-chat stream completes with `[DONE]`, non-empty text, finish reason, and usage.
fn assert_text_stream_succeeded(stream: &str, context: &str) {
    let events: Vec<&str> = stream
        .lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .collect();
    let done = events.last().copied();
    assert!(done == Some("[DONE]"), "{context}: {stream}");
    let chunks: Vec<Value> = events[..events.len() - 1]
        .iter()
        .map(|e| serde_json::from_str(e).expect(context))
        .collect();
    let ok_c = !chunks.is_empty() && chunks.iter().all(|c| c.get("error").is_none());
    assert!(ok_c, "{context}: {stream}");
    let text: String = chunks
        .iter()
        .filter_map(|c| c["choices"][0]["delta"]["content"].as_str())
        .collect();
    let fin = chunks
        .iter()
        .any(|c| !c["choices"][0]["finish_reason"].is_null());
    assert!(
        !text.is_empty(),
        "{context}: no assistant content: {stream}"
    );
    assert!(fin, "{context}: no finish_reason: {stream}");
    let usage = chunks
        .iter()
        .rev()
        .find_map(|c| c.get("usage").filter(|u| !u.is_null()));
    assert_eq!(
        usage.map(|u| &u["completion_tokens"]),
        Some(&json!(OUTPUT_TOKENS)),
        "{context}: wrong usage: {stream}"
    );
}

#[tokio::test]
async fn a_prepared_input_epd_gateway_serves_plain_text_without_encode_and_recovers_multimodal() {
    use smg::server::health::ProbeState;
    use smg_worker::worker::WorkerStatus;

    let boot_l = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let (boot, prefill, decode) = (
        boot_l.local_addr().unwrap().port(),
        worker(Role::Prefill, "prefill", Some(boot_l)).await,
        worker(Role::Decode, "decode", None).await,
    );
    let url = |port: u16| format!("grpc://127.0.0.1:{port}");
    let epd_cfg = |e, p, d| {
        grpc_router_config()
            .mode(RoutingMode::EncodePrefillDecode {
                encode_urls: e,
                prefill_urls: p,
                decode_urls: d,
                encode_policy: None,
                prefill_policy: None,
                decode_policy: None,
            })
            .round_robin_policy()
            .startup_worker_runtime_type(Some(RuntimeType::Sglang))
            .worker_startup_timeout_secs(60)
            .worker_startup_check_interval_secs(1)
            .build_unchecked()
    };
    let config = epd_cfg(vec![], vec![(url(prefill), Some(boot))], vec![url(decode)]);

    let src = tempfile::tempdir().unwrap();
    std::fs::write(src.path().join("config.json"), "{}").unwrap();
    let tokenizers = Arc::new(TokenizerRegistry::new());
    let m = MockTokenizer::new().with_content_format(ChatTemplateContentFormat::OpenAI);
    let tok: Arc<dyn Tokenizer> = Arc::new(m.with_chat_template(CHAT_TEMPLATE).unwrap());
    let dir = src.path().to_string_lossy();
    tokenizers
        .load("no-encode-tok", MODEL, &dir, || async { Ok(tok) })
        .await
        .unwrap();

    let mut ctx_cfg = config.clone();
    ctx_cfg.health_check.disable_health_check = true;
    let app = common::create_test_context_with_tokenizer_registry(ctx_cfg, tokenizers).await;
    let q = app.worker_job_queue.get().unwrap();
    let submit = |c| {
        q.submit(Job::InitializeWorkersFromConfig {
            router_config: Box::new(c),
        })
    };
    submit(config).await.unwrap();
    let reg = app.worker_registry.clone();
    async fn wait(f: impl Fn() -> bool) {
        let t0 = Instant::now();
        while !f() {
            assert!(t0.elapsed() < REGISTRATION_BOUND);
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    }
    wait(|| reg.get_all().iter().filter(|w| w.is_healthy()).count() >= 2).await;

    let json_body = |resp: axum::response::Response| async move {
        let b = axum::body::to_bytes(resp.into_body(), 1 << 20)
            .await
            .unwrap();
        serde_json::from_slice::<Value>(&b).unwrap()
    };
    let check_ready = |p: &ProbeState, code: http::StatusCode, mode: Option<&'static str>| {
        p.recompute(
            &app.worker_registry,
            &app.tokenizer_registry,
            &app.router_config,
        );
        let (actual, resp) = (p.readiness().degraded_mode, p.readiness_response());
        async move {
            assert_eq!((resp.status(), actual), (code, mode));
            let b = json_body(resp).await;
            let ok_body = mode.map_or_else(
                || b.get("degraded").is_none() && b.get("degraded_mode").is_none(),
                |m| b["degraded"] == true && b["degraded_mode"] == m,
            );
            assert!(ok_body, "expected degraded mode {mode:?}: {b}");
        }
    };

    let (ok, unav) = (http::StatusCode::OK, http::StatusCode::SERVICE_UNAVAILABLE);
    let probe = ProbeState::new(app.inflight_tracker.clone());
    check_ready(&probe, ok, Some("text_only")).await;
    let router = grpc_router(&app, Vec::new()).await;

    let (st, b) = chat(router.as_ref(), json!("Say hello without encode.")).await;
    assert_eq!(st, ok, "startup chat: {b}");
    assert_eq!(
        b["usage"]["completion_tokens"], OUTPUT_TOKENS,
        "startup chat: {b}"
    );
    let mp = json!([{"type": "text", "text": "Multipart text."}]);
    assert_eq!(chat(router.as_ref(), mp).await.0, ok);
    let (st, s) = streamed_chat(router.as_ref(), json!("Stream plain text.")).await;
    assert_eq!(st, ok, "{s}");
    assert_text_stream_succeeded(&s, "0-E startup stream");

    let tenant = TenantRequestMeta::new(TenantKey::new("pd-prepared-input-test-tenant"));
    let multi_req = serde_json::from_value(json!({"model": MODEL, "messages": [{"role": "user", "content": "Two choices."}], "max_completion_tokens": 8, "n": 2, "stream": false})).unwrap();
    let mr = router
        .route_chat(None, &tenant, Arc::new(multi_req), MODEL)
        .await;
    assert_eq!(mr.status(), ok);
    let mb = json_body(mr).await;
    assert_eq!(mb["choices"].as_array().map(Vec::len), Some(2));
    let comp_req = serde_json::from_value(
        json!({"model": MODEL, "prompt": "Complete.", "max_tokens": 8, "stream": false}),
    )
    .unwrap();
    let cr = router
        .route_completion(None, &tenant, comp_req, MODEL)
        .await;
    assert_eq!(cr.status(), ok);

    let img = json!([{"type": "text", "text": "Describe."}, {"type": "image_url", "image_url": {"url": IMAGE}}]);
    assert_eq!(chat(router.as_ref(), img.clone()).await.0, unav);

    let e_port = worker(Role::Encode, "encoder", None).await;
    let e_url = url(e_port);
    let e_cfg = epd_cfg(vec![(e_url.clone(), None)], vec![], vec![]);
    submit(e_cfg).await.unwrap();
    wait(|| reg.get_by_url(&e_url).is_some_and(|w| w.is_healthy())).await;

    check_ready(&probe, ok, None).await;
    let before = counted(e_port);
    assert_eq!(chat(router.as_ref(), img.clone()).await.0, ok);
    assert_eq!(counted(e_port)[1] - before[1], 1);

    let e_w = reg.get_by_url(&e_url).unwrap();
    e_w.set_status(WorkerStatus::NotReady);
    check_ready(&probe, ok, Some("text_only")).await;
    let t_down = chat(router.as_ref(), json!("Text while E down.")).await.0;
    assert_eq!(t_down, ok);
    let (st, s) = streamed_chat(router.as_ref(), json!("Stream while E down.")).await;
    assert_eq!(st, ok, "{s}");
    assert_text_stream_succeeded(&s, "E-outage stream");
    assert_eq!(chat(router.as_ref(), img.clone()).await.0, unav);

    e_w.set_status(WorkerStatus::Ready);
    check_ready(&probe, ok, None).await;
    assert_eq!(chat(router.as_ref(), img).await.0, ok);
    reg.get_by_url(&url(prefill))
        .unwrap()
        .set_status(WorkerStatus::NotReady);
    check_ready(&probe, unav, None).await;
}
