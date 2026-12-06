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
    future::{poll_fn, Future},
    pin::pin,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc,
    },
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
use openai_protocol::worker::MmProcessingMode;
use serde_json::{json, Value};
use smg::{
    config::RoutingMode, middleware::TenantRequestMeta, routers::RouterTrait,
    server::health::ProbeState, tenant::TenantKey, workflow::Job,
};
use smg_worker::{
    identity::basic::{RuntimeType, WorkerType},
    worker::WorkerStatus,
};
use tokio::{io::copy_bidirectional, net::TcpListener, sync::watch};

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
const CHAT_TEMPLATE: &str = "{% for message in messages %}{% if message['content'] is string %}{{ message['content'] }}{% else %}{% for content in message['content'] %}{% if content['type'] == 'image' or content['type'] == 'image_url' %} <|image_pad|> {% elif content['type'] == 'video' or content['type'] == 'video_url' %} <|video_pad|> {% elif content['type'] == 'text' %}{{ content['text'] }}{% endif %}{% endfor %}{% endif %}{% endfor %}";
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
fn capability_with_local_fallback(
    role: &str,
    bootstrap_port: Option<u16>,
    local_encode_fallback: bool,
) -> String {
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
    if role == "prefill" && local_encode_fallback {
        capability["local_encode_fallback"] = json!(true);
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
    worker_with_fallback_and_delay(role, name, bootstrap, false, Duration::ZERO).await
}

async fn worker_with_fallback(
    role: Role,
    name: &str,
    bootstrap: Option<TcpListener>,
    local_encode_fallback: bool,
) -> u16 {
    worker_with_fallback_and_delay(role, name, bootstrap, local_encode_fallback, Duration::ZERO)
        .await
}

async fn worker_with_fallback_and_delay(
    role: Role,
    name: &str,
    bootstrap: Option<TcpListener>,
    local_encode_fallback: bool,
    gen_delay: Duration,
) -> u16 {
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
        gen_delay,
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
        Value::String(capability_with_local_fallback(
            name,
            bootstrap_port,
            local_encode_fallback,
        )),
    );
    if role == Role::Encode || (role == Role::Prefill && local_encode_fallback) {
        info.insert("mm_processor".to_owned(), json!("smg"));
        info.insert("mm_media_ref_schemes".to_owned(), json!("http,https,data"));
    }
    if role != Role::Encode {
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

struct AbortableProxy {
    port: u16,
    fail: Arc<AtomicBool>,
    ok_accepts: Arc<AtomicUsize>,
    failed_accepts: Arc<AtomicUsize>,
    epoch_tx: watch::Sender<u64>,
}

impl AbortableProxy {
    #[expect(
        clippy::disallowed_methods,
        reason = "ephemeral test TCP proxy dropped at test end"
    )]
    async fn start(backend_port: u16) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind proxy port");
        let port = listener.local_addr().expect("proxy addr").port();
        let fail = Arc::new(AtomicBool::new(false));
        let ok_accepts = Arc::new(AtomicUsize::new(0));
        let failed_accepts = Arc::new(AtomicUsize::new(0));
        let (epoch_tx, epoch_rx) = watch::channel(0u64);
        let fail_accept = Arc::clone(&fail);
        let ok_accepts_task = Arc::clone(&ok_accepts);
        let failed_accepts_task = Arc::clone(&failed_accepts);
        tokio::spawn(async move {
            while let Ok((inbound, _)) = listener.accept().await {
                if fail_accept.load(Ordering::Acquire) {
                    failed_accepts_task.fetch_add(1, Ordering::Relaxed);
                    drop(inbound);
                    continue;
                }
                ok_accepts_task.fetch_add(1, Ordering::Relaxed);
                let mut inbound = inbound;
                let fail_conn = Arc::clone(&fail_accept);
                let mut rx = epoch_rx.clone();
                let seen_epoch = *rx.borrow_and_update();
                tokio::spawn(async move {
                    let Ok(mut outbound) =
                        tokio::net::TcpStream::connect(("127.0.0.1", backend_port)).await
                    else {
                        return;
                    };
                    if fail_conn.load(Ordering::Acquire) || *rx.borrow() != seen_epoch {
                        return;
                    }
                    tokio::select! {
                        _ = copy_bidirectional(&mut inbound, &mut outbound) => {},
                        _ = rx.changed() => {},
                    }
                });
            }
        });
        Self {
            port,
            fail,
            ok_accepts,
            failed_accepts,
            epoch_tx,
        }
    }

    fn set_failing(&self, failing: bool) {
        self.fail.store(failing, Ordering::Release);
        let next = self.epoch_tx.borrow().wrapping_add(1);
        let _ = self.epoch_tx.send(next);
    }

    fn reset_failed_accepts(&self) {
        self.ok_accepts.store(0, Ordering::Release);
        self.failed_accepts.store(0, Ordering::Release);
    }

    fn ok_accepts(&self) -> usize {
        self.ok_accepts.load(Ordering::Acquire)
    }

    fn failed_accepts(&self) -> usize {
        self.failed_accepts.load(Ordering::Acquire)
    }
}

async fn setup_epd_test_app_multi_prefill(
    encode_urls: Vec<String>,
    prefills: Vec<(u16, u16)>,
    decode_port: u16,
    grand_central: bool,
) -> (
    Arc<smg::app_context::AppContext>,
    Box<dyn RouterTrait>,
    tempfile::TempDir,
) {
    let url = |port: u16| format!("grpc://127.0.0.1:{port}");
    let expected_workers = encode_urls.len() + prefills.len() + 1;
    let config = grpc_router_config()
        .mode(RoutingMode::EncodePrefillDecode {
            encode_urls: encode_urls.into_iter().map(|u| (u, None)).collect(),
            prefill_urls: prefills
                .into_iter()
                .map(|(p, bootstrap)| (url(p), Some(bootstrap)))
                .collect(),
            decode_urls: vec![url(decode_port)],
            encode_policy: Some(smg::config::PolicyConfig::RoundRobin),
            prefill_policy: None,
            decode_policy: None,
        })
        .round_robin_policy()
        .grand_central(grand_central)
        .mm_processing(Some(MmProcessingMode::Worker))
        .startup_worker_runtime_type(Some(RuntimeType::Sglang))
        .worker_startup_timeout_secs(60)
        .worker_startup_check_interval_secs(1)
        .build_unchecked();
    let source = tempfile::tempdir().expect("temp model dir");
    std::fs::write(
        source.path().join("config.json"),
        r#"{"model_type":"qwen2_vl","image_token_id":151655,"video_token_id":151656}"#,
    )
    .expect("write config.json");
    let tokenizers = Arc::new(TokenizerRegistry::new());
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(
        MockTokenizer::new()
            .with_tokens(&[("<|image_pad|>", 151655), ("<|video_pad|>", 151656)])
            .with_content_format(ChatTemplateContentFormat::OpenAI)
            .with_chat_template(CHAT_TEMPLATE)
            .expect("chat template"),
    );
    tokenizers
        .load(
            "prepared-input-test-tokenizer",
            MODEL,
            &source.path().to_string_lossy(),
            || async move { Ok(tokenizer) },
        )
        .await
        .expect("load tokenizer");
    let mut context_config = config.clone();
    context_config.health_check.disable_health_check = true;
    let app_context =
        common::create_test_context_with_tokenizer_registry(context_config, tokenizers).await;
    app_context
        .worker_job_queue
        .get()
        .expect("job queue")
        .submit(Job::InitializeWorkersFromConfig {
            router_config: Box::new(config),
        })
        .await
        .expect("submit startup");
    let started = Instant::now();
    while app_context
        .worker_registry
        .get_all()
        .iter()
        .filter(|worker| worker.is_healthy())
        .count()
        < expected_workers
    {
        assert!(started.elapsed() < REGISTRATION_BOUND);
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let router = grpc_router(&app_context, Vec::new()).await;
    (app_context, router, source)
}

async fn setup_epd_test_app(
    encode_urls: Vec<String>,
    prefill_port: u16,
    bootstrap: u16,
    decode_port: u16,
    grand_central: bool,
) -> (
    Arc<smg::app_context::AppContext>,
    Box<dyn RouterTrait>,
    tempfile::TempDir,
) {
    setup_epd_test_app_multi_prefill(
        encode_urls,
        vec![(prefill_port, bootstrap)],
        decode_port,
        grand_central,
    )
    .await
}

async fn chat_with_metrics(
    router: &dyn RouterTrait,
    content: Value,
    n: u32,
) -> (http::StatusCode, Value, String) {
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let tenant = TenantRequestMeta::new(TenantKey::new("pd-prepared-input-test-tenant"));
    let request = serde_json::from_value(json!({
        "model": MODEL,
        "messages": [{"role": "user", "content": content}],
        "max_completion_tokens": 8,
        "n": n,
        "stream": false,
    }))
    .expect("chat request");
    let fut = router.route_chat(None, &tenant, Arc::new(request), MODEL);
    let mut fut = pin!(fut);
    let response =
        poll_fn(|cx| metrics::with_local_recorder(&recorder, || fut.as_mut().poll(cx))).await;
    let status = response.status();
    let bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
        .await
        .expect("response body");
    (
        status,
        serde_json::from_slice(&bytes).unwrap_or_default(),
        recorder.handle().render(),
    )
}

async fn chat_with_n(
    router: &dyn RouterTrait,
    content: Value,
    n: u32,
) -> (http::StatusCode, Value) {
    let tenant = TenantRequestMeta::new(TenantKey::new("pd-prepared-input-test-tenant"));
    let request = serde_json::from_value(json!({
        "model": MODEL,
        "messages": [{"role": "user", "content": content}],
        "max_completion_tokens": 8,
        "n": n,
        "stream": false,
    }))
    .expect("chat request");
    let response = router
        .route_chat(None, &tenant, Arc::new(request), MODEL)
        .await;
    let status = response.status();
    let bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
        .await
        .expect("response body");
    (status, serde_json::from_slice(&bytes).unwrap_or_default())
}

#[tokio::test]
async fn prepared_input_selection_fallback_and_readiness_classic_and_grand_central() {
    for grand_central in [false, true] {
        // Case A: P WITHOUT `local_encode_fallback` and E down -> readiness 503, text 200, mm 503.
        let b1 = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let b1_port = b1.local_addr().unwrap().port();
        let e_plain = worker(Role::Encode, "encoder", None).await;
        let p_plain = worker_with_fallback(Role::Prefill, "prefill", Some(b1), false).await;
        let d_plain = worker(Role::Decode, "decode", None).await;
        let (app_plain, router_plain, _plain_dir) = setup_epd_test_app(
            vec![format!("grpc://127.0.0.1:{e_plain}")],
            p_plain,
            b1_port,
            d_plain,
            grand_central,
        )
        .await;
        let e_id = app_plain
            .worker_registry
            .get_id_by_url(&format!("grpc://127.0.0.1:{e_plain}"))
            .unwrap();
        app_plain
            .worker_registry
            .transition_status(&e_id, WorkerStatus::NotReady);
        let probe_plain = ProbeState::new(app_plain.inflight_tracker.clone());
        probe_plain.recompute(
            &app_plain.worker_registry,
            &app_plain.tokenizer_registry,
            &app_plain.router_config,
        );
        assert_eq!(
            probe_plain.readiness_response().status(),
            http::StatusCode::SERVICE_UNAVAILABLE,
            "non-fallback P with E down must stay 503 (gc={grand_central})"
        );
        let (status, _) = chat(router_plain.as_ref(), json!("Pure text passes without E.")).await;
        assert_eq!(status, http::StatusCode::OK);
        let (status, _) = chat(
            router_plain.as_ref(),
            json!([
                {"type": "text", "text": "Need encode"},
                {"type": "image_url", "image_url": {"url": IMAGE}}
            ]),
        )
        .await;
        assert_eq!(status, http::StatusCode::SERVICE_UNAVAILABLE);

        // Case B: P WITH `local_encode_fallback` and E down -> readiness 200 degraded,
        // text + multimodal + detail image + n>1 fanout all succeed on P local encode, then recover.
        let b2 = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let b2_port = b2.local_addr().unwrap().port();
        let e = worker(Role::Encode, "encoder", None).await;
        let p = worker_with_fallback(Role::Prefill, "prefill", Some(b2), true).await;
        let d = worker(Role::Decode, "decode", None).await;
        let (app, router, _fallback_dir) = setup_epd_test_app(
            vec![format!("grpc://127.0.0.1:{e}")],
            p,
            b2_port,
            d,
            grand_central,
        )
        .await;
        let ports = [e, p, d];
        let before = ports.map(counted);

        let e_id = app
            .worker_registry
            .get_id_by_url(&format!("grpc://127.0.0.1:{e}"))
            .unwrap();
        app.worker_registry
            .transition_status(&e_id, WorkerStatus::NotReady);
        let probe = ProbeState::new(app.inflight_tracker.clone());
        probe.recompute(
            &app.worker_registry,
            &app.tokenizer_registry,
            &app.router_config,
        );
        assert_eq!(probe.readiness_response().status(), http::StatusCode::OK);
        assert_eq!(
            probe.readiness().degraded_mode,
            Some("local_encode_fallback")
        );

        let (status, _) = chat(router.as_ref(), json!("Text while E down")).await;
        assert_eq!(status, http::StatusCode::OK);
        let (status, _, metrics_text) = chat_with_metrics(
            router.as_ref(),
            json!([
                {"type": "text", "text": "Image fallback"},
                {"type": "image_url", "image_url": {"url": IMAGE, "detail": "high"}}
            ]),
            1,
        )
        .await;
        assert_eq!(status, http::StatusCode::OK);
        assert!(
            metrics_text.contains("smg_epd_encode_fallback_total")
                && metrics_text.contains("stage=\"selection\""),
            "expected selection fallback metric in:\n{metrics_text}"
        );
        let (status, body) = chat_with_n(
            router.as_ref(),
            json!([
                {"type": "text", "text": "Fanout fallback"},
                {"type": "image_url", "image_url": {"url": IMAGE}}
            ]),
            2,
        )
        .await;
        assert_eq!(status, http::StatusCode::OK, "n>1 fallback: {body}");
        assert_eq!(body["choices"].as_array().map(|c| c.len()), Some(2));
        // E received 0 encodes; P served 1 (text) + 1 (mm) + 2 (n=2 fanout) = 4 requests.
        assert_eq!(counted_since(ports, before), [[0, 0], [4, 0], [4, 0]]);

        // Recover E: readiness clears degraded_mode and multimodal routes back to E.
        app.worker_registry
            .transition_status(&e_id, WorkerStatus::Ready);
        probe.recompute(
            &app.worker_registry,
            &app.tokenizer_registry,
            &app.router_config,
        );
        assert!(probe.readiness().degraded_mode.is_none());
        let (status, _) = chat(
            router.as_ref(),
            json!([
                {"type": "text", "text": "Back on E"},
                {"type": "image_url", "image_url": {"url": IMAGE}}
            ]),
        )
        .await;
        assert_eq!(status, http::StatusCode::OK);
        assert_eq!(counted_since(ports, before), [[0, 1], [5, 0], [5, 0]]);
    }
}

#[tokio::test]
async fn prepared_input_execution_two_stage_failover_classic_and_grand_central() {
    for grand_central in [false, true] {
        // Stage 1: E1 + E2 + P(fallback) + D. E1 fails in execution (health still Ready)
        // -> single request switches to E2 and succeeds with 0 client errors.
        let b1 = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let b1_port = b1.local_addr().unwrap().port();
        let e1_backend = worker(Role::Encode, "encoder", None).await;
        let e2_backend = worker(Role::Encode, "encoder", None).await;
        let e1_proxy = AbortableProxy::start(e1_backend).await;
        let e2_proxy = AbortableProxy::start(e2_backend).await;
        let p = worker_with_fallback_and_delay(
            Role::Prefill,
            "prefill",
            Some(b1),
            true,
            Duration::from_millis(25),
        )
        .await;
        let d = worker(Role::Decode, "decode", None).await;
        let (_app, router, _exec_dir) = setup_epd_test_app(
            vec![
                format!("grpc://127.0.0.1:{}", e1_proxy.port),
                format!("grpc://127.0.0.1:{}", e2_proxy.port),
            ],
            p,
            b1_port,
            d,
            grand_central,
        )
        .await;

        let e2_before = counted(e2_backend);
        e1_proxy.set_failing(true);
        e1_proxy.reset_failed_accepts();
        e2_proxy.reset_failed_accepts();
        // With 2 encoders under round_robin, 2 requests guarantee hitting e1_proxy and exercising Stage 1 failover.
        for turn in 0..2 {
            let (status, body, stage1_metrics) = chat_with_metrics(
                router.as_ref(),
                json!([
                    {"type": "text", "text": "Failover E1->E2"},
                    {"type": "image_url", "image_url": {"url": IMAGE}}
                ]),
                1,
            )
            .await;
            assert_eq!(
                status,
                http::StatusCode::OK,
                "stage 1 failover turn {turn} (gc={grand_central}): {body}"
            );
            assert!(
                !stage1_metrics.contains("smg_epd_encode_fallback_total"),
                "Stage 1 with healthy E2 must not fall back to P local encode: {stage1_metrics}"
            );
        }
        assert!(
            e2_proxy.ok_accepts() > 0 || counted(e2_backend)[1] > e2_before[1],
            "Stage 1 failover must route encodes through healthy E2 (gc={grand_central})"
        );

        // Stage 2: Kill E2 as well while E1+E2 are still marked Ready -> falls back in-request to P local encode
        // for both n=1 and n=2 fanout, and succeeds cleanly when E2 recovers afterwards.
        e2_proxy.set_failing(true);
        let p_before = counted(p);
        let e2_stage2_before = counted(e2_backend);
        let (status, _, exec_metrics) = chat_with_metrics(
            router.as_ref(),
            json!([
                {"type": "text", "text": "All E down -> P fallback"},
                {"type": "image_url", "image_url": {"url": IMAGE}}
            ]),
            1,
        )
        .await;
        assert_eq!(status, http::StatusCode::OK);
        assert!(
            exec_metrics.contains("smg_epd_encode_fallback_total")
                && exec_metrics.contains("stage=\"execution\""),
            "expected execution fallback metric in:\n{exec_metrics}"
        );
        let (status, body) = chat_with_n(
            router.as_ref(),
            json!([
                {"type": "text", "text": "All E down fanout -> P fallback"},
                {"type": "image_url", "image_url": {"url": IMAGE}}
            ]),
            2,
        )
        .await;
        assert_eq!(status, http::StatusCode::OK, "stage 2 n=2 fallback: {body}");
        assert_eq!(body["choices"].as_array().map(|c| c.len()), Some(2));
        // Concurrent pre-abort PD dispatch on the failed E attempts may also touch P before
        // Stage 2 succeeds, so total P starts is >= 3 while E2 backend sees 0 encodes.
        assert!(counted(p)[0] - p_before[0] >= 3);
        assert_eq!(counted(e2_backend)[1] - e2_stage2_before[1], 0);

        // Re-enable E2 -> healthy E takes subsequent multimodal requests again.
        e2_proxy.set_failing(false);
        let e2_recovered_before = counted(e2_backend);
        let (status, _) = chat(
            router.as_ref(),
            json!([
                {"type": "text", "text": "Recovered E2"},
                {"type": "image_url", "image_url": {"url": IMAGE}}
            ]),
        )
        .await;
        assert_eq!(status, http::StatusCode::OK);
        assert_eq!(counted(e2_backend)[1] - e2_recovered_before[1], 1);
    }
}

#[tokio::test]
async fn prepared_input_three_encoders_capped_retry_and_mixed_prefill_pool_video_url() {
    for grand_central in [false, true] {
        // 3 failing encoders + [P_plain (no local fallback), P_fallback] + D.
        // Verifies: (1) execution failover tries at most 1 other E (never hitting the 3rd E)
        // before entering Stage 2; (2) Stage 2 re-selects away from P_plain onto P_fallback;
        // (3) video_url works through Stage 2 fallback.
        let b_plain = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let b_plain_port = b_plain.local_addr().unwrap().port();
        let b_fb = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let b_fb_port = b_fb.local_addr().unwrap().port();
        let e1_b = worker(Role::Encode, "encoder", None).await;
        let e2_b = worker(Role::Encode, "encoder", None).await;
        let e3_b = worker(Role::Encode, "encoder", None).await;
        let e1 = AbortableProxy::start(e1_b).await;
        let e2 = AbortableProxy::start(e2_b).await;
        let e3 = AbortableProxy::start(e3_b).await;
        let p_plain = worker_with_fallback(Role::Prefill, "prefill", Some(b_plain), false).await;
        let p_fb = worker_with_fallback(Role::Prefill, "prefill", Some(b_fb), true).await;
        let d = worker(Role::Decode, "decode", None).await;
        let (_app, router, _dir) = setup_epd_test_app_multi_prefill(
            vec![
                format!("grpc://127.0.0.1:{}", e1.port),
                format!("grpc://127.0.0.1:{}", e2.port),
                format!("grpc://127.0.0.1:{}", e3.port),
            ],
            vec![(p_plain, b_plain_port), (p_fb, b_fb_port)],
            d,
            grand_central,
        )
        .await;

        e1.set_failing(true);
        e2.set_failing(true);
        e3.set_failing(true);

        // Run 2 requests so initial round-robin would land on different prefills (P_plain vs P_fb).
        for turn in 0..2 {
            e1.reset_failed_accepts();
            e2.reset_failed_accepts();
            e3.reset_failed_accepts();
            let p_fb_before = counted(p_fb);
            let (status, body) = chat(
                router.as_ref(),
                json!([
                    {"type": "text", "text": format!("Mixed prefill + 3-E cap turn {turn}")},
                    {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAA"}}
                ]),
            )
            .await;
            assert_eq!(
                status,
                http::StatusCode::OK,
                "turn {turn} (gc={grand_central}): {body}"
            );
            assert!(
                counted(p_fb)[0] > p_fb_before[0],
                "Stage 2 must land on P_fallback (gc={grand_central})"
            );
            let proxies_touched = [
                e1.failed_accepts(),
                e2.failed_accepts(),
                e3.failed_accepts(),
            ]
            .into_iter()
            .filter(|&count| count > 0)
            .count();
            assert!(
                proxies_touched <= 2,
                "Expected at most 1 E retry (<= 2 encoders touched), touched {proxies_touched}"
            );
        }
    }
}

#[tokio::test]
async fn prepared_input_encode_failure_without_local_fallback_preserves_502() {
    for grand_central in [false, true] {
        // E1 fails in execution when P does NOT enable `local_encode_fallback`:
        // must preserve the original 502 `encode_dispatch_failed` instead of turning
        // into a 503 `no_available_workers` P/D pool refusal.
        let b = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let b_port = b.local_addr().unwrap().port();
        let e1_backend = worker(Role::Encode, "encoder", None).await;
        let e1_proxy = AbortableProxy::start(e1_backend).await;
        let p = worker_with_fallback(Role::Prefill, "prefill", Some(b), false).await;
        let d = worker(Role::Decode, "decode", None).await;
        let (_app, router, _dir) = setup_epd_test_app(
            vec![format!("grpc://127.0.0.1:{}", e1_proxy.port)],
            p,
            b_port,
            d,
            grand_central,
        )
        .await;

        e1_proxy.set_failing(true);
        let (status, body) = chat(
            router.as_ref(),
            json!([
                {"type": "text", "text": "No fallback P when E fails"},
                {"type": "image_url", "image_url": {"url": IMAGE}}
            ]),
        )
        .await;
        assert_eq!(
            status,
            http::StatusCode::BAD_GATEWAY,
            "expected 502 encode_dispatch_failed (gc={grand_central}): {body}"
        );
        assert_eq!(
            body["error"]["code"], "encode_dispatch_failed",
            "expected encode_dispatch_failed (gc={grand_central}): {body}"
        );
    }
}
