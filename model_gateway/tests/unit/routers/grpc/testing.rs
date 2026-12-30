use std::{
    sync::{Arc, Mutex, OnceLock},
    thread::{self, ThreadId},
};

use llm_tokenizer::{
    registry::TokenizerRegistry,
    traits::{Decoder, Encoder, Encoding, SpecialTokens, Tokenizer},
    MockTokenizer,
};
use serde_json::{json, Value};
use smg_data_connector::{
    ConversationItemStorage, ConversationStorage, MemoryConversationItemStorage,
    MemoryConversationStorage, MemoryResponseStorage, ResponseStorage,
};
use smg_mcp::{McpConfig, McpOrchestrator};
use smg_worker::{identity::basic::WorkerType, test_support::RefusedAddress};

use crate::{
    app_context::AppContext,
    config::{PolicyConfig, RouterConfig, RouterConfigBuilder, RoutingMode},
    policies::PolicyRegistry,
    routers::{
        common::{placement::hold::placing_by, snapshot::WorkerRegistry},
        grpc::{
            backend_client::BasicWorkerBuilder,
            context::WorkerSelection,
            regular::symphony::{Asks, Assignment},
        },
    },
    server::http_client,
};

pub(crate) async fn grpc_ctx(mode: RoutingMode) -> Arc<AppContext> {
    grpc_ctx_with_tool_parser(mode, None).await
}

pub(crate) async fn grpc_ctx_with_tool_parser(
    mode: RoutingMode,
    tool_parser: Option<&str>,
) -> Arc<AppContext> {
    let mcp_orchestrator = mcp_orchestrator().await;
    let mut builder = grpc_config(mode);
    if let Some(name) = tool_parser {
        builder = builder.tool_call_parser(name);
    }
    grpc_ctx_from(&builder.build_unchecked(), mcp_orchestrator)
}

pub(crate) fn grpc_config(mode: RoutingMode) -> RouterConfigBuilder {
    RouterConfig::builder()
        .mode(mode)
        .grpc_connection()
        .policy(PolicyConfig::Random)
        .host("127.0.0.1")
        .port(3001)
        .max_payload_size(1024 * 1024)
        .request_timeout_secs(60)
        .worker_startup_timeout_secs(10)
        .worker_startup_check_interval_secs(1)
        .max_concurrent_requests(64)
        .queue_timeout_secs(60)
}

/// Await this before building the config so the context future holds no `RouterConfig` across it.
pub(crate) async fn mcp_orchestrator() -> Arc<OnceLock<Arc<McpOrchestrator>>> {
    let mcp_orchestrator = Arc::new(OnceLock::new());
    mcp_orchestrator
        .set(Arc::new(
            McpOrchestrator::new(McpConfig::default())
                .await
                .expect("mcp orchestrator"),
        ))
        .ok();
    mcp_orchestrator
}

pub(crate) fn grpc_ctx_from(
    config: &RouterConfig,
    mcp_orchestrator: Arc<OnceLock<Arc<McpOrchestrator>>>,
) -> Arc<AppContext> {
    let policies = |workers: &WorkerRegistry| placing_by(config, workers);
    grpc_ctx_placed_by(policies, config, mcp_orchestrator)
}

pub(crate) fn grpc_ctx_placed_by(
    policies: impl FnOnce(&WorkerRegistry) -> PolicyRegistry,
    config: &RouterConfig,
    mcp_orchestrator: Arc<OnceLock<Arc<McpOrchestrator>>>,
) -> Arc<AppContext> {
    grpc_ctx_over_stores(
        policies,
        config,
        mcp_orchestrator,
        Arc::new(MemoryResponseStorage::new()),
        Arc::new(MemoryConversationStorage::new()),
        Arc::new(MemoryConversationItemStorage::new()),
    )
}

pub(crate) fn grpc_ctx_over_stores(
    policies: impl FnOnce(&WorkerRegistry) -> PolicyRegistry,
    config: &RouterConfig,
    mcp_orchestrator: Arc<OnceLock<Arc<McpOrchestrator>>>,
    response_storage: Arc<dyn ResponseStorage>,
    conversation_storage: Arc<dyn ConversationStorage>,
    conversation_item_storage: Arc<dyn ConversationItemStorage>,
) -> Arc<AppContext> {
    let worker_registry = Arc::new(WorkerRegistry::new());
    let policies = policies(&worker_registry);
    Arc::new(
        AppContext::builder()
            .router_config(config.clone())
            .client(http_client())
            .tokenizer_registry(Arc::new(TokenizerRegistry::new()))
            .worker_registry(worker_registry)
            .policy_registry(Arc::new(policies))
            .response_storage(response_storage)
            .conversation_storage(conversation_storage)
            .conversation_item_storage(conversation_item_storage)
            .worker_job_queue(Arc::new(OnceLock::new()))
            .workflow_engines(Arc::default())
            .mcp_orchestrator(mcp_orchestrator)
            .build()
            .expect("app context"),
    )
}

pub(crate) fn worker(labels: &[(&str, &str)]) -> WorkerSelection {
    let mut builder =
        BasicWorkerBuilder::new("grpc://engine:50051").worker_type(WorkerType::Regular);
    for (key, value) in labels {
        builder = builder.label(*key, *value);
    }
    WorkerSelection::Single {
        worker: Arc::new(builder.build()).into(),
    }
}

pub(crate) fn output_assignment(
    asks: Asks<'_>,
    tool: Option<&str>,
    reasoning: Option<&str>,
    prompt: &str,
    forced_json: bool,
) -> Assignment {
    use crate::routers::grpc::{
        regular::symphony::{assign, template::Templates},
        utils::{ModelNames, Names},
    };
    let names = Names {
        table: None,
        tool: tool.map(str::to_owned),
        reasoning: reasoning.map(str::to_owned),
    };
    let schema = forced_json.then(|| ("json_schema".to_string(), "{}".to_string()));
    assign(
        &ModelNames::flagged(&names),
        asks,
        schema.as_ref(),
        prompt,
        &Templates::new(Arc::new(TokenizerRegistry::new())),
    )
    .expect("known response format")
}

/// A Jinja checkpoint that omits developer media only when a tools block is visible.
pub(crate) fn tools_message_tokenizer() -> Arc<dyn Tokenizer> {
    use llm_tokenizer::HuggingFaceTokenizer;

    const TOOLS_MESSAGE_TEMPLATE: &str = "{% if not thinking is defined %}{% set thinking = false %}{% endif %}{% for message in messages %}<|{{ message['role'] }}|>{% if message['content'] is string %}{{ message['content'] }}{% else %}{% for part in message['content'] %}{% if part['type'] == 'text' %}{{ part['text'] }}{% else %}<IMG>{% endif %}{% endfor %}{% endif %}{% endfor %}{% if add_generation_prompt %}<|assistant|>{% if not thinking %}</think>{% else %}<think>{% endif %}{% endif %}";

    let checkpoint = tempfile::tempdir().unwrap();
    let tokenizer_path = checkpoint.path().join("tokenizer.json");
    std::fs::write(
        &tokenizer_path,
        r#"{"version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
            "normalizer": null, "pre_tokenizer": {"type": "Whitespace"},
            "post_processor": null, "decoder": null,
            "model": {"type": "BPE", "vocab": {"hello": 0}, "merges": []}}"#,
    )
    .unwrap();
    std::fs::write(
        checkpoint.path().join("config.json"),
        r#"{"architectures": ["DeepseekV3ForCausalLM"], "model_type": "deepseek_v3"}"#,
    )
    .unwrap();
    std::fs::write(
        checkpoint.path().join("tokenizer_config.json"),
        json!({"chat_template": TOOLS_MESSAGE_TEMPLATE}).to_string(),
    )
    .unwrap();
    let tokenizer = HuggingFaceTokenizer::from_file(tokenizer_path.to_str().unwrap()).unwrap();
    Arc::new(tokenizer)
}

pub(crate) fn tool(name: &str) -> Value {
    json!({
        "type": "function",
        "function": {"name": name, "parameters": {"type": "object", "properties": {}}}
    })
}

pub(crate) type ThreadRecord = Arc<Mutex<Vec<ThreadId>>>;

pub(crate) struct ThreadRecordingTokenizer {
    inner: MockTokenizer,
    ran_on: ThreadRecord,
}

pub(crate) fn thread_recording_tokenizer() -> (Arc<dyn Tokenizer>, ThreadRecord) {
    let ran_on: ThreadRecord = Arc::new(Mutex::new(Vec::new()));
    let tokenizer = Arc::new(ThreadRecordingTokenizer {
        inner: MockTokenizer::new(),
        ran_on: ran_on.clone(),
    });
    (tokenizer, ran_on)
}

impl ThreadRecordingTokenizer {
    fn record(&self) {
        self.ran_on.lock().unwrap().push(thread::current().id());
    }
}

impl Encoder for ThreadRecordingTokenizer {
    fn encode(&self, input: &str, add_special_tokens: bool) -> anyhow::Result<Encoding> {
        self.record();
        self.inner.encode(input, add_special_tokens)
    }

    fn encode_batch(
        &self,
        inputs: &[&str],
        add_special_tokens: bool,
    ) -> anyhow::Result<Vec<Encoding>> {
        self.record();
        self.inner.encode_batch(inputs, add_special_tokens)
    }
}

impl Decoder for ThreadRecordingTokenizer {
    fn decode(&self, token_ids: &[u32], skip_special_tokens: bool) -> anyhow::Result<String> {
        self.record();
        self.inner.decode(token_ids, skip_special_tokens)
    }
}

impl Tokenizer for ThreadRecordingTokenizer {
    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }

    fn get_special_tokens(&self) -> &SpecialTokens {
        self.inner.get_special_tokens()
    }

    fn token_to_id(&self, token: &str) -> Option<u32> {
        self.inner.token_to_id(token)
    }

    fn id_to_token(&self, id: u32) -> Option<String> {
        self.inner.id_to_token(id)
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// Frees do not subtract.
#[cfg(all(
    feature = "jemalloc-stats",
    not(target_env = "msvc"),
    not(target_env = "musl")
))]
pub(crate) fn bytes_allocated_during(f: impl FnOnce()) -> u64 {
    let allocated = tikv_jemalloc_ctl::thread::allocatedp::read().expect("thread.allocatedp");
    let before = allocated.get();
    f();
    allocated.get() - before
}

/// Invalid JSON simulates an unreadable checkpoint; a missing file would mean no config was found.
/// Keep the directory alive until requests finish.
pub(crate) fn unreadable_model_dir() -> tempfile::TempDir {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(dir.path().join("config.json"), "no model configuration").expect("config.json");
    dir
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum PeerEnd {
    Dies,
    ResetsTheStream,
    RefusesByGoaway,
}

/// The address of a worker that ends its first call below gRPC, and takes no other connection.
#[expect(
    clippy::disallowed_methods,
    reason = "bounded test fixture; the task ends with the test"
)]
pub(crate) async fn peer_ending(end: PeerEnd) -> String {
    use smg_grpc_client::h2;

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a loopback port");
    let url = format!("grpc://{}", listener.local_addr().expect("its address"));
    tokio::spawn(async move {
        let (socket, _) = listener.accept().await.expect("a connection");
        let mut peer = h2::server::handshake(socket).await.expect("a handshake");
        if matches!(end, PeerEnd::RefusesByGoaway) {
            peer.abrupt_shutdown(h2::Reason::ENHANCE_YOUR_CALM);
        } else {
            let call = peer.accept().await.expect("a call");
            let (_request, mut answer) = call.expect("a request");
            if matches!(end, PeerEnd::Dies) {
                drop((answer, peer));
                return std::future::pending().await;
            }
            answer.send_reset(h2::Reason::CANCEL);
        }
        let _ = std::future::poll_fn(|cx| peer.poll_closed(cx)).await;
    });
    url
}

/// The status of a call whose worker ends it below gRPC.
pub(crate) async fn call_ended(end: PeerEnd) -> tonic::Status {
    let client = smg_grpc_client::VllmEngineClient::connect(&peer_ending(end).await).await;
    let answer = client.expect("a client").health_check().await;
    answer.expect_err("the peer ended it")
}

pub(crate) async fn call_refused() -> tonic::Status {
    let nobody = RefusedAddress::reserve();
    let dialed = smg_grpc_client::connect_channel(&format!("grpc://{}", nobody.addr())).await;
    tonic::Status::from_error(dialed.err().expect("nobody listens"))
}
