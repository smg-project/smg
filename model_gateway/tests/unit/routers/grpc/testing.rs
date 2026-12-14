//! Test support of the gRPC router: the `AppContext` a test constructs its
//! router over, with the components `GrpcRouter::new` needs (the parser
//! factories always; an initialized MCP orchestrator, which the Responses
//! contexts of the regular and the disaggregated modes read), and the
//! labelled worker selection the stages' tests read a decode worker's
//! labels from, the format a processor's tests assign to a response,
//! and the model directory a media test registers its tokenizer from, so
//! that the model's config is not looked up on the model hub.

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
use smg_worker::identity::basic::WorkerType;

use crate::{
    app_context::AppContext,
    config::{PolicyConfig, RouterConfig, RouterConfigBuilder, RoutingMode},
    policies::PolicyRegistry,
    routers::{
        common::snapshot::WorkerRegistry,
        grpc::{
            backend_client::BasicWorkerBuilder,
            context::WorkerSelection,
            regular::symphony::{Asks, Assignment},
        },
    },
    server::http_client,
};

/// Minimal `AppContext` for constructing a gRPC router in `mode`. Regular and
/// PD both serve /v1/responses, so the MCP orchestrator must be initialized.
pub(crate) async fn grpc_ctx(mode: RoutingMode) -> Arc<AppContext> {
    grpc_ctx_with_tool_parser(mode, None).await
}

/// [`grpc_ctx`] with a tool-call format for models without worker overrides.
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

/// The gRPC router configuration the tests start from: `mode` over the gRPC
/// connection mode, the random policy, the HTTP request bound at 60 s and the
/// gRPC one at its default.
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

/// The initialized MCP orchestrator every test context carries: PD serves
/// /v1/responses, which needs it. Awaited before the configuration is built,
/// so no context future holds a `RouterConfig` across the await.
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

/// Minimal `AppContext` over `config` for constructing a gRPC router.
pub(crate) fn grpc_ctx_from(
    config: &RouterConfig,
    mcp_orchestrator: Arc<OnceLock<Arc<McpOrchestrator>>>,
) -> Arc<AppContext> {
    grpc_ctx_over_stores(
        config,
        mcp_orchestrator,
        Arc::new(MemoryResponseStorage::new()),
        Arc::new(MemoryConversationStorage::new()),
        Arc::new(MemoryConversationItemStorage::new()),
    )
}

/// [`grpc_ctx_from`] over the given stores: a test that reads what reaches
/// the store hands in its own (hooked) ones.
pub(crate) fn grpc_ctx_over_stores(
    config: &RouterConfig,
    mcp_orchestrator: Arc<OnceLock<Arc<McpOrchestrator>>>,
    response_storage: Arc<dyn ResponseStorage>,
    conversation_storage: Arc<dyn ConversationStorage>,
    conversation_item_storage: Arc<dyn ConversationItemStorage>,
) -> Arc<AppContext> {
    Arc::new(
        AppContext::builder()
            .router_config(config.clone())
            .client(http_client())
            .tokenizer_registry(Arc::new(TokenizerRegistry::new()))
            .worker_registry(Arc::new(WorkerRegistry::new()))
            .policy_registry(Arc::new(PolicyRegistry::new(config.policy.clone())))
            .response_storage(response_storage)
            .conversation_storage(conversation_storage)
            .conversation_item_storage(conversation_item_storage)
            .worker_job_queue(Arc::new(OnceLock::new()))
            .workflow_engines(Arc::new(OnceLock::new()))
            .mcp_orchestrator(mcp_orchestrator)
            .build()
            .expect("app context"),
    )
}

/// One regular gRPC worker carrying `labels`, as the selection a stage or a
/// parser utility reads the decode worker's labels from.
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

/// Assign the format and replayed prompt to a response in tests that call
/// the response processor directly, bypassing request preparation.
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

/// A chat tool declaration named `name`, with an empty object schema: what
/// the tool-reading tests put in a request's or a message's `tools`.
pub(crate) fn tool(name: &str) -> Value {
    json!({
        "type": "function",
        "function": {"name": name, "parameters": {"type": "object", "properties": {}}}
    })
}

/// The threads a [`ThreadRecordingTokenizer`]'s encodes and decodes ran on,
/// in order.
pub(crate) type ThreadRecord = Arc<Mutex<Vec<ThreadId>>>;

/// The mock tokenizer behind a record of the thread each of its encodes and
/// decodes ran on: the probe of the offload policy, under which an input
/// below the bound runs on the calling thread and one at or above it on the
/// blocking pool.
pub(crate) struct ThreadRecordingTokenizer {
    inner: MockTokenizer,
    ran_on: ThreadRecord,
}

/// A [`ThreadRecordingTokenizer`] over the plain mock, with its record.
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

/// Bytes the current thread allocated while `f` ran: the allocator's own
/// per-thread counter, read before and after (frees do not subtract). The
/// lib's test binary runs under that allocator (`lib.rs`) wherever the
/// executable does.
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

/// A model directory whose `config.json` is no JSON. A tokenizer registered
/// from it keeps the media path's lookup of the model's config on this
/// disk, where it fails as an unreadable checkpoint does; a directory with no
/// `config.json` in it is a model whose configuration is found nowhere, and
/// answers as one. The directory is gone once dropped: a test
/// holds it while its requests run.
pub(crate) fn unreadable_model_dir() -> tempfile::TempDir {
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(dir.path().join("config.json"), "no model configuration").expect("config.json");
    dir
}
