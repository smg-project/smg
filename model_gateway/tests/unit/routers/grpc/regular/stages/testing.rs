//! Test support for the regular stages: shared gateway components and a builder client on a mock
//! engine.

use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex,
};

use base64::{engine::general_purpose::STANDARD, Engine as _};
use llm_tokenizer::{
    chat_template::{ChatTemplateContentFormat, ChatTemplateParams},
    traits::{
        ChatTemplateOutput, Decoder, Encoder, Encoding, RendererCapabilities, SpecialTokens,
        Tokenizer,
    },
    MockTokenizer, TokenizerRegistry,
};
use openai_protocol::{
    chat::ChatCompletionRequest,
    model_card::ModelCard,
    worker::{HealthCheckConfig, MmProcessingMode},
};
use smg_grpc_client::{vllm_proto, VllmEngineClient};
use smg_worker::identity::basic::{ConnectionMode, RuntimeType, WorkerType};
use tokio::task::JoinHandle;

use crate::routers::{
    common::snapshot::WorkerRegistry,
    grpc::{
        backend_client::{BackendClient, BasicWorkerBuilder},
        client::GrpcClient,
        common::stages::helpers::{IdStamp, SamplingBaseline, ToolConstraintStamp},
        context::{
            AttemptStamp, ExecutionPlan, PreparationOutput, RequestContext, SharedComponents,
        },
        multimodal::{MultimodalComponents, MultimodalConfigRegistry, MultimodalSettings},
        proto_wrapper::{ProtoGenerateRequest, ProtoRequest},
        regular::{stages::chat::ChatPreparationStage, symphony::template::Templates},
        test_engine::mock_engine,
        utils::ParserResolver,
    },
};

pub(crate) fn components_over(
    tokenizer_registry: Arc<TokenizerRegistry>,
    worker_registry: Arc<WorkerRegistry>,
) -> Arc<SharedComponents> {
    Arc::new(SharedComponents {
        templates: Arc::new(Templates::new(Arc::clone(&tokenizer_registry))),
        tokenizer_registry,
        worker_registry,

        parser_resolver: ParserResolver::disabled(),
        multimodal: None,
        tokenizer_autoload: true,
        tokenizer_load_failures: Arc::default(),
    })
}

pub(crate) fn components() -> Arc<SharedComponents> {
    components_over(
        Arc::new(TokenizerRegistry::new()),
        Arc::new(WorkerRegistry::new()),
    )
}

pub(crate) async fn components_forwarding_media_of(
    model: &str,
    tokenizer: Arc<dyn Tokenizer>,
) -> (tempfile::TempDir, Arc<SharedComponents>) {
    let dir = tempfile::tempdir().expect("a config directory");
    std::fs::write(
        dir.path().join("config.json"),
        r#"{"model_type": "llama", "architectures": ["LlamaForCausalLM"]}"#,
    )
    .expect("write the config");
    let source = dir.path().to_str().expect("a utf-8 path");
    let tokenizer_registry = Arc::new(TokenizerRegistry::new());
    tokenizer_registry
        .load(model, model, source, || async move { Ok(tokenizer) })
        .await
        .expect("register the tokenizer");
    let mut multimodal = MultimodalComponents::new(
        Arc::new(MultimodalConfigRegistry::new()),
        None,
        None,
        &MultimodalSettings::default(),
    )
    .expect("multimodal components");
    multimodal.processing = MmProcessingMode::Worker;
    let components = Arc::into_inner(components_over(
        tokenizer_registry,
        Arc::new(WorkerRegistry::new()),
    ))
    .expect("the only handle");
    let components = SharedComponents {
        multimodal: Some(Arc::new(multimodal)),
        ..components
    };
    (dir, Arc::new(components))
}

/// The prompt the chat preparation renders for `request` over a chat template
/// that writes the reasoning effort it is handed and nothing else, served by
/// one worker whose card reports the model type `model_type`, the names of the
/// model read from its workers as the gateway reads them.
pub(crate) async fn effort_prompt_of(request: ChatCompletionRequest, model_type: &str) -> String {
    let tokenizer = MockTokenizer::new()
        .with_chat_template("{{ reasoning_effort }}")
        .expect("a chat template");
    let model = request.model.clone();
    let (_dir, mut components) = components_forwarding_media_of(&model, Arc::new(tokenizer)).await;
    let workers = Arc::clone(&components.worker_registry);
    workers.register(Arc::new(
        BasicWorkerBuilder::new("grpc://engine:50051")
            .model(ModelCard::new(&model).with_hf_model_type(model_type))
            .worker_type(WorkerType::Regular)
            .build(),
    ));
    Arc::get_mut(&mut components)
        .expect("not shared yet")
        .parser_resolver = ParserResolver::with_flags(workers, None, None);
    let mut ctx = RequestContext::for_chat(Arc::new(request), None, model, components);
    assert!(
        ChatPreparationStage::new(&[])
            .prepare(&mut ctx)
            .await
            .is_ok(),
        "the stage takes the request"
    );
    match ctx.state.preparation {
        Some(PreparationOutput::Chat {
            processed_messages, ..
        }) => processed_messages.text,
        _ => panic!("a chat preparation"),
    }
}

pub(crate) async fn mock_backend_client(model_id: &str) -> (BackendClient, JoinHandle<()>) {
    let (url, engine) = mock_engine(model_id).await;
    let client = VllmEngineClient::connect(&url)
        .await
        .expect("connect the mock engine");
    (BackendClient::Grpc(GrpcClient::Vllm(client)), engine)
}

pub(crate) const FORCED_CALL_TAG: &str = r#"{"type":"structural_tag","format":{"type":"triggered_tags","triggers":["<tool_call>"],"tags":[]}}"#;

pub(crate) fn assert_fixed_request_plan(
    plan: &ExecutionPlan,
    stamp: &AttemptStamp,
    prefix: &'static str,
) {
    let ExecutionPlan::Single(ProtoRequest::Generate(request)) = plan else {
        panic!("a single generate plan")
    };
    assert_eq!(request.structural_tag(), Some(FORCED_CALL_TAG));
    let ProtoGenerateRequest::Vllm(request) = request else {
        panic!("the mock engine's wire")
    };
    let minted = request
        .request_id
        .strip_prefix(prefix)
        .expect("the id minted under the prefix");
    uuid::Uuid::parse_str(minted).expect("a uuid after the prefix");
    let Some(vllm_proto::generate_request::Input::Tokenized(tokenized)) = request.input.as_ref()
    else {
        panic!("the ids are the prompt")
    };
    assert_eq!(tokenized.input_ids, [1, 2, 3]);
    assert_eq!(
        tokenized.original_text, "",
        "no media: the text stays off the wire"
    );
    let params = request.sampling_params.as_ref().expect("sampling params");
    assert_eq!(
        (params.temperature, params.max_tokens),
        (Some(0.5), Some(7))
    );

    assert!(matches!(stamp.id, IdStamp::Minted { prefix: minted } if minted == prefix));
    assert_eq!(
        format!("{:?}", stamp.sampling_mask),
        "Some(SamplingDefaultsMask { temperature: false, top_p: true, top_k: true, min_p: true, repetition_penalty: true })"
    );
    assert!(matches!(
        stamp.sampling_baseline,
        Some(SamplingBaseline::Vllm(_))
    ));
    assert!(!stamp.inject_pd_metadata);
    let Some(ToolConstraintStamp::Fixed {
        tag, first_token, ..
    }) = &stamp.tool_constraint
    else {
        panic!("the unshaped constraint on the stamp")
    };
    assert_eq!(tag, FORCED_CALL_TAG);
    assert!(!first_token);
}

pub(crate) struct SwappingTokenizer {
    inner: MockTokenizer,
    on_first_capabilities: Mutex<Option<Box<dyn FnOnce() + Send>>>,
}

impl SwappingTokenizer {
    pub(crate) fn new(
        inner: MockTokenizer,
        on_first_capabilities: impl FnOnce() + Send + 'static,
    ) -> Self {
        Self {
            inner,
            on_first_capabilities: Mutex::new(Some(Box::new(on_first_capabilities))),
        }
    }
}

impl Encoder for SwappingTokenizer {
    fn encode(&self, input: &str, add_special_tokens: bool) -> anyhow::Result<Encoding> {
        self.inner.encode(input, add_special_tokens)
    }

    fn encode_batch(
        &self,
        inputs: &[&str],
        add_special_tokens: bool,
    ) -> anyhow::Result<Vec<Encoding>> {
        self.inner.encode_batch(inputs, add_special_tokens)
    }
}

impl Decoder for SwappingTokenizer {
    fn decode(&self, token_ids: &[u32], skip_special_tokens: bool) -> anyhow::Result<String> {
        self.inner.decode(token_ids, skip_special_tokens)
    }
}

impl Tokenizer for SwappingTokenizer {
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

    fn eos_token_ids(&self) -> &[u32] {
        self.inner.eos_token_ids()
    }

    fn renderer_capabilities(&self) -> RendererCapabilities {
        if let Some(callback) = self.on_first_capabilities.lock().expect("swap lock").take() {
            callback();
        }
        self.inner.renderer_capabilities()
    }

    fn chat_template_content_format(&self) -> ChatTemplateContentFormat {
        self.inner.chat_template_content_format()
    }

    fn chat_template_content_format_for_request(
        &self,
        has_tools: bool,
    ) -> ChatTemplateContentFormat {
        self.inner
            .chat_template_content_format_for_request(has_tools)
    }

    fn apply_chat_template(
        &self,
        messages: &[serde_json::Value],
        params: ChatTemplateParams,
    ) -> anyhow::Result<String> {
        self.inner.apply_chat_template(messages, params)
    }

    fn apply_chat_template_with_encoding(
        &self,
        messages: &[serde_json::Value],
        params: ChatTemplateParams,
        assistant_prefix: Option<&str>,
    ) -> anyhow::Result<ChatTemplateOutput> {
        self.inner
            .apply_chat_template_with_encoding(messages, params, assistant_prefix)
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

pub(crate) fn tiny_png_base64() -> String {
    let mut png = Vec::new();
    image::DynamicImage::ImageRgb8(image::RgbImage::new(56, 56))
        .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
        .expect("encode 56x56 PNG");
    STANDARD.encode(png)
}

pub(crate) struct MultimodalSwapFixture {
    pub(crate) _dir_v1: tempfile::TempDir,
    pub(crate) _dir_v2: tempfile::TempDir,
    pub(crate) tokenizer_v1: Arc<dyn Tokenizer>,
    pub(crate) config_registry: Arc<MultimodalConfigRegistry>,
    pub(crate) swapped: Arc<AtomicBool>,
    pub(crate) components: Arc<SharedComponents>,
}

pub(crate) async fn register_swapping_multimodal_model(
    tokenizer_registry: &Arc<TokenizerRegistry>,
    config_registry: &Arc<MultimodalConfigRegistry>,
    worker_registry: &Arc<WorkerRegistry>,
    model: &str,
) -> (
    tempfile::TempDir,
    tempfile::TempDir,
    Arc<dyn Tokenizer>,
    Arc<AtomicBool>,
) {
    let dir_v1 = tempfile::tempdir().expect("v1 config dir");
    std::fs::write(
        dir_v1.path().join("config.json"),
        r#"{"model_type": "qwen2_vl", "image_token_id": 151655}"#,
    )
    .expect("write v1 config");
    let dir_v2 = tempfile::tempdir().expect("v2 config dir");
    std::fs::write(
        dir_v2.path().join("config.json"),
        r#"{"model_type": "step3_vl", "image_token_id": 128080}"#,
    )
    .expect("write v2 config");

    let source_v1 = dir_v1.path().to_str().expect("utf-8 v1 path").to_owned();
    let source_v2 = dir_v2.path().to_str().expect("utf-8 v2 path").to_owned();
    let swapped = Arc::new(AtomicBool::new(false));
    let tok_v2: Arc<dyn Tokenizer> =
        Arc::new(MockTokenizer::new().with_tokens(&[("<im_patch>", 128080)]));

    let registry_for_swap = Arc::clone(tokenizer_registry);
    let config_for_swap = Arc::clone(config_registry);
    let swapped_for_hook = Arc::clone(&swapped);
    let model_name = model.to_owned();
    let tokenizer_v1: Arc<dyn Tokenizer> = Arc::new(SwappingTokenizer::new(
        MockTokenizer::new().with_tokens(&[("<|image_pad|>", 151655)]),
        move || {
            let removed = registry_for_swap.remove(&model_name);
            assert!(removed.as_ref().is_some_and(|entry| entry.id == "tok-v1"));
            config_for_swap.remove("tok-v1");
            let replacement = Arc::clone(&tok_v2);
            futures::FutureExt::now_or_never(registry_for_swap.load(
                "tok-v2",
                &model_name,
                &source_v2,
                || std::future::ready(Ok(replacement)),
            ))
            .expect("uncontended load completes on first poll")
            .expect("register v2 tokenizer");
            swapped_for_hook.store(true, Ordering::SeqCst);
        },
    ));

    let loaded = Arc::clone(&tokenizer_v1);
    tokenizer_registry
        .load("tok-v1", model, &source_v1, || async move { Ok(loaded) })
        .await
        .expect("register v1 tokenizer");
    worker_registry
        .register(Arc::new(
            BasicWorkerBuilder::new("grpc://127.0.0.1:9831")
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Sglang)
                .model(ModelCard::new(model))
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .build(),
        ))
        .expect("register worker");

    (dir_v1, dir_v2, tokenizer_v1, swapped)
}

pub(crate) async fn multimodal_swap_fixture(model: &str) -> MultimodalSwapFixture {
    let tokenizer_registry = Arc::new(TokenizerRegistry::new());
    let config_registry = Arc::new(MultimodalConfigRegistry::with_tokenizer_registry(
        Arc::clone(&tokenizer_registry),
    ));
    let worker_registry = Arc::new(WorkerRegistry::new());
    let (dir_v1, dir_v2, tokenizer_v1, swapped) = register_swapping_multimodal_model(
        &tokenizer_registry,
        &config_registry,
        &worker_registry,
        model,
    )
    .await;

    let mut multimodal = MultimodalComponents::new(
        Arc::clone(&config_registry),
        None,
        None,
        &MultimodalSettings::default(),
    )
    .expect("multimodal components");
    multimodal.processing = MmProcessingMode::Router;

    let base = Arc::into_inner(components_over(tokenizer_registry, worker_registry))
        .expect("unique components");
    let components = Arc::new(SharedComponents {
        multimodal: Some(Arc::new(multimodal)),
        ..base
    });
    MultimodalSwapFixture {
        _dir_v1: dir_v1,
        _dir_v2: dir_v2,
        tokenizer_v1,
        config_registry,
        swapped,
        components,
    }
}
