//! Test support for the regular stages: shared gateway components and a builder client on a mock
//! engine.

use std::sync::Arc;

use llm_tokenizer::{traits::Tokenizer, MockTokenizer, TokenizerRegistry};
use openai_protocol::{
    chat::ChatCompletionRequest, model_card::ModelCard, worker::MmProcessingMode,
};
use smg_grpc_client::{vllm_proto, VllmEngineClient};
use smg_worker::identity::basic::WorkerType;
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

pub(crate) async fn mock_sglang_client(model_id: &str) -> (BackendClient, JoinHandle<()>) {
    let (url, engine) = mock_engine(model_id).await;
    let client = smg_grpc_client::SglangSchedulerClient::connect(&url)
        .await
        .expect("connect the mock SGLang scheduler");
    (BackendClient::Grpc(GrpcClient::Sglang(client)), engine)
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
