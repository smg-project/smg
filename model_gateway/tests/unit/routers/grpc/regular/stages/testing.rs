//! Test support of the regular stages: the shared components of a gateway
//! with no parser names (with `--parser symphony` and no worker, or over given
//! registries and parser), and a builder client on a mock engine.

use std::sync::Arc;

use llm_tokenizer::{traits::Tokenizer, MockTokenizer, TokenizerRegistry};
use openai_protocol::{
    chat::ChatCompletionRequest, model_card::ModelCard, worker::MmProcessingMode,
};
use reasoning_parser::ParserFactory as ReasoningParserFactory;
use smg_grpc_client::{vllm_proto, VllmEngineClient};
use smg_worker::identity::basic::WorkerType;
use tokio::task::JoinHandle;
use tool_parser::ParserFactory as ToolParserFactory;

use crate::{
    config::ParserChoice,
    routers::{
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
    },
};

/// The gateway's shared components over `tokenizer_registry` and `worker_registry`,
/// reading with `parser`: no parser names, no multimodal components, the tokenizer
/// autoload on.
pub(crate) fn components_over(
    tokenizer_registry: Arc<TokenizerRegistry>,
    worker_registry: Arc<WorkerRegistry>,
    parser: ParserChoice,
) -> Arc<SharedComponents> {
    Arc::new(SharedComponents {
        templates: Arc::new(Templates::new(Arc::clone(&tokenizer_registry))),
        tokenizer_registry,
        worker_registry,
        tool_parser_factory: ToolParserFactory::default(),
        reasoning_parser_factory: ReasoningParserFactory::default(),
        parser_resolver: ParserResolver::disabled(),
        multimodal: None,
        tokenizer_autoload: true,
        tokenizer_load_failures: Arc::default(),
        parser,
    })
}

/// The gateway with `--parser symphony`, no parser names and no worker.
pub(crate) fn components() -> Arc<SharedComponents> {
    components_over(
        Arc::new(TokenizerRegistry::new()),
        Arc::new(WorkerRegistry::new()),
        ParserChoice::Symphony,
    )
}

/// The components of a gateway whose workers process the media of `model`,
/// a model without a media spec: `tokenizer` registered for it over a text
/// family's config, in the directory handed back for the test to keep.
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
        ParserChoice::Legacy,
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

/// A builder client connected to a mock engine serving `model_id`, with the
/// engine's task, aborted by the test when it is done.
pub(crate) async fn mock_backend_client(model_id: &str) -> (BackendClient, JoinHandle<()>) {
    let (url, engine) = mock_engine(model_id).await;
    let client = VllmEngineClient::connect(&url)
        .await
        .expect("connect the mock engine");
    (BackendClient::Grpc(GrpcClient::Vllm(client)), engine)
}

/// A forced call's structural tag as preparation spells one. With no worker
/// selected the shaping leaves it as it is, so the engine's request carries
/// it unchanged and the attempt stamp carries it unshaped.
pub(crate) const FORCED_CALL_TAG: &str = r#"{"type":"structural_tag","format":{"type":"triggered_tags","triggers":["<tool_call>"],"tags":[]}}"#;

/// What the sequence the chat and Messages builders share makes of a fixed
/// request on the mock engine's wire: `temperature` 0.5 and `max_tokens` 7
/// asked, the ids `[1, 2, 3]` for the prompt, [`FORCED_CALL_TAG`] as the
/// constraint, no media, no selected worker, no PD. The plan carries the id
/// minted under `prefix`, the ids as the prompt with no text beside them, the
/// client's sampling knobs and the tag as the request carried it; the attempt
/// stamp carries the minted id, the mask of the knobs the client left unset,
/// the pre-default baseline and the unshaped constraint with no parser and no
/// first-token lead.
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
    let Some(ToolConstraintStamp::Registry {
        constraint,
        parser,
        first_token,
        require_reasoning: _,
    }) = &stamp.tool_constraint
    else {
        panic!("the unshaped constraint on the stamp")
    };
    assert_eq!(
        *constraint,
        ("structural_tag".to_string(), FORCED_CALL_TAG.to_string())
    );
    assert_eq!(*parser, None);
    assert!(!first_token);
}
