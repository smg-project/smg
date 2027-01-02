use llm_tokenizer::{traits::Tokenizer, MockTokenizer, TokenizerRegistry};
use openai_protocol::{
    generate::GenerateRequest, model_card::ModelCard, worker::HealthCheckConfig,
};
use serde_json::json;
use smg_worker::identity::basic::{ConnectionMode, RuntimeType, WorkerType};

use super::*;
use crate::routers::grpc::{
    backend_client::BasicWorkerBuilder, regular::symphony::template::Templates,
};

const CANONICAL_MODEL: &str = "canonical-model";
const MODEL_ALIAS: &str = "model-alias";

#[tokio::test]
async fn non_chat_pipelines_do_not_reresolve_repointed_canonical_model() {
    use http::StatusCode;
    use openai_protocol::{
        completion::CompletionRequest,
        decisions::DecisionsRequest,
        messages::CreateMessageRequest,
        transcription::{AudioFile, TranscriptionRequest},
    };

    use crate::routers::error::extract_error_code_from_response;

    const OLD_CANONICAL: &str = "Qwen/Qwen3-ASR-0.6B";
    const CROSS_FAMILY_OLD: &str = "nvidia/Nemotron-3.5-Transcribe";
    const LABEL_ONLY_OLD: &str = "asr-prod";
    const SERVED_CHAT: &str = "chat-prod";
    const REPLACEMENT: &str = "Qwen/Qwen3-ASR-1.7B";

    let assert_model_not_found = |resp: &Response, label: &str| {
        assert_eq!(resp.status(), StatusCode::NOT_FOUND, "{label}");
        assert_eq!(
            extract_error_code_from_response(resp),
            "model_not_found",
            "{label}"
        );
    };

    let worker_registry = Arc::new(WorkerRegistry::new());
    let worker = BasicWorkerBuilder::new("grpc://127.0.0.1:1")
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::Sglang)
        .model(
            ModelCard::new(REPLACEMENT)
                .with_alias(OLD_CANONICAL)
                .with_alias(CROSS_FAMILY_OLD)
                .with_alias(LABEL_ONLY_OLD),
        )
        .health_config(HealthCheckConfig {
            disable_health_check: true,
            ..Default::default()
        })
        .build();
    worker_registry.register(Arc::new(worker)).unwrap();
    let chat_worker = BasicWorkerBuilder::new("grpc://127.0.0.1:2")
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::Sglang)
        .model(ModelCard::new(SERVED_CHAT))
        .health_config(HealthCheckConfig {
            disable_health_check: true,
            ..Default::default()
        })
        .build();
    worker_registry.register(Arc::new(chat_worker)).unwrap();

    let tokenizer_registry = Arc::new(TokenizerRegistry::new());
    for name in [OLD_CANONICAL, CROSS_FAMILY_OLD, LABEL_ONLY_OLD, REPLACEMENT] {
        let tok = Arc::new(MockTokenizer::new()) as Arc<dyn Tokenizer>;
        tokenizer_registry
            .load(name, name, "test", || async move { Ok(tok) })
            .await
            .unwrap();
    }

    let deps = PipelineDeps::new(
        worker_registry.clone(),
        placing_by("round_robin"),
        None,
        None,
        Duration::from_secs(60),
    );
    let components = Arc::new(SharedComponents {
        templates: Arc::new(Templates::new(tokenizer_registry.clone())),
        tokenizer_registry,
        worker_registry,
        parser_resolver: utils::ParserResolver::disabled(),
        multimodal: None,
        tokenizer_autoload: false,
        tokenizer_load_failures: Arc::default(),
    });

    let generate_pipe = RequestPipeline::build(Endpoint::Chat, Mode::Regular, &deps).unwrap();
    for (label, body) in [
        (
            "generate-text",
            json!({"model": OLD_CANONICAL, "text": "hi"}),
        ),
        (
            "generate-input-ids",
            json!({"model": OLD_CANONICAL, "input_ids": [1, 2, 3]}),
        ),
    ] {
        let req: GenerateRequest = serde_json::from_value(body).unwrap();
        let resp = generate_pipe
            .execute_generate(
                Arc::new(req),
                None,
                OLD_CANONICAL.to_owned(),
                Arc::clone(&components),
                None,
                None,
                None,
            )
            .await;
        assert_model_not_found(&resp, label);
    }

    let completion_pipe =
        RequestPipeline::build(Endpoint::Completion, Mode::Regular, &deps).unwrap();
    let comp_req: CompletionRequest =
        serde_json::from_value(json!({"model": OLD_CANONICAL, "prompt": "hi"})).unwrap();
    let resp = completion_pipe
        .execute_completion(
            Arc::new(comp_req),
            None,
            OLD_CANONICAL.to_owned(),
            Arc::clone(&components),
            None,
            None,
            None,
        )
        .await;
    assert_model_not_found(&resp, "completion");

    let messages_pipe = RequestPipeline::build(Endpoint::Messages, Mode::Regular, &deps).unwrap();
    let msg_req: CreateMessageRequest = serde_json::from_value(json!({
        "model": OLD_CANONICAL,
        "max_tokens": 8,
        "messages": [{"role": "user", "content": "hi"}]
    }))
    .unwrap();
    let tools = MessagesTools::from(&msg_req);
    let resp = messages_pipe
        .execute_messages(
            Arc::new(msg_req),
            tools,
            None,
            OLD_CANONICAL.to_owned(),
            ProviderProfile::for_model(OLD_CANONICAL),
            Arc::clone(&components),
            None,
            None,
            None,
        )
        .await;
    assert_model_not_found(&resp, "messages");

    let decisions_pipe = RequestPipeline::build(Endpoint::Decisions, Mode::Regular, &deps).unwrap();
    let dec_req: DecisionsRequest = serde_json::from_value(json!({
        "model": OLD_CANONICAL,
        "input": "Evidence.",
        "questions": [{
            "type": "choice",
            "instructions": "Choose.",
            "choices": [{"value": "a"}, {"value": "b"}]
        }]
    }))
    .unwrap();
    let resp = decisions_pipe
        .execute_decisions(
            Arc::new(dec_req),
            None,
            OLD_CANONICAL.to_owned(),
            Arc::clone(&components),
            None,
            None,
            None,
        )
        .await;
    assert_model_not_found(&resp, "decisions");

    let transcription_pipe =
        RequestPipeline::build(Endpoint::Transcription, Mode::Regular, &deps).unwrap();
    let audio = Arc::new(AudioFile {
        bytes: bytes::Bytes::from_static(b"RIFFtest"),
        file_name: "sample.wav".to_owned(),
        content_type: Some("audio/wav".to_owned()),
    });
    for (label, model, body) in [
        (
            "transcription",
            OLD_CANONICAL,
            json!({"model": OLD_CANONICAL}),
        ),
        (
            "transcription-cross-family",
            CROSS_FAMILY_OLD,
            json!({"model": CROSS_FAMILY_OLD, "language": "sw"}),
        ),
        (
            "transcription-label-only",
            LABEL_ONLY_OLD,
            json!({"model": LABEL_ONLY_OLD}),
        ),
    ] {
        let tx_req: TranscriptionRequest = serde_json::from_value(body).unwrap();
        let resp = transcription_pipe
            .execute_transcription(
                Arc::new(tx_req),
                Arc::clone(&audio),
                None,
                model.to_owned(),
                Arc::clone(&components),
                None,
                None,
                None,
            )
            .await;
        assert_model_not_found(&resp, label);
    }
    let non_asr_req: TranscriptionRequest =
        serde_json::from_value(json!({"model": SERVED_CHAT})).unwrap();
    let non_asr_resp = transcription_pipe
        .execute_transcription(
            Arc::new(non_asr_req),
            Arc::clone(&audio),
            None,
            SERVED_CHAT.to_owned(),
            Arc::clone(&components),
            None,
            None,
            None,
        )
        .await;
    assert_eq!(non_asr_resp.status(), StatusCode::BAD_REQUEST);
    assert_eq!(
        extract_error_code_from_response(&non_asr_resp),
        "audio_transcription_model_not_supported"
    );
}

fn register_pd_worker(registry: &WorkerRegistry, url: &str, worker_type: WorkerType) {
    let worker = BasicWorkerBuilder::new(url)
        .worker_type(worker_type)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::Sglang)
        .model(ModelCard::new(CANONICAL_MODEL).with_alias(MODEL_ALIAS))
        .health_config(HealthCheckConfig {
            disable_health_check: true,
            ..Default::default()
        })
        .build();
    registry.register(Arc::new(worker)).unwrap();
}

#[tokio::test]
async fn pd_generate_alias_is_canonical_before_preparation() {
    let worker_registry = Arc::new(WorkerRegistry::new());
    register_pd_worker(
        &worker_registry,
        "grpc://prefill:30000",
        WorkerType::Prefill,
    );
    register_pd_worker(&worker_registry, "grpc://decode:30000", WorkerType::Decode);

    let tokenizer_registry = Arc::new(TokenizerRegistry::new());
    let tokenizer = Arc::new(MockTokenizer::new()) as Arc<dyn Tokenizer>;
    tokenizer_registry
        .load("tokenizer-id", CANONICAL_MODEL, "test", || async move {
            Ok(tokenizer)
        })
        .await
        .unwrap();

    let policy_registry = placing_by("round_robin");
    let deps = PipelineDeps::new(
        worker_registry.clone(),
        policy_registry,
        None,
        None,
        Duration::from_secs(60),
    );
    let pipeline = RequestPipeline::build(Endpoint::Chat, Mode::PrefillDecode, &deps).unwrap();
    let components = Arc::new(SharedComponents {
        templates: Arc::new(Templates::new(tokenizer_registry.clone())),
        tokenizer_registry,
        worker_registry,
        parser_resolver: utils::ParserResolver::disabled(),
        multimodal: None,
        tokenizer_autoload: true,
        tokenizer_load_failures: Arc::default(),
    });
    let request: GenerateRequest = serde_json::from_value(json!({
        "model": MODEL_ALIAS,
        "text": "Hello"
    }))
    .unwrap();
    let mut ctx =
        RequestContext::for_generate(Arc::new(request), None, MODEL_ALIAS.to_string(), components);

    assert_eq!(ctx.input.model_id, CANONICAL_MODEL);
    assert_eq!(ctx.generate_request_arc().model, CANONICAL_MODEL);

    pipeline.stages.preparation.execute(&mut ctx).await.unwrap();
    pipeline
        .stages
        .worker_selection
        .execute(&mut ctx)
        .await
        .unwrap();

    assert_eq!(ctx.input.model_id, CANONICAL_MODEL);
    assert_eq!(ctx.generate_request_arc().model, CANONICAL_MODEL);
    assert!(ctx.state.tokenizer.is_some());
    match ctx.state.workers.as_ref().unwrap() {
        WorkerSelection::Disaggregated {
            prefill, decode, ..
        } => {
            assert_eq!(prefill.url(), "grpc://prefill:30000");
            assert_eq!(decode.url(), "grpc://decode:30000");
        }
        WorkerSelection::Single { .. } => panic!("expected PD worker selection"),
    }
}
