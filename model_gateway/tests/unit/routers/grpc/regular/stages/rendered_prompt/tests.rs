use std::sync::Arc;

use axum::{http::StatusCode, response::Response};
use llm_multimodal::{MediaContentPart, Modality};
use llm_tokenizer::{
    mock::MockTokenizer,
    traits::{PromptEncoding, Tokenizer},
    TokenizerRegistry,
};
use openai_protocol::{
    chat::ChatCompletionRequest,
    model_card::ModelCard,
    worker::{MmProcessingMode, RuntimeType, WorkerType},
};
use smg_worker::{
    identity::basic::{ConnectionMode, Worker},
    test_support::no_health_check,
};
use tracing::Level;

use super::prepare_rendered_prompt;
use crate::{
    middleware::ReportedRefusal,
    observability::logging::test_support::{test_subscriber, LinesAtWarnOrAbove},
    routers::{
        common::{
            placement::PipelinePin,
            snapshot::{
                test_support::{grpc_worker, registry_with},
                WorkerRegistry,
            },
        },
        error::extract_error_code_from_response,
        grpc::{
            backend_client::BasicWorkerBuilder,
            context::RequestContext,
            multimodal::{
                ensure_model_accepts_media, media_refs_pipeline_pin, MediaContext, MediaPlan,
                MultimodalComponents, MultimodalConfigRegistry, MultimodalSettings,
                PlaceholderTokens, GATEWAY_PIPELINE_PROCESSOR, MM_ITEM_DETAIL_LABEL,
                MM_ITEM_HINTS_LABEL, MM_PROCESSOR_LABEL,
            },
            regular::stages::testing::components_over,
            testing::unreadable_model_dir,
        },
    },
};

async fn context() -> (RequestContext, Arc<dyn Tokenizer>) {
    context_over(WorkerRegistry::new()).await
}

async fn context_over(registry: WorkerRegistry) -> (RequestContext, Arc<dyn Tokenizer>) {
    context_of(
        registry,
        serde_json::json!({
            "model": "m", "messages": [{"role": "user", "content": "Hello world"}]
        }),
    )
    .await
}

async fn context_of(
    registry: WorkerRegistry,
    body: serde_json::Value,
) -> (RequestContext, Arc<dyn Tokenizer>) {
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(MockTokenizer::new());
    let tokenizer_registry = Arc::new(TokenizerRegistry::new());
    let loaded = tokenizer.clone();
    tokenizer_registry
        .load("tokenizer-id", "m", "test", || async move { Ok(loaded) })
        .await
        .unwrap();
    let components = components_over(tokenizer_registry, Arc::new(registry));
    let request: ChatCompletionRequest = serde_json::from_value(body).unwrap();
    (
        RequestContext::for_chat(Arc::new(request), None, "m".into(), components),
        tokenizer,
    )
}

fn media(mode: MmProcessingMode, placeholders: PlaceholderTokens) -> MediaContext {
    media_for(
        MediaPlan::new([MediaContentPart::ImageUrl {
            url: "https://a/1.png".to_string().into(),
            detail: None,
            uuid: None,
            max_long_side_pixel: None,
        }]),
        mode,
        placeholders,
    )
}

fn media_for(
    plan: MediaPlan,
    mode: MmProcessingMode,
    placeholders: PlaceholderTokens,
) -> MediaContext {
    let mut components = MultimodalComponents::new(
        Arc::new(MultimodalConfigRegistry::new()),
        None,
        None,
        &MultimodalSettings::default(),
    )
    .unwrap();
    components.processing = mode;
    MediaContext {
        plan,
        placeholders,
        components: Arc::new(components),
        tokenizer_id: "tokenizer-id".to_string(),
        tokenizer_source: "test".to_string(),
        model_config: None,
    }
}

#[tokio::test]
async fn a_prompt_encoded_on_the_blocking_pool_is_the_stages_again() {
    let (mut ctx, tokenizer) = context().await;
    let prompt = "Hello world ".repeat(1 << 16);
    let mut text = prompt.clone();
    let address = text.as_ptr();

    let Ok(rendered) = prepare_rendered_prompt(
        &mut ctx,
        &tokenizer,
        &mut text,
        PromptEncoding::FromText,
        None,
        &[],
        "test",
    )
    .await
    else {
        panic!("a prompt with no media is prepared");
    };
    let expected = tokenizer.encode(&prompt, false).unwrap();
    assert_eq!(rendered.token_ids, expected.token_ids());
    assert!(text == prompt, "the lent text came back whole");
    assert_eq!(text.as_ptr(), address, "the text came back, not a copy");
}

#[tokio::test]
async fn a_prompt_whose_anchors_miss_the_plan_is_refused_by_name() {
    let (mut ctx, tokenizer) = context().await;
    let mut placeholders = PlaceholderTokens::default();
    placeholders.insert(Modality::Image, "token".to_string());
    let media = media(MmProcessingMode::Router, placeholders);

    let Err(response) = prepare_rendered_prompt(
        &mut ctx,
        &tokenizer,
        &mut "Hello world".to_string(),
        PromptEncoding::FromText,
        Some(media),
        &[],
        "test",
    )
    .await
    else {
        panic!("a prompt without its anchor is refused");
    };
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    assert_eq!(
        response
            .headers()
            .get("x-smg-error-code")
            .and_then(|v| v.to_str().ok()),
        Some("multimodal_prompt_contract_mismatch")
    );
}

#[tokio::test]
async fn a_processing_failure_with_no_client_verdict_keeps_the_error_line() {
    // The media context names a local directory for the model's configuration, so the load fails on
    // this host with no fetch.
    let model_dir = unreadable_model_dir();
    let (mut ctx, tokenizer) = context().await;
    let mut placeholders = PlaceholderTokens::default();
    placeholders.insert(Modality::Image, "token".to_string());
    let mut media = media(MmProcessingMode::Router, placeholders);
    media.tokenizer_source = model_dir.path().to_str().unwrap().to_string();
    let lines = LinesAtWarnOrAbove::default();
    let _subscriber = test_subscriber(lines.clone());

    let Err(response) = prepare_rendered_prompt(
        &mut ctx,
        &tokenizer,
        &mut "Hello token".to_string(),
        PromptEncoding::FromText,
        Some(media),
        &[],
        "test",
    )
    .await
    else {
        panic!("media of a model without a media config is refused");
    };

    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    assert!(response.extensions().get::<ReportedRefusal>().is_none());
    assert_eq!(
        lines.lines(),
        [(Level::ERROR, "Multimodal processing failed".to_string())]
    );
}

#[tokio::test]
async fn media_a_worker_processes_itself_leaves_as_references_with_the_pin_set() {
    let (mut ctx, tokenizer) = context().await;
    let placeholders = PlaceholderTokens::worker_only();
    let media = media_for(
        MediaPlan::new([MediaContentPart::AudioUrl {
            url: "https://a/1.wav".to_string().into(),
            uuid: None,
        }]),
        MmProcessingMode::Worker,
        placeholders.clone(),
    );
    let expected_pin = media_refs_pipeline_pin(&media.plan, &placeholders);
    assert_ne!(
        expected_pin,
        PipelinePin::default(),
        "the plan must pin a pipeline the default does not"
    );

    let Ok(rendered) = prepare_rendered_prompt(
        &mut ctx,
        &tokenizer,
        &mut "Hello world".to_string(),
        PromptEncoding::FromText,
        Some(media),
        &[],
        "test",
    )
    .await
    else {
        panic!("worker-side media is prepared as references");
    };
    let expected = tokenizer.encode("Hello world", false).unwrap();
    assert_eq!(rendered.token_ids, expected.token_ids());
    assert!(rendered.multimodal_intermediate.is_none());
    assert_eq!(
        rendered
            .multimodal_refs
            .as_ref()
            .map(|plan| plan.parts().len()),
        Some(1)
    );
    assert_eq!(ctx.state.media_refs_pipeline, expected_pin);
}

#[tokio::test]
async fn kept_references_carry_the_specs_answer_on_the_grids() {
    for reads in [true, false] {
        let (mut ctx, tokenizer) = context().await;
        let mut placeholders = PlaceholderTokens::worker_only();
        placeholders.set_language_model_reads_grids(reads);
        let media = media_for(
            MediaPlan::new([MediaContentPart::AudioUrl {
                url: "https://a/1.wav".to_string().into(),
                uuid: None,
            }]),
            MmProcessingMode::Worker,
            placeholders,
        );
        let Ok(rendered) = prepare_rendered_prompt(
            &mut ctx,
            &tokenizer,
            &mut "Hello world".to_string(),
            PromptEncoding::FromText,
            Some(media),
            &[],
            "test",
        )
        .await
        else {
            panic!("worker-side media is prepared as references");
        };
        assert_eq!(
            rendered
                .multimodal_refs
                .as_ref()
                .map(MediaPlan::language_model_reads_grids),
            Some(reads)
        );
    }
}

#[tokio::test]
async fn hinted_media_forwarded_to_workers_that_apply_hints_sets_the_hint_demand() {
    let image = |max_long_side_pixel| {
        MediaPlan::new([MediaContentPart::ImageUrl {
            url: "https://a/1.png".to_string().into(),
            detail: None,
            uuid: None,
            max_long_side_pixel,
        }])
    };
    let placeholders = PlaceholderTokens::worker_only();
    for (name, plan, hinted, detailed) in [
        ("a hinted image", image(Some(504)), true, false),
        ("an image without hints", image(None), false, false),
        (
            "an image with detail",
            MediaPlan::new([MediaContentPart::ImageUrl {
                url: "https://a/1.png".to_string().into(),
                detail: Some(llm_multimodal::ImageDetail::Low),
                uuid: None,
                max_long_side_pixel: None,
            }]),
            false,
            true,
        ),
        (
            "an image with auto detail",
            MediaPlan::new([MediaContentPart::ImageUrl {
                url: "https://a/1.png".to_string().into(),
                detail: Some(llm_multimodal::ImageDetail::Auto),
                uuid: None,
                max_long_side_pixel: None,
            }]),
            false,
            false,
        ),
    ] {
        let (mut ctx, tokenizer) = context_over(registry_with(vec![grpc_worker(
            "grpc://127.0.0.1:9830",
            "m",
            RuntimeType::Vllm,
            &[
                (MM_PROCESSOR_LABEL, GATEWAY_PIPELINE_PROCESSOR),
                (MM_ITEM_HINTS_LABEL, "true"),
                (MM_ITEM_DETAIL_LABEL, "true"),
            ],
        )]))
        .await;
        let media = media_for(plan, MmProcessingMode::Worker, placeholders.clone());
        let rendered = match prepare_rendered_prompt(
            &mut ctx,
            &tokenizer,
            &mut "Hello world".to_string(),
            PromptEncoding::FromText,
            Some(media),
            &[],
            "test",
        )
        .await
        {
            Ok(rendered) => rendered,
            Err(response) => panic!("{name}: refused with {}", response.status()),
        };
        assert!(rendered.multimodal_refs.is_some(), "{name}");
        assert_eq!(ctx.state.media_refs_hints, hinted, "{name}");
        assert_eq!(ctx.state.media_refs_detail, detailed, "{name}");
    }
}

#[tokio::test]
async fn a_hinted_request_pinned_to_sglang_keeps_its_hints_with_the_router() {
    let fleet = || {
        registry_with(vec![grpc_worker(
            "grpc://127.0.0.1:9831",
            "m",
            RuntimeType::Vllm,
            &[
                (MM_PROCESSOR_LABEL, GATEWAY_PIPELINE_PROCESSOR),
                (MM_ITEM_HINTS_LABEL, "true"),
            ],
        )])
    };
    let hinted = || {
        MediaPlan::new([MediaContentPart::ImageUrl {
            url: "https://a/1.png".to_string().into(),
            detail: None,
            uuid: None,
            max_long_side_pixel: Some(504),
        }])
    };
    for (name, body, forwards) in [
        (
            "with a LoRA adapter",
            serde_json::json!({
                "model": "m", "lora_path": "adapter-a",
                "messages": [{"role": "user", "content": "Hello world"}]
            }),
            false,
        ),
        (
            "without an adapter",
            serde_json::json!({
                "model": "m", "messages": [{"role": "user", "content": "Hello world"}]
            }),
            true,
        ),
    ] {
        let (mut ctx, tokenizer) = context_of(fleet(), body).await;
        let media = media_for(
            hinted(),
            MmProcessingMode::Worker,
            PlaceholderTokens::worker_only(),
        );
        let prepared = prepare_rendered_prompt(
            &mut ctx,
            &tokenizer,
            &mut "Hello world".to_string(),
            PromptEncoding::FromText,
            Some(media),
            &[],
            "test",
        )
        .await;
        match (forwards, prepared) {
            (true, Ok(rendered)) => assert!(rendered.multimodal_refs.is_some(), "{name}"),
            (false, Err(response)) => {
                assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{name}");
                assert_eq!(
                    extract_error_code_from_response(&response),
                    "multimodal_hint_unsupported_in_worker_mode",
                    "{name}"
                );
            }
            (_, other) => panic!("{name}: {:?}", other.map(|_| ()).map_err(|r| r.status())),
        }
    }
}

#[tokio::test]
async fn a_prompt_without_media_is_the_renderers_tokens_and_nothing_else() {
    let (mut ctx, tokenizer) = context().await;

    let Ok(rendered) = prepare_rendered_prompt(
        &mut ctx,
        &tokenizer,
        &mut "Hello world".to_string(),
        PromptEncoding::FromText,
        None,
        &[],
        "test",
    )
    .await
    else {
        panic!("a prompt without media is prepared");
    };

    let expected = tokenizer.encode("Hello world", false).unwrap();
    assert_eq!(rendered.token_ids, expected.token_ids());
    assert_eq!(rendered.token_ids.len(), 2);
    assert!(rendered.multimodal_intermediate.is_none());
    assert!(rendered.multimodal_refs.is_none());
    assert_eq!(ctx.state.media_refs_pipeline, PipelinePin::Any);
}

async fn refusal(response: Response) -> (String, String) {
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let code = response
        .headers()
        .get("x-smg-error-code")
        .and_then(|v| v.to_str().ok())
        .expect("code header")
        .to_string();
    let body = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("drain body");
    let body: serde_json::Value = serde_json::from_slice(&body).expect("json error body");
    let message = body["error"]["message"]
        .as_str()
        .expect("message")
        .to_string();
    (code, message)
}

#[tokio::test]
async fn media_the_gateway_resolves_to_process_is_refused_before_the_fetch() {
    fn refs_worker(url: &str) -> Arc<dyn Worker> {
        grpc_worker(
            url,
            "m",
            RuntimeType::Sglang,
            &[(MM_PROCESSOR_LABEL, GATEWAY_PIPELINE_PROCESSOR)],
        )
    }
    fn audio() -> MediaPlan {
        MediaPlan::new([MediaContentPart::AudioBase64 {
            media_type: "audio/wav".to_string(),
            data: Arc::new("AAAA".to_string()),
            uuid: None,
        }])
    }
    fn image() -> MediaPlan {
        MediaPlan::new([MediaContentPart::ImageBase64 {
            media_type: "image/png".to_string(),
            data: Arc::new("AAAA".to_string()),
            detail: None,
            uuid: None,
            max_long_side_pixel: None,
        }])
    }
    fn hinted_video() -> MediaPlan {
        MediaPlan::new([MediaContentPart::VideoUrl {
            url: "data:video/mp4;base64,AAAA".to_string().into(),
            detail: None,
            uuid: None,
            fps: Some(1.0),
            max_long_side_pixel: None,
        }])
    }
    fn anchored(modality: Modality) -> PlaceholderTokens {
        let mut placeholders = PlaceholderTokens::default();
        placeholders.insert(modality, "token".to_string());
        placeholders
    }
    fn expandable(modality: Modality) -> PlaceholderTokens {
        let mut placeholders = anchored(modality);
        placeholders.set_worker_expandable(modality, true);
        placeholders
    }
    const NO_AUDIO: &str = "backend sglang does not support audio inputs";
    const NO_VIDEO: &str = "backend sglang does not support video inputs";
    let encode: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://127.0.0.1:9813")
            .model(ModelCard::new("m"))
            .worker_type(WorkerType::Encode)
            .runtime_type(RuntimeType::Sglang)
            .connection_mode(ConnectionMode::Grpc)
            .health_config(no_health_check())
            .build(),
    );
    let model_dir = unreadable_model_dir();

    for (name, mode, workers, plan, placeholders, text, sentence) in [
        (
            "auto, a pool where one worker processes references and one does not",
            MmProcessingMode::Auto,
            vec![
                refs_worker("grpc://127.0.0.1:9810"),
                grpc_worker("grpc://127.0.0.1:9811", "m", RuntimeType::Sglang, &[]),
            ],
            audio(),
            expandable(Modality::Audio),
            "Hello token",
            NO_AUDIO,
        ),
        (
            "auto, an encode-prefill-decode pool",
            MmProcessingMode::Auto,
            vec![refs_worker("grpc://127.0.0.1:9812"), encode],
            audio(),
            expandable(Modality::Audio),
            "Hello token",
            NO_AUDIO,
        ),
        (
            "auto, a model whose anchor the worker does not expand",
            MmProcessingMode::Auto,
            vec![refs_worker("grpc://127.0.0.1:9814")],
            audio(),
            anchored(Modality::Audio),
            "Hello token",
            NO_AUDIO,
        ),
        (
            "auto, a hinted item",
            MmProcessingMode::Auto,
            vec![refs_worker("grpc://127.0.0.1:9815")],
            hinted_video(),
            anchored(Modality::Video),
            "Hello token",
            NO_VIDEO,
        ),
        (
            "worker, a hinted item the gateway's pipeline serves",
            MmProcessingMode::Worker,
            vec![refs_worker("grpc://127.0.0.1:9816")],
            hinted_video(),
            anchored(Modality::Video),
            "Hello token",
            NO_VIDEO,
        ),
    ] {
        let registry = registry_with(workers);
        assert!(
            ensure_model_accepts_media(&registry, "m", &plan, false, WorkerType::Regular).is_ok(),
            "{name}: preparation's check passes"
        );
        let (mut ctx, tokenizer) = context_over(registry).await;
        let mut media = media_for(plan, mode, placeholders);
        media.tokenizer_source = model_dir.path().to_str().unwrap().to_string();

        let Err(response) = prepare_rendered_prompt(
            &mut ctx,
            &tokenizer,
            &mut text.to_string(),
            PromptEncoding::FromText,
            Some(media),
            &[],
            "test",
        )
        .await
        else {
            panic!("{name}: the media is refused");
        };
        let (code, message) = refusal(response).await;
        assert_eq!(code, "multimodal_not_supported", "{name}");
        assert_eq!(message, sentence, "{name}");
    }

    for (name, workers, plan, placeholders) in [
        (
            "the first row's pool and an image, which its engine takes",
            vec![
                refs_worker("grpc://127.0.0.1:9817"),
                grpc_worker("grpc://127.0.0.1:9818", "m", RuntimeType::Sglang, &[]),
            ],
            image(),
            expandable(Modality::Image),
        ),
        (
            "the first row's request over a pool where one engine takes audio",
            vec![
                refs_worker("grpc://127.0.0.1:9819"),
                grpc_worker("grpc://127.0.0.1:9820", "m", RuntimeType::TokenSpeed, &[]),
            ],
            audio(),
            expandable(Modality::Audio),
        ),
    ] {
        let (mut ctx, tokenizer) = context_over(registry_with(workers)).await;
        let mut media = media_for(plan, MmProcessingMode::Auto, placeholders);
        media.tokenizer_source = model_dir.path().to_str().unwrap().to_string();

        let Err(response) = prepare_rendered_prompt(
            &mut ctx,
            &tokenizer,
            &mut "Hello token".to_string(),
            PromptEncoding::FromText,
            Some(media),
            &[],
            "test",
        )
        .await
        else {
            panic!("{name}: the pipeline fails on the model's configuration");
        };
        let (code, _) = refusal(response).await;
        assert_eq!(code, "multimodal_processing_failed", "{name}");
    }
}

#[tokio::test]
async fn in_flight_multimodal_request_survives_config_eviction() {
    use base64::{engine::general_purpose::STANDARD, Engine as _};
    use llm_multimodal::PreProcessorConfig;

    use crate::{
        app_context::testing::app_context_for_tests,
        config::RouterConfig,
        endpoints::tokenize::remove_tokenizer,
        routers::grpc::{
            context::SharedComponents,
            multimodal::{resolve_media, MultimodalModelConfig},
        },
    };

    const MODEL: &str = "org/qwen2-vl";
    // Valid 56x56 PNG encoded as a data URL so Qwen2-VL router-side processing runs without I/O.
    let mut png = Vec::new();
    image::DynamicImage::ImageRgb8(image::RgbImage::new(56, 56))
        .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
        .unwrap();
    let png_url = format!("data:image/png;base64,{}", STANDARD.encode(png));

    let workers = registry_with(vec![grpc_worker(
        "grpc://127.0.0.1:9830",
        MODEL,
        RuntimeType::Sglang,
        &[],
    )]);
    let app_context = app_context_for_tests(
        RouterConfig::builder()
            .round_robin_policy()
            .build_unchecked(),
        Arc::new(workers),
    );

    let tokenizer: Arc<dyn Tokenizer> =
        Arc::new(MockTokenizer::new().with_tokens(&[("<|image_pad|>", 151655)]));
    let loaded = Arc::clone(&tokenizer);
    app_context
        .tokenizer_registry
        .load(
            "tok-bundle",
            MODEL,
            "/bundle-only/not-on-disk",
            || async move { Ok(loaded) },
        )
        .await
        .unwrap();

    app_context.multimodal_config_registry.insert(
        "tok-bundle".to_string(),
        Arc::new(MultimodalModelConfig::new(
            serde_json::json!({"model_type": "qwen2_vl", "image_token_id": 151655}),
            PreProcessorConfig::default(),
            None,
        )),
    );
    let mut multimodal = MultimodalComponents::new(
        Arc::clone(&app_context.multimodal_config_registry),
        None,
        None,
        &MultimodalSettings::default(),
    )
    .unwrap();
    multimodal.processing = MmProcessingMode::Router;

    let base = Arc::into_inner(components_over(
        Arc::clone(&app_context.tokenizer_registry),
        Arc::clone(&app_context.worker_registry),
    ))
    .unwrap();
    let components = Arc::new(SharedComponents {
        multimodal: Some(Arc::new(multimodal)),
        ..base
    });

    let resolved = resolve_media(
        &components,
        MODEL,
        &*tokenizer,
        "test",
        || {
            MediaPlan::new([MediaContentPart::ImageUrl {
                url: png_url.into(),
                detail: None,
                uuid: None,
                max_long_side_pixel: None,
            }])
        },
        false,
        false,
    )
    .await
    .unwrap_or_else(|_| panic!("resolve_media must succeed with bundle-preloaded config"));
    let media_ctx = resolved.media.expect("media context resolved");

    let removed = remove_tokenizer(&app_context, "tok-bundle").await;
    assert_eq!(removed.status(), StatusCode::OK);
    assert!(app_context
        .tokenizer_registry
        .get_by_id("tok-bundle")
        .is_none());
    assert!(app_context
        .multimodal_config_registry
        .get("tok-bundle")
        .is_none());

    let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model": MODEL,
        "messages": [{"role": "user", "content": "describe"}]
    }))
    .unwrap();
    let mut ctx = RequestContext::for_chat(
        Arc::new(request),
        None,
        MODEL.into(),
        Arc::clone(&components),
    );
    let mut prompt = "<|image_pad|>".to_string();
    let rendered = match prepare_rendered_prompt(
        &mut ctx,
        &tokenizer,
        &mut prompt,
        PromptEncoding::FromText,
        Some(media_ctx),
        &[],
        "test",
    )
    .await
    {
        Ok(rendered) => rendered,
        Err(response) => {
            let (code, message) = refusal(response).await;
            panic!("in-flight multimodal request must survive config eviction: {code}: {message}");
        }
    };
    assert!(rendered.multimodal_intermediate.is_some());
    assert!(
        app_context
            .multimodal_config_registry
            .get("tok-bundle")
            .is_none(),
        "in-flight request must not reinsert an evicted config entry"
    );
}

#[tokio::test]
async fn prepared_input_rejects_low_detail_for_low_detail_capped_specs_and_allows_others() {
    use llm_multimodal::ImageDetail;

    use crate::routers::grpc::{
        common::stages::encode::plan_prepared_input, context::EncodeOutputs,
    };

    for (resizes_low, detail, expect_refused) in [
        (true, Some("low"), true),
        (true, Some("high"), false),
        (true, Some("original"), false),
        (true, None, false),
        (false, Some("low"), false),
    ] {
        let mut image_url = serde_json::json!({"url": "https://a/1.png"});
        if let Some(detail) = detail {
            image_url["detail"] = serde_json::json!(detail);
        }
        let body = serde_json::json!({
            "model": "m",
            "messages": [{
                "role": "user",
                "content": [{"type": "image_url", "image_url": image_url}]
            }]
        });
        let (mut ctx, _) = context_of(WorkerRegistry::new(), body).await;
        let prepared = plan_prepared_input(&ctx)
            .expect("plan prepared input")
            .expect("image produces prepared input");
        ctx.state.encode_outputs = Some(EncodeOutputs::PreparedInput(Box::new(prepared)));

        let tokenizer: Arc<dyn Tokenizer> =
            Arc::new(MockTokenizer::new().with_tokens(&[("<｜deepseek_image｜>", 129264)]));
        let mut placeholders = PlaceholderTokens::default();
        placeholders.insert(Modality::Image, "<｜deepseek_image｜>".to_string());
        placeholders.set_resizes_low_detail_images(resizes_low);
        let parsed_detail = detail.and_then(ImageDetail::parse);
        let plan = MediaPlan::new([MediaContentPart::ImageUrl {
            url: "https://a/1.png".to_string().into(),
            detail: parsed_detail,
            uuid: None,
            max_long_side_pixel: None,
        }]);
        let media = media_for(plan, MmProcessingMode::Auto, placeholders);
        let mut prompt = "<｜deepseek_image｜>".to_string();
        let result = prepare_rendered_prompt(
            &mut ctx,
            &tokenizer,
            &mut prompt,
            PromptEncoding::FromText,
            Some(media),
            &[],
            "test",
        )
        .await;
        if expect_refused {
            let Err(response) = result else {
                panic!("resizes_low={resizes_low} detail={detail:?} must be refused");
            };
            assert_eq!(response.status(), StatusCode::BAD_REQUEST);
            let (code, message) = refusal(response).await;
            assert_eq!(code, "multimodal_low_detail_unsupported_in_prepared_input");
            assert!(message.contains(r#"detail "low""#), "{message}");
            assert!(message.contains(r#""auto""#), "{message}");
            assert!(!message.contains("prepared-input encoders"), "{message}");
        } else {
            let rendered = result.unwrap_or_else(|_| {
                panic!("resizes_low={resizes_low} detail={detail:?} should succeed")
            });
            assert!(rendered.multimodal_refs.is_some());
        }
    }
}

#[tokio::test]
async fn router_mode_salt_stays_stable_across_plain_and_low_detail_prompts() {
    use base64::{engine::general_purpose::STANDARD as BASE64_STANDARD, Engine as _};
    use llm_multimodal::{ImageDetail, PreProcessorConfig};

    use crate::routers::grpc::{
        multimodal::{assemble_multimodal_data, MultimodalModelConfig},
        proto_wrapper::MultimodalData,
        regular::stages::testing::mock_backend_client,
    };

    const MODEL: &str = "DeepSeek-V4.1-Flash-1214";
    let encode_png = |w, h| {
        let mut png = Vec::new();
        image::DynamicImage::new_rgb8(w, h)
            .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
            .unwrap();
        format!("data:image/png;base64,{}", BASE64_STANDARD.encode(png))
    };
    let url_a = encode_png(256, 256);
    let url_b = encode_png(1024, 768);

    let tokenizer: Arc<dyn Tokenizer> =
        Arc::new(MockTokenizer::new().with_tokens(&[("<｜deepseek_image｜>", 129264)]));
    let smg_registry = || {
        let worker = BasicWorkerBuilder::new("grpc://127.0.0.1:9831")
            .model(ModelCard::new(MODEL))
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Vllm)
            .worker_type(WorkerType::Regular)
            .label(MM_PROCESSOR_LABEL, GATEWAY_PIPELINE_PROCESSOR)
            .label(MM_ITEM_DETAIL_LABEL, "true")
            .health_config(no_health_check())
            .build();
        registry_with(vec![Arc::new(worker) as Arc<dyn Worker>])
    };
    let plain_registry = || {
        registry_with(vec![grpc_worker(
            "grpc://127.0.0.1:9832",
            MODEL,
            RuntimeType::Vllm,
            &[],
        )])
    };

    let run = |mode: MmProcessingMode,
               registry: WorkerRegistry,
               parts: Vec<MediaContentPart>,
               prompt_text: String| {
        let tokenizer = Arc::clone(&tokenizer);
        async move {
            let tokenizer_registry = Arc::new(TokenizerRegistry::new());
            let loaded = Arc::clone(&tokenizer);
            tokenizer_registry
                .load("tok-ds", MODEL, "unused", || async move { Ok(loaded) })
                .await
                .unwrap();
            let config_registry = Arc::new(MultimodalConfigRegistry::new());
            config_registry.insert(
                "tok-ds".to_string(),
                Arc::new(MultimodalModelConfig::new(
                    serde_json::json!({"model_type": "deepseek_v41", "image_token_id": 129264}),
                    PreProcessorConfig::default(),
                    None,
                )),
            );
            let mut mm = MultimodalComponents::new(
                config_registry,
                None,
                None,
                &MultimodalSettings::default(),
            )
            .unwrap();
            mm.processing = mode;

            let components = components_over(tokenizer_registry, Arc::new(registry));
            let req: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
                "model": MODEL,
                "messages": [{"role": "user", "content": "describe"}]
            }))
            .unwrap();
            let mut ctx = RequestContext::for_chat(Arc::new(req), None, MODEL.into(), components);

            let mut placeholders = PlaceholderTokens::default();
            placeholders.insert(Modality::Image, "<｜deepseek_image｜>".to_string());
            placeholders.set_resizes_low_detail_images(true);
            let media = MediaContext {
                plan: MediaPlan::new(parts),
                placeholders,
                components: Arc::new(mm),
                tokenizer_id: "tok-ds".to_string(),
                tokenizer_source: "unused".to_string(),
                model_config: None,
            };
            let mut prompt = prompt_text;
            prepare_rendered_prompt(
                &mut ctx,
                &tokenizer,
                &mut prompt,
                PromptEncoding::FromText,
                Some(media),
                &[],
                "test",
            )
            .await
            .unwrap_or_else(|_| panic!("mode={mode:?} should preprocess on router"))
            .multimodal_intermediate
            .expect("router intermediate")
        }
    };

    let part_a = || MediaContentPart::ImageUrl {
        url: url_a.clone().into(),
        detail: None,
        uuid: None,
        max_long_side_pixel: None,
    };
    let part_b_low = || MediaContentPart::ImageUrl {
        url: url_b.clone().into(),
        detail: Some(ImageDetail::Low),
        uuid: None,
        max_long_side_pixel: None,
    };

    let auto_a = run(
        MmProcessingMode::Auto,
        plain_registry(),
        vec![part_a()],
        "<｜deepseek_image｜>".to_string(),
    )
    .await;
    let auto_ab = run(
        MmProcessingMode::Auto,
        plain_registry(),
        vec![part_a(), part_b_low()],
        "<｜deepseek_image｜> <｜deepseek_image｜>".to_string(),
    )
    .await;
    assert_eq!(auto_a.mm_hash_salt(), Some("router-default"));
    assert_eq!(auto_ab.mm_hash_salt(), Some("router-default"));

    let (vllm_client, engine) = mock_backend_client(MODEL).await;
    let MultimodalData::Vllm(assembled_a) = assemble_multimodal_data(auto_a, &vllm_client, None)
        .await
        .expect("assemble [A]")
    else {
        panic!("expected vLLM data");
    };
    let MultimodalData::Vllm(assembled_ab) = assemble_multimodal_data(auto_ab, &vllm_client, None)
        .await
        .expect("assemble [A, low B]")
    else {
        panic!("expected vLLM data");
    };
    engine.abort();
    assert_eq!(
        assembled_a.mm_hashes[0], assembled_ab.mm_hashes[0],
        "adding a low-detail sibling must preserve A's vLLM cache identifier in auto mode"
    );

    let worker_low = run(
        MmProcessingMode::Worker,
        smg_registry(),
        vec![part_b_low()],
        "<｜deepseek_image｜>".to_string(),
    )
    .await;
    assert_eq!(worker_low.mm_hash_salt(), Some("router-default"));

    let router_low = run(
        MmProcessingMode::Router,
        smg_registry(),
        vec![part_b_low()],
        "<｜deepseek_image｜>".to_string(),
    )
    .await;
    assert_eq!(router_low.mm_hash_salt(), None);
}
