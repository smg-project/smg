use serde_json::Value;

use super::*;

async fn resolve_image_without_a_spec(
    format: ChatTemplateContentFormat,
) -> Result<ResolvedMedia, Response> {
    use llm_tokenizer::mock::MockTokenizer;

    use crate::routers::grpc::regular::stages::testing::components_forwarding_media_of;

    let tokenizer: Arc<dyn Tokenizer> = Arc::new(MockTokenizer::new().with_content_format(format));
    let (_dir, components) = components_forwarding_media_of("m", Arc::clone(&tokenizer)).await;
    let entry = components
        .tokenizer_registry
        .get_by_name("m")
        .expect("registered tokenizer entry");
    resolve_media(
        &components,
        "m",
        entry,
        "test",
        || {
            MediaPlan::new([llm_multimodal::MediaContentPart::ImageUrl {
                url: "https://a/1.png".to_string().into(),
                detail: None,
                uuid: None,
                max_long_side_pixel: None,
            }])
        },
        false,
        false,
    )
    .await
}

#[tokio::test]
async fn media_nothing_would_anchor_is_refused_before_rendering() {
    let Err(refused) = resolve_image_without_a_spec(ChatTemplateContentFormat::String).await else {
        panic!("an image that nothing would anchor in the prompt is refused");
    };
    assert_eq!(refused.status(), http::StatusCode::BAD_REQUEST);
    assert_eq!(
        refused
            .headers()
            .get("x-smg-error-code")
            .and_then(|code| code.to_str().ok()),
        Some("multimodal_not_supported")
    );
    let body = axum::body::to_bytes(refused.into_body(), usize::MAX)
        .await
        .unwrap();
    let body: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(
        body["error"]["message"],
        "image input is not supported by model 'm': its chat template takes text content \
             only and the gateway writes no media placeholder for this model"
    );

    let Ok(served) = resolve_image_without_a_spec(ChatTemplateContentFormat::OpenAI).await else {
        panic!("a template that takes content parts writes the anchor itself");
    };
    assert!(served
        .placeholders()
        .is_some_and(PlaceholderTokens::is_worker_only));
}

#[test]
fn a_request_without_media_is_observed_with_no_images_and_a_token_count_is_not() {
    use llm_tokenizer::mock::MockTokenizer;

    use crate::{
        observability::metrics::test_support::{assert_metric, render_with_recorder},
        routers::grpc::regular::stages::testing::components_forwarding_media_of,
    };

    let scrape_after_resolving = |record_media: bool| {
        render_with_recorder(|| {
            tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap()
                .block_on(async {
                    let tokenizer: Arc<dyn Tokenizer> = Arc::new(MockTokenizer::new());
                    let (_dir, components) =
                        components_forwarding_media_of("m", Arc::clone(&tokenizer)).await;
                    let entry = components
                        .tokenizer_registry
                        .get_by_name("m")
                        .expect("registered tokenizer entry");
                    let resolved = resolve_media(
                        &components,
                        "m",
                        entry,
                        "test",
                        || MediaPlan::new([]),
                        record_media,
                        false,
                    )
                    .await;
                    assert!(resolved.is_ok_and(|resolved| resolved.media.is_none()));
                });
        })
    };

    let request = scrape_after_resolving(true);
    let series = ["model=\"m\"", "source_class=\"none\""];
    assert_metric(&request, "smg_mm_request_images_count", &series, "1");
    assert_metric(&request, "smg_mm_request_images_sum", &series, "0");

    let token_count = scrape_after_resolving(false);
    assert!(
        !token_count.contains("smg_mm_request_images"),
        "a token count is not a request the family observes:\n{token_count}"
    );
}

#[tokio::test]
async fn resolve_media_uses_the_passed_snapshot_after_reregistration() {
    use http::StatusCode;
    use llm_tokenizer::mock::MockTokenizer;
    use openai_protocol::{
        model_card::ModelCard,
        worker::{HealthCheckConfig, RuntimeType},
    };
    use smg_worker::identity::basic::ConnectionMode;

    use crate::{
        app_context::testing::app_context_for_tests,
        config::RouterConfig,
        endpoints::tokenize::remove_tokenizer,
        routers::{
            common::snapshot::WorkerRegistry,
            grpc::{
                backend_client::BasicWorkerBuilder,
                multimodal::{MultimodalComponents, MultimodalSettings},
                regular::stages::testing::components_over,
                utils::lookup_tokenizer_for_media,
            },
        },
    };

    const MODEL: &str = "org/multimodal-swap";
    let image_plan = || {
        MediaPlan::new([llm_multimodal::MediaContentPart::ImageUrl {
            url: "https://a/1.png".to_string().into(),
            detail: None,
            uuid: None,
            max_long_side_pixel: None,
        }])
    };

    for (label, v2_config) in [
        (
            "same family with different image_token_id",
            Some(r#"{"model_type": "qwen2_vl", "image_token_id": 200001}"#),
        ),
        (
            "different family with incompatible placeholder vocabulary",
            Some(r#"{"model_type": "step3_vl", "image_token_id": 128080}"#),
        ),
        ("removal without re-registration", None),
    ] {
        let dir_v1 = tempfile::tempdir().expect("v1 dir");
        std::fs::write(
            dir_v1.path().join("config.json"),
            r#"{"model_type": "qwen2_vl", "image_token_id": 151655}"#,
        )
        .expect("write v1 config");
        let source_v1 = dir_v1.path().to_str().expect("utf-8 path").to_owned();

        let workers = WorkerRegistry::new();
        workers
            .register(Arc::new(
                BasicWorkerBuilder::new("grpc://127.0.0.1:9832")
                    .worker_type(WorkerType::Regular)
                    .connection_mode(ConnectionMode::Grpc)
                    .runtime_type(RuntimeType::Sglang)
                    .model(ModelCard::new(MODEL))
                    .health_config(HealthCheckConfig {
                        disable_health_check: true,
                        ..Default::default()
                    })
                    .build(),
            ))
            .expect("register worker");
        let app_context = app_context_for_tests(
            RouterConfig::builder()
                .round_robin_policy()
                .build_unchecked(),
            Arc::new(workers),
        );

        let tok_v1: Arc<dyn Tokenizer> =
            Arc::new(MockTokenizer::new().with_tokens(&[("<|image_pad|>", 151655)]));
        let loaded_v1 = Arc::clone(&tok_v1);
        app_context
            .tokenizer_registry
            .load("tok-v1", MODEL, &source_v1, || async move { Ok(loaded_v1) })
            .await
            .expect("register v1");

        let mut multimodal = MultimodalComponents::new(
            Arc::clone(&app_context.multimodal_config_registry),
            None,
            None,
            &MultimodalSettings::default(),
        )
        .expect("multimodal components");
        multimodal.processing = MmProcessingMode::Router;

        let base = Arc::into_inner(components_over(
            Arc::clone(&app_context.tokenizer_registry),
            Arc::clone(&app_context.worker_registry),
        ))
        .expect("unique components");
        let components = Arc::new(SharedComponents {
            multimodal: Some(Arc::new(multimodal)),
            ..base
        });

        let (_, snapshot_v1) =
            lookup_tokenizer_for_media(&components.tokenizer_registry, MODEL, true)
                .expect("v1 entry");
        let snapshot_v1 = snapshot_v1.expect("full tokenizer entry");

        let removed = remove_tokenizer(&app_context, "tok-v1").await;
        assert_eq!(removed.status(), StatusCode::OK, "{label}");

        let _dir_v2 = if let Some(config_json) = v2_config {
            let dir_v2 = tempfile::tempdir().expect("v2 dir");
            std::fs::write(dir_v2.path().join("config.json"), config_json)
                .expect("write v2 config");
            let source_v2 = dir_v2.path().to_str().expect("utf-8 path").to_owned();
            let tok_v2: Arc<dyn Tokenizer> =
                Arc::new(MockTokenizer::new().with_tokens(&[("<im_patch>", 128080)]));
            app_context
                .tokenizer_registry
                .load("tok-v2", MODEL, &source_v2, || async move { Ok(tok_v2) })
                .await
                .expect("register v2");
            Some(dir_v2)
        } else {
            None
        };

        let resolved = resolve_media(
            &components,
            MODEL,
            snapshot_v1,
            "test",
            image_plan,
            false,
            false,
        )
        .await
        .unwrap_or_else(|err| panic!("{label}: resolve_media failed with {}", err.status()));
        let media = resolved.media.expect("media context");
        assert_eq!(media.tokenizer_id, "tok-v1", "{label}");
        assert_eq!(media.tokenizer_source, source_v1, "{label}");
        assert_eq!(
            media.placeholders.get(Modality::Image),
            Some("<|image_pad|>"),
            "{label}"
        );
        assert_eq!(
            media.model_config.as_ref().expect("retained config").config["image_token_id"],
            151655,
            "{label}"
        );
        assert!(
            app_context
                .multimodal_config_registry
                .get("tok-v1")
                .is_none(),
            "{label}: evicted v1 config must not be cached"
        );
        assert!(
            app_context
                .multimodal_config_registry
                .get("tok-v2")
                .is_none(),
            "{label}: v2 config must not be read by v1 request"
        );
    }
}

#[test]
fn resolve_empty_media_records_zero_images_and_picks_order() {
    use llm_tokenizer::{mock::MockTokenizer, traits::RendererCapabilities};

    use crate::observability::metrics::test_support::{assert_metric, render_with_recorder};

    let plain = MockTokenizer::new();
    let template_text = MockTokenizer::new().with_renderer_capabilities(RendererCapabilities {
        media_handling: MediaHandling::TemplateText,
        ..Default::default()
    });

    let recorded = render_with_recorder(|| {
        let resolved = resolve_empty_media("m", &plain, true);
        assert_eq!(resolved.media_order, MediaPartOrder::MediaFirst);
        assert!(resolved.media.is_none());
    });
    let series = ["model=\"m\"", "source_class=\"none\""];
    assert_metric(&recorded, "smg_mm_request_images_count", &series, "1");
    assert_metric(&recorded, "smg_mm_request_images_sum", &series, "0");

    let unrecorded = render_with_recorder(|| {
        let resolved = resolve_empty_media("m", &template_text, false);
        assert_eq!(resolved.media_order, MediaPartOrder::Authored);
        assert!(resolved.media.is_none());
    });
    assert!(
        !unrecorded.contains("smg_mm_request_images"),
        "{unrecorded}"
    );
}
