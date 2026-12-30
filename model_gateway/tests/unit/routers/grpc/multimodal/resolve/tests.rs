use llm_tokenizer::traits::Tokenizer;
use serde_json::Value;

use super::*;

async fn resolve_image_without_a_spec(
    format: ChatTemplateContentFormat,
) -> Result<ResolvedMedia, Response> {
    use llm_tokenizer::mock::MockTokenizer;

    use crate::routers::grpc::regular::stages::testing::components_forwarding_media_of;

    let tokenizer: Arc<dyn Tokenizer> = Arc::new(MockTokenizer::new().with_content_format(format));
    let (_dir, components) = components_forwarding_media_of("m", Arc::clone(&tokenizer)).await;
    let published = PublishedTokenizer::resolve(&components.tokenizer_registry, "m").unwrap();
    resolve_media(
        &components,
        "m",
        &published,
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
                    let published =
                        PublishedTokenizer::resolve(&components.tokenizer_registry, "m").unwrap();
                    let resolved = resolve_media(
                        &components,
                        "m",
                        &published,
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
async fn resolve_media_uses_the_resolved_registration_after_concurrent_delete_and_reregister() {
    use llm_tokenizer::mock::MockTokenizer;

    use crate::routers::grpc::regular::stages::testing::components_forwarding_media_of;

    let tok_a: Arc<dyn Tokenizer> =
        Arc::new(MockTokenizer::new().with_content_format(ChatTemplateContentFormat::OpenAI));
    let (dir_a, components) = components_forwarding_media_of("m", Arc::clone(&tok_a)).await;
    let source_a = dir_a.path().to_str().unwrap().to_owned();
    let published_a = PublishedTokenizer::resolve(&components.tokenizer_registry, "m").unwrap();
    let id_a = published_a.id.clone();

    assert!(components.tokenizer_registry.remove_by_id(&id_a).is_some());
    let dir_b = tempfile::tempdir().unwrap();
    std::fs::write(dir_b.path().join("config.json"), "not valid json").unwrap();
    let tok_b: Arc<dyn Tokenizer> =
        Arc::new(MockTokenizer::new().with_content_format(ChatTemplateContentFormat::OpenAI));
    components
        .tokenizer_registry
        .load("id-b", "m", dir_b.path().to_str().unwrap(), || async move {
            Ok(tok_b)
        })
        .await
        .unwrap();

    let resolved = resolve_media(
        &components,
        "m",
        &published_a,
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
    .expect("resolve_media must use registration A, not the newer registration B");
    let media = resolved.media.expect("media context");
    assert_eq!(media.tokenizer_id, id_a);
    assert_eq!(media.tokenizer_source, source_a);
}

#[tokio::test]
async fn resolve_media_uses_preloaded_bundle_config_without_disk_or_registry() {
    use llm_multimodal::PreProcessorConfig;
    use llm_tokenizer::mock::MockTokenizer;

    use crate::routers::grpc::{
        multimodal::RegisteredConfigSource,
        regular::stages::testing::components_forwarding_media_of,
    };

    let tok: Arc<dyn Tokenizer> =
        Arc::new(MockTokenizer::new().with_content_format(ChatTemplateContentFormat::OpenAI));
    let (_dir, components) = components_forwarding_media_of("m", Arc::clone(&tok)).await;
    let preloaded = Arc::new(MultimodalModelConfig::new(
        serde_json::json!({"model_type": "llama", "architectures": ["LlamaForCausalLM"]}),
        PreProcessorConfig::default(),
        None,
    ));
    let published = PublishedTokenizer {
        id: "bundle-only-id".to_owned(),
        name: "m".to_owned(),
        config_source: "/bundle-only/not-on-disk".to_owned(),
        source: "/bundle-only/not-on-disk".to_owned(),
        tokenizer: tok,
        chat_template_path: None,
        worker_owned: true,
        multimodal: Some(RegisteredConfigSource::Preloaded(Arc::clone(&preloaded))),
    };

    let resolved = resolve_media(
        &components,
        "m",
        &published,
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
    .expect("preloaded bundle config must resolve without touching disk or config registry");
    let media = resolved.media.expect("media context");
    assert!(Arc::ptr_eq(
        media.model_config.as_ref().unwrap(),
        &preloaded
    ));
}

#[tokio::test]
async fn resolve_media_keeps_config_json_only_policy_after_delete() {
    use llm_tokenizer::mock::MockTokenizer;

    use crate::routers::grpc::{
        multimodal::RegisteredConfigSource,
        regular::stages::testing::components_forwarding_media_of,
    };

    let tok: Arc<dyn Tokenizer> =
        Arc::new(MockTokenizer::new().with_content_format(ChatTemplateContentFormat::OpenAI));
    let (_dir, components) = components_forwarding_media_of("m", Arc::clone(&tok)).await;
    let tekken_only = tempfile::tempdir().unwrap();
    std::fs::write(
        tekken_only.path().join("tekken.json"),
        serde_json::json!({
            "config": {"pattern": "", "num_vocab_tokens": 1, "default_vocab_size": 1, "default_num_special_tokens": 0, "version": "v7"},
            "vocab": [{"rank": 0, "token_bytes": "YQ==", "token_str": "a"}],
            "special_tokens": [],
            "image": {"image_patch_size": 14, "max_image_size": 1540, "spatial_merge_size": 2}
        })
        .to_string(),
    )
    .unwrap();
    let published = PublishedTokenizer {
        id: "deleted-id".to_owned(),
        name: "m".to_owned(),
        config_source: tekken_only.path().to_str().unwrap().to_owned(),
        source: tekken_only.path().to_str().unwrap().to_owned(),
        tokenizer: tok,
        chat_template_path: None,
        worker_owned: true,
        multimodal: Some(RegisteredConfigSource::ConfigJsonOnly),
    };
    components
        .multimodal
        .as_ref()
        .unwrap()
        .config_registry
        .remove("deleted-id");

    let refused = resolve_media(
        &components,
        "m",
        &published,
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
    .err()
    .expect("ConfigJsonOnly policy must refuse a tekken-only dir even after DELETE");
    assert_eq!(refused.status(), http::StatusCode::BAD_REQUEST);
}
