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
    let entry = components.tokenizer_registry.get_by_name("m").unwrap();
    resolve_media(
        &components,
        "m",
        &entry,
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

#[tokio::test]
async fn resolve_media_uses_the_resolved_tokenizer_entry_after_reregistration_or_removal() {
    use llm_tokenizer::mock::MockTokenizer;

    use crate::routers::grpc::regular::stages::testing::components_forwarding_media_of;

    let tok_a: Arc<dyn Tokenizer> = Arc::new(
        MockTokenizer::new()
            .with_tokens(&[("<|img_a|>", 151655)])
            .with_content_format(ChatTemplateContentFormat::OpenAI),
    );
    let tok_b: Arc<dyn Tokenizer> = Arc::new(
        MockTokenizer::new()
            .with_tokens(&[("<|img_b|>", 151999)])
            .with_content_format(ChatTemplateContentFormat::OpenAI),
    );
    let (dir_a, components) = components_forwarding_media_of("m", Arc::clone(&tok_a)).await;
    std::fs::write(
        dir_a.path().join("config.json"),
        r#"{"model_type": "lfm2_vl", "image_token_id": 151655}"#,
    )
    .unwrap();
    let dir_b = tempfile::tempdir().unwrap();
    std::fs::write(
        dir_b.path().join("config.json"),
        r#"{"model_type": "lfm2_vl", "image_token_id": 151999}"#,
    )
    .unwrap();
    let source_a = dir_a.path().to_str().unwrap().to_owned();
    let source_b = dir_b.path().to_str().unwrap().to_owned();

    components.tokenizer_registry.remove_by_id("m");
    let loaded_a = Arc::clone(&tok_a);
    components
        .tokenizer_registry
        .load("tok-a", "m", &source_a, || async move { Ok(loaded_a) })
        .await
        .unwrap();
    let entry_a = components.tokenizer_registry.get_by_name("m").unwrap();

    // Replace "m" with a different registration before resolve_media runs.
    components.tokenizer_registry.remove_by_id("tok-a");
    let loaded_b = Arc::clone(&tok_b);
    components
        .tokenizer_registry
        .load("tok-b", "m", &source_b, || async move { Ok(loaded_b) })
        .await
        .unwrap();

    let image_plan = || {
        MediaPlan::new([llm_multimodal::MediaContentPart::ImageUrl {
            url: "https://a/1.png".to_string().into(),
            detail: None,
            uuid: None,
            max_long_side_pixel: None,
        }])
    };
    let resolved = resolve_media(&components, "m", &entry_a, "test", image_plan, false, false)
        .await
        .unwrap_or_else(|_| panic!("resolve_media must keep the resolved registration"));
    let media = resolved.media.expect("media context");
    assert_eq!(media.tokenizer_id, "tok-a");
    assert_eq!(media.tokenizer_source, source_a);
    assert_eq!(
        media.model_config.as_ref().unwrap().config["image_token_id"],
        151655
    );
    assert_eq!(media.placeholders.get(Modality::Image), Some("<|img_a|>"));

    // Removing the registration altogether must still resolve from the captured snapshot.
    components.tokenizer_registry.remove_by_id("tok-b");
    let after_delete = resolve_media(&components, "m", &entry_a, "test", image_plan, false, false)
        .await
        .unwrap_or_else(|_| panic!("resolve_media must not fail after concurrent removal"));
    let media = after_delete.media.expect("media context after removal");
    assert_eq!(media.tokenizer_id, "tok-a");
    assert_eq!(media.tokenizer_source, source_a);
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
                    let entry = components.tokenizer_registry.get_by_name("m").unwrap();
                    let resolved = resolve_media(
                        &components,
                        "m",
                        &entry,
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
