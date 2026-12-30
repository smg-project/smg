use super::*;

#[test]
fn a_rate_limit_still_applies_when_a_retry_has_a_previous_engine_error() {
    let refusal = error::too_many_requests("rate_limit_exceeded", "try later");
    assert!(!RequestPipeline::no_retry_placement(&refusal));
}

/// The replacement decode needs a prefill in its pairing island with a vision
/// encoder to process the image references.
#[tokio::test]
async fn thinking_token_budget_retries_only_on_a_pair_that_accepts_the_built_request() {
    use llm_tokenizer::chat_template::ChatTemplateContentFormat;
    use smg_worker::labels::SUPPORTS_THINKING_TOKEN_BUDGET_LABEL;

    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("config.json"), r#"{"model_type":"test"}"#).unwrap();
    let tokenizers = Arc::new(TokenizerRegistry::new());
    let tokenizer = MockTokenizer::new()
        .with_content_format(ChatTemplateContentFormat::OpenAI)
        .with_deferred_chat_ids(vec![1, 2]);
    tokenizers
        .load("test", MODEL, dir.path().to_str().unwrap(), || async {
            Ok(Arc::new(tokenizer) as Arc<dyn Tokenizer>)
        })
        .await
        .unwrap();

    // A full queue and a queue timeout both leave the first decode as the
    // only engine that answered. An admitted second pair owns its own answer.
    for (alternative_vision, busy_queue_size, expected_status, expected_sends) in [
        ("false", None, http::StatusCode::INTERNAL_SERVER_ERROR, 1),
        ("true", Some(0), http::StatusCode::INTERNAL_SERVER_ERROR, 1),
        ("true", Some(1), http::StatusCode::INTERNAL_SERVER_ERROR, 1),
        ("true", None, http::StatusCode::OK, 2),
    ] {
        let admission = busy_queue_size
            .map(|size| Arc::new(PrefillAdmission::new(1, size, Duration::from_millis(20))));
        let mut _occupant = None;
        let registry = Arc::new(WorkerRegistry::new());
        let prefill = GatedScheduler::default();
        let decode = GatedScheduler {
            fail_first_internal: true,
            ..Default::default()
        };
        for (island, prefill_vision) in [("a", "true"), ("b", alternative_vision)] {
            for (role, vision, scheduler) in [
                (WorkerType::Prefill, prefill_vision, &prefill),
                (WorkerType::Decode, "true", &decode),
            ] {
                let port = Shape::Sequential.serve(scheduler.clone()).await;
                let registered = register_worker_of_runtime(
                    &registry,
                    port,
                    role,
                    RuntimeType::Vllm,
                    &[
                        (SUPPORTS_THINKING_TOKEN_BUDGET_LABEL, "true"),
                        ("pairing_protocol", island),
                        ("mm_processor", "inprocess"),
                        (SUPPORTS_VISION_LABEL, vision),
                    ],
                );
                if island == "b" && matches!(role, WorkerType::Prefill) {
                    if let Some(admission) = &admission {
                        _occupant = Some(
                            admission
                                .admit(None, select_worker(&registered))
                                .await
                                .unwrap(),
                        );
                    }
                }
            }
        }
        let deps = PipelineDeps::new(
            registry.clone(),
            placing_by("round_robin"),
            admission,
            None,
            NO_DEADLINE,
        );
        let pipeline = RequestPipeline::build(Endpoint::Chat, Mode::PrefillDecode, &deps).unwrap();
        let mut request = one_pixel_image_chat();
        request["thinking_token_budget"] = 0.into();
        let response = chat_response_with_retries(
            &pipeline,
            shared_components(tokenizers.clone(), registry, true),
            request,
            Some(&fast_retry_config(3)),
        )
        .await;
        let (status, body) = chat_body(response).await;
        assert_eq!(status, expected_status, "{body}");
        if status.is_server_error() {
            let message = body["error"]["message"].as_str().unwrap();
            assert!(
                message.contains("release-test induced engine failure"),
                "{body}"
            );
        }
        assert_eq!(prefill.started.load(Ordering::SeqCst), expected_sends);
        assert_eq!(decode.started.load(Ordering::SeqCst), expected_sends);
    }
}
