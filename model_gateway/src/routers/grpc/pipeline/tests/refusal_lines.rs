use tracing::Level;

use super::*;
use crate::{
    config::RouterConfig,
    observability::logging::test_support::{test_subscriber, LinesAtWarnOrAbove},
    routers::grpc::multimodal::{hub_answering, HubEnv},
};

fn marked(response: &Response) -> bool {
    response.extensions().get::<ReportedRefusal>().is_some()
}

#[tokio::test]
async fn a_refusal_block_with_a_503_leaves_the_report_to_the_access_log() {
    use placement::{
        hold::{engine_under, holding_spec, limited_spec},
        tests::engine_registry,
    };

    let registry = Arc::new(WorkerRegistry::new());
    register_worker(&registry, 1, WorkerType::Regular);
    let limits = serde_json::json!([{
        "shared": true, "tokens_per_minute": 1, "mode": "enforce",
        "refusal": { "status": 503 }
    }]);
    let spec = limited_spec(holding_spec(1000, false), limits);
    let policies = Arc::new(engine_registry());
    policies.set_engine(engine_under(&registry, &spec));
    let deps = PipelineDeps::new(
        registry.clone(),
        policies,
        None,
        None,
        Duration::from_secs(60),
    );
    let pipeline =
        RequestPipeline::build(Endpoint::Completion, Mode::Regular, &deps).expect("pipeline");
    let components = components(registry).await;
    let lines = LinesAtWarnOrAbove::default();
    let _subscriber = test_subscriber(lines.clone());

    let response = pipeline
        .execute_completion(
            completion_request(false),
            None,
            MODEL.to_string(),
            components,
            Some(TenantRequestMeta::new(TenantKey::new("test-tenant"))),
            Some(Arc::new(RateLimitCell::new())),
            Some(&fast_retry_config(1)),
        )
        .await;

    assert_eq!(response.status(), http::StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        error::extract_error_code_from_response(&response),
        "policy_rate_limit_exceeded"
    );
    assert!(!marked(&response));
    assert!(lines.lines().is_empty(), "{:?}", lines.lines());
}

#[tokio::test]
async fn an_overload_shed_in_worker_selection_is_marked_and_writes_no_error_lines() {
    let registry = Arc::new(WorkerRegistry::new());
    registry.set_overload_shed(true);
    let worker = register_worker(&registry, 1, WorkerType::Regular);
    worker.set_overloaded(true);
    let shedding = RouterConfig {
        worker_overload_shed: true,
        ..RouterConfig::default()
    };
    let deps = PipelineDeps::new(
        registry.clone(),
        Arc::new(placement::hold::placing_by(&shedding, &registry)),
        None,
        None,
        Duration::from_secs(60),
    );
    let pipeline =
        RequestPipeline::build(Endpoint::Completion, Mode::Regular, &deps).expect("pipeline");
    let components = components(registry).await;
    let lines = LinesAtWarnOrAbove::default();
    let _subscriber = test_subscriber(lines.clone());
    let recorder = PrometheusBuilder::new().build_recorder();
    let _metrics = metrics::set_default_local_recorder(&recorder);

    let response = pipeline
        .execute_completion(
            completion_request(false),
            None,
            MODEL.to_string(),
            components,
            None,
            None,
            Some(&fast_retry_config(1)),
        )
        .await;

    assert_eq!(response.status(), http::StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        error::extract_error_code_from_response(&response),
        "worker_overload_protection_shed"
    );
    assert!(marked(&response));
    let page = recorder.handle().render();
    let sheds: Vec<&str> = page
        .lines()
        .filter(|line| line.starts_with("smg_worker_overload_shed_total{"))
        .collect();
    assert_eq!(
        sheds,
        [r#"smg_worker_overload_shed_total{stage="selection"} 1"#]
    );
    let lines = lines.lines();
    assert!(
        !lines.iter().any(|(level, _)| *level == Level::ERROR),
        "an intentional overload shed must emit no ERROR lines: {lines:?}"
    );
}

#[tokio::test]
async fn an_overload_shed_in_pd_decode_admission_is_marked_and_writes_no_error_lines() {
    use crate::observability::logging::test_support::every_line;

    let prefill_port = spawn_stub(GatedScheduler::default()).await;
    let narrow_decode_port = spawn_stub(GatedScheduler::default()).await;

    let registry = Arc::new(WorkerRegistry::new());
    register_worker(&registry, prefill_port, WorkerType::Prefill);
    register_worker_with_labels(
        &registry,
        narrow_decode_port,
        WorkerType::Decode,
        &[("max_running_requests", "1")],
    );
    // Wide decode in membership keeps `widest_decode_short_of` returning `None` so `admit_decode`
    // sheds (503) instead of refusing 400; marking it overloaded makes selection pick the narrow
    // decode.
    let wide_decode = register_worker_with_labels(
        &registry,
        1,
        WorkerType::Decode,
        &[("max_running_requests", "4")],
    );
    registry.set_worker_overloaded(&wide_decode, true);

    let pipeline = completion_pipeline(&registry, Mode::PrefillDecode);
    let components = components(registry).await;
    let request: Arc<CompletionRequest> = Arc::new(
        serde_json::from_value(serde_json::json!({
            "model": MODEL,
            "prompt": "Hello world",
            "stream": false,
            "n": 2,
        }))
        .expect("completion request"),
    );
    let captured = every_line();

    let response = pipeline
        .execute_completion(
            request,
            None,
            MODEL.to_string(),
            components,
            None,
            None,
            Some(&fast_retry_config(1)),
        )
        .await;

    assert_eq!(response.status(), http::StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        error::extract_error_code_from_response(&response),
        "worker_overload_protection_shed"
    );
    assert!(
        marked(&response),
        "run_attempt shed must be marked reported"
    );
    captured.assert(|lines| {
        if lines.iter().any(|line| line.contains(" ERROR ")) {
            return Err(format!(
                "a PD decode-admission shed must emit no ERROR lines: {lines:?}"
            ));
        }
        if !lines
            .iter()
            .any(|line| line.contains("RequestPipeline::run_attempt"))
        {
            return Err(format!("expected run_attempt refusal line in {lines:?}"));
        }
        Ok(())
    });
}

#[tokio::test]
async fn a_refusal_no_stage_reports_is_left_to_the_access_logs_line() {
    let model_dir = unreadable_model_dir();
    let (pipeline, components, _) = chat_pipeline_over(
        RuntimeType::TokenSpeed,
        LANGUAGE_MODEL_ONLY,
        model_dir.path(),
    )
    .await;
    let lines = LinesAtWarnOrAbove::default();
    let _subscriber = test_subscriber(lines.clone());

    let response = chat_response(&pipeline, components, one_pixel_image_chat()).await;

    assert_eq!(response.status(), http::StatusCode::BAD_REQUEST);
    assert_eq!(
        error::extract_error_code_from_response(&response),
        "multimodal_not_supported"
    );
    assert!(!marked(&response));
    assert!(lines.lines().is_empty(), "{:?}", lines.lines());
}

async fn image_answer_over_model_config(config: &str) -> (Response, Vec<(Level, String)>) {
    let model_dir = tempfile::tempdir().expect("a model directory");
    std::fs::write(model_dir.path().join("config.json"), config).expect("the model's config");
    image_answer_over_model_dir(model_dir.path()).await
}

async fn image_answer_over_model_dir(model_dir: &Path) -> (Response, Vec<(Level, String)>) {
    let (pipeline, pooled, _) = chat_pipeline_over(RuntimeType::Sglang, &[], model_dir).await;
    let tokenizer = Arc::new(MockTokenizer::new()) as Arc<dyn Tokenizer>;
    let tokenizer_registry = Arc::new(TokenizerRegistry::new());
    tokenizer_registry
        .load(
            "tokenizer-id",
            MODEL,
            model_dir.to_str().expect("a UTF-8 path"),
            || async move { Ok(tokenizer) },
        )
        .await
        .expect("load the tokenizer");
    let mut multimodal = MultimodalComponents::new(
        Arc::new(MultimodalConfigRegistry::new()),
        None,
        None,
        &MultimodalSettings::default(),
    )
    .expect("multimodal components");
    multimodal.processing = openai_protocol::worker::MmProcessingMode::Router;
    let mut components =
        shared_components(tokenizer_registry, pooled.worker_registry.clone(), false);
    Arc::get_mut(&mut components)
        .expect("the components are not shared yet")
        .multimodal = Some(Arc::new(multimodal));
    let lines = LinesAtWarnOrAbove::default();
    let _subscriber = test_subscriber(lines.clone());

    let response = chat_response(&pipeline, components, one_pixel_image_chat()).await;

    (response, lines.lines())
}

#[tokio::test]
async fn media_the_preparation_refuses_is_one_warn_and_marked() {
    let (response, lines) = image_answer_over_model_config(r#"{"model_type":"llama"}"#).await;

    assert_eq!(response.status(), http::StatusCode::BAD_REQUEST);
    assert_eq!(
        error::extract_error_code_from_response(&response),
        "invalid_multimodal_request"
    );
    assert!(marked(&response));
    assert_eq!(
        lines,
        [(
            Level::WARN,
            "Failed to prepare the multimodal prompt plan".to_string()
        )]
    );
}

async fn a_deployment_fault_keeps_the_stages_error_line(config: &str, cause: &str) {
    let (response, lines) = image_answer_over_model_config(config).await;

    assert_eq!(response.status(), http::StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(
        error::extract_error_code_from_response(&response),
        "multimodal_processing_failed"
    );
    assert!(!marked(&response));
    assert_eq!(lines.len(), 2, "{lines:?}");
    assert_eq!(
        lines[0],
        (
            Level::ERROR,
            "Failed to prepare the multimodal prompt plan".to_string()
        )
    );
    assert!(
        lines[1].0 == Level::ERROR && lines[1].1.starts_with("Stage "),
        "{lines:?}"
    );
    let body = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("the answer's body");
    let body = String::from_utf8_lossy(&body);
    assert!(!body.contains(cause), "{body}");
    assert!(body.contains("the request is not at fault"), "{body}");
}

#[tokio::test]
async fn media_of_a_model_whose_config_cannot_be_loaded_keeps_the_stages_error_line() {
    a_deployment_fault_keeps_the_stages_error_line("{", "Failed to parse config.json").await;
}

#[tokio::test]
async fn media_for_a_vocabulary_without_the_placeholder_token_keeps_the_stages_error_line() {
    a_deployment_fault_keeps_the_stages_error_line(
        r#"{"model_type":"llava"}"#,
        "placeholder token '<image>' is missing from the tokenizer vocabulary",
    )
    .await;
}

#[tokio::test]
async fn media_of_a_model_whose_config_is_found_nowhere_keeps_the_answer_it_had() {
    use std::sync::atomic::{AtomicU16, Ordering};

    let home = tempfile::tempdir().expect("a hub cache");
    let model_dir = tempfile::tempdir().expect("a model directory with no config.json");
    let repository = Path::new("cell/absent");
    let hub_answer = Arc::new(AtomicU16::new(404));
    let endpoint = hub_answering(hub_answer.clone()).await;
    let _env = HubEnv::set(home.path(), &endpoint).await;
    let stage_line = [(
        Level::ERROR,
        "Failed to prepare the multimodal prompt plan".to_string(),
    )];

    // The directory's turn runs under the hub's 503: a lookup would make its answer a 502.
    for (source, status) in [
        (model_dir.path(), 503),
        (repository, 404),
        (repository, 401),
        (repository, 403),
    ] {
        hub_answer.store(status, Ordering::SeqCst);
        let (response, lines) = image_answer_over_model_dir(source).await;

        assert_eq!(
            response.status(),
            http::StatusCode::BAD_REQUEST,
            "the hub's {status}"
        );
        assert_eq!(
            error::extract_error_code_from_response(&response),
            "invalid_multimodal_request",
            "the hub's {status}"
        );
        assert!(!marked(&response), "the hub's {status}");
        assert_eq!(lines, stage_line, "the hub's {status}");
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("the answer's body");
        let body = String::from_utf8_lossy(&body);
        assert!(
            body.contains("Failed to resolve model config directory"),
            "the hub's {status}: {body}"
        );
    }

    hub_answer.store(503, Ordering::SeqCst);
    let (response, lines) = image_answer_over_model_dir(repository).await;
    assert_eq!(response.status(), http::StatusCode::BAD_GATEWAY);
    assert_eq!(
        error::extract_error_code_from_response(&response),
        "multimodal_config_unavailable"
    );
    assert!(!marked(&response));
    assert_eq!(lines.first(), stage_line.first(), "{lines:?}");
}

async fn both_doors_over(
    tokenizer: Arc<dyn Tokenizer>,
) -> (RequestPipeline, RequestPipeline, Arc<SharedComponents>) {
    let tokenizer_registry = Arc::new(TokenizerRegistry::new());
    tokenizer_registry
        .load(
            "tokenizer-id",
            MODEL,
            "test",
            || async move { Ok(tokenizer) },
        )
        .await
        .expect("load the tokenizer");
    let worker_registry = Arc::new(WorkerRegistry::new());
    register_worker(&worker_registry, 1, WorkerType::Regular);
    let components = shared_components(tokenizer_registry, worker_registry.clone(), false);
    let deps = PipelineDeps::new(
        worker_registry,
        Arc::new(placement::tests::placing("random")),
        None,
        None,
        Duration::from_secs(60),
    );
    let chat = RequestPipeline::build(Endpoint::Chat, Mode::Regular, &deps).expect("chat pipeline");
    let messages = RequestPipeline::build(Endpoint::Messages, Mode::Regular, &deps)
        .expect("messages pipeline");
    (chat, messages, components)
}

async fn one_turn_through_both_doors(
    chat: &RequestPipeline,
    messages: &RequestPipeline,
    components: Arc<SharedComponents>,
) -> [Response; 2] {
    let from_chat = chat_response(
        chat,
        components.clone(),
        serde_json::json!({"model": MODEL, "messages": [{"role": "user", "content": "hi"}]}),
    )
    .await;
    let request: Arc<CreateMessageRequest> = Arc::new(
        serde_json::from_value(serde_json::json!({
            "model": MODEL, "max_tokens": 8, "messages": [{"role": "user", "content": "hi"}]
        }))
        .expect("messages request"),
    );
    let tools = MessagesTools::from(&*request);
    let from_messages = messages
        .execute_messages(
            request,
            tools,
            None,
            MODEL.to_string(),
            components,
            None,
            None,
            None,
        )
        .await;
    [from_chat, from_messages]
}

#[tokio::test]
async fn a_conversation_the_template_refuses_is_one_warn_and_marked_on_both_doors() {
    let tokenizer = Arc::new(
        MockTokenizer::new()
            .with_chat_template("{{ raise_exception('the roles must alternate') }}")
            .expect("a template that refuses"),
    ) as Arc<dyn Tokenizer>;
    let (chat, messages, components) = both_doors_over(tokenizer).await;
    let lines = LinesAtWarnOrAbove::default();
    let _subscriber = test_subscriber(lines.clone());

    let answers = one_turn_through_both_doors(&chat, &messages, components).await;

    for response in &answers {
        assert_eq!(response.status(), http::StatusCode::BAD_REQUEST);
        assert_eq!(
            error::extract_error_code_from_response(response),
            "process_messages_failed"
        );
        assert!(marked(response));
    }
    assert_eq!(
        lines.lines(),
        [
            (Level::WARN, "Failed to process chat messages".to_string()),
            (Level::WARN, "Failed to process messages".to_string()),
        ]
    );
}

#[tokio::test]
async fn a_template_that_fails_on_its_own_is_a_500_with_the_error_lines_on_both_doors() {
    let tokenizer = Arc::new(
        MockTokenizer::new()
            .with_chat_template("{% include 'tools.jinja' %}")
            .expect("a template that compiles and cannot render"),
    ) as Arc<dyn Tokenizer>;
    let (chat, messages, components) = both_doors_over(tokenizer).await;
    let lines = LinesAtWarnOrAbove::default();
    let _subscriber = test_subscriber(lines.clone());

    let answers = one_turn_through_both_doors(&chat, &messages, components).await;

    for response in &answers {
        assert_eq!(response.status(), http::StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(
            error::extract_error_code_from_response(response),
            "chat_template_render_failed"
        );
        assert!(!marked(response));
    }
    let lines = lines.lines();
    assert_eq!(lines.len(), 4, "{lines:?}");
    assert_eq!(
        [&lines[0], &lines[2]],
        [
            &(Level::ERROR, "Failed to process chat messages".to_string()),
            &(Level::ERROR, "Failed to process messages".to_string()),
        ]
    );
    for line in [&lines[1], &lines[3]] {
        assert!(
            line.0 == Level::ERROR && line.1.starts_with("Stage "),
            "{lines:?}"
        );
    }
    for response in answers {
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("the answer's body");
        let body = String::from_utf8_lossy(&body);
        assert!(
            body.contains(
                "Failed to apply chat template: Failed to render template: template not found: "
            ),
            "{body}"
        );
    }
}

#[tokio::test]
async fn a_render_that_stops_on_a_value_stays_a_400_on_both_doors() {
    for template in [
        "{{ messages[1]['content'] }}",
        "{% for part in 42 %}{{ part }}{% endfor %}",
        "{% if messages[0].content == 'hello' %}{% macro greet() %}hi there{% endmacro %}\
         {% endif %}{{ greet() }}",
    ] {
        let tokenizer = Arc::new(
            MockTokenizer::new()
                .with_chat_template(template)
                .expect("a template that compiles"),
        ) as Arc<dyn Tokenizer>;
        let (chat, messages, components) = both_doors_over(tokenizer).await;
        let lines = LinesAtWarnOrAbove::default();
        let _subscriber = test_subscriber(lines.clone());

        let answers = one_turn_through_both_doors(&chat, &messages, components).await;

        for response in &answers {
            assert_eq!(
                response.status(),
                http::StatusCode::BAD_REQUEST,
                "{template}"
            );
            assert_eq!(
                error::extract_error_code_from_response(response),
                "process_messages_failed",
                "{template}"
            );
            assert!(!marked(response), "{template}");
        }
        assert_eq!(
            lines.lines(),
            [
                (Level::ERROR, "Failed to process chat messages".to_string()),
                (Level::ERROR, "Failed to process messages".to_string()),
            ],
            "{template}"
        );
    }
}

#[tokio::test]
async fn a_template_argument_that_breaks_the_render_stays_a_400() {
    for (template, kwargs, kind) in [
        (
            "{% set ns = namespace(found=false) %}{{ ns.found }}",
            serde_json::json!({"namespace": 0}),
            "invalid operation",
        ),
        (
            "{{ raise_exception('the roles must alternate') }}",
            serde_json::json!({"raise_exception": 0}),
            "invalid operation",
        ),
        (
            "{{ 'Today Date: ' + date_string }}",
            serde_json::json!({"date_string": 20_261_120}),
            "invalid operation",
        ),
        (
            "{% include fragments %}",
            serde_json::json!({"fragments": ["missing.jinja"]}),
            "template not found",
        ),
    ] {
        let tokenizer = Arc::new(
            MockTokenizer::new()
                .with_chat_template(template)
                .expect("a template that compiles"),
        ) as Arc<dyn Tokenizer>;
        let (chat, _, components) = both_doors_over(tokenizer).await;
        let lines = LinesAtWarnOrAbove::default();
        let _subscriber = test_subscriber(lines.clone());

        let response = chat_response(
            &chat,
            components,
            serde_json::json!({
                "model": MODEL,
                "messages": [{"role": "user", "content": "hi"}],
                "chat_template_kwargs": kwargs
            }),
        )
        .await;

        assert_eq!(
            response.status(),
            http::StatusCode::BAD_REQUEST,
            "{template}"
        );
        assert_eq!(
            error::extract_error_code_from_response(&response),
            "process_messages_failed",
            "{template}"
        );
        assert!(!marked(&response), "{template}");
        assert_eq!(
            lines.lines(),
            [(Level::ERROR, "Failed to process chat messages".to_string())],
            "{template}"
        );
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("the answer's body");
        let body = String::from_utf8_lossy(&body);
        assert!(
            body.contains(&format!(
                "Failed to apply chat template: Failed to render template: {kind}: "
            )),
            "{template}: {body}"
        );
    }
}

async fn a_message_with_reasoning_continued_over(
    template: &str,
) -> (Response, Vec<(Level, String)>) {
    let mut tokenizer =
        llm_tokenizer::TiktokenTokenizer::new(llm_tokenizer::TiktokenModel::Cl100kBase)
            .expect("a tokenizer");
    tokenizer
        .set_chat_template(template.to_string())
        .expect("a template that compiles");
    let (chat, _, components) = both_doors_over(Arc::new(tokenizer)).await;
    let lines = LinesAtWarnOrAbove::default();
    let _subscriber = test_subscriber(lines.clone());

    let response = chat_response(
        &chat,
        components,
        serde_json::json!({
            "model": MODEL,
            "continue_final_message": true,
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "Partial", "reasoning_content": "still thinking"}
            ]
        }),
    )
    .await;

    (response, lines.lines())
}

#[tokio::test]
async fn a_continuation_the_render_refuses_stays_a_400() {
    let (response, lines) = a_message_with_reasoning_continued_over(
        "{% for m in messages %}{% if m.role == 'user' %}{{ m.content }}\n{% endif %}{% endfor %}",
    )
    .await;

    assert_eq!(response.status(), http::StatusCode::BAD_REQUEST);
    assert_eq!(
        error::extract_error_code_from_response(&response),
        "process_messages_failed"
    );
    assert!(!marked(&response));
    assert_eq!(
        lines,
        [(Level::ERROR, "Failed to process chat messages".to_string())]
    );
}

#[tokio::test]
async fn a_continuation_over_a_template_that_fails_on_its_own_is_a_500() {
    let (response, lines) =
        a_message_with_reasoning_continued_over("{% include 'tools.jinja' %}").await;

    assert_eq!(response.status(), http::StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(
        error::extract_error_code_from_response(&response),
        "chat_template_render_failed"
    );
    assert!(!marked(&response));
    assert_eq!(lines.len(), 2, "{lines:?}");
    assert_eq!(
        lines[0],
        (Level::ERROR, "Failed to process chat messages".to_string())
    );
    assert!(
        lines[1].0 == Level::ERROR && lines[1].1.starts_with("Stage "),
        "{lines:?}"
    );
    let body = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("the answer's body");
    let body = String::from_utf8_lossy(&body);
    assert!(
        body.contains("Failed to render template: template not found: ")
            && body.contains("its reasoning_content would be lost"),
        "{body}"
    );
}

#[tokio::test]
async fn a_tokenizer_with_no_chat_template_keeps_the_error_line_on_both_doors() {
    let tokenizer_dir = tempfile::tempdir().expect("a tokenizer directory");
    let tokenizer_file = tokenizer_dir.path().join("tokenizer.json");
    std::fs::write(
        &tokenizer_file,
        r#"{"version":"1.0","model":{"type":"WordLevel","vocab":{"[UNK]":0,"hi":1},"unk_token":"[UNK]"}}"#,
    )
    .expect("the tokenizer file");
    let tokenizer = Arc::new(
        HuggingFaceTokenizer::from_file(tokenizer_file.to_str().expect("a UTF-8 path"))
            .expect("a tokenizer with no chat template"),
    ) as Arc<dyn Tokenizer>;
    let (chat, messages, components) = both_doors_over(tokenizer).await;
    let lines = LinesAtWarnOrAbove::default();
    let _subscriber = test_subscriber(lines.clone());

    let answers = one_turn_through_both_doors(&chat, &messages, components).await;

    for response in &answers {
        assert_eq!(response.status(), http::StatusCode::BAD_REQUEST);
        assert_eq!(
            error::extract_error_code_from_response(response),
            "process_messages_failed"
        );
        assert!(!marked(response));
    }
    assert_eq!(
        lines.lines(),
        [
            (Level::ERROR, "Failed to process chat messages".to_string()),
            (Level::ERROR, "Failed to process messages".to_string()),
        ]
    );
    for response in answers {
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("the answer's body");
        let body = String::from_utf8_lossy(&body);
        assert!(
            body.contains(
                "Failed to apply chat template: The model has no chat template. One must be \
                 configured for the model; a request cannot supply it."
            ),
            "{body}"
        );
    }
}

#[tokio::test]
async fn a_responses_input_the_conversion_refuses_is_one_warn_and_marked() {
    let ctx = responses_context(&Arc::new(WorkerRegistry::new()), 0).await;
    let request: Arc<ResponsesRequest> = Arc::new(
        serde_json::from_value(serde_json::json!({
            "model": MODEL,
            "input": [{"type": "message", "role": "user", "content": [
                {"type": "input_file", "file_data": "JVBERi0xLjQK", "filename": "a.pdf"}
            ]}],
        }))
        .expect("responses request"),
    );
    let lines = LinesAtWarnOrAbove::default();
    let _subscriber = test_subscriber(lines.clone());

    let profile = responses_profile(MODEL);
    let response =
        route_responses(&ctx, request, None, anonymous(), MODEL.to_string(), profile).await;

    assert_eq!(response.status(), http::StatusCode::BAD_REQUEST);
    assert_eq!(
        error::extract_error_code_from_response(&response),
        "unsupported_content_part"
    );
    assert!(marked(&response));
    assert_eq!(
        lines.lines(),
        [(
            Level::WARN,
            "Failed to convert ResponsesRequest to ChatCompletionRequest".to_string()
        )]
    );
}

#[tokio::test]
async fn a_generate_input_the_request_gets_wrong_is_one_warn_and_marked() {
    let unknown = MockTokenizer::new().vocab_size() as u32 + 7;
    for body in [
        serde_json::json!({"model": MODEL, "input_ids": [[1, 2], [3]]}),
        serde_json::json!({"model": MODEL, "input_ids": [1, -2, 3]}),
        serde_json::json!({"model": MODEL, "input_ids": [1, unknown]}),
        serde_json::json!({"model": MODEL}),
    ] {
        let input = body.to_string();
        let (pipeline, _, components) = both_doors_over(Arc::new(MockTokenizer::new())).await;
        let request: Arc<GenerateRequest> =
            Arc::new(serde_json::from_value(body).expect("generate request"));
        let lines = LinesAtWarnOrAbove::default();
        let _subscriber = test_subscriber(lines.clone());

        let response = pipeline
            .execute_generate(
                request,
                None,
                MODEL.to_string(),
                components,
                None,
                None,
                None,
            )
            .await;

        assert_eq!(response.status(), http::StatusCode::BAD_REQUEST, "{input}");
        assert_eq!(
            error::extract_error_code_from_response(&response),
            "resolve_input_failed",
            "{input}"
        );
        assert!(marked(&response), "{input}");
        assert_eq!(
            lines.lines(),
            [(Level::WARN, "Failed to resolve generate input".to_string())],
            "{input}"
        );
    }
}

#[tokio::test]
async fn a_failure_in_the_server_class_keeps_the_pipelines_error_line() {
    let port = spawn_stub(GatedScheduler::default()).await;
    let worker_registry = Arc::new(WorkerRegistry::new());
    register_worker(&worker_registry, port, WorkerType::Regular);
    let pipeline = completion_pipeline(&worker_registry, Mode::Regular);
    let components = Arc::new(SharedComponents {
        templates: Arc::new(Templates::new(Arc::new(TokenizerRegistry::new()))),
        published_tokenizers: Arc::new(crate::workflow::PublishedTokenizers::new(Arc::new(
            TokenizerRegistry::new(),
        ))),
        tokenizer_registry: Arc::new(TokenizerRegistry::new()),
        worker_registry,
        parser_resolver: utils::ParserResolver::disabled(),
        multimodal: None,
        tokenizer_autoload: false,
        tokenizer_load_failures: Arc::default(),
    });
    let lines = LinesAtWarnOrAbove::default();
    let _subscriber = test_subscriber(lines.clone());

    let response = pipeline
        .execute_completion(
            completion_request(false),
            None,
            MODEL.to_string(),
            components,
            None,
            None,
            Some(&fast_retry_config(1)),
        )
        .await;

    assert_eq!(response.status(), http::StatusCode::INTERNAL_SERVER_ERROR);
    assert!(!marked(&response));
    let lines = lines.lines();
    assert!(
        lines
            .iter()
            .any(|(level, line)| *level == Level::ERROR && line.starts_with("Stage ")),
        "{lines:?}"
    );
}
