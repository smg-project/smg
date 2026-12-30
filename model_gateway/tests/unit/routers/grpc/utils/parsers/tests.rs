use std::sync::Arc;

use llm_multimodal::MediaPartOrder;
use smg_worker::identity::basic::WorkerType;

use super::*;
use crate::routers::grpc::{
    backend_client::BasicWorkerBuilder,
    testing::worker,
    utils::{chat_utils, message_utils},
};

#[test]
fn constrained_decoding_follows_the_spec_then_the_label_of_the_decode_worker() {
    assert_eq!(
        WorkerDecoding::of(None).policy,
        ConstrainedDecoding::Requested
    );
    assert_eq!(
        WorkerDecoding::of(Some(&worker(&[("constrained_decoding", "always")]))).policy,
        ConstrainedDecoding::Always
    );
    assert_eq!(
        WorkerDecoding::of(Some(&worker(&[("constrained_decoding", "sometimes")]))).policy,
        ConstrainedDecoding::Requested
    );
    assert_eq!(
        WorkerDecoding::of(Some(&worker(&[]))).policy,
        ConstrainedDecoding::Requested
    );
    let spec_wins = BasicWorkerBuilder::new("grpc://engine:50051")
        .worker_type(WorkerType::Regular)
        .label("constrained_decoding", "requested")
        .constrained_decoding(ConstrainedDecoding::Always)
        .build();
    assert_eq!(
        WorkerDecoding::of(Some(&WorkerSelection::Single {
            worker: Arc::new(spec_wins).into(),
        }))
        .policy,
        ConstrainedDecoding::Always
    );
    let prefill = Arc::new(
        BasicWorkerBuilder::new("grpc://prefill:50051")
            .worker_type(WorkerType::Prefill)
            .label("constrained_decoding", "always")
            .build(),
    );
    let decode = Arc::new(
        BasicWorkerBuilder::new("grpc://decode:50051")
            .worker_type(WorkerType::Decode)
            .build(),
    );
    assert_eq!(
        WorkerDecoding::of(Some(&WorkerSelection::Disaggregated {
            encode_assignments: None,
            prefill,
            decode: decode.into(),
            runtime_type: openai_protocol::worker::RuntimeType::TokenSpeed,
        }))
        .policy,
        ConstrainedDecoding::Requested
    );
}

#[test]
fn a_retry_takes_only_workers_that_decide_the_constraint_alike() {
    let always = ("constrained_decoding", "always");
    let first_token = ("constrained_decoding_start", "first_token");
    let older = ("structural_tag_vocabulary", "older");
    let labels: [&[(&str, &str)]; 8] = [
        &[],
        &[first_token],
        &[always, first_token],
        &[always, ("constrained_decoding_start", "after_reasoning")],
        &[always],
        &[always, first_token, older],
        &[older],
        &[always, older],
    ];
    // Each worker's group of alike ones: 0 `requested`, any vocabulary; 1 whole turn, current
    // vocabulary; 2 `always` starting the grammar later or unsaid, any vocabulary; 3 whole turn,
    // older vocabulary.
    let alike = [0, 0, 1, 2, 2, 3, 0, 2];
    let engine = |labels: &[(&str, &str)]| match worker(labels) {
        WorkerSelection::Single { worker } => worker,
        WorkerSelection::Disaggregated { .. } => panic!("expected one worker"),
    };
    let prefill = BasicWorkerBuilder::new("grpc://prefill:50051")
        .worker_type(WorkerType::Prefill)
        .build();
    for (first, first_labels) in labels.iter().enumerate() {
        let decided_on = WorkerDecoding::of(Some(&worker(first_labels)));
        for (other, other_labels) in labels.iter().enumerate() {
            assert_eq!(
                decided_on.decides_alike(&*engine(other_labels)),
                alike[first] == alike[other],
                "decided on {first_labels:?}, retried on {other_labels:?}"
            );
        }
        assert!(decided_on.decides_alike(&prefill));
    }
}

#[test]
fn a_strict_tool_takes_a_grammar_under_auto_where_every_engine_sent_it_compiles_one() {
    let compiles = ("structural_tag_vocabulary", "xgrammar-0.2.7");
    let always = ("constrained_decoding", "always");
    let taken = |workers: &WorkerSelection| WorkerDecoding::of(Some(workers)).strict_tools;
    let engine = |role: WorkerType, labels: &[(&str, &str)]| {
        let mut engine = BasicWorkerBuilder::new("grpc://engine:50051").worker_type(role);
        for (key, value) in labels {
            engine = engine.label(*key, *value);
        }
        Arc::new(engine.build())
    };
    for labels in [&[compiles][..], &[always, compiles]] {
        assert!(taken(&worker(labels)), "a retry keeps it: {labels:?}");
    }
    for labels in [&[][..], &[("structural_tag_vocabulary", "older")]] {
        assert!(!taken(&worker(labels)), "{labels:?}");
    }
    for (prefill, decode, both) in [
        (&[compiles][..], &[compiles][..], true),
        (&[always, compiles], &[compiles], true),
        (&[compiles], &[always, compiles], true),
        (&[], &[compiles], false),
        (&[compiles], &[], false),
    ] {
        let pair = WorkerSelection::Disaggregated {
            encode_assignments: None,
            prefill: engine(WorkerType::Prefill, prefill),
            decode: engine(WorkerType::Decode, decode).into(),
            runtime_type: openai_protocol::worker::RuntimeType::TokenSpeed,
        };
        assert_eq!(taken(&pair), both, "{prefill:?} {decode:?}");
    }
}

#[test]
fn the_structural_tag_vocabulary_follows_the_label_of_the_decode_worker() {
    assert_eq!(WorkerDecoding::of(None).vocabulary, TagVocabulary::Current);
    assert_eq!(
        WorkerDecoding::of(Some(&worker(&[]))).vocabulary,
        TagVocabulary::Current
    );
    assert_eq!(
        WorkerDecoding::of(Some(&worker(&[("structural_tag_vocabulary", "older")]))).vocabulary,
        TagVocabulary::Older
    );
    assert_eq!(
        WorkerDecoding::of(Some(&worker(&[("structural_tag_vocabulary", "current")]))).vocabulary,
        TagVocabulary::Current
    );
    let prefill = Arc::new(
        BasicWorkerBuilder::new("grpc://prefill:50051")
            .worker_type(WorkerType::Prefill)
            .label("structural_tag_vocabulary", "older")
            .build(),
    );
    let decode = Arc::new(
        BasicWorkerBuilder::new("grpc://decode:50051")
            .worker_type(WorkerType::Decode)
            .build(),
    );
    assert_eq!(
        WorkerDecoding::of(Some(&WorkerSelection::Disaggregated {
            encode_assignments: None,
            prefill,
            decode: decode.into(),
            runtime_type: openai_protocol::worker::RuntimeType::TokenSpeed,
        }))
        .vocabulary,
        TagVocabulary::Current
    );
}

#[test]
fn grammar_start_comes_from_the_workers_label() {
    assert_eq!(WorkerDecoding::of(None).start, GrammarStart::Unknown);
    assert_eq!(
        WorkerDecoding::of(Some(&worker(&[]))).start,
        GrammarStart::Unknown
    );
    assert_eq!(
        WorkerDecoding::of(Some(&worker(&[(
            "constrained_decoding_start",
            "after_reasoning"
        )])))
        .start,
        GrammarStart::AfterReasoning
    );
    assert_eq!(
        WorkerDecoding::of(Some(&worker(&[(
            "constrained_decoding_start",
            "first_token"
        )])))
        .start,
        GrammarStart::FirstToken
    );
    assert_eq!(
        WorkerDecoding::of(Some(&worker(&[("constrained_decoding_start", "later")]))).start,
        GrammarStart::Unknown
    );
}

#[test]
fn template_without_a_switch_starts_in_reasoning_when_its_prompt_opens_the_think_block() {
    use llm_tokenizer::MockTokenizer;
    // GLM-5.3: no thinking switch, the generation prompt ends in `<think>`.
    // No request field can switch thinking off, so none may disarm the parser.
    let always_thinks = MockTokenizer::new()
        .with_thinking_toggle(ThinkingToggle::None)
        .with_think_in_prefill(true);
    for user_thinking in [None, Some(true), Some(false)] {
        assert!(
            should_mark_reasoning_started(user_thinking, &always_thinks),
            "{user_thinking:?}"
        );
    }
    let closed_block = MockTokenizer::new()
        .with_thinking_toggle(ThinkingToggle::None)
        .with_think_in_prefill(true)
        .with_prefill_opens_think_block(false);
    for user_thinking in [None, Some(true), Some(false)] {
        assert!(
            !should_mark_reasoning_started(user_thinking, &closed_block),
            "{user_thinking:?}"
        );
    }
    let never_prefills = MockTokenizer::new().with_thinking_toggle(ThinkingToggle::None);
    for user_thinking in [None, Some(true), Some(false)] {
        assert!(!should_mark_reasoning_started(
            user_thinking,
            &never_prefills
        ));
    }
}

#[test]
fn resolve_thinking_pref_precedence() {
    let effort = |value: &str| ProviderProfile::Generic.thinking_from_reasoning_effort(Some(value));
    assert_eq!(
        resolve_thinking_pref(Some(false), Some(true), Some(true), effort("high")),
        Some(false)
    );
    assert_eq!(
        resolve_thinking_pref(None, Some(true), Some(false), effort("none")),
        Some(true)
    );
    assert_eq!(
        resolve_thinking_pref(None, None, Some(false), effort("high")),
        Some(false)
    );
    assert_eq!(
        resolve_thinking_pref(None, None, Some(true), effort("none")),
        Some(true)
    );
    assert_eq!(
        resolve_thinking_pref(None, None, None, effort("none")),
        Some(false)
    );
    assert_eq!(
        resolve_thinking_pref(None, None, None, effort("high")),
        None
    );
    assert_eq!(resolve_thinking_pref(None, None, None, None), None);
}

#[test]
fn kwargs_none_disarms_like_the_renderer() {
    let tok = T(llm_tokenizer::MockTokenizer::new());
    let none_kw = std::collections::HashMap::from([(
        "reasoning_effort".to_string(),
        Value::String("none".to_string()),
    )]);
    assert_eq!(
        extract_template_effort_thinking(Some(&none_kw), None, &tok),
        Some(false)
    );
    assert_eq!(
        resolve_user_thinking(Some(&none_kw), None, None, &tok, ProviderProfile::Generic),
        Some(false)
    );
    assert_eq!(
        resolve_user_thinking(None, Some("none"), None, &tok, ProviderProfile::Generic),
        Some(false)
    );
    // The request-level field is written over the kwargs entry, as the engine renders it.
    assert_eq!(
        extract_template_effort_thinking(Some(&none_kw), Some("high"), &tok),
        Some(true)
    );
    assert_eq!(
        resolve_user_thinking(
            Some(&none_kw),
            Some("high"),
            None,
            &tok,
            ProviderProfile::Generic
        ),
        Some(true)
    );
    let minimal_kw = std::collections::HashMap::from([(
        "reasoning_effort".to_string(),
        Value::String("minimal".to_string()),
    )]);
    assert_eq!(
        extract_template_effort_thinking(Some(&minimal_kw), None, &tok),
        Some(false)
    );
}

use llm_tokenizer::traits::{Encoder, Encoding};
struct T(llm_tokenizer::MockTokenizer);
impl Encoder for T {
    fn encode(&self, i: &str, s: bool) -> anyhow::Result<Encoding> {
        self.0.encode(i, s)
    }
    fn encode_batch(&self, i: &[&str], s: bool) -> anyhow::Result<Vec<Encoding>> {
        self.0.encode_batch(i, s)
    }
}
impl llm_tokenizer::traits::Decoder for T {
    fn decode(&self, ids: &[u32], s: bool) -> anyhow::Result<String> {
        self.0.decode(ids, s)
    }
}
impl Tokenizer for T {
    fn vocab_size(&self) -> usize {
        self.0.vocab_size()
    }
    fn get_special_tokens(&self) -> &llm_tokenizer::traits::SpecialTokens {
        self.0.get_special_tokens()
    }
    fn token_to_id(&self, t: &str) -> Option<u32> {
        self.0.token_to_id(t)
    }
    fn id_to_token(&self, id: u32) -> Option<String> {
        self.0.id_to_token(id)
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn native_reasoning_effort_values(&self) -> &'static [&'static str] {
        &["low", "high", "max"]
    }
    fn thinking_key_name(&self) -> Option<ThinkingKeyName> {
        Some(ThinkingKeyName::ThinkingMode)
    }
}

#[test]
fn sglang_thinking_budget_checks_the_selected_templates_generation_header() {
    use llm_multimodal::Modality;
    use serde_json::{json, Value};

    use crate::routers::grpc::multimodal::PlaceholderTokens;
    const MODEL: &str = "Qwen/Qwen3-8B";
    const OFF: &str = "<think>\n\n</think>\n\n";
    const TURN: &str =
        "{{ messages[-1].content }}{% if add_generation_prompt %}<|im_start|>assistant\n";
    let normal = format!("{TURN}{{% if enable_thinking|default(true) %}}<think>{{% else %}}{{{{ '<think>\\n\\n</think>\\n\\n' }}}}{{% endif %}}{{% endif %}}");
    let named = normal.replace(
        "enable_thinking|default(true)",
        "thinking_mode != 'disabled'",
    );
    let echo = format!("{{# enable_thinking #}}{TURN}{{{{ messages[-1].content }}}}{{% endif %}}");
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("tokenizer.json"),
        r#"{"version":"1.0","model":{"type":"BPE","vocab":{"hi":0},"merges":[]}}"#,
    )
    .unwrap();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let allows = |template: Value, tools: bool, kwargs: Value, content: Value| {
        std::fs::write(
            dir.path().join("tokenizer_config.json"),
            json!({"chat_template":template}).to_string(),
        )
        .unwrap();
        let tokenizer = llm_tokenizer::create_tokenizer(dir.path().to_str().unwrap()).unwrap();
        let request: Arc<ChatCompletionRequest> = serde_json::from_value(json!({
            "model":MODEL, "messages":[{"role":"user","content":content}],
            "tools":tools.then(Vec::<Value>::new), "chat_template_kwargs":kwargs, "thinking_token_budget":0
        })).unwrap();
        let mut placeholders = PlaceholderTokens::default();
        placeholders.insert(Modality::Image, "<image>".to_owned());
        runtime.block_on(async {
            let provider = ProviderProfile::Generic;
            let render = async |input| {
                chat_utils::render_chat_blocking(
                    &request,
                    input,
                    &tokenizer,
                    Some(&placeholders),
                    MediaPartOrder::Authored,
                    provider,
                    None,
                    &chat_utils::CallTurns::default,
                    &|| false,
                    &|| false,
                    || (chat_utils::CallTurns::default, || false, || false),
                )
                .await
                .ok()
                .map(|(rendered, _, _)| rendered)
            };
            let mut view = chat_utils::request_as_rendered_for(&request, provider);
            let prompt = render(chat_utils::ChatRenderInput::Prompt(&mut view))
                .await
                .unwrap()
                .text;
            if content.is_array() {
                assert!(prompt.starts_with("hi\n<image>"));
            }
            chat_budget_has_disabled_thinking(
                &request,
                provider,
                tokenizer.as_ref(),
                &prompt,
                || ::symphony::formats::for_model_shared(MODEL),
                render(chat_utils::ChatRenderInput::History),
            )
            .await
        })
    };
    let off = json!({"enable_thinking":false});
    for tools in [false, true] {
        assert!(allows(json!(normal), tools, off.clone(), json!("hi")));
    }
    assert!(allows(
        json!(normal),
        false,
        off.clone(),
        json!("What does </think> mean?")
    ));
    assert!(allows(
        json!(normal),
        false,
        off.clone(),
        json!([
            {"type":"text","text":"hi"},
            {"type":"image_url","image_url":{"url":"https://example.com/image.png"}}
        ])
    ));
    let templates =
        json!([{"name":"default","template":normal},{"name":"tool_use","template":named}]);
    // The tokenizer translates the default switch unless the caller sets the tool template's key.
    assert!(allows(templates.clone(), true, off.clone(), json!("hi")));
    assert!(!allows(
        templates.clone(),
        true,
        json!({"enable_thinking":false,"thinking_mode":"enabled"}),
        json!("hi")
    ));
    assert!(allows(
        templates,
        true,
        json!({"thinking_mode":"disabled"}),
        json!("hi")
    ));
    assert!(
        !allows(json!(echo), true, off.clone(), json!(OFF)),
        "a user-supplied close inside the header"
    );
    assert!(
        !allows(
            json!("{# enable_thinking #}{{ messages[-1].content }}"),
            false,
            off,
            json!(OFF)
        ),
        "a close in history"
    );
}

/// A tokenizer shaped like the DeepSeek-V4.1 renderer: `thinking` key,
/// native effort names, thinking on by default, and V4.1's rendering
/// capabilities declared.
fn v41_like() -> llm_tokenizer::MockTokenizer {
    llm_tokenizer::MockTokenizer::new()
        .with_thinking_toggle(ThinkingToggle::DefaultOn)
        .with_thinking_key_name(ThinkingKeyName::Thinking)
        .with_native_reasoning_effort_values(&[
            "minimal", "low", "medium", "high", "xhigh", "max", "ultra",
        ])
        .with_native_reasoning_effort_off_values(&["none"])
        .with_renderer_capabilities(llm_tokenizer::traits::RendererCapabilities {
            media_handling: llm_tokenizer::traits::MediaHandling::Preprocess,
            enable_thinking_alias: true,
            thinking_mode_words: false,
            native_assistant_continuation: true,
            raw_tool_call_arguments: true,
            tool_call_arguments_policies: llm_tokenizer::traits::ToolCallArgumentsPolicies::default(
            ),
            leading_system_only: false,
            json_requires_separate_reasoning: false,
            json_requires_empty_assistant_prefix: false,
        })
}

#[test]
fn v41_alias_and_kwargs_none_arm_like_the_renderer() {
    let tok = v41_like();
    let alias_off =
        std::collections::HashMap::from([("enable_thinking".to_string(), Value::Bool(false))]);
    assert_eq!(
        extract_thinking_from_kwargs(Some(&alias_off), None, &tok),
        Some(false)
    );
    assert_eq!(
        resolve_user_thinking(
            Some(&alias_off),
            Some("high"),
            None,
            &tok,
            ProviderProfile::Generic
        ),
        Some(false)
    );
    let both = std::collections::HashMap::from([
        ("thinking".to_string(), Value::Bool(true)),
        ("enable_thinking".to_string(), Value::Bool(false)),
    ]);
    assert_eq!(
        extract_thinking_from_kwargs(Some(&both), None, &tok),
        Some(true)
    );
    let other = T(llm_tokenizer::MockTokenizer::new());
    assert_eq!(
        extract_thinking_from_kwargs(Some(&alias_off), None, &other),
        None
    );

    let none_kw = std::collections::HashMap::from([(
        "reasoning_effort".to_string(),
        Value::String("none".to_string()),
    )]);
    assert_eq!(
        extract_template_effort_thinking(Some(&none_kw), None, &tok),
        Some(false)
    );
    assert_eq!(
        resolve_user_thinking(Some(&none_kw), None, None, &tok, ProviderProfile::Generic),
        Some(false)
    );
    assert_eq!(
        resolve_user_thinking(
            Some(&none_kw),
            Some("high"),
            None,
            &tok,
            ProviderProfile::Generic
        ),
        Some(true)
    );
    assert_eq!(
        resolve_user_thinking(None, Some("xhigh"), None, &tok, ProviderProfile::Generic),
        Some(true)
    );
    assert_eq!(
        resolve_user_thinking(None, Some("none"), None, &tok, ProviderProfile::Generic),
        Some(false)
    );
    let explicit_on = std::collections::HashMap::from([
        ("thinking".to_string(), Value::Bool(true)),
        (
            "reasoning_effort".to_string(),
            Value::String("none".to_string()),
        ),
    ]);
    assert_eq!(
        resolve_user_thinking(
            Some(&explicit_on),
            None,
            None,
            &tok,
            ProviderProfile::Generic
        ),
        Some(true)
    );
    assert!(should_mark_reasoning_started(
        resolve_user_thinking(
            Some(&explicit_on),
            None,
            None,
            &tok,
            ProviderProfile::Generic
        ),
        &tok
    ));

    let request = |continue_final: bool, last_role: &str| -> ChatCompletionRequest {
        serde_json::from_value(serde_json::json!({
            "model": "m",
            "messages": [
                {"role": "user", "content": "q"},
                {"role": last_role, "content": "a"}
            ],
            "continue_final_message": continue_final,
        }))
        .expect("chat request")
    };
    assert!(chat_reasoning_starts_in_rendered_prefill(
        &request(false, "assistant"),
        true,
        false,
        &tok
    ));
    assert!(!chat_reasoning_starts_in_rendered_prefill(
        &request(true, "assistant"),
        true,
        true,
        &tok
    ));
    assert!(chat_reasoning_starts_in_rendered_prefill(
        &request(true, "user"),
        true,
        false,
        &tok
    ));
    let closed = |continue_final: bool, last_role: &str| -> ChatCompletionRequest {
        let mut body = serde_json::to_value(request(continue_final, last_role)).expect("value");
        body["add_generation_prompt"] = Value::Bool(false);
        serde_json::from_value(body).expect("chat request")
    };
    assert!(!chat_reasoning_starts_in_rendered_prefill(
        &closed(false, "user"),
        false,
        false,
        &tok
    ));
    assert!(!chat_reasoning_starts_in_rendered_prefill(
        &closed(false, "assistant"),
        false,
        false,
        &tok
    ));
    assert!(!chat_reasoning_starts_in_rendered_prefill(
        &closed(true, "assistant"),
        true,
        true,
        &tok
    ));
    // The gateway decides from the rendered prompt, not the request: a
    // renderer with an encoder of its own writes the header whatever the
    // request asked (the DeepSeek ports, as the engine's own encoders
    // do), so its prompt arms as before; one that honoured the request
    // rendered no header and does not; a continued message keeps the
    // native rule.
    assert!(chat_reasoning_starts_in_rendered_prefill(
        &closed(false, "user"),
        true,
        false,
        &tok
    ));
    assert!(!chat_reasoning_starts_in_rendered_prefill(
        &closed(false, "user"),
        false,
        false,
        &tok
    ));
    assert!(!chat_reasoning_starts_in_rendered_prefill(
        &closed(true, "assistant"),
        false,
        true,
        &tok
    ));
    assert!(should_mark_reasoning_started(
        resolve_user_thinking(
            Some(&none_kw),
            Some("high"),
            None,
            &tok,
            ProviderProfile::Generic
        ),
        &tok
    ));
}

#[test]
fn messages_prefill_continued_natively_does_not_arm() {
    let request = |last: Value| -> openai_protocol::messages::CreateMessageRequest {
        serde_json::from_value(serde_json::json!({
            "model": "m",
            "max_tokens": 8,
            "messages": [{"role": "user", "content": "q"}, last]
        }))
        .expect("messages request")
    };
    let prefill = request(serde_json::json!({"role": "assistant", "content": "a"}));
    let tool_use = request(serde_json::json!({"role": "assistant", "content": [
        {"type": "tool_use", "id": "toolu_1", "name": "f", "input": {}}
    ]}));
    let text_and_tool_use = request(serde_json::json!({"role": "assistant", "content": [
        {"type": "text", "text": "a"},
        {"type": "tool_use", "id": "toolu_1", "name": "f", "input": {}}
    ]}));
    let thinking_on =
        || llm_tokenizer::MockTokenizer::new().with_thinking_toggle(ThinkingToggle::DefaultOn);
    let native =
        thinking_on().with_renderer_capabilities(llm_tokenizer::traits::RendererCapabilities {
            native_assistant_continuation: true,
            ..Default::default()
        });
    let armed = |request: &openai_protocol::messages::CreateMessageRequest,
                 tokenizer: &dyn Tokenizer| {
        let (processed, _) = message_utils::process_messages(
            request,
            tokenizer,
            None,
            None,
            MediaPartOrder::MediaFirst,
            ProviderProfile::for_model(&request.model),
        )
        .expect("rendered");
        messages_reasoning_starts_in_prefill(
            request,
            processed.generation_prompt,
            processed.continued_final_message,
            tokenizer,
        )
    };

    assert!(!armed(&prefill, &native));
    assert!(armed(&tool_use, &native));
    assert!(armed(&text_and_tool_use, &native));
    assert!(armed(&prefill, &thinking_on()));
}

const THINKING_PROMPT_NO_ASSISTANT_TURNS: &str = r"
{%- for m in messages -%}
{%- if m.role != 'assistant' -%}{{- '<|im_start|>' + m.role + '\n' + m.content + '<|im_end|>\n' -}}{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\n' -}}
{%- if enable_thinking is not defined or enable_thinking -%}{{- '<think>\n' -}}{%- endif -%}
{%- endif -%}";

const PREFILL_AFTER_THINKING_PROMPT: &str =
    "<|im_start|>user\nq<|im_end|>\n<|im_start|>assistant\n<think>\nLet me";

fn thinking_prompt_tokenizer() -> llm_tokenizer::TiktokenTokenizer {
    let mut tokenizer =
        llm_tokenizer::TiktokenTokenizer::new(llm_tokenizer::TiktokenModel::Cl100kBase)
            .expect("tokenizer");
    tokenizer
        .set_chat_template(THINKING_PROMPT_NO_ASSISTANT_TURNS.to_string())
        .expect("template");
    tokenizer
}

fn reasoning_and_answer(armed: bool) -> (String, String) {
    use symphony::{
        adapt::chat, CallSyntax, Declared, Engine, EngineFinish, Events, Input, Parser as _,
        TokenSpan,
    };
    let mut engine = Engine::new(
        symphony::formats::qwen3(CallSyntax::Json),
        Declared::default(),
    );
    let mut events = Events::new();
    let prompt = if armed {
        "<|im_start|>assistant\n<think>\n"
    } else {
        "<|im_start|>assistant\n"
    };
    engine
        .feed(
            Input::Prompt {
                token_ids: &[],
                text: prompt,
            },
            &mut events,
        )
        .unwrap();
    let text = " check.</think>Done";
    let span = [TokenSpan {
        token_id: 1,
        start: 0,
        end: text.len(),
        continued: false,
    }];
    engine
        .feed(
            Input::Delta {
                token_ids: &[1],
                text,
                spans: &span,
            },
            &mut events,
        )
        .unwrap();
    engine
        .feed(
            Input::End {
                finish: EngineFinish::Stop,
            },
            &mut events,
        )
        .unwrap();
    let message = chat::message(0, &events).message;
    (
        message.reasoning_content.unwrap_or_default(),
        message.content.unwrap_or_default(),
    )
}

#[test]
fn messages_continuation_after_a_thinking_generation_prompt_arms() {
    let tokenizer = thinking_prompt_tokenizer();
    let request: openai_protocol::messages::CreateMessageRequest =
        serde_json::from_value(serde_json::json!({
            "model": "m",
            "max_tokens": 8,
            "messages": [
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": "Let me"}
            ]
        }))
        .expect("messages request");
    let (processed, _) = message_utils::process_messages(
        &request,
        &tokenizer,
        None,
        None,
        MediaPartOrder::MediaFirst,
        ProviderProfile::for_model(&request.model),
    )
    .expect("rendered");
    assert_eq!(processed.text, PREFILL_AFTER_THINKING_PROMPT);
    assert!(!processed.continued_final_message);
    let armed = messages_reasoning_starts_in_prefill(
        &request,
        processed.generation_prompt,
        processed.continued_final_message,
        &tokenizer,
    );
    assert_eq!(
        reasoning_and_answer(armed),
        (" check.".to_string(), "Done".to_string())
    );
}

#[test]
fn chat_continuation_after_a_thinking_generation_prompt_arms() {
    let tokenizer = thinking_prompt_tokenizer();
    let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model": "m",
        "messages": [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "Let me"}
        ],
        "continue_final_message": true
    }))
    .expect("chat request");
    let (processed, _) = chat_utils::process_chat_messages_with_placeholders(
        &request,
        &tokenizer,
        None,
        MediaPartOrder::MediaFirst,
        ProviderProfile::for_model(&request.model),
    )
    .expect("rendered");
    assert_eq!(processed.text, PREFILL_AFTER_THINKING_PROMPT);
    assert!(!processed.continued_final_message);
    let armed = chat_reasoning_starts_in_rendered_prefill(
        &request,
        processed.generation_prompt,
        processed.continued_final_message,
        &tokenizer,
    );
    assert_eq!(
        reasoning_and_answer(armed),
        (" check.".to_string(), "Done".to_string())
    );
}

#[test]
fn typed_thinking_toggle_ranks_between_kwargs_and_effort() {
    let k3 = llm_tokenizer::MockTokenizer::new()
        .with_thinking_toggle(ThinkingToggle::DefaultOn)
        .with_thinking_key_name(ThinkingKeyName::Thinking);

    assert_eq!(
        resolve_user_thinking(
            None,
            Some("max"),
            Some(false),
            &k3,
            ProviderProfile::Generic
        ),
        Some(false)
    );
    assert!(!should_mark_reasoning_started(
        resolve_user_thinking(
            None,
            Some("max"),
            Some(false),
            &k3,
            ProviderProfile::Generic
        ),
        &k3
    ));
    assert!(should_mark_reasoning_started(
        resolve_user_thinking(None, None, None, &k3, ProviderProfile::Generic),
        &k3
    ));
    let kw_on = std::collections::HashMap::from([("thinking".to_string(), Value::Bool(true))]);
    assert_eq!(
        resolve_user_thinking(
            Some(&kw_on),
            None,
            Some(false),
            &k3,
            ProviderProfile::Generic
        ),
        Some(true)
    );
    assert_eq!(
        resolve_user_thinking(
            None,
            Some("none"),
            Some(true),
            &k3,
            ProviderProfile::Generic
        ),
        Some(true)
    );
    assert_eq!(
        resolve_user_thinking(None, Some("none"), None, &k3, ProviderProfile::Generic),
        Some(false)
    );

    let v41 = v41_like();
    assert_eq!(
        resolve_user_thinking(
            None,
            Some("high"),
            Some(false),
            &v41,
            ProviderProfile::Generic
        ),
        Some(true)
    );
    // DeepSeek's API reads `medium` and `minimal` as thinking on; only `none` switches it off.
    for effort in ["medium", "minimal"] {
        assert_eq!(
            resolve_user_thinking(
                None,
                Some(effort),
                Some(false),
                &v41,
                ProviderProfile::Generic
            ),
            Some(true),
            "{effort}"
        );
    }
    assert_eq!(
        resolve_user_thinking(
            None,
            Some("none"),
            Some(true),
            &v41,
            ProviderProfile::Generic
        ),
        Some(false)
    );

    let request = |thinking: Value| -> ChatCompletionRequest {
        serde_json::from_value(serde_json::json!({
            "model": "kimi-k3",
            "messages": [{"role": "user", "content": "q"}],
            "thinking": thinking,
            "reasoning_effort": "none",
        }))
        .expect("chat request")
    };
    assert!(chat_reasoning_starts_in_rendered_prefill(
        &request(serde_json::json!({"type": "enabled"})),
        true,
        false,
        &k3
    ));
    assert!(!chat_reasoning_starts_in_rendered_prefill(
        &request(serde_json::json!({"type": "disabled"})),
        true,
        false,
        &k3
    ));
    assert!(chat_reasoning_starts_in_rendered_prefill(
        &request(serde_json::json!({"effort": "high"})),
        true,
        false,
        &v41
    ));
}

#[test]
fn v41_parser_is_armed_the_way_the_prompt_was_rendered() {
    use crate::routers::grpc::utils::process_chat_messages;

    let dir = tempfile::TempDir::new().unwrap();
    std::fs::write(
        dir.path().join("tokenizer.json"),
        r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":{"type":"Whitespace"},"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"[UNK]":0,"q":1},"unk_token":"[UNK]"}}"#,
    )
    .unwrap();
    std::fs::write(
        dir.path().join("config.json"),
        r#"{"architectures": ["DeepseekV41ForCausalLM"], "model_type": "deepseek_v41"}"#,
    )
    .unwrap();
    let tokenizer = llm_tokenizer::HuggingFaceTokenizer::from_file(
        dir.path().join("tokenizer.json").to_str().unwrap(),
    )
    .unwrap();
    let armed_like_the_prompt = |fields: Value| -> bool {
        let mut body = serde_json::json!({
            "model": "served-under-an-opaque-name",
            "messages": [{"role": "user", "content": "q"}],
        });
        body.as_object_mut()
            .unwrap()
            .extend(fields.as_object().unwrap().clone());
        let request: ChatCompletionRequest = serde_json::from_value(body).expect("chat request");
        let prompt = process_chat_messages(&request, &tokenizer, None)
            .expect("render")
            .text;
        let opens_think = prompt.ends_with("<think>");
        assert!(opens_think || prompt.ends_with("</think>"), "{prompt}");
        assert_eq!(
            chat_reasoning_starts_in_rendered_prefill(
                &request,
                request.adds_generation_prompt() || request.continues_final_assistant(),
                request.continues_final_assistant(),
                &tokenizer
            ),
            opens_think,
            "{fields}: prompt {prompt:?}"
        );
        opens_think
    };
    for effort in [
        serde_json::json!("minimal"),
        serde_json::json!("medium"),
        serde_json::json!("high"),
    ] {
        assert!(
            armed_like_the_prompt(serde_json::json!({
                "thinking": {"type": "disabled"}, "reasoning_effort": effort
            })),
            "{effort}"
        );
    }
    assert!(!armed_like_the_prompt(serde_json::json!({
        "thinking": {"type": "enabled"}, "reasoning_effort": "none"
    })));
    assert!(!armed_like_the_prompt(serde_json::json!({
        "chat_template_kwargs": {"thinking": false}, "reasoning_effort": "max"
    })));
    for fields in [
        serde_json::json!({"reasoning_effort": 42}),
        serde_json::json!({"reasoning_effort": "42"}),
        serde_json::json!({"chat_template_kwargs": {"reasoning_effort": 42}}),
    ] {
        let mut body = serde_json::json!({
            "model": "served-under-an-opaque-name",
            "messages": [{"role": "user", "content": "q"}],
            "thinking": {"type": "disabled"},
        });
        body.as_object_mut()
            .unwrap()
            .extend(fields.as_object().unwrap().clone());
        let request: ChatCompletionRequest = serde_json::from_value(body).expect("chat request");
        let err = process_chat_messages(&request, &tokenizer, None)
            .err()
            .unwrap_or_else(|| panic!("{fields}: an integer effort renders no prompt"));
        assert!(
            format!("{err:?}").contains("DeepSeek V4.1 reasoning_effort invalid"),
            "{fields}: {err:?}"
        );
    }

    for kwarg in ["minimal", "high"] {
        let mut request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "deepseek-v4.1-flash",
            "messages": [{"role": "user", "content": "q"}],
            "reasoning_effort": "none",
            "chat_template_kwargs": {"reasoning_effort": kwarg},
        }))
        .expect("chat request");
        openai_protocol::validated::Normalizable::normalize(&mut request);
        let prompt = process_chat_messages(&request, &tokenizer, None)
            .expect("render")
            .text;
        assert!(prompt.ends_with("</think>"), "{kwarg}: {prompt}");
        assert!(
            !chat_reasoning_starts_in_rendered_prefill(
                &request,
                request.adds_generation_prompt() || request.continues_final_assistant(),
                request.continues_final_assistant(),
                &tokenizer
            ),
            "{kwarg}"
        );
    }
    assert!(armed_like_the_prompt(serde_json::json!({})));
}

fn v41_1214_shaped_template() -> (tempfile::TempDir, llm_tokenizer::HuggingFaceTokenizer) {
    let template = r#"{%- if thinking_mode is not defined -%}
    {%- if thinking is defined and thinking is not none -%}
        {%- set thinking_mode = "thinking" if thinking else "chat" -%}
    {%- elif enable_thinking is defined and enable_thinking is not none -%}
        {%- set thinking_mode = "thinking" if enable_thinking else "chat" -%}
    {%- else -%}
        {%- set thinking_mode = "chat" if (reasoning_effort is defined and reasoning_effort == "none") else "thinking" -%}
    {%- endif -%}
{%- endif -%}
{%- if thinking_mode not in ["chat", "thinking"] -%}
    {{- raise_exception("Invalid thinking_mode") -}}
{%- endif -%}
{%- for m in messages -%}<U>{{ m.content }}{%- endfor -%}
{%- if add_generation_prompt -%}<A>{%- if thinking_mode == "thinking" -%}<think>{%- else -%}</think>{%- endif -%}{%- endif -%}"#;
    let dir = tempfile::TempDir::new().unwrap();
    std::fs::write(
        dir.path().join("tokenizer.json"),
        r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":{"type":"Whitespace"},"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"[UNK]":0,"q":1},"unk_token":"[UNK]"}}"#,
    )
    .unwrap();
    std::fs::write(dir.path().join("chat_template.jinja"), template).unwrap();
    let tokenizer = llm_tokenizer::HuggingFaceTokenizer::from_file(
        dir.path().join("tokenizer.json").to_str().unwrap(),
    )
    .unwrap();
    (dir, tokenizer)
}

#[test]
fn a_template_checking_thinking_then_enable_thinking_is_read_as_it_renders() {
    use crate::routers::grpc::utils::process_chat_messages;

    let (_dir, tokenizer) = v41_1214_shaped_template();
    assert_eq!(
        tokenizer.thinking_key_name(),
        Some(ThinkingKeyName::Thinking)
    );
    assert_eq!(tokenizer.thinking_toggle(), ThinkingToggle::DefaultOn);

    for (kwargs, thinks) in [
        (serde_json::json!({"thinking": false}), false),
        (serde_json::json!({"enable_thinking": false}), false),
        (
            serde_json::json!({"thinking": true, "enable_thinking": false}),
            true,
        ),
        (serde_json::json!({}), true),
    ] {
        let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "served-under-an-opaque-name",
            "messages": [{"role": "user", "content": "q"}],
            "chat_template_kwargs": kwargs,
        }))
        .expect("chat request");
        let read =
            extract_thinking_from_kwargs(request.chat_template_kwargs.as_ref(), None, &tokenizer);
        assert_eq!(read.unwrap_or(true), thinks, "{kwargs}: read {read:?}");
        let prompt = process_chat_messages(&request, &tokenizer, None)
            .expect("render")
            .text;
        let tail = if thinks { "<A><think>" } else { "<A></think>" };
        assert!(prompt.ends_with(tail), "{kwargs}: {prompt}");
        assert_eq!(
            chat_reasoning_starts_in_rendered_prefill(
                &request,
                request.adds_generation_prompt() || request.continues_final_assistant(),
                request.continues_final_assistant(),
                &tokenizer
            ),
            thinks,
            "{kwargs}: prompt {prompt:?}"
        );
    }
}

#[test]
fn an_explicit_enable_thinking_is_read_over_the_request_level_switch() {
    use crate::routers::grpc::utils::process_chat_messages;

    let (_dir, tokenizer) = v41_1214_shaped_template();
    for (fields, thinks) in [
        (
            serde_json::json!({
                "reasoning_effort": "none",
                "chat_template_kwargs": {"enable_thinking": true}
            }),
            true,
        ),
        (
            serde_json::json!({
                "thinking": {"type": "disabled"},
                "chat_template_kwargs": {"enable_thinking": true}
            }),
            true,
        ),
        (
            serde_json::json!({
                "reasoning_effort": "high",
                "chat_template_kwargs": {"enable_thinking": false}
            }),
            false,
        ),
        (serde_json::json!({"reasoning_effort": "none"}), false),
    ] {
        let mut body = serde_json::json!({
            "model": "served-under-an-opaque-name",
            "messages": [{"role": "user", "content": "q"}],
        });
        body.as_object_mut()
            .unwrap()
            .extend(fields.as_object().unwrap().clone());
        let request: ChatCompletionRequest = serde_json::from_value(body).expect("chat request");
        let prompt = process_chat_messages(&request, &tokenizer, None)
            .expect("render")
            .text;
        let tail = if thinks { "<A><think>" } else { "<A></think>" };
        assert!(prompt.ends_with(tail), "{fields}: {prompt}");
        assert_eq!(
            chat_reasoning_starts_in_rendered_prefill(
                &request,
                request.adds_generation_prompt() || request.continues_final_assistant(),
                request.continues_final_assistant(),
                &tokenizer
            ),
            thinks,
            "{fields}: prompt {prompt:?}"
        );
    }
}

#[test]
fn a_thinking_mode_word_is_read_ahead_of_the_boolean_on_that_template() {
    use crate::routers::grpc::utils::process_chat_messages;

    let (_dir, tokenizer) = v41_1214_shaped_template();
    assert!(tokenizer.renderer_capabilities().thinking_mode_words);
    for (kwargs, thinks) in [
        (
            serde_json::json!({"thinking_mode": "chat", "thinking": true}),
            false,
        ),
        (
            serde_json::json!({"thinking_mode": "thinking", "thinking": false}),
            true,
        ),
        (
            serde_json::json!({"thinking_mode": "chat", "enable_thinking": true}),
            false,
        ),
    ] {
        let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "served-under-an-opaque-name",
            "messages": [{"role": "user", "content": "q"}],
            "chat_template_kwargs": kwargs,
        }))
        .expect("chat request");
        let prompt = process_chat_messages(&request, &tokenizer, None)
            .expect("render")
            .text;
        let tail = if thinks { "<A><think>" } else { "<A></think>" };
        assert!(prompt.ends_with(tail), "{kwargs}: {prompt}");
        assert_eq!(
            chat_reasoning_starts_in_rendered_prefill(
                &request,
                request.adds_generation_prompt() || request.continues_final_assistant(),
                request.continues_final_assistant(),
                &tokenizer
            ),
            thinks,
            "{kwargs}: prompt {prompt:?}"
        );
    }
}

#[test]
fn a_tool_use_template_renders_the_switch_the_parser_is_armed_from() {
    use crate::routers::grpc::utils::process_chat_messages;

    let turns = "{%- for m in messages -%}<U>{{ m.content }}{%- endfor -%}";
    let default = format!(
        "{turns}{{%- if add_generation_prompt -%}}<A>{{%- if thinking is defined and not thinking -%}}</think>{{%- else -%}}<think>{{%- endif -%}}{{%- endif -%}}"
    );
    let tool_use = format!(
        "tools:{turns}{{%- if add_generation_prompt -%}}<A>\
         {{%- if thinking is defined and thinking is not none -%}}{{%- set on = thinking -%}}\
         {{%- elif enable_thinking is defined and enable_thinking is not none -%}}{{%- set on = enable_thinking -%}}\
         {{%- else -%}}{{%- set on = true -%}}{{%- endif -%}}\
         {{%- if on -%}}<think>{{%- else -%}}</think>{{%- endif -%}}{{%- endif -%}}"
    );
    let dir = tempfile::TempDir::new().unwrap();
    std::fs::write(
        dir.path().join("tokenizer.json"),
        r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":{"type":"Whitespace"},"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"[UNK]":0,"q":1},"unk_token":"[UNK]"}}"#,
    )
    .unwrap();
    std::fs::write(
        dir.path().join("tokenizer_config.json"),
        serde_json::json!({"chat_template": [
            {"name": "default", "template": default},
            {"name": "tool_use", "template": tool_use},
        ]})
        .to_string(),
    )
    .unwrap();
    let tokenizer = llm_tokenizer::HuggingFaceTokenizer::from_file(
        dir.path().join("tokenizer.json").to_str().unwrap(),
    )
    .unwrap();
    assert!(!tokenizer.renderer_capabilities().enable_thinking_alias);

    let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model": "served-under-an-opaque-name",
        "messages": [{"role": "user", "content": "q"}],
        "tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}],
        "reasoning_effort": "none",
        "chat_template_kwargs": {"enable_thinking": true},
    }))
    .expect("chat request");
    let prompt = process_chat_messages(&request, &tokenizer, None)
        .expect("render")
        .text;
    assert!(prompt.starts_with("tools:"), "{prompt}");
    assert_eq!(
        prompt.ends_with("<A><think>"),
        chat_reasoning_starts_in_rendered_prefill(
            &request,
            request.adds_generation_prompt() || request.continues_final_assistant(),
            request.continues_final_assistant(),
            &tokenizer
        ),
        "{prompt}"
    );
    assert!(prompt.ends_with("<A></think>"), "{prompt}");
}

fn k3_stub() -> (tempfile::TempDir, llm_tokenizer::TiktokenTokenizer) {
    use base64::{engine::general_purpose::STANDARD as BASE64, Engine as _};
    let dir = tempfile::TempDir::new().unwrap();
    let vocabulary: String = (0..=255u8)
        .map(|byte| format!("{} {byte}\n", BASE64.encode([byte])))
        .collect();
    std::fs::write(dir.path().join("tiktoken.model"), vocabulary).unwrap();
    std::fs::write(
        dir.path().join("config.json"),
        r#"{"architectures": ["KimiK3ForConditionalGeneration"]}"#,
    )
    .unwrap();
    let tokenizer = llm_tokenizer::TiktokenTokenizer::from_dir(dir.path()).unwrap();
    (dir, tokenizer)
}

#[test]
fn k3_parser_is_armed_the_way_the_prompt_was_rendered() {
    use crate::routers::grpc::utils::process_chat_messages;

    let (_dir, tokenizer) = k3_stub();
    let request = |fields: Value| -> ChatCompletionRequest {
        let mut body = serde_json::json!({
            "model": "kimi-k3",
            "messages": [{"role": "user", "content": "q"}],
        });
        body.as_object_mut()
            .unwrap()
            .extend(fields.as_object().unwrap().clone());
        serde_json::from_value(body).expect("chat request")
    };
    let armed_like_the_prompt = |fields: Value| -> bool {
        let request = request(fields.clone());
        let prompt = process_chat_messages(&request, &tokenizer, None)
            .expect("render")
            .text;
        let opens_think = prompt.ends_with("<|open|>think<|sep|>");
        assert!(
            opens_think || prompt.ends_with("<|open|>response<|sep|>"),
            "{prompt}"
        );
        assert_eq!(
            chat_reasoning_starts_in_rendered_prefill(
                &request,
                request.adds_generation_prompt() || request.continues_final_assistant(),
                request.continues_final_assistant(),
                &tokenizer
            ),
            opens_think,
            "{fields}: prompt {prompt:?}"
        );
        opens_think
    };
    assert!(!armed_like_the_prompt(serde_json::json!({
        "thinking": {"type": "disabled"}, "reasoning_effort": "high"
    })));
    // A kwargs `minimal` is not the renderer's off word: thinking stays on.
    assert!(armed_like_the_prompt(serde_json::json!({
        "chat_template_kwargs": {"reasoning_effort": "minimal"}
    })));
    assert!(!armed_like_the_prompt(serde_json::json!({
        "chat_template_kwargs": {"reasoning_effort": "none"}, "thinking": {"type": "enabled"}
    })));
    assert!(!armed_like_the_prompt(
        serde_json::json!({"reasoning_effort": "none"})
    ));
    // The top-level `minimal` reaches the renderer as the protocol's off toggle.
    assert!(!armed_like_the_prompt(
        serde_json::json!({"reasoning_effort": "minimal"})
    ));
    assert!(armed_like_the_prompt(
        serde_json::json!({"reasoning_effort": "high"})
    ));
    assert!(!armed_like_the_prompt(serde_json::json!({
        "chat_template_kwargs": {"thinking": false, "reasoning_effort": "high"}
    })));
    assert!(!armed_like_the_prompt(serde_json::json!({
        "thinking": {"type": "enabled"}, "reasoning_effort": "none",
        "chat_template_kwargs": {"reasoning_effort": null}
    })));
    assert!(armed_like_the_prompt(serde_json::json!({})));
}

#[test]
fn template_effort_thinking_covers_kwargs_and_top_level_field() {
    let tok = T(llm_tokenizer::MockTokenizer::new());

    assert_eq!(
        extract_template_effort_thinking(None, Some("high"), &tok),
        Some(true)
    );
    assert_eq!(
        extract_template_effort_thinking(None, Some("medium"), &tok),
        None
    );
    let kwargs = std::collections::HashMap::from([(
        "reasoning_effort".to_string(),
        Value::String("max".to_string()),
    )]);
    assert_eq!(
        extract_template_effort_thinking(Some(&kwargs), Some("medium"), &tok),
        None
    );
    assert_eq!(
        extract_template_effort_thinking(Some(&kwargs), None, &tok),
        Some(true)
    );
    assert_eq!(
        extract_template_effort_thinking(
            Some(&kwargs),
            Some("high"),
            &llm_tokenizer::MockTokenizer::new()
        ),
        None
    );
}

#[test]
fn minimax_effort_none_disarms_the_parser_as_everywhere() {
    let tok = llm_tokenizer::MockTokenizer::new()
        .with_thinking_toggle(ThinkingToggle::DefaultOff)
        .with_thinking_key_name(ThinkingKeyName::ThinkingMode);
    assert_eq!(
        resolve_user_thinking(None, Some("none"), None, &tok, ProviderProfile::Minimax),
        Some(false),
        "MiniMax none"
    );
    for effort in ["minimal", "low", "high", "max"] {
        assert_eq!(
            resolve_user_thinking(None, Some(effort), None, &tok, ProviderProfile::Minimax),
            None,
            "MiniMax {effort}"
        );
    }
    assert_eq!(
        resolve_user_thinking(None, Some("none"), None, &tok, ProviderProfile::Generic),
        Some(false)
    );
    assert_eq!(
        resolve_user_thinking(None, Some("none"), None, &tok, ProviderProfile::Kimi),
        Some(false)
    );
    assert_eq!(
        resolve_user_thinking(
            None,
            Some("none"),
            Some(true),
            &tok,
            ProviderProfile::Minimax
        ),
        Some(true)
    );
    assert_eq!(
        resolve_user_thinking(
            None,
            Some("high"),
            Some(false),
            &tok,
            ProviderProfile::Minimax
        ),
        Some(false)
    );
    assert_eq!(
        resolve_user_thinking(None, None, Some(false), &tok, ProviderProfile::Minimax),
        Some(false)
    );
    assert_eq!(
        resolve_user_thinking(
            None,
            Some("high"),
            Some(false),
            &tok,
            ProviderProfile::Generic
        ),
        Some(false)
    );
}

#[test]
fn thinking_disabled_wins_over_reasoning_effort() {
    let tok = llm_tokenizer::MockTokenizer::new()
        .with_thinking_toggle(ThinkingToggle::DefaultOff)
        .with_thinking_key_name(ThinkingKeyName::ThinkingMode);
    let request = |fields: Value| -> ChatCompletionRequest {
        let mut value = serde_json::json!({
            "model": "MiniMax-M3",
            "messages": [{"role": "user", "content": "Hi"}],
        });
        value
            .as_object_mut()
            .unwrap()
            .extend(fields.as_object().cloned().unwrap_or_default());
        serde_json::from_value(value).expect("chat request")
    };
    for (fields, rendered, armed) in [
        (
            serde_json::json!({"thinking": {"type": "disabled"}}),
            Some(false),
            false,
        ),
        (
            serde_json::json!({"reasoning_effort": "high", "thinking": {"type": "disabled"}}),
            Some(false),
            false,
        ),
        (
            serde_json::json!({"reasoning_effort": "low", "thinking": {"type": "disabled"}}),
            Some(false),
            false,
        ),
        (
            serde_json::json!({"thinking": {"type": "disabled", "effort": "high"}}),
            Some(false),
            false,
        ),
        (serde_json::json!({"reasoning_effort": "high"}), None, false),
        (
            serde_json::json!({"thinking": {"type": "enabled"}}),
            Some(true),
            true,
        ),
    ] {
        let request = request(fields.clone());
        assert_eq!(request.template_thinking(), rendered, "{fields}");
        assert_eq!(
            chat_reasoning_starts_in_rendered_prefill(
                &request,
                request.adds_generation_prompt() || request.continues_final_assistant(),
                request.continues_final_assistant(),
                &tok
            ),
            armed,
            "{fields}"
        );
    }
}

#[test]
fn thinking_mode_kwargs_map_to_tristate_pref() {
    let tok = T(llm_tokenizer::MockTokenizer::new());
    let kw = |v: Value| std::collections::HashMap::from([("thinking_mode".to_string(), v)]);

    assert_eq!(
        extract_thinking_from_kwargs(Some(&kw(Value::String("enabled".to_string()))), None, &tok),
        Some(true)
    );
    assert_eq!(
        extract_thinking_from_kwargs(Some(&kw(Value::String("disabled".to_string()))), None, &tok),
        Some(false)
    );
    assert_eq!(
        extract_thinking_from_kwargs(Some(&kw(Value::String("adaptive".to_string()))), None, &tok),
        None
    );
    assert_eq!(
        extract_thinking_from_kwargs(Some(&kw(Value::Bool(true))), None, &tok),
        None
    );
    assert_eq!(extract_thinking_from_kwargs(None, None, &tok), None);
}
