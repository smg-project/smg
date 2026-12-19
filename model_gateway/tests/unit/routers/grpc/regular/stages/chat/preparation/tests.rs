use openai_protocol::validated::Normalizable;
use serde_json::{json, Value};

use super::*;
use crate::routers::grpc::testing::tool;

/// A system message declaring `tools`, as the profiles that read such
/// declarations take it.
fn declaring(tools: &[Value]) -> Value {
    json!({"role": "system", "content": "", "tools": tools})
}

fn user() -> Value {
    json!({"role": "user", "content": "weather?"})
}

/// A request as the HTTP layer hands it on: normalized, so an empty `tools`
/// list has become `tool_choice: none`.
fn request(value: Value) -> ChatCompletionRequest {
    let mut request: ChatCompletionRequest =
        serde_json::from_value(value).expect("request deserializes");
    request.normalize();
    request
}

/// [`skips_special_tokens`] under the request's own provider profile.
fn skips(request: &ChatCompletionRequest, json_schema_constraint: bool, kept: bool) -> bool {
    skips_special_tokens(
        request,
        ProviderProfile::for_model(&request.model),
        json_schema_constraint,
        kept,
    )
}

fn message_level_only() -> ChatCompletionRequest {
    request(json!({
        "model": "kimi-k3",
        "messages": [declaring(&[tool("get_weather")]), user()]
    }))
}

#[test]
fn tools_keep_the_special_tokens_wherever_they_are_declared() {
    let request_level_only = request(json!({
        "model": "kimi-k3",
        "messages": [user()],
        "tools": [tool("get_time")]
    }));
    assert!(!skips(&request_level_only, false, false));

    assert!(!skips(&message_level_only(), false, false));

    let both = request(json!({
        "model": "kimi-k3",
        "messages": [declaring(&[tool("get_weather")]), user()],
        "tools": [tool("get_time")]
    }));
    assert!(!skips(&both, false, false));

    // No tools anywhere: the request's own setting, whichever way it goes.
    let none = request(json!({"model": "kimi-k3", "messages": [user()]}));
    assert!(skips(&none, false, false));
    let kept = request(json!({
        "model": "kimi-k3",
        "messages": [user()],
        "skip_special_tokens": false
    }));
    assert!(!skips(&kept, false, false));
}

#[test]
fn conflicting_declarations_resolve_as_the_other_gates_resolve_them() {
    // An empty request-level list beside a message's declaration: the
    // normalizer's `tool_choice: none` switches the calls off, as it does
    // without the message, so the parser is off too and nothing is kept.
    let empty_list = request(json!({
        "model": "kimi-k3",
        "messages": [declaring(&[tool("get_weather")]), user()],
        "tools": []
    }));
    assert!(matches!(
        empty_list.tool_choice,
        Some(ToolChoice::Value(ToolChoiceValue::None))
    ));
    assert!(skips(&empty_list, false, false));

    // `tool_choice: none` written by the client, over a message's declaration.
    let switched_off = request(json!({
        "model": "kimi-k3",
        "messages": [declaring(&[tool("get_weather")]), user()],
        "tool_choice": "none"
    }));
    assert!(skips(&switched_off, false, false));

    // A message's declaration under a profile that reads none widens nothing.
    let unread = request(json!({
        "model": "self-hosted-model",
        "messages": [declaring(&[tool("get_weather")]), user()]
    }));
    assert!(skips(&unread, false, false));
}

#[test]
fn the_constraint_and_the_reasoning_markers_decide_before_the_tools() {
    // A JSON-schema constraint forces the call's JSON: nothing to keep, the
    // request's setting stands even with a message-declared tool.
    assert!(skips(&message_level_only(), true, false));

    // Reasoning markers the decoder would drop are kept whatever the request says.
    let none = request(json!({"model": "kimi-k3", "messages": [user()]}));
    assert!(!skips(&none, false, true));
    assert!(!skips(&none, true, true));
}

/// Explicit text leaves string stops eligible for local matching.
#[test]
fn a_text_response_format_constrains_the_output_no_more_than_none() {
    let constrains = |mut body: Value| {
        body["model"] = json!("m");
        body["messages"] = json!([user()]);
        own_format_constrains(&request(body))
    };
    assert!(!constrains(json!({})));
    assert!(!constrains(json!({"response_format": {"type": "text"}})));
    for body in [
        json!({"response_format": {"type": "json_object"}}),
        json!({"response_format": {
            "type": "json_schema",
            "json_schema": {"name": "answer", "schema": {"type": "object"}}
        }}),
        json!({"response_format": {"type": "structural_tag", "structures": [], "triggers": []}}),
        json!({"regex": "[a-z]+"}),
        json!({"ebnf": "root ::= \"a\""}),
    ] {
        assert!(constrains(body.clone()), "{body}");
    }
}

/// Media of a model without a media spec is judged by the template the
/// request renders through, the one for requests with tools when the
/// request declares tools and the default one otherwise: refused where
/// that template takes one string per message, served where it takes
/// content parts.
#[tokio::test]
async fn media_without_a_spec_is_judged_by_the_template_the_request_renders_through() {
    use std::sync::Arc;

    use llm_tokenizer::{chat_template::ChatTemplateContentFormat, mock::MockTokenizer};

    use crate::routers::grpc::regular::stages::testing::components_forwarding_media_of;

    for (default, with_tools) in [
        (
            ChatTemplateContentFormat::String,
            ChatTemplateContentFormat::OpenAI,
        ),
        (
            ChatTemplateContentFormat::OpenAI,
            ChatTemplateContentFormat::String,
        ),
    ] {
        let tokenizer = MockTokenizer::new()
            .with_deferred_chat_ids(vec![1, 2, 3])
            .with_content_format(default)
            .with_tool_content_format(with_tools);
        let (_dir, components) = components_forwarding_media_of("m", Arc::new(tokenizer)).await;
        for (declares_tools, format) in [(true, with_tools), (false, default)] {
            let mut body = json!({
                "model": "m",
                "messages": [{"role": "user", "content": [
                    {"type": "text", "text": "What is this?"},
                    {"type": "image_url", "image_url": {"url": "https://a/1.png"}}
                ]}]
            });
            if declares_tools {
                body["tools"] = json!([{"type": "function", "function": {
                    "name": "lookup", "parameters": {"type": "object", "properties": {}}
                }}]);
            }
            let mut ctx = RequestContext::for_chat(
                Arc::new(request(body)),
                None,
                "m".into(),
                components.clone(),
            );
            let refused_with = ChatPreparationStage::new(&[])
                .prepare(&mut ctx)
                .await
                .err()
                .map(|response| {
                    response
                        .headers()
                        .get("x-smg-error-code")
                        .and_then(|code| code.to_str().ok())
                        .unwrap_or_default()
                        .to_owned()
                });
            assert_eq!(
                refused_with.as_deref(),
                (format == ChatTemplateContentFormat::String).then_some("multimodal_not_supported"),
                "declares tools: {declares_tools}"
            );
        }
    }
}

/// The stage reads how the road of a request lists its media. On the regular
/// road a system image is taken: the plan follows the rendered prompt. Where
/// the list was built ahead of the stage, in request order (the
/// prepared-input road), the stage refuses it at its door, and a tool image
/// is taken on both roads. An assistant image is refused on both: no plan
/// lists it.
#[tokio::test]
async fn a_system_image_is_refused_where_the_media_were_listed_in_request_order() {
    use std::sync::Arc;

    use llm_tokenizer::{chat_template::ChatTemplateContentFormat, mock::MockTokenizer};

    use crate::routers::grpc::{
        common::stages::encode, regular::stages::testing::components_forwarding_media_of,
    };

    let tokenizer = MockTokenizer::new()
        .with_deferred_chat_ids(vec![1, 2, 3])
        .with_content_format(ChatTemplateContentFormat::OpenAI);
    let (_dir, components) = components_forwarding_media_of("m", Arc::new(tokenizer)).await;
    for (role, listed_ahead, refused) in [
        ("system", false, None),
        ("system", true, Some("unsupported_content_part")),
        ("tool", false, None),
        ("tool", true, None),
        ("assistant", false, Some("unsupported_content_part")),
        ("assistant", true, Some("unsupported_content_part")),
    ] {
        let mut message = json!({"role": role, "content": [
            {"type": "text", "text": "You see the attached image."},
            {"type": "image_url", "image_url": {"url": "https://a/1.png"}}
        ]});
        if role == "tool" {
            message["tool_call_id"] = json!("call_1");
        }
        // No plan lists an assistant image, so a request is listed ahead of
        // the stage only where another message holds media: the user message
        // of that row carries an image of its own.
        let question = if role == "assistant" && listed_ahead {
            json!([
                {"type": "text", "text": "Describe it."},
                {"type": "image_url", "image_url": {"url": "https://a/2.png"}}
            ])
        } else {
            json!("Describe it.")
        };
        let body = json!({
            "model": "m",
            "messages": [message, {"role": "user", "content": question}]
        });
        let mut ctx = RequestContext::for_chat(
            Arc::new(request(body)),
            None,
            "m".into(),
            components.clone(),
        );
        if listed_ahead {
            // As the pipeline does ahead of the stage for a request with media.
            let prepared = encode::plan_prepared_input(&ctx)
                .ok()
                .flatten()
                .expect("a request with media is prepared");
            ctx.state.encode_outputs = Some(EncodeOutputs::PreparedInput(Box::new(prepared)));
        }
        let refused_with = ChatPreparationStage::new(&[])
            .prepare(&mut ctx)
            .await
            .err()
            .map(|response| {
                let code = response
                    .headers()
                    .get("x-smg-error-code")
                    .and_then(|code| code.to_str().ok())
                    .unwrap_or_default()
                    .to_owned();
                (response.status().as_u16(), code)
            });
        assert_eq!(
            refused_with
                .as_ref()
                .map(|(status, code)| (*status, code.as_str())),
            refused.map(|code| (400, code)),
            "{role}, listed ahead: {listed_ahead}"
        );
    }
}

/// A template that takes a parts list and has no branch for a developer
/// message: the renderer hands such a message on as a system message and
/// merges the system messages at the front, keeping their texts alone.
const PARTS_TEMPLATE: &str = "{% for message in messages %}<|{{ message['role'] }}|>{% if message['content'] is string %}{{ message['content'] }}{% else %}{% for part in message['content'] %}{% if part['type'] == 'image' %}<IMG>{% elif part['type'] == 'text' %}{{ part['text'] }}{% endif %}{% endfor %}{% endif %}<|end|>{% endfor %}";

/// A media part in a message the rendered prompt leaves out is refused at
/// the stage, before the registries are read: the template takes that
/// message as text alone, so no prompt would hold its media. The road whose
/// workers process the media of a model without a media spec and the road
/// of a model with one answer alike.
#[tokio::test]
async fn a_media_part_the_rendered_prompt_leaves_out_is_refused_on_every_road() {
    use std::sync::Arc;

    use llm_tokenizer::{traits::Tokenizer as _, TiktokenModel, TiktokenTokenizer};

    use crate::routers::grpc::regular::stages::testing::components_forwarding_media_of;

    let mut answers = Vec::new();
    for media_spec in [false, true] {
        let mut tokenizer = TiktokenTokenizer::new(TiktokenModel::Cl100kBase).unwrap();
        tokenizer
            .set_chat_template(PARTS_TEMPLATE.to_string())
            .unwrap();
        let (dir, components) = components_forwarding_media_of("m", Arc::new(tokenizer)).await;
        if media_spec {
            // The config of a family with a media spec, which the first
            // request with media reads: its anchors are then counted.
            std::fs::write(
                dir.path().join("config.json"),
                r#"{"model_type":"phi3_v","image_token_index":32044}"#,
            )
            .unwrap();
            std::fs::write(
                dir.path().join("preprocessor_config.json"),
                r#"{"image_processor_type":"Phi3VImageProcessor"}"#,
            )
            .unwrap();
        }
        let body = json!({
            "model": "m",
            "messages": [
                {"role": "system", "content": "Be brief."},
                {"role": "developer", "content": [
                    {"type": "text", "text": "You see the attached image."},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="}}
                ]},
                {"role": "user", "content": "Describe it."}
            ]
        });
        let mut ctx = RequestContext::for_chat(
            Arc::new(request(body)),
            None,
            "m".into(),
            components.clone(),
        );
        let refused_with = ChatPreparationStage::new(&[])
            .prepare(&mut ctx)
            .await
            .err()
            .map(|response| {
                let code = response
                    .headers()
                    .get("x-smg-error-code")
                    .and_then(|code| code.to_str().ok())
                    .unwrap_or_default()
                    .to_owned();
                (response.status().as_u16(), code)
            });
        answers.push((media_spec, refused_with));
    }
    let refused = || Some((400, "unsupported_content_part".to_owned()));
    assert_eq!(answers, [(false, refused()), (true, refused())]);
}

/// A parts-list template of the one checkpoint whose tokenizer hands its
/// template the request's tools as one more system message (the template
/// has a `thinking` switch, off by default, and writes nothing for tools):
/// that message merges a leading developer message, and the merge keeps the
/// text of the developer message alone.
const TOOLS_MESSAGE_TEMPLATE: &str = "{% if not thinking is defined %}{% set thinking = false %}{% endif %}{% for message in messages %}<|{{ message['role'] }}|>{% if message['content'] is string %}{{ message['content'] }}{% else %}{% for part in message['content'] %}{% if part['type'] == 'text' %}{{ part['text'] }}{% else %}<IMG>{% endif %}{% endfor %}{% endif %}{% endfor %}{% if add_generation_prompt %}<|assistant|>{% if not thinking %}</think>{% else %}<think>{% endif %}{% endif %}";

/// A declared tools list that holds no tool renders no tools message, so
/// nothing merges the leading developer message and the prompt holds its
/// image: the stage takes the request as it takes the one without tools,
/// and the plan it keeps lists both images in request order.
/// The same request with a tool is refused: its tools message merges the
/// developer message, and no prompt holds that image.
#[tokio::test]
async fn an_empty_tools_list_is_planned_as_the_request_without_a_tools_message() {
    use std::sync::Arc;

    use llm_multimodal::MediaContentPart;
    use llm_tokenizer::HuggingFaceTokenizer;

    use crate::routers::grpc::regular::stages::testing::components_forwarding_media_of;

    let checkpoint = tempfile::tempdir().unwrap();
    let tokenizer_path = checkpoint.path().join("tokenizer.json");
    std::fs::write(
        &tokenizer_path,
        r#"{"version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
            "normalizer": null, "pre_tokenizer": {"type": "Whitespace"},
            "post_processor": null, "decoder": null,
            "model": {"type": "BPE", "vocab": {"hello": 0}, "merges": []}}"#,
    )
    .unwrap();
    std::fs::write(
        checkpoint.path().join("config.json"),
        r#"{"architectures": ["DeepseekV3ForCausalLM"], "model_type": "deepseek_v3"}"#,
    )
    .unwrap();
    std::fs::write(
        checkpoint.path().join("tokenizer_config.json"),
        json!({"chat_template": TOOLS_MESSAGE_TEMPLATE}).to_string(),
    )
    .unwrap();
    let tokenizer = HuggingFaceTokenizer::from_file(tokenizer_path.to_str().unwrap()).unwrap();
    let (_dir, components) = components_forwarding_media_of("m", Arc::new(tokenizer)).await;

    let mut answers = Vec::new();
    for tools in [None, Some(json!([])), Some(json!([tool("lookup")]))] {
        let mut body = json!({
            "model": "m",
            "messages": [
                {"role": "developer", "content": [
                    {"type": "text", "text": "Be brief."},
                    {"type": "image_url", "image_url": {"url": "https://a/1.png"}}
                ]},
                {"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": "https://a/2.png"}},
                    {"type": "text", "text": "Describe it."}
                ]}
            ]
        });
        if let Some(tools) = tools {
            body["tools"] = tools;
        }
        let mut ctx = RequestContext::for_chat(
            Arc::new(request(body)),
            None,
            "m".into(),
            components.clone(),
        );
        let refused_with = ChatPreparationStage::new(&[])
            .prepare(&mut ctx)
            .await
            .err()
            .map(|response| {
                response
                    .headers()
                    .get("x-smg-error-code")
                    .and_then(|code| code.to_str().ok())
                    .unwrap_or_default()
                    .to_owned()
            });
        // The plan the stage keeps for a request it takes: the images it
        // lists, in the order it lists them.
        let planned: Vec<String> = ctx
            .state
            .multimodal_refs
            .iter()
            .flat_map(|plan| plan.parts())
            .map(|part| match part {
                MediaContentPart::ImageUrl { url, .. } => url.as_str().to_owned(),
                _ => panic!("an image part"),
            })
            .collect();
        answers.push((refused_with, planned));
    }
    let both = || vec!["https://a/1.png".to_owned(), "https://a/2.png".to_owned()];
    assert_eq!(
        answers,
        [
            (None, both()),
            (None, both()),
            (Some("unsupported_content_part".to_owned()), Vec::new()),
        ]
    );
}

/// What the template's prepared set keeps for its forced calls reaches the
/// constraint only where the constraint reads the very list the template
/// rendered: a choice that narrows the tools asks a tag of another list.
#[test]
fn a_sets_kept_calls_reach_a_constraint_over_the_rendered_list_alone() {
    use crate::routers::grpc::utils::{forced_calls, prepare_tools, PREPARED_TOOLS_SERIAL};

    let _serial = PREPARED_TOOLS_SERIAL.lock().unwrap();
    let handed = |choice: Value| {
        let request = request(json!({
            "model": "kept-calls",
            "messages": [user()],
            "tools": [tool("handed_first"), tool("handed_second")],
            "tool_choice": choice,
        }));
        let rendered = utils::request_as_rendered(&request);
        let listed = rendered.tools.as_deref().expect("rendered tools");
        prepare_tools(listed).expect("prepared");
        let kept = forced_calls(listed).expect("the template's preparation kept the set");
        let callable = request.callable_tools_for(ProviderProfile::for_model(&request.model));
        kept_for_callable(Some(&kept), Some(listed), &callable).is_some()
    };
    assert!(handed(json!("required")), "every tool: the rendered list");
    assert!(
        !handed(json!({"type": "function", "function": {"name": "handed_first"}})),
        "a named function: every tool rendered, one callable"
    );
    assert!(
        !handed(
            json!({"type": "allowed_tools", "mode": "required", "tools": [
                {"type": "function", "name": "handed_first"}
            ]})
        ),
        "allowed tools: the subset rendered and the subset callable are two lists"
    );
}

/// The stage hands the constraint what the prepared set of the tools the
/// template rendered keeps for forced calls: of two requests that force a
/// call over one list the first builds the constraint and keeps it, and the
/// second keeps nothing more: both are given the same constraint and the set
/// keeps one behind each. A named function is forced over one tool of that
/// list, not over the list: behind them, two requests that name one function
/// each are given a constraint of their own, and the set keeps nothing more.
#[test]
fn the_stage_keeps_a_forced_calls_constraint_with_the_tools_the_template_rendered() {
    use std::sync::Arc;

    use llm_tokenizer::{traits::Tokenizer, HuggingFaceTokenizer, TokenizerRegistry};

    use crate::routers::{
        common::snapshot::WorkerRegistry,
        grpc::{
            context::PreparationOutput,
            regular::{stages::testing::components_over, symphony},
            utils::{forced_calls, PREPARED_TOOLS_SERIAL},
        },
    };

    const MODEL: &str = "Qwen/Qwen3-8B";
    let checkpoint = tempfile::tempdir().unwrap();
    let tokenizer_path = checkpoint.path().join("tokenizer.json");
    std::fs::write(
        &tokenizer_path,
        r#"{"version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
            "normalizer": null, "pre_tokenizer": {"type": "Whitespace"},
            "post_processor": null, "decoder": null,
            "model": {"type": "BPE", "vocab": {"hello": 0}, "merges": []}}"#,
    )
    .unwrap();
    std::fs::write(
        checkpoint.path().join("tokenizer_config.json"),
        json!({"chat_template": "{% for m in messages %}{{ m['content'] }} {% endfor %}"})
            .to_string(),
    )
    .unwrap();
    let tokenizer: Arc<dyn Tokenizer> =
        Arc::new(HuggingFaceTokenizer::from_file(tokenizer_path.to_str().unwrap()).unwrap());
    let asking = |choice: Value| {
        Arc::new(request(json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "hello"}],
            "tools": [tool("stage_kept_chat_search"), tool("stage_kept_chat_fetch")],
            "tool_choice": choice,
        })))
    };
    let named = |name: &str| asking(json!({"type": "function", "function": {"name": name}}));
    let required = asking(json!("required"));
    // Two requests that force a call over every tool, then one for each
    // named function: the template renders the same list for all four.
    let rounds = [
        Arc::clone(&required),
        Arc::clone(&required),
        named("stage_kept_chat_search"),
        named("stage_kept_chat_fetch"),
    ];
    let rendered = utils::request_as_rendered(&required);
    let listed = rendered.tools.as_deref().expect("rendered tools");
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    // The table is the process's, so its tests run one at a time: the test
    // holds the lock around the runtime, not inside the stage's future.
    let _serial = PREPARED_TOOLS_SERIAL
        .lock()
        .expect("the table's tests run one at a time");
    let behind_each = runtime.block_on(async {
        let tokenizer_registry = Arc::new(TokenizerRegistry::new());
        tokenizer_registry
            .load(MODEL, MODEL, "test", || async move { Ok(tokenizer) })
            .await
            .unwrap();
        let components = components_over(tokenizer_registry, Arc::new(WorkerRegistry::new()));
        let mut behind_each = Vec::new();
        for asked in &rounds {
            let mut ctx =
                RequestContext::for_chat(Arc::clone(asked), None, MODEL.into(), components.clone());
            ChatPreparationStage::new(&[])
                .prepare(&mut ctx)
                .await
                .unwrap_or_else(|response| panic!("refused: {}", response.status()));
            let Some(PreparationOutput::Chat {
                tool_constraints, ..
            }) = ctx.state.preparation.take()
            else {
                panic!("no chat preparation");
            };
            assert!(
                matches!(tool_constraints, Ok(symphony::Prepared::Constraint { .. })),
                "{tool_constraints:?}"
            );
            let kept = forced_calls(listed).map_or(0, |calls| calls.kept().len());
            behind_each.push((format!("{tool_constraints:?}"), kept));
        }
        behind_each
    });
    let [required_first, required_second, named_first, named_second] = behind_each.as_slice()
    else {
        panic!("four requests");
    };
    assert_eq!(
        (required_first.1, required_second.1),
        (1, 1),
        "the first request builds the constraint and keeps it, the second keeps nothing more"
    );
    assert_eq!(
        required_first.0, required_second.0,
        "both are given the same constraint"
    );
    assert_ne!(
        named_first.0, named_second.0,
        "each named function is given its own constraint"
    );
    assert_eq!(
        (named_first.1, named_second.1),
        (1, 1),
        "a named function keeps nothing with the rendered list's set"
    );
}

/// The chat template of a model the gpt-oss table reads knows three effort
/// tiers alone, `low`, `medium` and `high`: the outer tiers reach it clamped
/// inward, and a value outside the tiers as the `medium` default.
#[tokio::test]
async fn a_gpt_oss_model_hands_its_template_the_effort_in_three_tiers() {
    use crate::routers::grpc::regular::stages::testing::effort_prompt_of;

    for (sent, tier) in [
        ("none", "low"),
        ("minimal", "low"),
        ("low", "low"),
        ("medium", "medium"),
        ("high", "high"),
        ("xhigh", "high"),
        ("max", "high"),
        ("deep", "medium"),
    ] {
        let chat = request(json!({"model": "m", "messages": [user()], "reasoning_effort": sent}));
        assert_eq!(effort_prompt_of(chat, "gpt_oss").await, tier, "{sent}");
    }
}

/// An effort set under `thinking.effort` alone reaches the chat template of a
/// model the gpt-oss table reads in the same three tiers.
#[tokio::test]
async fn a_gpt_oss_model_hands_its_template_a_thinking_effort_in_three_tiers() {
    use crate::routers::grpc::regular::stages::testing::effort_prompt_of;

    for (sent, tier) in [("none", "low"), ("max", "high")] {
        let chat = request(json!({
            "model": "m", "messages": [user()], "thinking": {"effort": sent}
        }));
        assert_eq!(effort_prompt_of(chat, "gpt_oss").await, tier, "{sent}");
    }
}

/// Every other model hands its chat template the effort as sent, and a
/// request with no effort hands it none.
#[tokio::test]
async fn every_other_model_hands_its_template_the_effort_as_sent() {
    use crate::routers::grpc::regular::stages::testing::effort_prompt_of;

    for sent in [
        "none", "minimal", "low", "medium", "high", "xhigh", "max", "deep",
    ] {
        let chat = request(json!({"model": "m", "messages": [user()], "reasoning_effort": sent}));
        assert_eq!(effort_prompt_of(chat, "llama").await, sent);
    }
    for model_type in ["gpt_oss", "llama"] {
        let chat = request(json!({"model": "m", "messages": [user()]}));
        assert_eq!(effort_prompt_of(chat, model_type).await, "", "{model_type}");
    }
}

#[tokio::test]
async fn resolved_chat_preparation_rejects_repointed_alias_even_with_cached_tokenizer() {
    use std::sync::Arc;

    use axum::http::StatusCode;
    use llm_tokenizer::{chat_template::ChatTemplateContentFormat, mock::MockTokenizer};
    use openai_protocol::{
        model_card::ModelCard,
        worker::{HealthCheckConfig, RuntimeType},
    };
    use smg_worker::{
        identity::basic::{ConnectionMode, WorkerType},
        labels::SUPPORTS_VISION_LABEL,
    };

    use crate::routers::{
        error,
        grpc::{
            backend_client::BasicWorkerBuilder,
            regular::stages::testing::components_forwarding_media_of,
        },
    };

    const PROD: &str = "prod-vision";
    const BACKUP: &str = "backup-text";

    let tokenizer = MockTokenizer::new()
        .with_deferred_chat_ids(vec![1, 2, 3])
        .with_content_format(ChatTemplateContentFormat::OpenAI);
    let (_dir, components) = components_forwarding_media_of(PROD, Arc::new(tokenizer)).await;
    let backup = BasicWorkerBuilder::new("grpc://127.0.0.1:41000")
        .model(ModelCard::new(BACKUP).with_alias(PROD))
        .worker_type(WorkerType::Regular)
        .runtime_type(RuntimeType::Vllm)
        .connection_mode(ConnectionMode::Grpc)
        .label(SUPPORTS_VISION_LABEL, "false")
        .health_config(HealthCheckConfig {
            disable_health_check: true,
            ..Default::default()
        })
        .build();
    components
        .worker_registry
        .register(Arc::new(backup))
        .expect("register backup");

    let body = request(json!({
        "model": PROD,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "What is this?"},
            {"type": "image_url", "image_url": {"url": "https://a/1.png"}}
        ]}]
    }));
    let provider = ProviderProfile::for_model(PROD);
    let mut ctx =
        RequestContext::for_resolved_chat(Arc::new(body), None, PROD.into(), provider, components);
    let err = ChatPreparationStage::new(&[])
        .prepare(&mut ctx)
        .await
        .expect_err("repointed canonical model must fail in preparation");
    assert_eq!(err.status(), StatusCode::NOT_FOUND);
    assert_eq!(
        error::extract_error_code_from_response(&err),
        "model_not_found"
    );
}
