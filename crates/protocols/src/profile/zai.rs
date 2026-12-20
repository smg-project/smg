//! z.ai (GLM) contract rules, from the providers-verifier golden set recorded against GLM-5.3-Flash
//! and docs.z.ai.

use serde_json::Value;

use crate::{
    chat::{ChatCompletionRequest, ChatMessage, MessageContent, ThinkingType},
    common::{invalid, invalid_at, on_field, ContentPart},
    responses::ReasoningEffort,
};

/// Applied when the client omits the field so a self-hosted engine does not substitute its own.
const DEFAULT_TEMPERATURE: f32 = 1.0;
const DEFAULT_TOP_P: f32 = 0.95;

const DEFAULTS_MARKERS: [&str; 5] = ["glm-5", "glm5", "glm_5", "glm-4.6", "glm-4.7"];

/// The GLM-5.3 series, which cannot switch thinking off; GLM-5-Next is left out, as its contract
/// is not recorded.
const GLM53_MARKERS: [&str; 5] = ["glm-5.3", "glm5.3", "glm_5.3", "glm-5-3", "glm5-3"];

const GLM53_FLASH_MARKERS: [&str; 5] = [
    "glm-5.3-flash",
    "glm5.3-flash",
    "glm_5.3-flash",
    "glm-5-3-flash",
    "glm5-3-flash",
];

const DO_SAMPLE: &str = "do_sample";

const REASONING_EFFORTS: [&str; 7] = ["none", "minimal", "low", "medium", "high", "xhigh", "max"];

const GLM53_ALLOWED_EFFORTS: &str = "low, high or max, or minimal, medium or xhigh";

const TOOL_TYPE: &str = "function";

const TOOL_STREAM: &str = "tool_stream";

const CLEAR_THINKING: &str = "clear_thinking";

const FILE_URL: &str = "file_url";

/// The marker's last digit must not be continued by another (`glm-5.3` is not `glm-5.30`); Flash
/// markers also reject alphabetic continuations.
fn model_matches(model: &str, markers: &[&str]) -> bool {
    model.split('/').any(|segment| {
        markers.iter().any(|marker| {
            super::starts_with_ignore_ascii_case(segment, marker)
                && !segment[marker.len()..].starts_with(|c: char| {
                    c.is_ascii_digit() || (marker.ends_with("flash") && c.is_ascii_alphabetic())
                })
        })
    })
}

fn is_series(model: &str, markers: &[&str]) -> bool {
    super::served_under(model, |name| model_matches(name, markers))
}

pub(super) fn is_glm53(model: &str) -> bool {
    is_series(model, &GLM53_MARKERS)
}

pub(super) fn is_glm53_name(model: &str) -> bool {
    model_matches(model, &GLM53_MARKERS)
}

pub(super) fn is_glm53_flash(model: &str) -> bool {
    is_series(model, &GLM53_FLASH_MARKERS)
}

/// z.ai reads minimal as low, medium as high and xhigh as max; `none` gives `None` because the
/// series cannot switch thinking off.
fn glm53_level(effort: &str) -> Option<&'static str> {
    match effort {
        "low" | "minimal" => Some("low"),
        "high" | "medium" => Some("high"),
        "max" | "xhigh" => Some("max"),
        _ => None,
    }
}

pub(super) fn glm53_responses_effort(
    effort: ReasoningEffort,
) -> Result<ReasoningEffort, validator::ValidationError> {
    glm53_level(effort.as_str())
        .and_then(ReasoningEffort::parse)
        .ok_or_else(|| {
            on_field(
                pinned(
                    "reasoning_effort_not_allowed",
                    "reasoning.effort",
                    GLM53_ALLOWED_EFFORTS,
                ),
                "reasoning.effort",
            )
        })
}

pub(super) fn normalize_chat(req: &mut ChatCompletionRequest) {
    let flash = is_glm53_flash(&req.model);
    if flash || is_series(&req.model, &DEFAULTS_MARKERS) {
        req.temperature.get_or_insert(DEFAULT_TEMPERATURE);
        req.top_p.get_or_insert(DEFAULT_TOP_P);
    }
    if flash {
        if req.other.get(DO_SAMPLE).and_then(Value::as_bool) == Some(false) {
            req.temperature = Some(0.0);
            req.top_p = Some(1.0);
            req.top_k = Some(1);
        } else if req.top_p == Some(0.0) {
            // The gRPC backends interpret a zero top_p as unset, so zero top-p is encoded as top-1.
            req.top_p = Some(1.0);
            req.top_k = Some(1);
        }
    }
    if is_glm53(&req.model) {
        for effort in super::effort_fields(req) {
            if let Some(level) = glm53_level(effort) {
                *effort = level.into();
            }
        }
    }
    if let Some(clear) = req.thinking.as_ref().and_then(|t| t.clear_thinking) {
        req.chat_template_kwargs
            .get_or_insert_default()
            .entry(CLEAR_THINKING.to_string())
            .or_insert(Value::Bool(clear));
    }
    req.other.remove(TOOL_STREAM);
}

pub(super) fn validate_chat(req: &ChatCompletionRequest) -> Result<(), validator::ValidationError> {
    if is_glm53_flash(&req.model) {
        validate_flash_sampling(req)?;
    }
    let glm53 = is_glm53(&req.model);
    validate_thinking_type(req, glm53)?;
    if glm53 {
        validate_thinking_enabled(req)?;
        validate_efforts(
            req,
            |effort| glm53_level(effort).is_some(),
            GLM53_ALLOWED_EFFORTS,
        )?;
    } else {
        validate_efforts(
            req,
            |effort| REASONING_EFFORTS.contains(&effort),
            "none, minimal, low, medium, high, xhigh or max",
        )?;
    }
    validate_tools(req)?;
    validate_content_parts(req)
}

fn validate_flash_sampling(req: &ChatCompletionRequest) -> Result<(), validator::ValidationError> {
    if req
        .other
        .get(DO_SAMPLE)
        .is_some_and(|value| !value.is_null() && !value.is_boolean())
    {
        return Err(invalid_at(
            DO_SAMPLE,
            "invalid_flash_boolean",
            "do_sample must be a boolean or null for this model",
        ));
    }
    if req
        .temperature
        .is_some_and(|value| !(0.0..=1.0).contains(&value))
    {
        return Err(invalid_at(
            "temperature",
            "temperature_out_of_range",
            "temperature must be between 0 and 1 for this model",
        ));
    }
    Ok(())
}

/// `adaptive` is a Kimi value and is rejected profile-wide.
fn validate_thinking_type(
    req: &ChatCompletionRequest,
    glm53: bool,
) -> Result<(), validator::ValidationError> {
    let adaptive = req
        .thinking
        .as_ref()
        .is_some_and(|thinking| thinking.r#type == Some(ThinkingType::Adaptive));
    if adaptive {
        let allowed = if glm53 {
            "enabled"
        } else {
            "enabled or disabled"
        };
        return Err(pinned(
            "thinking_type_not_supported",
            "thinking.type",
            allowed,
        ));
    }
    Ok(())
}

fn validate_thinking_enabled(
    req: &ChatCompletionRequest,
) -> Result<(), validator::ValidationError> {
    if req
        .thinking
        .as_ref()
        .is_some_and(|thinking| thinking.r#type == Some(ThinkingType::Disabled))
    {
        return Err(invalid(
            "thinking_disabled_not_supported",
            "thinking cannot be disabled for this model",
        ));
    }
    Ok(())
}

fn validate_efforts(
    req: &ChatCompletionRequest,
    accepted: impl Fn(&str) -> bool,
    hint: &str,
) -> Result<(), validator::ValidationError> {
    let efforts = [
        (
            "thinking.effort",
            req.thinking.as_ref().and_then(|t| t.effort.as_deref()),
        ),
        ("reasoning_effort", req.reasoning_effort.as_deref()),
    ];
    for (field, effort) in efforts {
        if effort.is_some_and(|effort| !accepted(effort)) {
            return Err(pinned("reasoning_effort_not_allowed", field, hint));
        }
    }
    Ok(())
}

fn validate_tools(req: &ChatCompletionRequest) -> Result<(), validator::ValidationError> {
    if let Some(tool) = req
        .tools
        .as_deref()
        .into_iter()
        .flatten()
        .find(|tool| tool.tool_type != TOOL_TYPE)
    {
        return Err(invalid(
            "tool_type_not_supported",
            format!(
                "invalid tools[].type '{}': only '{TOOL_TYPE}' is supported",
                tool.tool_type
            ),
        ));
    }
    Ok(())
}

/// `file_url` is served by the vendor's own fetcher; SMG has none, so the
/// block is refused up front instead of failing as an unknown part later.
fn validate_content_parts(req: &ChatCompletionRequest) -> Result<(), validator::ValidationError> {
    let parts = req.messages.iter().filter_map(|message| match message {
        ChatMessage::System { content, .. }
        | ChatMessage::User { content, .. }
        | ChatMessage::Developer { content, .. }
        | ChatMessage::Root { content, .. }
        | ChatMessage::Tool { content, .. } => Some(content),
        ChatMessage::Assistant { content, .. } => content.as_ref(),
        ChatMessage::Function { .. } => None,
    });
    for content in parts {
        let MessageContent::Parts(parts) = content else {
            continue;
        };
        let is_file_url = |part: &ContentPart| {
            matches!(part, ContentPart::Unknown(fields)
                if fields.get("type").and_then(|t| t.as_str()) == Some(FILE_URL))
        };
        if parts.iter().any(is_file_url) {
            return Err(invalid(
                "content_part_not_supported",
                format!("{FILE_URL} content blocks are not supported"),
            ));
        }
    }
    Ok(())
}

fn pinned(code: &'static str, field: &str, allowed: &str) -> validator::ValidationError {
    invalid(
        code,
        format!("invalid {field}: only {allowed} is allowed for this model"),
    )
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::{chat::ChatCompletionRequest, profile::ProviderProfile};

    fn request(fields: Value) -> ChatCompletionRequest {
        let mut body = json!({
            "model": "zai-org/GLM-5.3-Flash",
            "messages": [{"role": "user", "content": "Is 97 prime? One word."}]
        });
        body.as_object_mut()
            .unwrap()
            .extend(fields.as_object().unwrap().clone());
        serde_json::from_value(body).expect("request deserializes")
    }

    fn validate(req: &ChatCompletionRequest) -> Result<(), String> {
        ProviderProfile::for_model(&req.model)
            .validate_chat(req)
            .map_err(|e| e.code.to_string())
    }

    #[test]
    fn sampling_defaults_fill_only_what_the_client_omitted() {
        let mut req = request(json!({}));
        ProviderProfile::Zai.normalize_chat(&mut req);
        assert_eq!(req.temperature, Some(1.0));
        assert_eq!(req.top_p, Some(0.95));

        let mut req = request(json!({"temperature": 0.0, "top_p": 0.5}));
        ProviderProfile::Zai.normalize_chat(&mut req);
        assert_eq!(req.temperature, Some(0.0));
        assert_eq!(req.top_p, Some(0.5));
    }

    #[test]
    fn thinking_cannot_be_disabled() {
        assert_eq!(
            validate(&request(json!({"thinking": {"type": "disabled"}}))),
            Err("thinking_disabled_not_supported".into())
        );
        assert_eq!(
            validate(&request(json!({"thinking": {"type": "adaptive"}}))),
            Err("thinking_type_not_supported".into())
        );
        assert_eq!(
            validate(&request(json!({"thinking": {"type": "enabled"}}))),
            Ok(())
        );
        assert_eq!(validate(&request(json!({}))), Ok(()));
    }

    #[test]
    fn glm53_takes_its_three_levels_and_the_names_zai_maps_to_them() {
        for effort in ["low", "high", "max"] {
            assert_eq!(
                validate(&request(json!({"reasoning_effort": effort}))),
                Ok(()),
                "{effort}"
            );
            assert_eq!(
                validate(&request(json!({"thinking": {"effort": effort}}))),
                Ok(()),
                "thinking.effort {effort}"
            );
            let mut req = request(json!({"reasoning_effort": effort}));
            ProviderProfile::Zai.normalize_chat(&mut req);
            assert_eq!(req.reasoning_effort.as_deref(), Some(effort), "{effort}");
        }
        for (name, level) in [("minimal", "low"), ("medium", "high"), ("xhigh", "max")] {
            assert_eq!(
                validate(&request(json!({"reasoning_effort": name}))),
                Ok(()),
                "{name}"
            );
            assert_eq!(
                validate(&request(json!({"thinking": {"effort": name}}))),
                Ok(()),
                "thinking.effort {name}"
            );
            let mut req = request(json!({
                "reasoning_effort": name,
                "thinking": {"type": "enabled", "effort": name}
            }));
            ProviderProfile::Zai.normalize_chat(&mut req);
            assert_eq!(req.reasoning_effort.as_deref(), Some(level), "{name}");
            assert_eq!(
                req.thinking.as_ref().and_then(|t| t.effort.as_deref()),
                Some(level),
                "thinking.effort {name}"
            );
            assert_eq!(validate(&req), Ok(()), "{name} after normalization");
        }
        for effort in ["none", "ultra", "turbo"] {
            assert_eq!(
                validate(&request(json!({"reasoning_effort": effort}))),
                Err("reasoning_effort_not_allowed".into()),
                "{effort}"
            );
            assert_eq!(
                validate(&request(
                    json!({"thinking": {"type": "enabled", "effort": effort}})
                )),
                Err("reasoning_effort_not_allowed".into()),
                "thinking.effort {effort}"
            );
        }
        assert_eq!(
            validate(&request(json!({
                "thinking": {"type": "enabled", "effort": "low"},
                "reasoning_effort": "none"
            }))),
            Err("reasoning_effort_not_allowed".into())
        );
    }

    #[test]
    fn clear_thinking_reaches_the_chat_template_without_overriding_an_explicit_kwarg() {
        let mut req = request(json!({"thinking": {"type": "enabled", "clear_thinking": false}}));
        ProviderProfile::Zai.normalize_chat(&mut req);
        assert_eq!(
            req.chat_template_kwargs.as_ref().unwrap()[CLEAR_THINKING],
            Value::Bool(false)
        );

        let mut req = request(json!({
            "thinking": {"type": "enabled", "clear_thinking": true},
            "chat_template_kwargs": {"clear_thinking": false}
        }));
        ProviderProfile::Zai.normalize_chat(&mut req);
        assert_eq!(
            req.chat_template_kwargs.as_ref().unwrap()[CLEAR_THINKING],
            Value::Bool(false),
            "an explicit chat_template_kwargs entry wins"
        );

        let mut req = request(json!({"thinking": {"type": "enabled"}}));
        ProviderProfile::Zai.normalize_chat(&mut req);
        assert!(req.chat_template_kwargs.is_none());
    }

    #[test]
    fn tool_stream_is_accepted_and_consumed() {
        let mut req = request(json!({"tool_stream": true, "stream": true}));
        assert_eq!(req.other.get(TOOL_STREAM), Some(&Value::Bool(true)));
        ProviderProfile::Zai.normalize_chat(&mut req);
        assert!(!req.other.contains_key(TOOL_STREAM));
        assert!(req.stream);
    }

    #[test]
    fn only_function_tools_are_accepted() {
        let tool = |kind: &str| json!({"tools": [{"type": kind, "function": {"name": "x", "parameters": {"type": "object"}}}]});
        assert_eq!(validate(&request(tool("function"))), Ok(()));
        assert_eq!(
            validate(&request(tool("retrieval"))),
            Err("tool_type_not_supported".into())
        );
    }

    #[test]
    fn a_flash_budget_past_the_hosted_maximum_is_left_to_the_backend() {
        for fields in [
            json!({"max_tokens": 131_073}),
            json!({"max_tokens": 262_144}),
            json!({"max_completion_tokens": 262_144}),
            json!({"max_tokens": 1, "max_completion_tokens": 1_048_576}),
        ] {
            assert_eq!(validate(&request(fields.clone())), Ok(()), "{fields}");
        }
    }

    #[test]
    fn a_file_url_content_block_is_rejected_by_name() {
        let req = request(json!({
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "Summarize this file."},
                {"type": "file_url", "file_url": {"url": "https://cdn.bigmodel.cn/static/demo/demo2.txt"}}
            ]}]
        }));
        assert_eq!(validate(&req), Err("content_part_not_supported".into()));
        let image = request(json!({
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "What is this?"},
                {"type": "image_url", "image_url": {"url": "https://a/1.png"}}
            ]}]
        }));
        assert_eq!(validate(&image), Ok(()));
    }

    #[test]
    fn glm53_thinking_rules_do_not_reach_other_generations() {
        let with_model = |model: &str, fields: Value| {
            let mut req = request(fields);
            req.model = model.to_string();
            req
        };
        for model in ["zai-org/GLM-5.2", "glm-5", "zai-org/GLM-4.6"] {
            assert_eq!(
                validate(&with_model(
                    model,
                    json!({"thinking": {"type": "disabled"}})
                )),
                Ok(()),
                "{model}"
            );
            assert_eq!(
                validate(&with_model(model, json!({"reasoning_effort": "none"}))),
                Ok(()),
                "{model}"
            );
            for effort in ["turbo", "ultra"] {
                assert_eq!(
                    validate(&with_model(model, json!({"reasoning_effort": effort}))),
                    Err("reasoning_effort_not_allowed".into()),
                    "{model} {effort}"
                );
            }
            assert_eq!(
                validate(&with_model(
                    model,
                    json!({"thinking": {"type": "adaptive"}})
                )),
                Err("thinking_type_not_supported".into()),
                "{model}"
            );
            assert_eq!(
                validate(&with_model(
                    model,
                    json!({
                        "messages": [{"role": "user", "content": [
                            {"type": "file_url", "file_url": {"url": "https://a/f.txt"}}
                        ]}]
                    })
                )),
                Err("content_part_not_supported".into()),
                "{model}"
            );
            let mut req = with_model(model, json!({"tool_stream": true}));
            ProviderProfile::Zai.normalize_chat(&mut req);
            assert!(!req.other.contains_key(TOOL_STREAM), "{model}");
            let mut req = with_model(
                model,
                json!({"reasoning_effort": "medium", "thinking": {"effort": "xhigh"}}),
            );
            ProviderProfile::Zai.normalize_chat(&mut req);
            assert_eq!(req.reasoning_effort.as_deref(), Some("medium"), "{model}");
            assert_eq!(
                req.thinking.as_ref().and_then(|t| t.effort.as_deref()),
                Some("xhigh"),
                "{model}"
            );
        }
        assert_eq!(
            validate(&with_model(
                "glm-5.3",
                json!({"thinking": {"type": "disabled"}})
            )),
            Err("thinking_disabled_not_supported".into())
        );
        for model in [
            "GLM-5.3-Flash",
            "glm-5.3",
            "zai-org/glm5.3-air",
            "glm_5.3",
            "glm-5-3-flash",
            "glm5-3",
        ] {
            assert!(is_glm53(model), "{model}");
        }
        for model in [
            "zai-org/GLM-5.2",
            "glm-5",
            "glm-5.30",
            "zai-org/GLM-5-Next",
            "glm-4.6",
            "chatglm3-6b",
        ] {
            assert!(!is_glm53(model), "{model}");
        }
    }

    #[test]
    fn vendor_sampling_defaults_follow_the_documented_models() {
        for model in [
            "zai-org/GLM-5.3-Flash",
            "glm-5.2",
            "glm-5",
            "GLM-4.7",
            "zai-org/glm-4.6",
        ] {
            let mut req = request(json!({}));
            req.model = model.to_string();
            ProviderProfile::Zai.normalize_chat(&mut req);
            assert_eq!(req.temperature, Some(1.0), "{model}");
            assert_eq!(req.top_p, Some(0.95), "{model}");
        }
        for model in ["glm-4.5-air", "THUDM/glm-4-9b-chat", "glm-4.60"] {
            let mut req = request(json!({}));
            req.model = model.to_string();
            ProviderProfile::Zai.normalize_chat(&mut req);
            assert_eq!(req.temperature, None, "{model}");
            assert_eq!(req.top_p, None, "{model}");
        }
    }

    #[test]
    fn root_messages_are_rejected() {
        let req = request(json!({
            "messages": [{"role": "root", "content": "x"}, {"role": "user", "content": "hi"}]
        }));
        assert_eq!(validate(&req), Err("invalid_role".into()));
    }

    #[test]
    fn a_registered_alias_of_a_glm53_model_takes_its_rules() {
        // Names unique to this test: the alias table is process-wide.
        const ALIAS: &str = "chat-under-an-opaque-alias-of-glm53";
        ProviderProfile::register_model_aliases([(ALIAS, "zai-org/GLM-5.3-Flash")]);
        assert_eq!(ProviderProfile::for_model(ALIAS), ProviderProfile::Zai);

        let mut req = request(json!({"model": ALIAS}));
        ProviderProfile::for_model(&req.model).normalize_chat(&mut req);
        assert_eq!(req.temperature, Some(DEFAULT_TEMPERATURE));
        assert_eq!(req.top_p, Some(DEFAULT_TOP_P));

        assert_eq!(
            validate(&request(
                json!({"model": ALIAS, "thinking": {"type": "disabled"}})
            )),
            Err("thinking_disabled_not_supported".into())
        );
        assert_eq!(
            validate(&request(
                json!({"model": ALIAS, "reasoning_effort": "none"})
            )),
            Err("reasoning_effort_not_allowed".into())
        );
        assert_eq!(
            validate(&request(
                json!({"model": ALIAS, "reasoning_effort": "high"})
            )),
            Ok(())
        );
        let mut req = request(json!({"model": ALIAS, "reasoning_effort": "medium"}));
        ProviderProfile::for_model(&req.model).normalize_chat(&mut req);
        assert_eq!(req.reasoning_effort.as_deref(), Some("high"));
    }

    #[test]
    fn another_vendors_name_for_a_glm53_model_takes_its_rules() {
        const ALIAS: &str = "kimi-k2-name-of-a-glm53-model";
        ProviderProfile::register_model_aliases([(ALIAS, "zai-org/GLM-5.3-Flash")]);
        assert_eq!(ProviderProfile::for_model(ALIAS), ProviderProfile::Zai);

        let mut req = request(json!({"model": ALIAS}));
        ProviderProfile::for_model(&req.model).normalize_chat(&mut req);
        assert_eq!(req.temperature, Some(DEFAULT_TEMPERATURE));
        assert_eq!(
            validate(&request(
                json!({"model": ALIAS, "thinking": {"type": "disabled"}})
            )),
            Err("thinking_disabled_not_supported".into())
        );
        assert_eq!(
            validate(&request(
                json!({"model": ALIAS, "reasoning_effort": "none"})
            )),
            Err("reasoning_effort_not_allowed".into())
        );
        let mut req = request(json!({"model": ALIAS, "reasoning_effort": "medium"}));
        ProviderProfile::for_model(&req.model).normalize_chat(&mut req);
        assert_eq!(req.reasoning_effort.as_deref(), Some("high"));
    }

    #[test]
    fn resolve_responses_effort_handles_glm53_aliases_and_card_aliases() {
        use crate::responses::ReasoningEffort;

        const CONFIGURED_ALIAS: &str = "resolve-effort-configured-alias";
        const INACTIVE_ALIAS: &str = "resolve-effort-inactive-alias";
        const SHADOWED_SERVED: &str = "resolve-effort-shadowed-served";
        const SHADOWED_GLM53: &str = "glm-5.3-shadowed-live-checkpoint";
        const MIXED_OPAQUE: &str = "resolve-effort-mixed-opaque";
        ProviderProfile::register_model_aliases([
            (CONFIGURED_ALIAS, "zai-org/GLM-5.3-Flash"),
            (INACTIVE_ALIAS, "zai-org/GLM-5.3"),
            (SHADOWED_SERVED, "MiniMax-M3"),
            (SHADOWED_GLM53, "deepseek-v4-pro"),
            ("zai-org/GLM-5.3-mixed-a", MIXED_OPAQUE),
            ("zai-org/GLM-5.2-mixed-b", MIXED_OPAQUE),
        ]);

        let code = |requested: &str, canonical: Option<&str>, effort: ReasoningEffort| {
            ProviderProfile::resolve_responses_effort(requested, canonical, effort)
                .map_err(|err| err.code.to_string())
        };

        for (requested, canonical) in [
            ("zai-org/GLM-5.3", None),
            ("zai-org/GLM-5.3-Flash", None),
            (CONFIGURED_ALIAS, None),
            (CONFIGURED_ALIAS, Some("zai-org/GLM-5.3-Flash")),
            ("card-fast", Some("zai-org/GLM-5.3")),
            ("kimi-k2", Some("zai-org/GLM-5.3")),
            ("zai-org/GLM-5.2", Some("zai-org/GLM-5.3")),
            ("zai-org/GLM-5.3", Some("opaque-ckpt")),
            ("zai-org/GLM-5.3", Some(SHADOWED_SERVED)),
            ("zai-org/GLM-5.3-mixed-a", Some(MIXED_OPAQUE)),
            ("fast-to-shadowed", Some(SHADOWED_GLM53)),
            (SHADOWED_GLM53, Some(SHADOWED_GLM53)),
        ] {
            let err = ProviderProfile::resolve_responses_effort(
                requested,
                canonical,
                ReasoningEffort::None,
            )
            .expect_err(&format!("{requested} -> {canonical:?} must refuse none"));
            assert_eq!(
                err.code, "reasoning_effort_not_allowed",
                "{requested} -> {canonical:?}"
            );
            assert_eq!(
                err.params.get("field").and_then(Value::as_str),
                Some("reasoning.effort"),
                "{requested} -> {canonical:?}"
            );
            assert_eq!(
                code(requested, canonical, ReasoningEffort::Minimal),
                Ok(ReasoningEffort::Low),
                "{requested} -> {canonical:?}"
            );
            assert_eq!(
                code(requested, canonical, ReasoningEffort::Medium),
                Ok(ReasoningEffort::High),
                "{requested} -> {canonical:?}"
            );
            assert_eq!(
                code(requested, canonical, ReasoningEffort::Xhigh),
                Ok(ReasoningEffort::Max),
                "{requested} -> {canonical:?}"
            );
        }

        for (requested, canonical) in [
            ("zai-org/GLM-5.2", None),
            ("glm52-card-alias", Some("zai-org/GLM-5.2")),
            ("zai-org/GLM-5.2-mixed-b", Some(MIXED_OPAQUE)),
            ("zai-org/GLM-5.2", Some("opaque-ckpt")),
            (SHADOWED_GLM53, None),
            (MIXED_OPAQUE, None),
            ("zai-org/GLM-5.3", Some("deepseek-v4-pro")),
            (INACTIVE_ALIAS, Some("gpt-4o")),
            ("gpt-5.4", None),
            ("local-model", None),
        ] {
            assert_eq!(
                code(requested, canonical, ReasoningEffort::None),
                Ok(ReasoningEffort::None),
                "{requested} -> {canonical:?}"
            );
            assert_eq!(
                code(requested, canonical, ReasoningEffort::Medium),
                Ok(ReasoningEffort::Medium),
                "{requested} -> {canonical:?}"
            );
        }
    }
}
