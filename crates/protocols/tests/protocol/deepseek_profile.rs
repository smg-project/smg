//! DeepSeek V4 rules calibrated against the official Chat API.
use openai_protocol::{
    chat::ChatCompletionRequest, profile::ProviderProfile, validated::Normalizable,
};
use serde_json::{json, Value};
use validator::Validate;

use super::error_codes;

#[expect(clippy::expect_used, reason = "test helper")]
fn request(extra: Value) -> ChatCompletionRequest {
    let mut body =
        json!({"model": "deepseek-flash", "messages": [{"role": "user", "content": "hello"}]});
    body.as_object_mut()
        .expect("object")
        .extend(extra.as_object().expect("object").clone());
    let mut req: ChatCompletionRequest = serde_json::from_value(body).expect("request");
    req.normalize();
    req
}

#[test]
fn deepseek_profile_is_limited_to_the_verified_v4_family() {
    for model in [
        "deepseek-flash",
        "deepseek-v4-pro",
        "deepseek-v4-flash",
        "deepseek-ai/DeepSeek-V4.1-Flash",
        "/models/DeepSeek-V4.1-Flash",
        "deepseek-ai/DeepSeek-V4.1-Flash-1017",
        "deepseek-ai/DeepSeek-V4.1-Flash-1214",
    ] {
        assert_ne!(
            ProviderProfile::for_model(model),
            ProviderProfile::Generic,
            "{model}"
        );
    }
    for model in [
        "deepseek-chat",
        "deepseek-reasoner",
        "deepseek-ai/DeepSeek-V3.2",
        "deepseek-ai/DeepSeek-R1",
        "deepseek-v40-pro",
        "deepseek-v4.10-flash",
        "deepseek-v4.2-flash",
        "deepseek-flashlight",
        "my-deepseek-v4-pro",
        "opaque-alias",
    ] {
        assert_eq!(
            ProviderProfile::for_model(model),
            ProviderProfile::Generic,
            "{model}"
        );
    }
}

#[test]
fn deepseek_effort_aliases_preserve_thinking_and_normalize_levels() {
    for (input, canonical) in [
        ("minimal", "low"),
        ("medium", "high"),
        ("xhigh", "high"),
        ("ultra", "max"),
        ("none", "none"),
        ("low", "low"),
        ("high", "high"),
        ("max", "max"),
    ] {
        let req = request(json!({"reasoning_effort": input}));
        assert!(req.validate().is_ok());
        assert_eq!(req.effective_reasoning_effort(), Some(canonical));
        let req = request(json!({"thinking": {"effort": input}}));
        assert!(req.validate().is_ok());
        assert_eq!(req.effective_reasoning_effort(), Some(canonical));
    }
    let req = request(json!({"model": "gpt-4o", "reasoning_effort": "minimal"}));
    assert_eq!(req.effective_reasoning_effort(), Some("minimal"));
}

#[test]
fn deepseek_rejects_unsupported_thinking_and_effort() {
    for extra in [
        json!({"reasoning_effort": "turbo"}),
        json!({"thinking": {"effort": "turbo"}, "reasoning_effort": "high"}),
    ] {
        assert!(request(extra.clone()).validate().is_err(), "{extra}");
    }
}

/// A forced tool choice (a named function, `required`) validates in either
/// thinking mode: a self-hosted engine serves the call after the model's
/// thought, and the vendor's own API refuses the combination by itself where
/// it does. `auto` and `none` validate as before.
#[test]
fn deepseek_forced_tools_validate_in_either_thinking_mode() {
    for choice in [
        json!("required"),
        json!({"type": "function", "function": {"name": "weather"}}),
    ] {
        for mode in [
            json!({}),
            json!({"thinking": {"type": "enabled"}}),
            json!({"thinking": {"type": "disabled"}}),
            json!({"reasoning_effort": "none"}),
            json!({"reasoning_effort": "minimal"}),
            json!({"chat_template_kwargs": {"thinking": false}}),
            json!({"chat_template_kwargs": {"enable_thinking": false}}),
            json!({"chat_template_kwargs": {"reasoning_effort": "none"}}),
        ] {
            let mut extra = json!({"tools": [{"type": "function", "function": {"name": "weather", "parameters": {"type": "object", "properties": {}}}}], "tool_choice": choice});
            extra
                .as_object_mut()
                .unwrap()
                .extend(mode.as_object().unwrap().clone());
            assert!(request(extra.clone()).validate().is_ok(), "{extra}");
        }
    }
    for choice in ["auto", "none"] {
        assert!(request(json!({"tool_choice": choice})).validate().is_ok());
    }
}

#[test]
fn deepseek_projects_one_thinking_decision_for_validation_and_rendering() {
    for model in ["deepseek-v4-pro", "deepseek-ai/DeepSeek-V4.1-Flash"] {
        for (extra, enabled) in [
            (json!({}), true),
            (json!({"reasoning_effort":"minimal"}), true),
            (json!({"reasoning_effort":"low"}), true),
            (json!({"reasoning_effort":"none"}), false),
            (
                json!({"thinking":{"type":"disabled"},"reasoning_effort":"high"}),
                false,
            ),
            (
                json!({"thinking":{"type":"enabled"},"reasoning_effort":"none"}),
                true,
            ),
            (
                json!({"chat_template_kwargs":{"enable_thinking":false},"reasoning_effort":"high"}),
                false,
            ),
            (
                json!({"chat_template_kwargs":{"thinking":true},"thinking":{"type":"disabled"}}),
                true,
            ),
            (
                json!({"chat_template_kwargs":{"reasoning_effort":"none"},"thinking":{"type":"enabled"}}),
                false,
            ),
        ] {
            let mut extra = extra;
            extra["model"] = json!(model);
            let mut req = request(extra.clone());
            assert_eq!(
                req.chat_template_kwargs
                    .as_ref()
                    .and_then(|k| k.get("thinking")),
                Some(&json!(enabled)),
                "{extra}"
            );
            let once = serde_json::to_value(&req).unwrap();
            req.normalize();
            assert_eq!(
                serde_json::to_value(&req).unwrap(),
                once,
                "normalization must be idempotent"
            );
        }
    }
}

/// `thinking.type: adaptive` reads as `enabled`, as DeepSeek's API reads it
/// (measured 2026-12-16 on deepseek-v4-pro and deepseek-flash: each effort
/// renders the prompt of `enabled` with that effort, and `none` keeps
/// thinking on): it validates and normalizes to the request `enabled`
/// gives, winning over the effort's `none` as `enabled` does.
#[test]
fn deepseek_reads_adaptive_thinking_as_enabled_as_its_api_does() {
    for model in ["deepseek-v4-pro", "deepseek-ai/DeepSeek-V4.1-Flash"] {
        for effort in [None, Some("none"), Some("low"), Some("high"), Some("max")] {
            let mut extra = json!({"model": model});
            if let Some(effort) = effort {
                extra["reasoning_effort"] = json!(effort);
            }
            let normalized = |thinking: &str| {
                let mut extra = extra.clone();
                extra["thinking"] = json!({"type": thinking});
                let req = request(extra);
                assert!(req.validate().is_ok(), "{thinking} {effort:?}");
                serde_json::to_value(&req).unwrap()
            };
            let adaptive = normalized("adaptive");
            assert_eq!(adaptive, normalized("enabled"), "{model} {effort:?}");
            assert_eq!(adaptive["thinking"], json!({"type": "enabled"}));
            assert_eq!(
                adaptive["chat_template_kwargs"]["thinking"],
                json!(true),
                "{model} {effort:?}"
            );
        }
    }
}

/// `allowed_tools` in `required` mode is a forced choice too, and validates in
/// either thinking mode like the others.
#[test]
fn deepseek_required_allowed_tools_validate_in_either_thinking_mode() {
    for enabled in [true, false] {
        let req = request(json!({
            "thinking":{"type": if enabled {"enabled"} else {"disabled"}},
            "tools":[{"type":"function","function":{"name":"weather"}}],
            "tool_choice":{"type":"allowed_tools","mode":"required","tools":[{"type":"function","name":"weather"}]}
        }));
        assert!(req.validate().is_ok(), "thinking enabled: {enabled}");
    }
}

/// DeepSeek's API reads a forced tool choice (`required` or a named function)
/// on a request without tools as `auto`: with thinking off, `[user "q"]` with
/// either counts 5 prompt tokens on deepseek-flash and deepseek-v4-pro, the
/// count of the prompt without the choice (measured 2026-12-15 and
/// 2026-12-16). Such a request validates and normalizes to the request
/// without the choice, in either thinking mode, with no tool list or an empty
/// one. A `tools` list, an empty one too, outranks the deprecated `functions`,
/// as `normalize` reads them. Before, the request was refused with
/// `tool_choice_requires_tools`.
#[test]
fn deepseek_reads_a_forced_choice_without_tools_as_auto_as_its_api_does() {
    let get_time = json!({"name": "get_time", "parameters": {"type": "object", "properties": {}}});
    for model in [
        "deepseek-flash",
        "deepseek-v4-pro",
        "deepseek-v4-flash",
        "deepseek-v4.1-flash",
        "deepseek-ai/DeepSeek-V4-Pro",
    ] {
        for choice in [
            json!("required"),
            json!({"type": "function", "function": {"name": "get_time"}}),
        ] {
            for extra in [
                json!({}),
                json!({"thinking": {"type": "disabled"}}),
                json!({"tools": []}),
                json!({"functions": []}),
                json!({"tools": [], "functions": [get_time]}),
            ] {
                let mut without = extra;
                without["model"] = json!(model);
                let mut with = without.clone();
                with["tool_choice"] = choice.clone();
                let req = request(with.clone());
                assert_eq!(error_codes(&req), Vec::<String>::new(), "{with}");
                assert_eq!(
                    serde_json::to_value(&req).unwrap(),
                    serde_json::to_value(request(without)).unwrap(),
                    "{with} normalizes to the request without its choice"
                );
            }
        }
    }
}

/// The deprecated `function_call` goes with the choice it would become.
/// Alone, `{"name": ...}` is a forced named choice, and DeepSeek's API, whose
/// request has no such field, serves the plain prompt: with thinking off,
/// `[user "q"]` counts 5 prompt tokens on deepseek-flash, alone or beside
/// `tool_choice: "required"` (measured 2026-12-16). Beside a forced
/// `tool_choice` it is shadowed, and it does not take the dropped choice's
/// place. One normalization yields the request without either field, which
/// validates. A second reads that request back from its JSON, as a worker that
/// runs SMG does with the body the HTTP router forwards, and changes nothing.
/// Without this rule, each of these requests reaches validation with a forced
/// choice over no tools, and validation refuses it.
#[test]
fn deepseek_drops_a_forced_function_call_without_tools_in_one_normalization() {
    let named = json!({"type": "function", "function": {"name": "get_time"}});
    for model in ["deepseek-flash", "deepseek-v4-pro"] {
        for extra in [
            json!({"function_call": {"name": "get_time"}}),
            json!({"tools": [], "function_call": {"name": "get_time"}}),
            json!({"tool_choice": "required", "function_call": {"name": "get_time"}}),
            json!({"tool_choice": named, "function_call": {"name": "get_time"}}),
            json!({"tool_choice": "required", "function_call": "auto"}),
        ] {
            let mut body = extra;
            body["model"] = json!(model);
            let mut plain = body.clone();
            let fields = plain.as_object_mut().unwrap();
            fields.remove("tool_choice");
            fields.remove("function_call");
            let req = request(body.clone());
            assert_eq!(error_codes(&req), Vec::<String>::new(), "{body}");
            let once = serde_json::to_value(&req).unwrap();
            assert_eq!(
                once,
                serde_json::to_value(request(plain)).unwrap(),
                "{body} normalizes to the request without either field"
            );
            let mut again: ChatCompletionRequest = serde_json::from_value(once.clone()).unwrap();
            again.normalize();
            assert_eq!(
                serde_json::to_value(&again).unwrap(),
                once,
                "{body}: normalizing the forwarded body again changes nothing"
            );
        }
    }
}

/// Only the DeepSeek V4 family's profile drops a forced choice over no tools:
/// a generic model and DeepSeek V3.2 still refuse it.
#[test]
fn other_models_still_refuse_a_forced_choice_without_tools() {
    for model in ["m", "deepseek-ai/DeepSeek-V3.2"] {
        for choice in [
            json!("required"),
            json!({"type": "function", "function": {"name": "get_time"}}),
        ] {
            let req = request(json!({"model": model, "tool_choice": choice}));
            assert_eq!(
                error_codes(&req),
                ["tool_choice_requires_tools"],
                "{model} {choice}"
            );
        }
    }
}

/// A DeepSeek request keeps every other tool choice as sent. A forced choice
/// stays over tools listed in `tools` or in the deprecated `functions`,
/// whether `tool_choice` or the deprecated `function_call` spells it. `none`
/// and `auto` stay without tools. A choice of another type than `function` is
/// still refused without tools: an allowed-tools choice, which DeepSeek's API
/// does not have (it refuses one with a 422), and an allowed-tools object
/// carrying a `function` member, which reads as a named choice of type
/// `allowed_tools`.
#[test]
fn deepseek_keeps_every_other_tool_choice_as_sent() {
    let get_time = json!({"name": "get_time", "parameters": {"type": "object", "properties": {}}});
    let named = json!({"type": "function", "function": {"name": "get_time"}});
    let allowed = |mode: &str| json!({"mode": mode, "tools": [{"type": "function", "function": {"name": "get_time"}}]});
    for model in ["deepseek-flash", "deepseek-v4-pro"] {
        for (field, choice) in [
            ("tool_choice", json!("required")),
            ("tool_choice", named.clone()),
            ("function_call", json!({"name": "get_time"})),
        ] {
            // `normalize` moves a `function_call` into `tool_choice`.
            let kept = if field == "function_call" {
                &named
            } else {
                &choice
            };
            for declared in [
                json!({"tools": [{"type": "function", "function": get_time}]}),
                json!({"functions": [get_time]}),
            ] {
                let mut body = declared;
                body["model"] = json!(model);
                body[field] = choice.clone();
                let req = request(body.clone());
                assert_eq!(error_codes(&req), Vec::<String>::new(), "{body}");
                assert_eq!(
                    &serde_json::to_value(&req.tool_choice).unwrap(),
                    kept,
                    "{body} keeps its choice"
                );
            }
        }
        for choice in ["none", "auto"] {
            let req = request(json!({"model": model, "tool_choice": choice}));
            assert_eq!(error_codes(&req), Vec::<String>::new(), "{model} {choice}");
            assert_eq!(
                serde_json::to_value(&req.tool_choice).unwrap(),
                json!(choice),
                "{model} keeps {choice}"
            );
        }
        for choice in [
            json!({"type": "allowed_tools", "allowed_tools": allowed("required")}),
            json!({"type": "allowed_tools", "allowed_tools": allowed("auto")}),
            json!({"type": "allowed_tools", "function": {"name": "get_time"},
                "allowed_tools": {"mode": "required", "tools": []}}),
        ] {
            let req = request(json!({"model": model, "tool_choice": choice}));
            assert_eq!(
                error_codes(&req),
                ["tool_choice_requires_tools"],
                "{model} {choice}"
            );
        }
    }
}

#[test]
fn deepseek_rejects_ambiguous_template_thinking_overrides() {
    for kwargs in [
        json!({"thinking":"bad","enable_thinking":false}),
        json!({"enable_thinking":0}),
        json!({"thinking":true,"enable_thinking":false}),
    ] {
        let req = request(
            json!({"model":"deepseek-v4-pro","reasoning_effort":"high","chat_template_kwargs":kwargs}),
        );
        assert!(req.validate().is_err());
    }
    let req = request(
        json!({"thinking":{"type":"disabled"},"chat_template_kwargs":{"thinking":null,"enable_thinking":null,"reasoning_effort":42}}),
    );
    assert!(req.validate().is_ok());
    assert_eq!(
        req.chat_template_kwargs.as_ref().unwrap()["thinking"],
        false
    );
}

#[test]
fn deepseek_v41_reads_medium_and_xhigh_as_high_in_both_effort_fields() {
    // The vendor's API reads `medium` and `xhigh` as `high` and `minimal` as
    // `low` for both versions; before, V4.1 kept `medium` and `xhigh` for the
    // checkpoint's own chat template
    // (https://api-docs.deepseek.com/api/create-chat-completion/).
    for model in [
        "deepseek-v4.1-flash",
        "deepseek-ai/DeepSeek-V4.1-Flash",
        "/models/DEEPSEEK-V4.1-FLASH",
        "deepseek-ai/DeepSeek-V4.1-Flash-1017",
        "deepseek-ai/DeepSeek-V4.1-Flash-1214",
    ] {
        for (effort, level) in [("medium", "high"), ("xhigh", "high"), ("minimal", "low")] {
            for extra in [
                json!({"reasoning_effort": effort}),
                json!({"thinking": {"effort": effort}}),
            ] {
                let mut extra = extra;
                extra["model"] = json!(model);
                let req = request(extra);
                assert!(req.validate().is_ok(), "{model} {effort}");
                assert_eq!(req.effective_reasoning_effort(), Some(level), "{model}");
            }
        }
    }
}

#[test]
fn a_template_kwarg_level_thinks_under_both_versions() {
    // A template kwarg effort reads as the API reads the public field: every
    // level, `minimal` and `medium` included, thinks ahead of the typed
    // toggle, and `none` does not. Before, a kwarg `minimal` switched
    // thinking off and a V4 kwarg `medium` left the mode to the toggle.
    for model in ["deepseek-ai/DeepSeek-V4.1-Flash", "deepseek-v4-pro"] {
        for (effort, typed, enabled) in [
            ("medium", "disabled", true),
            ("minimal", "disabled", true),
            ("xhigh", "disabled", true),
            ("none", "enabled", false),
        ] {
            let req = request(json!({
                "model": model,
                "thinking": {"type": typed},
                "chat_template_kwargs": {"reasoning_effort": effort},
            }));
            assert!(req.validate().is_ok(), "{model} {effort}");
            assert_eq!(
                req.chat_template_kwargs
                    .as_ref()
                    .and_then(|kwargs| kwargs.get("thinking")),
                Some(&json!(enabled)),
                "{model} {effort}"
            );
        }
    }
}

#[test]
fn a_kwarg_level_does_not_outrank_the_requests_own_effort() {
    // The request's own effort is what the gateway renders in the
    // `reasoning_effort` kwarg's place, so a kwarg level beside it has no say
    // on the mode: a top-level `none` stays non-thinking mode. Before, the
    // kwarg's level wrote `thinking: true` and the prompt thought at `high`.
    for model in ["deepseek-v4.1-flash", "deepseek-v4-pro"] {
        for kwarg in ["minimal", "low", "high"] {
            for effort in [
                json!({"reasoning_effort": "none"}),
                json!({"thinking": {"effort": "none"}}),
            ] {
                let mut body = effort.clone();
                body["model"] = json!(model);
                body["chat_template_kwargs"] = json!({"reasoning_effort": kwarg});
                let req = request(body);
                assert!(req.validate().is_ok());
                assert_eq!(
                    req.chat_template_kwargs
                        .as_ref()
                        .and_then(|kwargs| kwargs.get("thinking")),
                    Some(&json!(false)),
                    "{model} {kwarg} {effort}"
                );
            }
        }
    }
}

#[test]
fn deepseek_forwards_the_vendors_levels_to_an_upstream_renderer() {
    // An upstream that renders the prompt itself gets the vendor's levels,
    // which every upstream knows, in both top-level spellings; a template
    // kwarg goes out as sent.
    let mut req = request(json!({
        "model": "deepseek-v4.1-flash",
        "reasoning_effort": "medium",
        "thinking": {"effort": "xhigh"},
        "chat_template_kwargs": {"reasoning_effort": "medium"},
    }));
    ProviderProfile::DeepSeek.normalize_chat_for_upstream(&mut req);
    assert_eq!(req.reasoning_effort.as_deref(), Some("high"));
    assert_eq!(
        req.thinking
            .as_ref()
            .and_then(|thinking| thinking.effort.as_deref()),
        Some("high")
    );
    assert_eq!(
        req.chat_template_kwargs
            .as_ref()
            .and_then(|kwargs| kwargs.get("reasoning_effort")),
        Some(&json!("medium"))
    );

    // A body that skipped normalization is held to the same reading.
    let mut req: ChatCompletionRequest = serde_json::from_value(json!({
        "model": "deepseek-v4-pro",
        "messages": [{"role": "user", "content": "hi"}],
        "reasoning_effort": "minimal",
    }))
    .unwrap();
    ProviderProfile::DeepSeek.normalize_chat_for_upstream(&mut req);
    assert_eq!(req.reasoning_effort.as_deref(), Some("low"));

    // Another vendor's profile forwards the field as sent.
    let mut req = request(json!({"model": "gpt-4o", "reasoning_effort": "medium"}));
    ProviderProfile::for_model(&req.model).normalize_chat_for_upstream(&mut req);
    assert_eq!(req.reasoning_effort.as_deref(), Some("medium"));
}

#[test]
fn deepseek_refuses_an_integer_effort_as_its_api_does() {
    // DeepSeek's API takes the effort names alone: it refuses a JSON number
    // (400) and a digit string (422) on deepseek-flash (V4.1) and
    // deepseek-v4-pro alike (measured 2026-12-15). Before, a V4.1 name took
    // an integer from 1 to 100 as the checkpoint encoder's budget.
    for model in [
        "deepseek-ai/DeepSeek-V4.1-Flash",
        "deepseek-v4.1-flash",
        "deepseek-flash",
        "deepseek-v4-pro",
    ] {
        for budget in [
            "1",
            "42",
            "100",
            "0",
            "101",
            "-1",
            "+42",
            " 42 ",
            "42.0",
            "٤٢",
            "999999999999999999999999999",
        ] {
            for extra in [
                json!({"reasoning_effort": budget}),
                json!({"reasoning_effort": "high", "thinking": {"effort": budget}}),
            ] {
                let mut extra = extra;
                extra["model"] = json!(model);
                assert!(request(extra.clone()).validate().is_err(), "{extra}");
            }
        }
        for budget in [1, 42, 100] {
            let body = json!({"model": model, "reasoning_effort": budget});
            assert!(request(body.clone()).validate().is_err(), "{body}");
        }
    }
}

#[test]
fn deepseek_keeps_its_reading_under_a_registered_alias() {
    // An opaque alias of a DeepSeek served model is judged as that model, so
    // a request normalizes and validates the same way under either name.
    // Names unique to this test: the alias table is process-wide.
    const ALIAS: &str = "chat-large-under-an-opaque-alias";
    ProviderProfile::register_model_aliases([(ALIAS, "deepseek-ai/DeepSeek-V4.1-Flash")]);
    assert_eq!(ProviderProfile::for_model(ALIAS), ProviderProfile::DeepSeek);

    // The vendor's aliases resolve under the alias as under the name it
    // serves, in both spellings.
    for (effort, level) in [("medium", "high"), ("xhigh", "high"), ("minimal", "low")] {
        for extra in [
            json!({"model": ALIAS, "reasoning_effort": effort}),
            json!({"model": ALIAS, "thinking": {"effort": effort}}),
        ] {
            let req = request(extra);
            assert!(req.validate().is_ok(), "{effort}");
            assert_eq!(req.effective_reasoning_effort(), Some(level));
        }
    }

    // A template kwarg level thinks, ahead of the typed toggle.
    let req = request(json!({
        "model": ALIAS,
        "thinking": {"type": "disabled"},
        "chat_template_kwargs": {"reasoning_effort": "medium"},
    }));
    assert!(req.validate().is_ok());
    assert_eq!(
        req.chat_template_kwargs
            .as_ref()
            .and_then(|kwargs| kwargs.get("thinking")),
        Some(&json!(true))
    );

    // An integer is refused under the alias as under the name.
    assert!(request(json!({"model": ALIAS, "reasoning_effort": 62}))
        .validate()
        .is_err());

    // An upstream that renders the prompt itself gets the vendor's level.
    let mut req = request(json!({"model": ALIAS, "reasoning_effort": "medium"}));
    ProviderProfile::for_model(&req.model).normalize_chat_for_upstream(&mut req);
    assert_eq!(req.reasoning_effort.as_deref(), Some("high"));
}

#[test]
fn deepseek_is_read_from_the_names_that_carry_the_contract() {
    // A served model with an opaque name takes the contract from the
    // DeepSeek-named alias it is served under, whichever name the request
    // carries; so does one served under the names of both versions, and one
    // vendor's name for a DeepSeek model.
    const SERVED: &str = "served-model-under-a-v41-name";
    const V41_NAME: &str = "alias-test/deepseek-v4.1-flash";
    const SERVED_UNDER_TWO: &str = "served-model-under-two-versions";
    const V4_NAME: &str = "two-versions/deepseek-v4-flash";
    const V41_NAME_TOO: &str = "two-versions/deepseek-v4.1-flash";
    const KIMI_NAME_OF_A_V41_MODEL: &str = "cross-vendor/kimi-k2";
    ProviderProfile::register_model_aliases([
        (V41_NAME, SERVED),
        (V4_NAME, SERVED_UNDER_TWO),
        (V41_NAME_TOO, SERVED_UNDER_TWO),
        (KIMI_NAME_OF_A_V41_MODEL, "deepseek-v4.1-flash"),
    ]);
    for model in [
        SERVED,
        V41_NAME,
        SERVED_UNDER_TWO,
        V4_NAME,
        V41_NAME_TOO,
        KIMI_NAME_OF_A_V41_MODEL,
    ] {
        assert_eq!(
            ProviderProfile::for_model(model),
            ProviderProfile::DeepSeek,
            "{model}"
        );
        let req = request(json!({"model": model, "reasoning_effort": "medium"}));
        assert!(req.validate().is_ok(), "{model}");
        assert_eq!(req.effective_reasoning_effort(), Some("high"), "{model}");
        assert!(
            request(json!({"model": model, "reasoning_effort": 62}))
                .validate()
                .is_err(),
            "{model}"
        );
    }
}

/// The sampling and length fields leave this profile as the client wrote
/// them. The family's reference library resolves them for the vendor's own
/// serving instead: `temperature` 1.0 in thinking mode; `top_p` at least
/// 0.95 under V4.1 thinking, 0.95 under V4 thinking with tools, 1.0 under V4
/// thinking without them and under V4.1 outside thinking; an absent
/// `max_tokens` 8192 outside thinking, 65536 in it and 131072 at `max`
/// effort, within the context left after the prompt; a `max_tokens` above
/// 393216 and an `n` other than 1 refused. A self-hosted engine fills an
/// absent value with its own default, bounds the budget by its own window,
/// serves `n` choices and honours a value the client wrote, so the request
/// keeps its fields and the profile adds none.
#[test]
fn deepseek_sampling_and_length_fields_leave_the_profile_as_the_client_wrote_them() {
    let tools = json!([{"type": "function", "function": {"name": "weather",
        "parameters": {"type": "object", "properties": {}}}}]);
    for model in ["deepseek-v4-pro", "deepseek-ai/DeepSeek-V4.1-Flash"] {
        // A value the client wrote stays: in either thinking mode, with or
        // without tools, below and above the vendor's thinking floor.
        for (extra, thinking, temperature, top_p, max_tokens) in [
            (
                json!({"temperature": 0.2, "top_p": 0.5}),
                true,
                Some(0.2),
                Some(0.5),
                None,
            ),
            (
                json!({"temperature": 0.2, "top_p": 0.5, "reasoning_effort": "none"}),
                false,
                Some(0.2),
                Some(0.5),
                None,
            ),
            (
                json!({"temperature": 0.2, "top_p": 0.5, "tools": tools}),
                true,
                Some(0.2),
                Some(0.5),
                None,
            ),
            (json!({"top_p": 0.99}), true, None, Some(0.99), None),
            (
                json!({"max_tokens": 4096, "reasoning_effort": "max"}),
                true,
                None,
                None,
                Some(4096),
            ),
            // An absent value stays absent in every mode and effort.
            (json!({}), true, None, None, None),
            (json!({"reasoning_effort": "none"}), false, None, None, None),
            (json!({"reasoning_effort": "max"}), true, None, None, None),
            (json!({"tools": tools}), true, None, None, None),
        ] {
            let mut extra = extra;
            extra["model"] = json!(model);
            let req = request(extra.clone());
            assert!(req.validate().is_ok(), "{extra}");
            assert_eq!(
                req.chat_template_kwargs
                    .as_ref()
                    .and_then(|kwargs| kwargs.get("thinking")),
                Some(&json!(thinking)),
                "{extra}"
            );
            assert_eq!(
                (req.temperature, req.top_p, req.output_token_cap()),
                (temperature, top_p, max_tokens),
                "{extra}"
            );
        }
        // The vendor's bound on the budget and its one choice per request
        // are its own serving limits: the window check and `n` stay the
        // engine's.
        for extra in [json!({"max_tokens": 393_217}), json!({"n": 2})] {
            let mut extra = extra;
            extra["model"] = json!(model);
            assert!(request(extra.clone()).validate().is_ok(), "{extra}");
        }
        // The ranges both refuse.
        for extra in [
            json!({"temperature": 2.5}),
            json!({"top_p": 1.5}),
            json!({"top_p": 0.0}),
            json!({"max_tokens": 0}),
        ] {
            let mut extra = extra;
            extra["model"] = json!(model);
            assert!(request(extra.clone()).validate().is_err(), "{extra}");
        }
    }
}

/// DeepSeek's prompt lists only the tools a `tool_choice` lets the model
/// call: none under `none`, the named tool alone, an `allowed_tools` subset;
/// every declared tool under `auto`, `required` and no choice. Other
/// profiles leave the list to the gateway, and a request without tools has
/// nothing to narrow.
#[test]
fn deepseek_prompt_lists_only_the_tools_the_choice_lets_the_model_call() {
    let tools = request(json!({"tools": [
        {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {}}}},
        {"type": "function", "function": {"name": "get_time", "parameters": {"type": "object", "properties": {}}}}
    ]}))
    .tools
    .expect("tools")
    .to_vec();
    let choice = |value: Value| {
        request(json!({"tools": [
            {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {}}}},
            {"type": "function", "function": {"name": "get_time", "parameters": {"type": "object", "properties": {}}}}
        ], "tool_choice": value}))
        .tool_choice
        .expect("tool_choice")
    };
    let names = |listed: Option<Vec<openai_protocol::common::Tool>>| {
        listed.map(|tools| {
            tools
                .into_iter()
                .map(|tool| tool.function.name)
                .collect::<Vec<_>>()
        })
    };
    let deepseek = ProviderProfile::DeepSeek;

    assert_eq!(
        names(deepseek.prompt_tools(&tools, Some(&choice(json!("none"))))),
        Some(vec![])
    );
    assert_eq!(
        names(deepseek.prompt_tools(
            &tools,
            Some(&choice(
                json!({"type": "function", "function": {"name": "get_time"}})
            ))
        )),
        Some(vec!["get_time".to_string()])
    );
    assert_eq!(
        names(deepseek.prompt_tools(
            &tools,
            Some(&choice(json!({
                "type": "allowed_tools", "mode": "auto",
                "tools": [{"type": "function", "name": "get_weather"}]
            })))
        )),
        Some(vec!["get_weather".to_string()])
    );
    for every in [json!("auto"), json!("required")] {
        assert_eq!(
            names(deepseek.prompt_tools(&tools, Some(&choice(every.clone())))),
            None,
            "{every}"
        );
    }
    assert_eq!(names(deepseek.prompt_tools(&tools, None)), None);
    assert_eq!(
        names(deepseek.prompt_tools(&[], Some(&choice(json!("none"))))),
        None
    );
    for other in [
        ProviderProfile::Generic,
        ProviderProfile::Kimi,
        ProviderProfile::Minimax,
    ] {
        assert_eq!(
            names(other.prompt_tools(&tools, Some(&choice(json!("none"))))),
            None,
            "{other:?}"
        );
    }
}

#[test]
fn deepseek_chat_accepts_up_to_sixteen_stop_sequences_and_rejects_seventeen() {
    for model in [
        "deepseek-flash",
        "deepseek-v4-pro",
        "deepseek-v4-flash",
        "deepseek-v4.1-flash-1214",
    ] {
        for count in [4, 5, 16] {
            assert!(
                request(json!({"model": model, "stop": vec!["end"; count]}))
                    .validate()
                    .is_ok(),
                "{model} ({count})"
            );
        }
        let errs = request(json!({"model": model, "stop": vec!["end"; 17]}))
            .validate()
            .expect_err("17 stops");
        let err = &errs.field_errors()["stop"][0];
        assert_eq!(err.code, "array_above_max_length");
        assert!(err
            .message
            .as_deref()
            .is_some_and(|m| m.contains("maximum length 16") && m.contains("length 17")));
        assert!(
            request(json!({"model": model, "stop": ["a", "b", "c", "d", ""]}))
                .validate()
                .is_err()
        );
        let long = request(json!({"model": model, "stop": ["a", "b", "c", "d", "x".repeat(1025)]}))
            .validate()
            .expect_err("1025-byte stop");
        assert_eq!(
            long.field_errors()["stop"][0].code,
            "stop_sequence_too_long"
        );
    }
    for model in ["gpt-4o", "glm-5.2", "deepseek-chat", "test-model"] {
        assert!(request(json!({"model": model, "stop": vec!["end"; 4]}))
            .validate()
            .is_ok());
        let bad = request(json!({"model": model, "stop": vec!["end"; 5]}))
            .validate()
            .expect_err("5 stops");
        assert_eq!(bad.field_errors()["stop"][0].code, "array_above_max_length");
    }
}

#[test]
fn deepseek_chat_stop_limit_rechecks_when_resolved_to_another_provider() {
    const ALIAS: &str = "relay/deepseek-v4-pro";
    let mut five = request(json!({"model": ALIAS, "stop": vec!["end"; 5]}));
    assert!(five.validate().is_ok());
    for canonical in ["glm-5.2", "kimi-k3", "minimax-m2.5"] {
        let err = ProviderProfile::for_resolved_model(ALIAS, Some(canonical))
            .prepare_resolved_chat(&mut five, ALIAS, Some(canonical))
            .expect_err("cross-provider alias enforces 4-stop cap");
        assert_eq!(err.code, "array_above_max_length");
        assert_eq!(
            err.params.get("field").and_then(Value::as_str),
            Some("stop")
        );
    }
    let mut four = request(json!({"model": ALIAS, "stop": vec!["end"; 4]}));
    assert!(ProviderProfile::for_resolved_model(ALIAS, Some("glm-5.2"))
        .prepare_resolved_chat(&mut four, ALIAS, Some("glm-5.2"))
        .is_ok());
    let mut sixteen = request(json!({"model": ALIAS, "stop": vec!["end"; 16]}));
    for canonical in ["deepseek-v4.1-flash-1214", "opaque-card"] {
        assert!(ProviderProfile::for_resolved_model(ALIAS, Some(canonical))
            .prepare_resolved_chat(&mut sixteen, ALIAS, Some(canonical))
            .is_ok());
    }

    const STARTUP_ALIAS: &str = "stop-limit-startup/deepseek-v4-pro";
    const SHADOWED_GLM: &str = "stop-limit-shadow/glm-5.2";
    const BOUND_ALIAS: &str = "stop-ds-contract/deepseek-v4-pro";
    const BOUND_SERVED: &str = "stop-ds-contract/gpt-4o";
    ProviderProfile::register_model_aliases([
        (STARTUP_ALIAS, "stop-limit-startup/glm-5.2"),
        (SHADOWED_GLM, "stop-limit-shadow/deepseek-v4-pro"),
        (BOUND_ALIAS, BOUND_SERVED),
    ]);
    assert_eq!(
        request(json!({"model": STARTUP_ALIAS, "stop": vec!["end"; 5]}))
            .validate()
            .expect_err("startup non-DeepSeek alias rejects 5 stops")
            .field_errors()["stop"][0]
            .code,
        "array_above_max_length"
    );
    let mut shadowed_five = request(json!({"model": SHADOWED_GLM, "stop": vec!["end"; 5]}));
    assert!(shadowed_five.validate().is_ok());
    let err = ProviderProfile::for_resolved_model(SHADOWED_GLM, None)
        .prepare_resolved_chat(&mut shadowed_five, SHADOWED_GLM, None)
        .expect_err("directly served GLM shadowing a DeepSeek alias enforces 4-stop cap");
    assert_eq!(err.code, "array_above_max_length");
    assert_eq!(
        err.params.get("field").and_then(Value::as_str),
        Some("stop")
    );
    let mut shadowed_four = request(json!({"model": SHADOWED_GLM, "stop": vec!["end"; 4]}));
    assert!(ProviderProfile::for_resolved_model(SHADOWED_GLM, None)
        .prepare_resolved_chat(&mut shadowed_four, SHADOWED_GLM, None)
        .is_ok());
    for (requested, canonical) in [(BOUND_SERVED, None), (BOUND_ALIAS, Some(BOUND_SERVED))] {
        for count in [5, 16] {
            let mut req = request(json!({"model": requested, "stop": vec!["end"; count]}));
            assert!(req.validate().is_ok());
            assert!(ProviderProfile::for_resolved_model(requested, canonical)
                .prepare_resolved_chat(&mut req, requested, canonical)
                .is_ok());
        }
    }

    // SGLang LoRA `base:adapter` ingress relaxes only unregistered selectors whose base is
    // DeepSeek; unstripped exact names still trigger unaliased rechecks to enforce 4 stops.
    const LORA_FAST: &str = "stop-lora/fast";
    const LORA_OPENAI: &str = "stop-lora/gpt-4o";
    const EXACT_COLON: &str = "stop-lora/deepseek-v4-pro:v1";
    const EXACT_OPENAI_COLON: &str = "stop-lora/gpt-4o:v1";
    ProviderProfile::register_model_aliases([
        (LORA_FAST, "stop-lora/deepseek-v4-pro"),
        (LORA_OPENAI, "stop-lora/deepseek-v4-pro"),
        (EXACT_COLON, "stop-lora/opaque"),
        (EXACT_OPENAI_COLON, "stop-lora/opaque"),
    ]);
    for model in [
        "deepseek-v4-pro:adapter",
        "stop-lora/fast:adapter",
        "stop-lora/gpt-4o:adapter",
    ] {
        for count in [5, 16] {
            assert!(
                request(json!({"model": model, "stop": vec!["end"; count]}))
                    .validate()
                    .is_ok(),
                "{model} ({count})"
            );
        }
        let errs = request(json!({"model": model, "stop": vec!["end"; 17]}))
            .validate()
            .expect_err("17 stops");
        assert_eq!(
            errs.field_errors()["stop"][0].code,
            "array_above_max_length"
        );
        assert!(
            request(json!({"model": model, "stop": ["a", "b", "c", "d", ""]}))
                .validate()
                .is_err()
        );
        assert!(
            request(json!({"model": model, "stop": ["a", "b", "c", "d", "x".repeat(1025)]}))
                .validate()
                .is_err()
        );
        let mut unstripped = request(json!({"model": model, "stop": vec!["end"; 5]}));
        let profile = ProviderProfile::for_model(model);
        assert!(profile.needs_unaliased_chat_check(&unstripped));
        let err = profile
            .prepare_resolved_chat(&mut unstripped, model, None)
            .expect_err("unstripped colon selector enforces 4-stop cap");
        assert_eq!(err.code, "array_above_max_length");
        assert_eq!(
            err.params.get("field").and_then(Value::as_str),
            Some("stop")
        );
    }
    for base in [LORA_FAST, LORA_OPENAI] {
        for count in [5, 16] {
            assert!(request(
                json!({"model": base, "lora_path": "adapter", "stop": vec!["end"; count]})
            )
            .validate()
            .is_ok());
        }
        assert_eq!(
            request(json!({"model": base, "lora_path": "adapter", "stop": vec!["end"; 17]}))
                .validate()
                .expect_err("17 stops")
                .field_errors()["stop"][0]
                .code,
            "array_above_max_length"
        );
    }
    for model in [
        "deepseek-v4-pro: ",
        "stop-lora/gpt-4o: ",
        "glm-5.2:adapter",
        EXACT_COLON,
        EXACT_OPENAI_COLON,
    ] {
        let errs = request(json!({"model": model, "stop": vec!["end"; 5]}))
            .validate()
            .expect_err("non-DeepSeek/blank/registered colon model rejects 5 stops");
        assert_eq!(
            errs.field_errors()["stop"][0].code,
            "array_above_max_length",
            "{model}"
        );
    }
    for canonical in [None, Some(LORA_FAST)] {
        let profile = ProviderProfile::for_resolved_model(LORA_FAST, canonical);
        assert_eq!(
            profile.effective_dispatch_profile(LORA_FAST, canonical),
            ProviderProfile::DeepSeek
        );
        for count in [5, 16] {
            let mut req = request(json!({"model": LORA_FAST, "stop": vec!["end"; count]}));
            assert!(profile
                .prepare_resolved_chat(&mut req, LORA_FAST, canonical)
                .is_ok());
        }
    }
    let mut fast_to_glm = request(json!({"model": LORA_FAST, "stop": vec!["end"; 5]}));
    assert_eq!(
        ProviderProfile::for_resolved_model(LORA_FAST, Some("stop-lora/glm-5.2"))
            .prepare_resolved_chat(&mut fast_to_glm, LORA_FAST, Some("stop-lora/glm-5.2"))
            .expect_err("opaque alias to GLM enforces 4 stops")
            .code,
        "array_above_max_length"
    );
    for canonical in [None, Some(LORA_OPENAI)] {
        let profile = ProviderProfile::for_resolved_model(LORA_OPENAI, canonical);
        assert_eq!(
            profile.effective_dispatch_profile(LORA_OPENAI, canonical),
            ProviderProfile::OpenAi
        );
        let mut req = request(json!({"model": LORA_OPENAI, "stop": vec!["end"; 5]}));
        assert_eq!(
            profile
                .prepare_resolved_chat(&mut req, LORA_OPENAI, canonical)
                .expect_err("directly served gpt-4o shadows DeepSeek alias")
                .code,
            "array_above_max_length"
        );
    }
    let mut openai_to_ds = request(json!({"model": LORA_OPENAI, "stop": vec!["end"; 16]}));
    assert!(
        ProviderProfile::for_resolved_model(LORA_OPENAI, Some("stop-lora/deepseek-v4-pro"))
            .prepare_resolved_chat(
                &mut openai_to_ds,
                LORA_OPENAI,
                Some("stop-lora/deepseek-v4-pro"),
            )
            .is_ok()
    );
    assert_eq!(
        ProviderProfile::for_resolved_model(SHADOWED_GLM, None)
            .effective_dispatch_profile(SHADOWED_GLM, None),
        ProviderProfile::Zai
    );
}

#[test]
fn deepseek_responses_ingress_gates_ultra_fast_and_zero_max_tool_calls_without_mutating() {
    use openai_protocol::responses::{ReasoningEffort, ResponsesRequest, ServiceTier};

    let parse = |body: Value| -> ResponsesRequest {
        let mut req: ResponsesRequest = serde_json::from_value(body).expect("responses request");
        req.normalize();
        req
    };
    for model in [
        "deepseek-flash",
        "deepseek-v4-pro",
        "deepseek-v4-flash",
        "deepseek-v4.1-flash-1214",
    ] {
        let req = parse(json!({
            "model": model, "input": "hello", "service_tier": "fast", "max_tool_calls": 0,
            "reasoning": {"effort": "ultra"}, "top_logprobs": 5,
        }));
        assert!(req.validate().is_ok(), "{model}");
        assert!(matches!(req.service_tier, Some(ServiceTier::Fast)));
        assert_eq!(req.max_tool_calls, Some(0));
        assert_eq!(
            req.reasoning.as_ref().and_then(|r| r.effort),
            Some(ReasoningEffort::Ultra)
        );
        assert!(req.include.is_none());
    }
    for (extra, param, code) in [
        (
            json!({"service_tier": "fast"}),
            "service_tier",
            "invalid_value",
        ),
        (
            json!({"max_tool_calls": 0}),
            "max_tool_calls",
            "integer_below_min_value",
        ),
        (
            json!({"reasoning": {"effort": "ultra"}}),
            "reasoning.effort",
            "invalid_value",
        ),
    ] {
        for model in ["gpt-4o", "glm-5.4", "deepseek-chat", "local-model"] {
            let mut body = json!({"model": model, "input": "hello"});
            body.as_object_mut()
                .expect("object")
                .extend(extra.as_object().expect("object").clone());
            let errs = parse(body)
                .validate()
                .expect_err("non-DeepSeek must reject");
            let err = &errs.field_errors()["__all__"][0];
            assert_eq!(err.code, code, "{model} {extra}");
            assert_eq!(err.params.get("field").and_then(Value::as_str), Some(param));
        }
    }
}

#[test]
fn deepseek_responses_resolved_profile_normalizes_or_rejects_and_preserves_stateful_fields() {
    use openai_protocol::responses::{IncludeField, ReasoningEffort, ResponsesRequest};

    let ds_only = [
        (
            json!({"service_tier": "fast"}),
            "service_tier",
            "invalid_value",
        ),
        (
            json!({"max_tool_calls": 0}),
            "max_tool_calls",
            "integer_below_min_value",
        ),
        (
            json!({"reasoning": {"effort": "ultra"}}),
            "reasoning.effort",
            "invalid_value",
        ),
    ];
    for (requested, canonical) in [
        ("deepseek-v4-pro", None),
        ("deepseek-flash", None),
        ("deepseek-v4.1-flash-1214", None),
        ("prod/fast", Some("deepseek-v4-pro")),
        ("relay/deepseek-v4-pro", Some("opaque-card")),
    ] {
        let mut req: ResponsesRequest = serde_json::from_value(json!({
            "model": requested, "input": "hello", "service_tier": "fast", "max_tool_calls": 0,
            "reasoning": {"effort": "ultra"}, "top_logprobs": 5, "store": true,
            "previous_response_id": "resp_prev",
            "tools": [
                {"type": "mcp", "server_label": "srv", "server_url": "https://example.com/mcp"},
                {"type": "web_search"},
                {"type": "function", "name": "lookup", "parameters": {"type": "object"}}
            ],
        }))
        .expect("responses request");
        let profile = ProviderProfile::for_resolved_model(requested, canonical);
        assert_eq!(
            profile,
            ProviderProfile::DeepSeek,
            "{requested} -> {canonical:?}"
        );
        assert_eq!(
            profile
                .prepare_resolved_responses(&mut req, requested, canonical)
                .expect("ok"),
            Some("max")
        );
        assert!(req.service_tier.is_none() && req.max_tool_calls.is_none());
        assert_eq!(
            req.reasoning.as_ref().and_then(|r| r.effort),
            Some(ReasoningEffort::Max)
        );
        assert_eq!(
            req.include,
            Some(vec![IncludeField::MessageOutputTextLogprobs])
        );
        assert_eq!(
            (req.store, req.previous_response_id.as_deref()),
            (Some(true), Some("resp_prev"))
        );
        assert_eq!(req.tools.as_deref().map(<[_]>::len), Some(3));
    }

    let mut zero_lp: ResponsesRequest = serde_json::from_value(
        json!({"model": "deepseek-v4-pro", "input": "hi", "top_logprobs": 0}),
    )
    .expect("req");
    ProviderProfile::DeepSeek
        .prepare_resolved_responses(&mut zero_lp, "deepseek-v4-pro", None)
        .expect("ok");
    assert!(zero_lp.include.is_none());

    for (extra, param, code) in &ds_only {
        for canonical in ["glm-5.2", "kimi-k3", "minimax-m2.5"] {
            let mut body = json!({"model": "relay/deepseek-v4-pro", "input": "hi"});
            body.as_object_mut()
                .expect("obj")
                .extend(extra.as_object().expect("obj").clone());
            let mut req: ResponsesRequest = serde_json::from_value(body).expect("req");
            let err = ProviderProfile::for_resolved_model("relay/deepseek-v4-pro", Some(canonical))
                .prepare_resolved_responses(&mut req, "relay/deepseek-v4-pro", Some(canonical))
                .expect_err("cross-provider alias rejects DeepSeek-only params");
            assert_eq!(
                (
                    err.code.as_ref(),
                    err.params.get("field").and_then(Value::as_str)
                ),
                (*code, Some(*param))
            );
        }
    }

    let mut non_ds_lp: ResponsesRequest = serde_json::from_value(
        json!({"model": "relay/deepseek-v4-pro", "input": "hi", "top_logprobs": 5}),
    )
    .expect("req");
    ProviderProfile::for_resolved_model("relay/deepseek-v4-pro", Some("glm-5.2"))
        .prepare_resolved_responses(&mut non_ds_lp, "relay/deepseek-v4-pro", Some("glm-5.2"))
        .expect("ok");
    assert!(non_ds_lp.include.is_none());

    const SHADOWED_GLM: &str = "resp-shadow/glm-5.2";
    ProviderProfile::register_model_aliases([(SHADOWED_GLM, "resp-shadow/deepseek-v4-pro")]);
    let shadowed_profile = ProviderProfile::for_resolved_model(SHADOWED_GLM, None);
    assert_eq!(
        shadowed_profile.effective_dispatch_profile(SHADOWED_GLM, None),
        ProviderProfile::Zai
    );
    assert!(!shadowed_profile.uses_user_role_for_responses_developer(SHADOWED_GLM, None));
    for (extra, param, code) in &ds_only {
        let mut body = json!({"model": SHADOWED_GLM, "input": "hi"});
        body.as_object_mut()
            .expect("obj")
            .extend(extra.as_object().expect("obj").clone());
        let mut req: ResponsesRequest = serde_json::from_value(body).expect("req");
        assert!(req.validate().is_ok());
        let err = shadowed_profile
            .prepare_resolved_responses(&mut req, SHADOWED_GLM, None)
            .expect_err("directly served GLM shadowing DeepSeek alias rejects");
        assert_eq!(
            (
                err.code.as_ref(),
                err.params.get("field").and_then(Value::as_str)
            ),
            (*code, Some(*param))
        );
    }

    const BOUND_ALIAS: &str = "resp-ds-contract/deepseek-v4-pro";
    const BOUND_SERVED: &str = "resp-ds-contract/gpt-4o";
    ProviderProfile::register_model_aliases([(BOUND_ALIAS, BOUND_SERVED)]);
    for (requested, canonical) in [(BOUND_SERVED, None), (BOUND_ALIAS, Some(BOUND_SERVED))] {
        let mut req: ResponsesRequest = serde_json::from_value(json!({
            "model": requested, "input": "hi", "service_tier": "fast", "max_tool_calls": 0,
            "reasoning": {"effort": "ultra"}, "top_logprobs": 2,
        }))
        .expect("bound req");
        assert!(req.validate().is_ok(), "{requested}");
        assert_eq!(
            ProviderProfile::for_resolved_model(requested, canonical)
                .prepare_resolved_responses(&mut req, requested, canonical)
                .expect("bound contract"),
            Some("max")
        );
        assert!(req.service_tier.is_none() && req.max_tool_calls.is_none());
        assert_eq!(
            req.include,
            Some(vec![IncludeField::MessageOutputTextLogprobs])
        );
    }

    for (requested, canonical, expected) in [
        ("deepseek-v4-pro", None, true),
        ("deepseek-ai/DeepSeek-V4-Pro", None, true),
        ("prod/fast", Some("deepseek-v4-pro"), true),
        ("relay/deepseek-v4-pro", Some("opaque-card"), true),
        ("deepseek-flash", None, false),
        ("deepseek-v4.1-flash-1214", None, false),
        ("deepseek-v4-pro", Some("deepseek-v4.1-flash-1214"), false),
        ("deepseek-v4-pro", Some("glm-5.2"), false),
        ("gpt-4o", None, false),
    ] {
        assert_eq!(
            ProviderProfile::for_resolved_model(requested, canonical)
                .uses_user_role_for_responses_developer(requested, canonical),
            expected,
            "{requested} -> {canonical:?}"
        );
    }

    const CHAIN_ALIAS: &str = "resp-chain/deepseek-v4-pro";
    const CHAIN_PROD: &str = "resp-chain/prod";
    const CHAIN_BACKUP: &str = "resp-chain/backup";
    const KIMI_CHAIN_ALIAS: &str = "resp-chain/kimi-k3";
    const KIMI_CHAIN_PROD: &str = "resp-chain/prod-chat";
    const KIMI_CHAIN_K2: &str = "resp-chain/kimi-k2";
    const GLM52_CHAIN_ALIAS: &str = "resp-chain/glm-5.2";
    const GLM52_CHAIN_PROD: &str = "resp-chain/stage-a";
    const GLM52_CHAIN_OUT: &str = "resp-chain/glm-5.3";
    const GLM53_CHAIN_ALIAS: &str = "resp-chain-b/glm-5.3";
    const GLM53_CHAIN_PROD: &str = "resp-chain-b/stage-b";
    const GLM53_CHAIN_OUT: &str = "resp-chain-b/glm-5.2";
    const FLASH_SHADOW: &str = "resp-chain/deepseek-flash";
    ProviderProfile::register_model_aliases([
        (CHAIN_ALIAS, CHAIN_PROD),
        (CHAIN_PROD, CHAIN_BACKUP),
        (KIMI_CHAIN_ALIAS, KIMI_CHAIN_PROD),
        (KIMI_CHAIN_PROD, KIMI_CHAIN_K2),
        (GLM52_CHAIN_ALIAS, GLM52_CHAIN_PROD),
        (GLM52_CHAIN_PROD, GLM52_CHAIN_OUT),
        (GLM53_CHAIN_ALIAS, GLM53_CHAIN_PROD),
        (GLM53_CHAIN_PROD, GLM53_CHAIN_OUT),
        (FLASH_SHADOW, "resp-chain/deepseek-v4-pro"),
    ]);
    for (requested, canonical) in [(CHAIN_PROD, None), (CHAIN_ALIAS, Some(CHAIN_PROD))] {
        let profile = ProviderProfile::for_resolved_model(requested, canonical)
            .effective_dispatch_profile(requested, canonical);
        assert_eq!(profile, ProviderProfile::DeepSeek, "{requested}");
        assert!(
            profile.uses_user_role_for_responses_developer(requested, canonical),
            "{requested} -> {canonical:?} must both map developer -> user"
        );
    }
    assert!(!ProviderProfile::for_resolved_model(FLASH_SHADOW, None)
        .uses_user_role_for_responses_developer(FLASH_SHADOW, None));

    // Opaque Kimi middle name binds K3's served contract for aliased callers, while direct Chat
    // stays on the K2 target so gRPC and HTTP agree.
    let mut kimi_aliased = request(json!({"model": "resp-chain/opaque-caller", "top_p": 0.8}));
    assert!(
        ProviderProfile::for_resolved_model("resp-chain/opaque-caller", Some(KIMI_CHAIN_PROD))
            .prepare_resolved_chat(
                &mut kimi_aliased,
                "resp-chain/opaque-caller",
                Some(KIMI_CHAIN_PROD),
            )
            .is_err()
    );
    let mut kimi_chain_chat = request(json!({"model": KIMI_CHAIN_PROD, "top_p": 0.8}));
    assert!(kimi_chain_chat.validate().is_ok());
    assert!(ProviderProfile::for_resolved_model(KIMI_CHAIN_PROD, None)
        .prepare_resolved_chat(&mut kimi_chain_chat, KIMI_CHAIN_PROD, None)
        .is_ok());

    // Direct GLM Responses consults the served contract ahead of any inactive outbound alias,
    // keeping `prod` and `glm-5.2` (or `glm-5.3`) consistent across HTTP, gRPC, and External.
    for (requested, canonical) in [
        (GLM52_CHAIN_PROD, None),
        (GLM52_CHAIN_ALIAS, Some(GLM52_CHAIN_PROD)),
    ] {
        let mut req: ResponsesRequest = serde_json::from_value(json!({
            "model": requested,
            "input": "hi",
            "reasoning": {"effort": "none"},
        }))
        .expect("responses request");
        assert_eq!(
            ProviderProfile::for_resolved_model(requested, canonical)
                .prepare_resolved_responses(&mut req, requested, canonical)
                .expect("glm-5.2 served contract accepts effort none"),
            Some("none"),
            "{requested} -> {canonical:?}"
        );
    }
    for (requested, canonical) in [
        (GLM53_CHAIN_PROD, None),
        (GLM53_CHAIN_ALIAS, Some(GLM53_CHAIN_PROD)),
    ] {
        let mut req: ResponsesRequest = serde_json::from_value(json!({
            "model": requested,
            "input": "hi",
            "reasoning": {"effort": "none"},
        }))
        .expect("responses request");
        assert_eq!(
            ProviderProfile::for_resolved_model(requested, canonical)
                .prepare_resolved_responses(&mut req, requested, canonical)
                .expect_err("glm-5.3 served contract rejects effort none")
                .code,
            "reasoning_effort_not_allowed",
            "{requested} -> {canonical:?}"
        );
    }
}
