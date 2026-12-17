//! DeepSeek V4 rules calibrated against the official Chat API.
use openai_protocol::{
    chat::ChatCompletionRequest, profile::ProviderProfile, validated::Normalizable,
};
use serde_json::{json, Value};
use validator::Validate;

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

/// DeepSeek's API drops a system message whose content is empty:
/// `[system "", user "hi"]` counts 5 prompt tokens, as `[user "hi"]` does, and
/// `[user "a", system "", user "b"]` 7, the two user messages joined (measured
/// 2026-12-15 on deepseek-flash). Empty means no text once the parts are
/// joined by a blank line: an empty string, no part, or one empty text part
/// (5 tokens each on deepseek-flash, measured 2026-12-16). A V4.1 request
/// drops it, under a V4.1 name or an opaque alias of a V4.1 model. Before, the
/// message stayed and V4.1 rendered an empty system turn (6 and 8 tokens).
#[test]
fn deepseek_v41_drops_an_empty_system_message_as_its_api_does() {
    // A name unique to this test: the alias table is process-wide.
    const ALIAS: &str = "opaque-alias-of-a-v41-model-with-empty-system-messages";
    ProviderProfile::register_model_aliases([(ALIAS, "deepseek-ai/DeepSeek-V4.1-Flash")]);
    let user = |text: &str| json!({"role": "user", "content": text});
    let system = |content: &Value| json!({"role": "system", "content": content});
    for model in [
        "deepseek-flash",
        "deepseek-v4.1-flash",
        "deepseek-ai/DeepSeek-V4.1-Flash-1214",
        "/models/DEEPSEEK-V4.1-FLASH",
        ALIAS,
    ] {
        for empty in [json!(""), json!([]), json!([{"type": "text", "text": ""}])] {
            for (sent, kept) in [
                (vec![system(&empty), user("hi")], vec![user("hi")]),
                (
                    vec![user("a"), system(&empty), user("b")],
                    vec![user("a"), user("b")],
                ),
                (
                    vec![system(&empty), system(&json!("S")), user("hi")],
                    vec![system(&json!("S")), user("hi")],
                ),
                (
                    vec![
                        json!({"role": "system", "content": empty, "name": "n"}),
                        user("hi"),
                    ],
                    vec![user("hi")],
                ),
            ] {
                let mut req = request(json!({"model": model, "messages": sent}));
                assert!(req.validate().is_ok(), "{model} {empty}");
                let normalized = serde_json::to_value(&req.messages).unwrap();
                assert_eq!(normalized, json!(kept), "{model} {empty}");
                req.normalize();
                assert_eq!(
                    serde_json::to_value(&req.messages).unwrap(),
                    normalized,
                    "normalization must be idempotent: {model} {empty}"
                );
            }
        }
    }
}

/// Whitespace is text to DeepSeek's API: a system message of one space stays
/// (7 prompt tokens beside `user "hi"` on deepseek-flash, where an empty one
/// counts 5), as do two empty text parts, which join to a blank line (7
/// tokens on deepseek-flash; measured 2026-12-16). An image part stays too:
/// the vendor's conversion renders the image, or its placeholder text for a
/// model without image input. So does an empty refusal part, which is no
/// text: the gRPC path refuses it outside an assistant message, as before.
#[test]
fn deepseek_v41_keeps_a_system_message_of_whitespace_or_of_two_empty_parts() {
    for model in ["deepseek-flash", "deepseek-v4.1-flash"] {
        for content in [
            json!(" "),
            json!("\n"),
            json!([{"type": "text", "text": ""}, {"type": "text", "text": ""}]),
            json!([{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}]),
            json!([{"type": "refusal", "refusal": ""}]),
        ] {
            let sent = json!([
                {"role": "system", "content": content},
                {"role": "user", "content": "hi"},
            ]);
            let req = request(json!({"model": model, "messages": sent}));
            assert_eq!(
                serde_json::to_value(&req.messages).unwrap(),
                sent,
                "{model} keeps {content}"
            );
        }
    }
}

/// A request of empty system messages alone is left as sent. DeepSeek's API
/// renders one to four of them alike, with no message in the prompt (3
/// prompt tokens with thinking off on deepseek-flash), but validation refuses
/// an empty message list, and keeping only one would lose the generation
/// header V4.1's encoder writes after a system message past the first.
#[test]
fn deepseek_v41_leaves_a_request_of_empty_system_messages_alone_as_sent() {
    for model in ["deepseek-flash", "deepseek-v4.1-flash"] {
        for count in 1..=4 {
            let sent = json!(vec![json!({"role": "system", "content": ""}); count]);
            let req = request(json!({"model": model, "messages": sent}));
            assert!(req.validate().is_ok(), "{model} {count}");
            assert_eq!(
                serde_json::to_value(&req.messages).unwrap(),
                sent,
                "{model} {count}"
            );
        }
    }
}

/// An empty system message among the results an assistant's tool calls still
/// wait for stays, and validation refuses the request, as DeepSeek's API
/// refuses it (400: "An assistant message with 'tool_calls' must be followed
/// by tool messages responding to each 'tool_call_id'", measured 2026-12-16
/// on deepseek-flash). After the last result it is dropped like any other.
#[test]
fn deepseek_v41_refuses_an_empty_system_message_among_awaited_tool_results_as_its_api_does() {
    let tools = json!([{"type": "function", "function": {"name": "get_time",
        "parameters": {"type": "object", "properties": {}}}}]);
    let ask = json!({"role": "user", "content": "What time is it?"});
    let get_time = json!({"name": "get_time", "arguments": "{}"});
    let call = |id: &str| json!({"id": id, "type": "function", "function": get_time});
    let calls = |ids: &[&str]| {
        let calls: Vec<Value> = ids.iter().map(|id| call(id)).collect();
        json!({"role": "assistant", "content": "", "tool_calls": calls})
    };
    let result = |id: &str| json!({"role": "tool", "tool_call_id": id, "content": "12:00"});
    let empty = json!({"role": "system", "content": ""});
    for model in ["deepseek-flash", "deepseek-v4.1-flash"] {
        for sent in [
            json!([ask, calls(&["a"]), empty, result("a")]),
            json!([ask, calls(&["a", "b"]), result("a"), empty, result("b")]),
        ] {
            let req = request(json!({"model": model, "tools": tools, "messages": sent}));
            assert!(req.validate().is_err(), "{model} refuses {sent}");
        }
        let sent = json!([ask, calls(&["a", "b"]), result("a"), result("b"), empty]);
        let req = request(json!({"model": model, "tools": tools, "messages": sent}));
        assert!(req.validate().is_ok(), "{model}");
        let normalized = serde_json::to_value(&req.messages).unwrap();
        let roles: Vec<&str> = normalized
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|message| message["role"].as_str())
            .collect();
        assert_eq!(roles, ["user", "assistant", "tool", "tool"], "{model}");
    }
}

/// The empty system message at the start stays when it is the carrier
/// DeepSeek's API itself puts there for the tool list: the API drops it, then
/// adds an empty system message at the start when the request lists tools
/// and another role opens the conversation. With two tools,
/// `[system "", user, system "SYS3"]` counts 312 prompt tokens on
/// deepseek-flash, as the API renders it; with the message dropped, the
/// tools went onto `SYS3` and the prompt counted 311 (the grid,
/// 2026-12-15/16). Only the first one stays. A system message of the
/// client's that opens the conversation carries the tools itself, and under
/// `tool_choice: none` the API lists none: there the empty message is
/// dropped.
#[test]
fn deepseek_v41_keeps_the_empty_system_message_that_carries_the_tool_list() {
    let tools = json!([{"type": "function", "function": {"name": "get_time",
        "parameters": {"type": "object", "properties": {}}}}]);
    let empty = json!({"role": "system", "content": ""});
    let user = json!({"role": "user", "content": "q"});
    let system = json!({"role": "system", "content": "SYS3"});
    let normalized = |model: &str, choice: Option<Value>, sent: &Value| {
        let mut body = json!({"model": model, "tools": tools, "messages": sent});
        if let Some(choice) = choice {
            body["tool_choice"] = choice;
        }
        let req = request(body);
        assert!(req.validate().is_ok(), "{model} {sent}");
        serde_json::to_value(&req.messages).unwrap()
    };
    for model in ["deepseek-flash", "deepseek-v4.1-flash"] {
        for choice in [
            None,
            Some(json!("auto")),
            Some(json!("required")),
            Some(json!({"type": "function", "function": {"name": "get_time"}})),
        ] {
            let sent = json!([empty, user, system]);
            assert_eq!(
                normalized(model, choice.clone(), &sent),
                sent,
                "{model} {choice:?}"
            );
            assert_eq!(
                normalized(model, choice.clone(), &json!([empty, empty, user, system])),
                sent,
                "{model} {choice:?}"
            );
            assert_eq!(
                normalized(model, choice.clone(), &json!([empty, system, user])),
                json!([system, user]),
                "{model} {choice:?}"
            );
        }
        assert_eq!(
            normalized(model, Some(json!("none")), &json!([empty, user, system])),
            json!([user, system]),
            "{model}"
        );
    }
}

/// An empty system message also stays where dropping it would leave an
/// assistant message last or put two assistant messages side by side: V4.1's
/// encoder here writes no assistant header after an assistant message, and
/// opens the turn after a system message past the first instead. With
/// thinking on, `[user, assistant, system ""]` ends in
/// `<｜System｜><｜Assistant｜><think>`; dropped, it would end on the
/// assistant's end token, with the assistant's reasoning rendered. One of a
/// run stays. Before a user message, or after one, it is dropped.
#[test]
fn deepseek_v41_keeps_an_empty_system_message_that_parts_an_assistant_from_the_next_or_the_end() {
    let empty = json!({"role": "system", "content": ""});
    let user = json!({"role": "user", "content": "q"});
    let answer = json!({"role": "assistant", "content": "a", "reasoning_content": "r"});
    for model in ["deepseek-flash", "deepseek-v4.1-flash"] {
        for (sent, kept) in [
            (json!([user, answer, empty]), json!([user, answer, empty])),
            (
                json!([user, answer, empty, answer]),
                json!([user, answer, empty, answer]),
            ),
            (
                json!([user, answer, empty, empty]),
                json!([user, answer, empty]),
            ),
            (
                json!([user, answer, empty, user]),
                json!([user, answer, user]),
            ),
            (json!([user, empty, answer]), json!([user, answer])),
        ] {
            let req = request(json!({"model": model, "thinking": {"type": "enabled"},
                "messages": sent}));
            assert!(req.validate().is_ok(), "{model} {sent}");
            assert_eq!(
                serde_json::to_value(&req.messages).unwrap(),
                kept,
                "{model} {sent}"
            );
        }
    }
}

/// A JSON request under `tool_choice: none` (DeepSeek's API lists no tool
/// under it), thinking on by default, drops only its empty system message
/// from `[system "", system "S", developer "D", assistant "A", user "json"]`:
/// that message carries no tool list, and no assistant message comes before
/// it. Its prompt, with the assistant header before `A`, is pinned through
/// the V4.1 encoder in the gateway's chat tests.
#[test]
fn deepseek_v41_drops_only_the_empty_system_message_of_a_json_request_under_tool_choice_none() {
    let tools = json!([{"type": "function", "function": {"name": "get_time",
        "parameters": {"type": "object", "properties": {}}}}]);
    let empty = json!({"role": "system", "content": ""});
    let kept = json!([
        {"role": "system", "content": "S"},
        {"role": "developer", "content": "D"},
        {"role": "assistant", "content": "A"},
        {"role": "user", "content": "json"},
    ]);
    let mut sent = vec![empty];
    sent.extend(kept.as_array().unwrap().iter().cloned());
    for model in ["deepseek-flash", "deepseek-v4.1-flash"] {
        let body = json!({"model": model, "tools": tools, "tool_choice": "none",
            "response_format": {"type": "json_object"}, "messages": sent});
        let req = request(body);
        assert!(req.validate().is_ok(), "{model}");
        assert_eq!(
            serde_json::to_value(&req.messages).unwrap(),
            kept,
            "{model}"
        );
    }
}

/// A V4 request keeps its empty system messages for now: V4's encoder writes
/// the assistant header after a system message that ends the conversation or
/// that an assistant follows, but not after a final assistant message, nor
/// before an assistant message that opens the conversation or follows
/// another, where the API writes it. An empty system message in those places
/// gives the header the API writes, so dropping it lost the API's prompt on
/// 167 grid requests that had it (measured 2026-12-16). A model served under
/// the names of both versions keeps them too, as do DeepSeek V3.2 and every
/// other model.
#[test]
fn a_deepseek_v4_request_and_other_models_keep_their_empty_system_messages() {
    // Names unique to this test: the alias table is process-wide.
    const SERVED_UNDER_TWO: &str = "served-model-under-both-versions-with-empty-system-messages";
    ProviderProfile::register_model_aliases([
        ("both-versions/deepseek-v4-flash", SERVED_UNDER_TWO),
        ("both-versions/deepseek-v4.1-flash", SERVED_UNDER_TWO),
    ]);
    for sent in [
        json!([
            {"role": "system", "content": ""},
            {"role": "user", "content": "a"},
            {"role": "system", "content": []},
            {"role": "user", "content": "b"},
            {"role": "system", "content": [{"type": "text", "text": ""}]},
        ]),
        json!([
            {"role": "system", "content": ""},
            {"role": "system", "content": ""},
        ]),
    ] {
        for model in [
            "deepseek-v4-pro",
            "deepseek-v4-flash",
            "deepseek-ai/DeepSeek-V4-Pro",
            SERVED_UNDER_TWO,
            "deepseek-ai/DeepSeek-V3.2",
            "deepseek-chat",
            "m",
        ] {
            let req = request(json!({"model": model, "messages": sent}));
            assert_eq!(
                serde_json::to_value(&req.messages).unwrap(),
                sent,
                "{model}"
            );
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
