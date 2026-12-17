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

/// A message's text parts read as one text joined by a blank line, in every
/// role, as DeepSeek's API reads them and deepseek-recipe 0.2.3 joins them.
/// deepseek-v4-pro counts the parts `["Hello\n ", "world"]` one prompt token
/// above a single newline's join: 8 instead of 7 in a user message, measured
/// 2026-12-15, and the same step in a system, an assistant and a tool
/// message, measured 2026-12-16. An empty list reads as the empty text, an
/// empty part keeps its place between blank lines, and a list that holds a
/// part of an unknown type stays as sent.
#[test]
fn deepseek_joins_a_messages_text_parts_with_a_blank_line_in_every_role() {
    let text = |text: &str| json!({"type": "text", "text": text});
    let parts = |first: &str, second: &str| json!([text(first), text(second)]);
    let call = json!([{"id": "call_1", "type": "function",
        "function": {"name": "get_time", "arguments": "{}"}}]);
    let with_unknown = json!([text("a"), {"type": "file", "file": {"file_id": "file-1"}}]);
    // Each role in a request of its own, the parts at a known place, with
    // the content the message reads as.
    let cases = [
        (
            json!([{"role": "system", "content": parts("S1", "S2")},
                {"role": "user", "content": "q"}]),
            0,
            json!("S1\n\nS2"),
        ),
        (
            json!([{"role": "developer", "content": parts("D1", "D2")},
                {"role": "user", "content": "q"}]),
            0,
            json!("D1\n\nD2"),
        ),
        (
            json!([{"role": "user", "content": parts("Hello\n ", "world")}]),
            0,
            json!("Hello\n \n\nworld"),
        ),
        (
            json!([{"role": "user", "content": "q"},
                {"role": "assistant", "content": parts("A1", "A2")},
                {"role": "user", "content": "q2"}]),
            1,
            json!("A1\n\nA2"),
        ),
        (
            json!([{"role": "user", "content": "q"},
                {"role": "assistant", "content": "", "tool_calls": call},
                {"role": "tool", "tool_call_id": "call_1", "content": parts("T1", "T2")}]),
            2,
            json!("T1\n\nT2"),
        ),
        (json!([{"role": "user", "content": []}]), 0, json!("")),
        (
            json!([{"role": "user", "content": parts("", "a")}]),
            0,
            json!("\n\na"),
        ),
        (
            json!([{"role": "user", "content": with_unknown}]),
            0,
            with_unknown.clone(),
        ),
    ];
    for model in [
        "deepseek-v4-pro",
        "deepseek-v4-flash",
        "deepseek-ai/DeepSeek-V4-Pro",
        "deepseek-flash",
        "deepseek-v4.1-flash",
    ] {
        for (messages, index, reads_as) in &cases {
            let mut req = request(json!({"model": model, "messages": messages}));
            assert!(req.validate().is_ok(), "{model} {messages}");
            let body = serde_json::to_value(&req).unwrap();
            assert_eq!(
                &body["messages"][index]["content"], reads_as,
                "{model}: the content as DeepSeek's API reads it, {messages}"
            );
            req.normalize();
            assert_eq!(
                serde_json::to_value(&req).unwrap(),
                body,
                "{model}: normalization is idempotent"
            );
        }
    }
}

/// A list that holds a part other than text keeps its parts: the gateway
/// reads a media part where it sits, and DeepSeek's API refuses a refusal
/// part (a 422 on deepseek-v4-pro, measured 2026-12-16). A list of text
/// alone beside them is still joined.
#[test]
fn a_deepseek_message_with_a_media_or_refusal_part_keeps_its_parts() {
    let with_image = json!([{"type": "text", "text": "look"},
        {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}]);
    let with_refusal = json!([{"type": "text", "text": "a"},
        {"type": "refusal", "refusal": "no"}]);
    for model in ["deepseek-v4-pro", "deepseek-flash"] {
        let req = request(json!({"model": model, "messages": [
            {"role": "user", "content": with_image},
            {"role": "assistant", "content": with_refusal},
            {"role": "user", "content": [{"type": "text", "text": "b"}, {"type": "text", "text": "c"}]},
        ]}));
        let body = serde_json::to_value(&req).unwrap();
        assert_eq!(body["messages"][0]["content"], with_image, "{model}");
        assert_eq!(body["messages"][1]["content"], with_refusal, "{model}");
        assert_eq!(
            body["messages"][2]["content"],
            json!("b\n\nc"),
            "{model}: a list of text alone is joined"
        );
    }
}

/// The join is DeepSeek V4's and V4.1's: a request for DeepSeek V3.2 or a
/// model of no profile keeps its text parts as sent, where the same request
/// for deepseek-v4-pro reads them as one text.
#[test]
fn text_parts_stay_parts_outside_the_deepseek_v4_family() {
    let parts = json!([{"type": "text", "text": "Hello\n "}, {"type": "text", "text": "world"}]);
    let content = |model: &str| {
        let req = request(json!({"model": model,
            "messages": [{"role": "user", "content": parts}]}));
        serde_json::to_value(&req).unwrap()["messages"][0]["content"].clone()
    };
    for model in ["deepseek-ai/DeepSeek-V3.2", "m"] {
        assert_eq!(content(model), parts, "{model}: the parts stay as sent");
    }
    assert_eq!(content("deepseek-v4-pro"), json!("Hello\n \n\nworld"));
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
