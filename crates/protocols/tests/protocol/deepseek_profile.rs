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

/// The messages of a request as JSON, in their order.
#[expect(clippy::expect_used, reason = "test helper")]
fn messages(req: &ChatCompletionRequest) -> Value {
    serde_json::to_value(&req.messages).expect("messages")
}

/// DeepSeek V4's API puts the system messages first: their texts go to the
/// start as one system message, joined by a blank line. Then adjacent user
/// messages become one, their texts joined by a blank line, whether a moved
/// system message stood between them or not (deepseek-recipe's V4
/// `normalize_messages`). Before, each system message stayed where it was
/// sent, and the V4 encoder glued it to the turn before it. V4.1's API keeps
/// each system message in place, and DeepSeek V3.x and other models are not
/// this profile's.
#[test]
fn a_v4_request_has_its_system_messages_first_and_adjacent_user_messages_joined() {
    let sent = json!([
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Hi"},
        {"role": "system", "content": "Answer in French."},
        {"role": "user", "content": "Weather?"},
        {"role": "assistant", "content": "Il pleut."},
        {"role": "system", "content": "Use Celsius."},
        {"role": "user", "content": "Tomorrow?"},
        {"role": "user", "content": "In Paris."},
    ]);
    for model in [
        "deepseek-v4-pro",
        "deepseek-v4-flash",
        "deepseek-ai/DeepSeek-V4-Pro",
        "/models/DEEPSEEK-V4-FLASH",
    ] {
        let mut req = request(json!({"model": model, "messages": sent}));
        assert_eq!(
            messages(&req),
            json!([
                {"role": "system", "content": "Be brief.\n\nAnswer in French.\n\nUse Celsius."},
                {"role": "user", "content": "Hi\n\nWeather?"},
                {"role": "assistant", "content": "Il pleut."},
                {"role": "user", "content": "Tomorrow?\n\nIn Paris."},
            ]),
            "{model}"
        );
        assert!(req.validate().is_ok(), "{model}");
        let once = messages(&req);
        req.normalize();
        assert_eq!(messages(&req), once, "{model}: normalization is idempotent");
    }
    for model in [
        "deepseek-flash",
        "deepseek-v4.1-flash",
        "deepseek-ai/DeepSeek-V4.1-Flash-1214",
        "deepseek-ai/DeepSeek-V3.2",
        "m",
    ] {
        let req = request(json!({"model": model, "messages": sent}));
        assert_eq!(messages(&req), sent, "{model} keeps the messages as sent");
    }
}

/// An empty system message stays where it was sent, and an empty user text
/// adds no blank line to the user text it joins, as the vendor's conversion
/// joins only the texts that have one.
#[test]
fn a_v4_empty_system_message_stays_and_an_empty_user_text_adds_nothing_to_its_join() {
    let req = request(json!({
        "model": "deepseek-v4-pro",
        "messages": [
            {"role": "user", "content": ""},
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Hi"},
            {"role": "user", "content": ""},
            {"role": "system", "content": ""},
            {"role": "user", "content": "Weather?"},
        ],
    }));
    assert_eq!(
        messages(&req),
        json!([
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Hi"},
            {"role": "system", "content": ""},
            {"role": "user", "content": "Weather?"},
        ])
    );
}

/// A V4 request keeps its order where a system message is a list of parts:
/// the rule moves texts, and such a message may carry media. The same
/// request with that message as a string has its system messages first.
#[test]
fn a_v4_request_with_a_system_message_of_parts_keeps_its_order() {
    let sent = |first: Value| {
        json!([
            {"role": "system", "content": first},
            {"role": "user", "content": "Hi"},
            {"role": "system", "content": "Answer in French."},
            {"role": "user", "content": "Weather?"},
        ])
    };
    let parts = sent(json!([{"type": "text", "text": "Be brief."}]));
    let req = request(json!({"model": "deepseek-v4-pro", "messages": parts}));
    assert_eq!(messages(&req), parts);
    let req = request(json!({"model": "deepseek-v4-pro", "messages": sent(json!("Be brief."))}));
    assert_eq!(
        messages(&req),
        json!([
            {"role": "system", "content": "Be brief.\n\nAnswer in French."},
            {"role": "user", "content": "Hi\n\nWeather?"},
        ])
    );
}

/// A V4 request has its system messages first wherever they stand among
/// assistant messages, in either thinking mode: the V4 encoder writes the
/// assistant header before every assistant message, right after another
/// one too, and after a final one, as the API does, so the move takes no
/// header from the prompt where it sets two assistant messages side by side
/// or leaves one last. Before, such a request kept its order, while the
/// encoder wrote no header after an assistant message. An empty system
/// message stays where it stands, between them or at the end.
#[test]
fn a_v4_request_has_its_system_messages_first_wherever_they_stand_among_assistant_messages() {
    for (sent, moved) in [
        (
            json!([
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello"},
                {"role": "system", "content": "Answer in French."},
            ]),
            json!([
                {"role": "system", "content": "Answer in French."},
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello"},
            ]),
        ),
        (
            json!([
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello"},
                {"role": "system", "content": "Answer in French."},
                {"role": "assistant", "content": "Bonjour"},
                {"role": "user", "content": "Weather?"},
            ]),
            json!([
                {"role": "system", "content": "Answer in French."},
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello"},
                {"role": "assistant", "content": "Bonjour"},
                {"role": "user", "content": "Weather?"},
            ]),
        ),
        (
            json!([
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello"},
                {"role": "system", "content": "Answer in French."},
                {"role": "system", "content": "Use Celsius."},
            ]),
            json!([
                {"role": "system", "content": "Be brief.\n\nAnswer in French.\n\nUse Celsius."},
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello"},
            ]),
        ),
        (
            json!([
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello"},
                {"role": "system", "content": "Answer in French."},
                {"role": "user", "content": "Weather?"},
            ]),
            json!([
                {"role": "system", "content": "Answer in French."},
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello"},
                {"role": "user", "content": "Weather?"},
            ]),
        ),
        (
            json!([
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello"},
                {"role": "system", "content": "Answer in French."},
                {"role": "system", "content": ""},
            ]),
            json!([
                {"role": "system", "content": "Answer in French."},
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello"},
                {"role": "system", "content": ""},
            ]),
        ),
        (
            json!([
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello"},
                {"role": "system", "content": ""},
                {"role": "system", "content": "Answer in French."},
                {"role": "assistant", "content": "Bonjour"},
                {"role": "user", "content": "Weather?"},
            ]),
            json!([
                {"role": "system", "content": "Answer in French."},
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello"},
                {"role": "system", "content": ""},
                {"role": "assistant", "content": "Bonjour"},
                {"role": "user", "content": "Weather?"},
            ]),
        ),
    ] {
        for thinking in ["enabled", "disabled"] {
            let req = request(json!({
                "model": "deepseek-v4-pro",
                "messages": sent,
                "thinking": {"type": thinking},
            }));
            assert_eq!(messages(&req), moved, "thinking {thinking}: {sent}");
        }
    }
}

/// A system message goes first where a developer message stands between it
/// and the assistant message before it, and another assistant message
/// follows it. With thinking on and no tool in the prompt (a declared tool
/// under `tool_choice: none`, or none declared), the V4 encoder drops the
/// developer message with the thinking, which sets the two assistant
/// messages side by side, and opens the second with its own header right
/// after the first's end token (the gateway's chat tests render the
/// prompt). The rest keeps its order.
#[test]
fn a_v4_system_message_after_a_developer_message_between_two_assistant_messages_goes_first() {
    let tool = json!({"type": "function", "function": {"name": "get_weather",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}});
    for tools in [json!({"tools": [tool], "tool_choice": "none"}), json!({})] {
        let mut body = json!({
            "model": "deepseek-v4-pro",
            "thinking": {"type": "enabled"},
            "messages": [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello"},
                {"role": "developer", "content": "Be formal."},
                {"role": "system", "content": "Answer in French."},
                {"role": "assistant", "content": "Bonjour"},
                {"role": "user", "content": "Weather?"},
            ],
        });
        body.as_object_mut()
            .unwrap()
            .extend(tools.as_object().unwrap().clone());
        let req = request(body);
        assert_eq!(
            messages(&req),
            json!([
                {"role": "system", "content": "Answer in French."},
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello"},
                {"role": "developer", "content": "Be formal."},
                {"role": "assistant", "content": "Bonjour"},
                {"role": "user", "content": "Weather?"},
            ]),
            "{tools}"
        );
        assert!(req.validate().is_ok(), "{tools}");
    }
}

/// A request that continues its final assistant message in thinking mode
/// keeps its order where the move would put that message right after
/// another assistant message: the gateway writes the continued text after
/// the render, which in thinking mode ends with no header after a final
/// assistant message, so the text would follow the end token. Before the
/// move, the system message takes that header. The system message moves
/// with thinking off, where the render ends with the header as after any
/// final assistant message; when the request does not continue the
/// message; and with a user turn before the continued message.
#[test]
fn a_v4_message_continued_in_thinking_mode_keeps_its_order_after_a_system_message() {
    let normalized = |messages: &Value, fields: Value| {
        let mut body = json!({"model": "deepseek-v4-pro", "messages": messages});
        body.as_object_mut()
            .unwrap()
            .extend(fields.as_object().unwrap().clone());
        request(body)
    };
    let sent = json!([
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello"},
        {"role": "system", "content": "Answer in French."},
        {"role": "assistant", "content": "Bon"},
    ]);
    // Thinking is on by default, and by its toggle.
    for fields in [
        json!({"continue_final_message": true}),
        json!({"continue_final_message": true, "thinking": {"type": "enabled"}}),
    ] {
        let req = normalized(&sent, fields.clone());
        assert_eq!(messages(&req), sent, "{fields}");
        assert!(req.continues_final_assistant(), "{fields}");
    }
    for fields in [
        json!({"continue_final_message": true, "thinking": {"type": "disabled"}}),
        json!({}),
    ] {
        let req = normalized(&sent, fields.clone());
        assert_eq!(
            messages(&req),
            json!([
                {"role": "system", "content": "Answer in French."},
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello"},
                {"role": "assistant", "content": "Bon"},
            ]),
            "{fields}"
        );
    }

    let req = normalized(
        &json!([
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello"},
            {"role": "system", "content": "Answer in French."},
            {"role": "user", "content": "Weather?"},
            {"role": "assistant", "content": "Il"},
        ]),
        json!({"continue_final_message": true}),
    );
    assert_eq!(
        messages(&req),
        json!([
            {"role": "system", "content": "Answer in French."},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello"},
            {"role": "user", "content": "Weather?"},
            {"role": "assistant", "content": "Il"},
        ])
    );
    assert!(req.continues_final_assistant());
}

/// A merged message keeps a name only when every message merged into it
/// carries it, or none does: the vendor's API reads no name, but an
/// upstream the request is forwarded to may, and a merged message must not
/// hand one participant another's words. The merge itself goes as for
/// unnamed messages, as the API joins adjacent user messages whatever
/// their names.
#[test]
fn a_merged_v4_message_keeps_a_name_only_when_every_merged_message_carries_it() {
    let named = |role: &str, content: &str, name: &str| json!({"role": role, "content": content, "name": name});
    let user = |content: &str| json!({"role": "user", "content": content});
    let french = json!({"role": "system", "content": "Answer in French."});
    for (sent, normalized) in [
        (
            json!([named("user", "", "Alice"), named("user", "Hello", "Bob")]),
            json!([user("Hello")]),
        ),
        (
            json!([named("user", "Hi", "Alice"), user("Hello")]),
            json!([user("Hi\n\nHello")]),
        ),
        (
            json!([
                named("user", "Hi", "Alice"),
                named("user", "Hello", "Alice")
            ]),
            json!([named("user", "Hi\n\nHello", "Alice")]),
        ),
        (
            json!([
                named("user", "Hi", "Alice"),
                french,
                named("user", "Hello", "Bob")
            ]),
            json!([french, user("Hi\n\nHello")]),
        ),
        (
            json!([
                named("system", "Be brief.", "ops"),
                user("Hi"),
                named("system", "Answer in French.", "policy"),
            ]),
            json!([
                {"role": "system", "content": "Be brief.\n\nAnswer in French."},
                user("Hi"),
            ]),
        ),
        (
            json!([
                named("system", "Be brief.", "ops"),
                user("Hi"),
                named("system", "Answer in French.", "ops"),
            ]),
            json!([
                named("system", "Be brief.\n\nAnswer in French.", "ops"),
                user("Hi")
            ]),
        ),
    ] {
        let req = request(json!({"model": "deepseek-v4-pro", "messages": sent}));
        assert_eq!(messages(&req), normalized, "{sent}");
    }
}

/// A system message among the results of a call keeps the request as sent,
/// so validation still refuses it, as the vendor's API does: moved first,
/// it would let the request through. After the last result it moves.
#[test]
fn a_v4_system_message_among_the_results_of_a_call_is_still_refused() {
    let user = json!({"role": "user", "content": "Time?"});
    let call = json!({"role": "assistant", "tool_calls": [{"id": "call_1", "type": "function",
        "function": {"name": "get_time", "arguments": "{}"}}]});
    let system = json!({"role": "system", "content": "Answer in French."});
    let result = json!({"role": "tool", "tool_call_id": "call_1", "content": "12:00"});
    let next = json!({"role": "user", "content": "And now?"});

    let sent = json!([user, call, system, result]);
    let req = request(json!({"model": "deepseek-v4-pro", "messages": sent}));
    assert_eq!(messages(&req), sent);
    assert!(req.validate().is_err());

    let req = request(json!({
        "model": "deepseek-v4-pro",
        "messages": [user, call, result, system, next],
    }));
    assert_eq!(messages(&req), json!([system, user, call, result, next]));
    assert!(req.validate().is_ok());
}

/// A name that carries a V4 model's contract has its system messages first
/// as the V4 name does; a model served under the names of both versions
/// keeps its order, the version unknown.
#[test]
fn an_opaque_alias_of_a_v4_model_has_its_system_messages_first() {
    // Names unique to this test: the alias table is process-wide.
    const ALIAS: &str = "chat-pro-under-an-opaque-alias";
    const SERVED_UNDER_BOTH: &str = "served-model-under-both-versions-for-the-hoist";
    ProviderProfile::register_model_aliases([
        (ALIAS, "deepseek-ai/DeepSeek-V4-Pro"),
        ("hoist-test/deepseek-v4-pro", SERVED_UNDER_BOTH),
        ("hoist-test/deepseek-v4.1-flash", SERVED_UNDER_BOTH),
    ]);
    let sent = json!([
        {"role": "user", "content": "Hi"},
        {"role": "system", "content": "Answer in French."},
        {"role": "user", "content": "Weather?"},
    ]);
    let req = request(json!({"model": ALIAS, "messages": sent}));
    assert_eq!(
        messages(&req),
        json!([
            {"role": "system", "content": "Answer in French."},
            {"role": "user", "content": "Hi\n\nWeather?"},
        ])
    );
    assert_eq!(
        ProviderProfile::for_model(SERVED_UNDER_BOTH),
        ProviderProfile::DeepSeek
    );
    let req = request(json!({"model": SERVED_UNDER_BOTH, "messages": sent}));
    assert_eq!(messages(&req), sent);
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
