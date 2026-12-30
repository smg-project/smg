//! Qwen4 chat templates: native effort detection, translation, and named-template narrowing.

use super::*;

const QWEN4_TEST_TEMPLATE: &str = "\
{%- set enable_thinking = enable_thinking | default(none) -%}\
{%- set reasoning_effort = reasoning_effort | default(none) -%}\
{%- if reasoning_effort is not none and reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}\
{{- raise_exception('Unexpected reasoning effort ' ~ reasoning_effort) -}}\
{%- endif -%}\
{%- if enable_thinking is none -%}\
{%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}\
{%- elif enable_thinking -%}\
{%- if reasoning_effort == 'off' -%}{{- raise_exception('conflict') -}}{%- endif -%}\
{%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}\
{%- else -%}\
{%- if reasoning_effort is not none and reasoning_effort != 'off' -%}{{- raise_exception('conflict') -}}{%- endif -%}\
{%- set effort = 'off' -%}\
{%- endif -%}\
effort={{ effort }}:{{ messages[0]['content'] }}:<think>{% if effort == 'off' %}</think>{% endif %}";

#[test]
fn qwen4_template_translates_openai_efforts_and_preserves_explicit_toggle() {
    let mut state = ChatTemplateState::new(Some(QWEN4_TEST_TEMPLATE.to_string())).unwrap();
    assert_eq!(
        state.native_reasoning_effort_values(),
        &["minimal", "low", "medium", "high", "xhigh", "max", "ultra"]
    );
    assert_eq!(state.native_reasoning_effort_off_values(), &["none", "off"]);
    let messages = [serde_json::json!({"role": "user", "content": "hi"})];
    for (input, thinking, expected) in [
        ("none", None, "effort=off:hi:<think></think>"),
        ("none", Some(false), "effort=off:hi:<think></think>"),
        ("off", None, "effort=off:hi:<think></think>"),
        ("minimal", None, "effort=low:hi:<think>"),
        ("minimal", Some(true), "effort=low:hi:<think>"),
        ("low", None, "effort=low:hi:<think>"),
        ("medium", None, "effort=high:hi:<think>"),
        ("high", None, "effort=high:hi:<think>"),
        ("xhigh", None, "effort=xhigh:hi:<think>"),
        ("max", None, "effort=xhigh:hi:<think>"),
        ("ultra", None, "effort=xhigh:hi:<think>"),
    ] {
        let kwargs = HashMap::from([("reasoning_effort".to_string(), serde_json::json!(input))]);
        let rendered = state
            .apply(
                &messages,
                ChatTemplateParams {
                    add_generation_prompt: true,
                    template_kwargs: Some(&kwargs),
                    thinking,
                    ..Default::default()
                },
            )
            .unwrap_or_else(|e| panic!("{input}/{thinking:?}: {e}"));
        assert_eq!(rendered, expected, "{input}/{thinking:?}");
    }
    for (kwargs, thinking) in [
        (
            HashMap::from([("reasoning_effort".to_string(), serde_json::json!("bogus"))]),
            None,
        ),
        (
            HashMap::from([("reasoning_effort".to_string(), serde_json::json!("high"))]),
            Some(false),
        ),
        (
            HashMap::from([("reasoning_effort".to_string(), serde_json::json!("minimal"))]),
            Some(false),
        ),
        (
            HashMap::from([("reasoning_effort".to_string(), serde_json::json!("none"))]),
            Some(true),
        ),
        (
            HashMap::from([
                ("enable_thinking".to_string(), serde_json::json!(false)),
                ("reasoning_effort".to_string(), serde_json::json!("minimal")),
            ]),
            None,
        ),
        (
            HashMap::from([
                ("enable_thinking".to_string(), serde_json::json!(true)),
                ("reasoning_effort".to_string(), serde_json::json!("none")),
            ]),
            None,
        ),
    ] {
        assert!(
            state
                .apply(
                    &messages,
                    ChatTemplateParams {
                        add_generation_prompt: true,
                        template_kwargs: Some(&kwargs),
                        thinking,
                        ..Default::default()
                    },
                )
                .is_err(),
            "{kwargs:?}/{thinking:?}"
        );
    }
    state
        .set("effort={{ reasoning_effort | default('unset') }}".to_string())
        .unwrap();
    assert!(state.native_reasoning_effort_values().is_empty());
    let kwargs = HashMap::from([("reasoning_effort".to_string(), serde_json::json!("medium"))]);
    assert_eq!(
        state
            .apply(
                &messages,
                ChatTemplateParams {
                    template_kwargs: Some(&kwargs),
                    ..Default::default()
                },
            )
            .unwrap(),
        "effort=medium"
    );
}

#[test]
fn qwen4_detector_rejects_near_match_templates() {
    let broken_medium = QWEN4_TEST_TEMPLATE.replace(
        "{%- if reasoning_effort is not none",
        "{%- if reasoning_effort == 'medium' -%}{{ reasoning_effort | no_such_filter }}\
         {%- elif reasoning_effort is not none",
    );
    let with_ultra = QWEN4_TEST_TEMPLATE.replace("('xhigh',", "('ultra', 'xhigh',");
    let xhigh_eq_off = QWEN4_TEST_TEMPLATE.replace(
        "effort={{ effort }}:{{ messages[0]['content'] }}:<think>{% if effort == 'off' %}</think>{% endif %}",
        "{%- if effort in ('off', 'xhigh') -%}<think></think>{%- else -%}effort={{ effort }}:<think>{%- endif -%}",
    );
    let effort_only = "\
{%- set reasoning_effort = reasoning_effort | default('high') -%}\
{%- if reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}\
{{- raise_exception('bad') -}}{%- endif -%}\
effort={{ reasoning_effort }}:<think>{% if reasoning_effort == 'off' %}</think>{% endif %}";
    let default_off = "\
{%- set enable_thinking = enable_thinking | default(false) -%}\
{%- set reasoning_effort = reasoning_effort | default('high') -%}\
{%- if reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}\
{{- raise_exception('bad') -}}{%- endif -%}\
effort={{ reasoning_effort }}:{% if enable_thinking %}<think>{% endif %}";
    let default_on_independent = default_off.replace("default(false)", "default(true)");

    let messages = [serde_json::json!({"role": "user", "content": "hi"})];
    for (name, src) in [
        ("broken_medium", broken_medium.as_str()),
        ("with_ultra", with_ultra.as_str()),
        ("xhigh_eq_off", xhigh_eq_off.as_str()),
        ("effort_only", effort_only),
        ("default_off", default_off),
        ("default_on_independent", default_on_independent.as_str()),
    ] {
        let state = ChatTemplateState::new(Some(src.to_string())).unwrap();
        assert!(state.native_reasoning_effort_values().is_empty(), "{name}");
    }
    let ultra = ChatTemplateState::new(Some(with_ultra)).unwrap();
    let kw = HashMap::from([("reasoning_effort".to_string(), serde_json::json!("ultra"))]);
    assert_eq!(
        ultra
            .apply(
                &messages,
                ChatTemplateParams {
                    add_generation_prompt: true,
                    template_kwargs: Some(&kw),
                    ..Default::default()
                },
            )
            .unwrap(),
        "effort=ultra:hi:<think>"
    );
    let def_off = ChatTemplateState::new(Some(default_off.to_string())).unwrap();
    let kw_high = HashMap::from([("reasoning_effort".to_string(), serde_json::json!("high"))]);
    assert_eq!(
        def_off
            .apply(
                &messages,
                ChatTemplateParams {
                    add_generation_prompt: true,
                    template_kwargs: Some(&kw_high),
                    thinking: Some(true),
                    ..Default::default()
                },
            )
            .unwrap(),
        "effort=high:<think>"
    );
}

#[test]
fn qwen4_named_tool_use_checkpoints_get_no_translation_and_keep_processor() {
    let messages = [serde_json::json!({"role": "user", "content": "hi"})];
    let tools = [serde_json::json!({"type": "function", "function": {"name": "f"}})];
    let boolean_tool_use =
        "{%- if enable_thinking is defined and not enable_thinking -%}off{%- else -%}on{%- endif -%}";
    let default_on_independent = "\
{%- set enable_thinking = enable_thinking | default(true) -%}\
{%- set reasoning_effort = reasoning_effort | default('high') -%}\
{%- if reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}\
{{- raise_exception('bad') -}}{%- endif -%}\
effort={{ reasoning_effort }}:{% if enable_thinking %}<think>{% endif %}";
    let call = |state: &ChatTemplateState, with_tools: bool, effort: &str| {
        let kwargs = HashMap::from([("reasoning_effort".to_string(), serde_json::json!(effort))]);
        state.apply(
            &messages,
            ChatTemplateParams {
                add_generation_prompt: true,
                tools: with_tools.then_some(tools.as_slice()),
                template_kwargs: Some(&kwargs),
                ..Default::default()
            },
        )
    };

    // Named `tool_use` present: no translation on any template, matching processor stays kept.
    let with_proc = ChatTemplateState::from_checkpoint(
        ConfigChatTemplates {
            default: Some(QWEN4_TEST_TEMPLATE.to_string()),
            tool_use: Some(boolean_tool_use.to_string()),
        },
        Some(format!("proc:{QWEN4_TEST_TEMPLATE}")),
    )
    .unwrap();
    assert!(with_proc.native_reasoning_effort_values().is_empty());
    assert!(with_proc.native_reasoning_effort_off_values().is_empty());
    assert!(call(&with_proc, false, "none").is_err());
    assert_eq!(
        call(&with_proc, false, "off").unwrap(),
        "proc:effort=off:hi:<think></think>"
    );

    // Default Qwen4 + independent `tool_use`: `off` stays as on `main` (both on).
    let independent = ChatTemplateState::from_config(ConfigChatTemplates {
        default: Some(QWEN4_TEST_TEMPLATE.to_string()),
        tool_use: Some(default_on_independent.to_string()),
    })
    .unwrap();
    assert!(independent.native_reasoning_effort_off_values().is_empty());
    assert_eq!(
        call(&independent, true, "off").unwrap(),
        "effort=off:<think>"
    );

    // Boolean or absent default + Qwen4 `tool_use`: kwargs-only `none` stays refused as on `main`.
    for default in [Some(boolean_tool_use.to_string()), None] {
        let reversed = ChatTemplateState::from_config(ConfigChatTemplates {
            default,
            tool_use: Some(QWEN4_TEST_TEMPLATE.to_string()),
        })
        .unwrap();
        assert!(reversed.native_reasoning_effort_values().is_empty());
        assert!(call(&reversed, true, "none").is_err());
    }

    // Single-template checkpoint with a matching Qwen4 processor translates through processor;
    // a mismatched boolean processor is dropped.
    let single_match = ChatTemplateState::from_checkpoint(
        ConfigChatTemplates {
            default: Some(QWEN4_TEST_TEMPLATE.to_string()),
            tool_use: None,
        },
        Some(format!("proc:{QWEN4_TEST_TEMPLATE}")),
    )
    .unwrap();
    assert_eq!(
        call(&single_match, false, "minimal").unwrap(),
        "proc:effort=low:hi:<think>"
    );
    let single_mismatch = ChatTemplateState::from_checkpoint(
        ConfigChatTemplates {
            default: Some(QWEN4_TEST_TEMPLATE.to_string()),
            tool_use: None,
        },
        Some(boolean_tool_use.to_string()),
    )
    .unwrap();
    assert_eq!(
        call(&single_mismatch, false, "minimal").unwrap(),
        "effort=low:hi:<think>"
    );
}
