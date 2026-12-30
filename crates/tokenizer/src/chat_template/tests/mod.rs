mod emit_split;
mod hy_v4;
mod method_dispatch;
mod random_filter;
mod render_context;
mod render_copies;

use super::*;

/// A history call's `arguments` reach a template as the text the request
/// sent only when the template writes them that way: one that concatenates
/// them cannot render the parsed object; one that serializes or indexes
/// the object, or branches on its type, and one without a tool-call branch
/// keep the object.
#[test]
fn a_template_that_concatenates_tool_call_arguments_takes_them_as_text() {
    let state = ChatTemplateState::new(Some(CONCATENATING_CALLS.to_string())).unwrap();
    assert!(state.raw_tool_call_arguments());

    let indexing = "{% for m in messages %}{% if m.tool_calls %}{% for t in m.tool_calls %}\
                    <call>{{ t.function.name }}:{% for k, v in t.function.arguments | items %}\
                    {{ k }}={{ v }}{% endfor %}</call>{% endfor %}{% else %}{{ m.content }}\
                    {% endif %}{% endfor %}";
    let branching = "{% for m in messages %}{% if m.tool_calls %}{% for t in m.tool_calls %}\
                     <call>{{ t.function.name }}:{% if t.function.arguments is string %}\
                     {{ t.function.arguments }}{% else %}{{ t.function.arguments | tojson }}\
                     {% endif %}</call>{% endfor %}{% else %}{{ m.content }}{% endif %}{% endfor %}";
    let without_calls = "{% for m in messages %}{{ m.content }}{% endfor %}";
    for template in [SERIALIZING_CALLS, indexing, branching, without_calls] {
        let state = ChatTemplateState::new(Some(template.to_string())).unwrap();
        assert!(!state.raw_tool_call_arguments(), "{template}");
    }
    assert!(!ChatTemplateState::empty().raw_tool_call_arguments());
    assert!(!ChatTemplateState::new(None)
        .unwrap()
        .raw_tool_call_arguments());
}

/// A render without a template says what the model lacks and that no request
/// can supply it: a render call carries no template of its own. The failure is
/// not the template's refusal, so a caller does not read it as its input's.
#[test]
fn a_render_without_a_template_says_that_the_model_has_none() {
    let messages = [serde_json::json!({"role": "user", "content": "hi"})];
    for state in [
        ChatTemplateState::empty(),
        ChatTemplateState::new(None).unwrap(),
    ] {
        let error = state
            .apply(&messages, ChatTemplateParams::default())
            .expect_err("a render without a template");
        assert_eq!(
            error.to_string(),
            "The model has no chat template. One must be configured for the model; \
             a request cannot supply it."
        );
        assert!(!TemplateRefusal::is(&error), "{error:#}");
    }
}

/// A replacement template answers for itself.
#[test]
fn a_replacement_template_refreshes_the_tool_call_arguments_answer() {
    let mut state = ChatTemplateState::new(Some(SERIALIZING_CALLS.to_string())).unwrap();
    assert!(!state.raw_tool_call_arguments());
    state.set(CONCATENATING_CALLS.to_string()).unwrap();
    assert!(state.raw_tool_call_arguments());
    state.set(SERIALIZING_CALLS.to_string()).unwrap();
    assert!(!state.raw_tool_call_arguments());
}

/// A state reads the names its templates read: a bare name anywhere in an
/// expression of the default template, or of an alternate a request may
/// render through. The gateway hands a request control to the template
/// under its name only when the template reads it.
#[test]
fn a_state_reads_the_names_its_templates_read() {
    let reading = "{% macro format(f) %}{{ f | tojson }}{% endmacro %}{% for m in messages %}\
                   {{ m.content }}{% endfor %}{% if response_format is defined %}\
                   {{ format(response_format) }}{% endif %}";
    let state = ChatTemplateState::new(Some(reading.to_string())).unwrap();
    assert!(state.reads("response_format"));
    assert!(state.reads("messages"));
    assert!(!state.reads("tool_choice"));

    let plain = "{% for m in messages %}{{ m.content }}{% endfor %}";
    let state = ChatTemplateState::new(Some(plain.to_string())).unwrap();
    assert!(!state.reads("response_format"));
    assert!(!state.reads("tool_choice"));

    // An alternate's reads count: the `tool_use` template a request with
    // tools renders through.
    let state = ChatTemplateState::from_config(ConfigChatTemplates {
        default: Some(plain.to_string()),
        tool_use: Some(format!("{plain}{{{{ tool_choice }}}}")),
    })
    .unwrap();
    assert!(state.reads("tool_choice"));
    assert!(!state.reads("response_format"));

    // A name read only as a call block's parameter default counts: the
    // block's parameters are expressions of the template, as a macro's.
    let call_block = "{% macro wrap() %}{{ caller() }}{% endmacro %}{% for m in messages %}\
                      {{ m.content }}{% endfor %}{% call(fmt=response_format) wrap() %}\
                      {{ fmt | tojson }}{% endcall %}";
    let state = ChatTemplateState::new(Some(call_block.to_string())).unwrap();
    assert!(state.reads("response_format"));
    assert!(!state.reads("tool_choice"));

    // The processor alternate's reads count too: a checkpoint's processor
    // template, which a request without tools renders through.
    let state = ChatTemplateState::from_checkpoint(
        ConfigChatTemplates {
            default: Some(plain.to_string()),
            tool_use: None,
        },
        Some(format!("processor:{plain}{{{{ response_format }}}}")),
    )
    .unwrap();
    assert!(format!("{state:?}").contains("has_processor: true"));
    assert!(state.reads("response_format"));
    assert!(!state.reads("tool_choice"));

    // A replacement template answers for itself.
    let mut state = ChatTemplateState::new(Some(plain.to_string())).unwrap();
    state.set(reading.to_string()).unwrap();
    assert!(state.reads("response_format"));

    // No template: nothing to leave a name out of.
    assert!(ChatTemplateState::empty().reads("response_format"));
    assert!(ChatTemplateState::new(None).unwrap().reads("tool_choice"));

    // A template the detector could not parse leaves the names unknown,
    // and an unknown set reads every name rather than none.
    assert!(detect_all("{% if %}").names_read.is_none());
    let mut state = ChatTemplateState::new(Some(plain.to_string())).unwrap();
    state.names_read = None;
    assert!(state.reads("response_format"));
}

/// A template that writes a history call by string concatenation, as the
/// DeepSeek V3 line's templates do.
const CONCATENATING_CALLS: &str =
    "{% for m in messages %}{% if m.tool_calls %}{% for t in m.tool_calls %}\
     {{ '<call>' + t.function.name + ':' + t.function.arguments + '</call>' }}\
     {% endfor %}{% else %}{{ m.content }}{% endif %}{% endfor %}";
/// A template that serializes the arguments object, as most do.
const SERIALIZING_CALLS: &str =
    "{% for m in messages %}{% if m.tool_calls %}{% for t in m.tool_calls %}\
     <call>{{ t.function.name }}:{{ t.function.arguments | tojson }}</call>\
     {% endfor %}{% else %}{{ m.content }}{% endif %}{% endfor %}";

/// Transformers' `{% generation %}` block (the assistant-token mask marker)
/// renders its body; the engine here has no such statement, so the block
/// is rewritten to a plain `if` before parsing, and the content-format
/// detection parses such a template as well.
#[test]
fn generation_blocks_render_their_body() {
    let template = "{%- for m in messages -%}\n{%- if m.role == 'assistant' -%}\n\
                    {% generation %}\n<a>{{ m.content }}</a>\n{%- endgeneration -%}\n\
                    {%- else -%}\n<u>{{ m.content }}</u>\n{%- endif -%}\n{%- endfor -%}";
    let processor = ChatTemplateProcessor::new(template.to_string()).unwrap();
    let messages = [
        serde_json::json!({"role": "user", "content": "hi"}),
        serde_json::json!({"role": "assistant", "content": "yo"}),
    ];
    let rendered = processor
        .apply_chat_template(&messages, ChatTemplateParams::default())
        .unwrap();
    assert_eq!(rendered, "<u>hi</u><a>yo</a>");

    let parts_template = "{% for message in messages %}{% if message['role'] == 'user' %}USER: \
                          {% for content in message['content'] | selectattr('type', 'equalto', 'text') %}\
                          {% generation %}{{ content['text'] + ' ' }}{% endgeneration %}{% endfor %}\
                          {% endif %}{% endfor %}";
    assert_eq!(
        detect_chat_template_content_format(parts_template),
        ChatTemplateContentFormat::OpenAI
    );
}

/// A template that keeps the messages it loops over in a namespace
/// attribute (`ns.rest = messages[1:]`) and renders each message's
/// content through a macro that walks its parts is of the "openai"
/// format: its parts reach the template, which writes the media anchors
/// itself. Any other non-name assignment target still falls back to the
/// "string" format.
#[test]
fn namespace_message_lists_are_followed_to_their_content_loop() {
    let template = "{%- macro render_content(content) -%}\
                    {%- if content is string -%}{{ content }}\
                    {%- else -%}{%- for part in content -%}\
                    {%- if part.get('type', '') in ['image', 'image_url'] -%}<|patch|>\
                    {%- elif part.get('type', '') == 'text' -%}{{ part.get('text', '') }}\
                    {%- endif -%}{%- endfor -%}{%- endif -%}{%- endmacro -%}\
                    {%- set ns = namespace(rest=messages) -%}\
                    {%- if messages and messages[0]['role'] == 'system' -%}\
                    {%- set ns.rest = messages[1:] -%}{%- endif -%}\
                    {%- for message in ns.rest -%}\
                    <|start|>{{ message['role'] }}<|message|>{{ render_content(message['content']) }}<|eot|>\
                    {%- endfor -%}";
    assert_eq!(
        detect_chat_template_content_format(template),
        ChatTemplateContentFormat::OpenAI
    );
    let processor = ChatTemplateProcessor::new(template.to_string()).unwrap();
    let messages = [serde_json::json!({"role": "user", "content": [
        {"type": "image"}, {"type": "text", "text": "what is this?"}
    ]})];
    let rendered = processor
        .apply_chat_template(&messages, ChatTemplateParams::default())
        .unwrap();
    assert_eq!(
        rendered,
        "<|start|>user<|message|><|patch|>what is this?<|eot|>"
    );

    // A plain string-content template with the same namespace shape stays string-format.
    let plain = "{%- set ns = namespace(rest=messages) -%}{%- for message in ns.rest -%}\
                 {{ message['content'] }}{%- endfor -%}";
    assert_eq!(
        detect_chat_template_content_format(plain),
        ChatTemplateContentFormat::String
    );
}

/// `{{ x }}` of a list or a dict is Python's repr, the bytes the engine's
/// prompt holds when a template prints a content value its chat utils
/// handed over as parts; a float alone spells as Python's `str` does; a
/// string, an integer and a flag are written as before.
#[test]
fn a_sequence_or_a_map_is_written_as_python_s_repr() {
    let state = ChatTemplateState::new(Some("{{ messages[0].content }}".to_string())).unwrap();
    let render = |content: serde_json::Value| {
        state
            .apply(
                &[serde_json::json!({"role": "user", "content": content})],
                ChatTemplateParams::default(),
            )
            .unwrap()
    };
    assert_eq!(
        render(serde_json::json!([{"type": "text", "text": "Welcome! How can I help?"}])),
        "[{'type': 'text', 'text': 'Welcome! How can I help?'}]"
    );
    // Python's quote choice and escapes (`python3 -c 'print(repr(...))'`).
    assert_eq!(
        render(serde_json::json!([
            {"type": "text", "text": "it's"},
            {"type": "text", "text": "say \"hi\""},
            {"t": "both ' and \""}
        ])),
        r#"[{'type': 'text', 'text': "it's"}, {'type': 'text', 'text': 'say "hi"'}, {'t': 'both \' and "'}]"#
    );
    assert_eq!(
        render(serde_json::json!({
            "a": null, "b": true, "c": 1.0, "d": 1e16, "e": 0.0001, "f": 1e-5,
            "g": "tab\tnl\nbs\\ nbsp\u{a0} zw\u{200b} eé 😀", "h": [1, 2.5, -3, 100.0, 0.001]
        })),
        "{'a': None, 'b': True, 'c': 1.0, 'd': 1e+16, 'e': 0.0001, 'f': 1e-05, \
         'g': 'tab\\tnl\\nbs\\\\ nbsp\\xa0 zw\\u200b eé 😀', 'h': [1, 2.5, -3, 100.0, 0.001]}"
    );
    assert_eq!(render(serde_json::json!([])), "[]");
    assert_eq!(render(serde_json::json!({})), "{}");
    assert_eq!(render(serde_json::json!("plain")), "plain");
    assert_eq!(render(serde_json::json!(2.0)), "2.0");
    // A float printed alone spells as Python's `str` does, like one in a
    // list; an integer as before.
    assert_eq!(render(serde_json::json!(1e-5)), "1e-05");
    assert_eq!(render(serde_json::json!(1e16)), "1e+16");
    assert_eq!(render(serde_json::json!(100.0)), "100.0");
    assert_eq!(render(serde_json::json!(-0.001)), "-0.001");
    assert_eq!(render(serde_json::json!(12)), "12");
    assert_eq!(render(serde_json::json!(false)), "False");
    assert_eq!(render(serde_json::json!(null)), "None");

    // The `string` and `trim` filters start with the same `str`.
    let filtered = ChatTemplateState::new(Some(
        "{{ messages[0].content | string }}|{{ messages[0].content | trim }}|\
         {{ ' x ' | trim }}|{{ 'ab' | trim('a') }}|{{ 7 | string }}|{{ 0.00001 | string }}"
            .to_string(),
    ))
    .unwrap();
    let rendered = filtered
        .apply(
            &[serde_json::json!({"role": "user", "content": [{"type": "text", "text": "Hi"}]})],
            ChatTemplateParams::default(),
        )
        .unwrap();
    assert_eq!(
        rendered,
        "[{'type': 'text', 'text': 'Hi'}]|[{'type': 'text', 'text': 'Hi'}]|x|b|7|1e-05"
    );
}

/// The string filters Jinja2 starts with `str(value)` write a list or a
/// dict as Python does, like `string` and `trim`: `join` of every item
/// (or of an attribute of each), `replace` (with a count), `upper`,
/// `lower`, `capitalize`, `title` (a word-final sigma and a `\x1c`
/// separator as Python has them); a string and an integer are untouched.
#[test]
fn the_string_filters_start_with_python_s_str() {
    let state = ChatTemplateState::new(Some(
        "{{ messages[0].content | join(' + ') }}|\
         {{ messages[0].content | replace('text', 'T') }}|\
         {{ messages[0].content | upper }}|{{ messages[0].content[0] | lower }}|\
         {{ ['a', 'b'] | join(', ') }}|{{ 'Ab' | upper }}|{{ 7 | lower }}|\
         {{ 1.5 | replace('.', ',') }}|{{ 'x.y' | replace('.', '') }}|\
         {{ messages[0].content | capitalize }}|{{ messages[0].content | title }}|\
         {{ \"get_weather don't\" | title }}|\
         {{ messages[1].content | title }}|{{ messages[1].content | capitalize }}|\
         {{ 'ΑΣ' | title }}{{ 'ΑΣ' | capitalize }}|\
         {{ 'x.y.z' | replace('.', '-', 1) }}|{{ messages[0].content | join(', ', attribute='text') }}"
            .to_string(),
    ))
    .unwrap();
    let rendered = state
        .apply(
            &[
                serde_json::json!({"role": "user", "content": [
                    {"type": "text", "text": "Hi"},
                    {"type": "text", "text": "Yo"}
                ]}),
                serde_json::json!({"role": "user", "content": "a\u{1c}b ΟΔΟΣ ΚΑΙ"}),
            ],
            ChatTemplateParams::default(),
        )
        .unwrap();
    assert_eq!(
        rendered,
        "{'type': 'text', 'text': 'Hi'} + {'type': 'text', 'text': 'Yo'}|\
         [{'type': 'T', 'T': 'Hi'}, {'type': 'T', 'T': 'Yo'}]|\
         [{'TYPE': 'TEXT', 'TEXT': 'HI'}, {'TYPE': 'TEXT', 'TEXT': 'YO'}]|\
         {'type': 'text', 'text': 'hi'}|a, b|AB|7|1,5|xy|\
         [{'type': 'text', 'text': 'hi'}, {'type': 'text', 'text': 'yo'}]|\
         [{'type': 'text', 'text': 'hi'}, {'type': 'text', 'text': 'yo'}]|\
         Get_weather Don't|A\u{1c}B Οδος Και|A\u{1c}b οδος και|ΑσΑς|x-y.z|Hi, Yo"
    );
}

/// A filter call without keyword arguments takes its defaults without
/// reading any (the engine records every read in a set it allocates per
/// call); a call with a keyword the filter does not know still raises
/// the engine's own error, and so does a splat with a non-string key
/// (the key `args()` does not list), for `tojson` and for `join`.
#[test]
fn a_filter_call_with_an_unknown_keyword_still_raises_the_engine_s_error() {
    let messages = [serde_json::json!({"role": "user", "content": "Hi"})];
    let tools = vec![serde_json::json!({"type": "function", "function": {"name": "f"}})];
    for (template, expected) in [
        (
            "{{ tools | tojson(bogus=1) }}",
            "unknown keyword argument 'bogus'",
        ),
        (
            "{{ ['a', 'b'] | join(', ', bogus=1) }}",
            "unknown keyword argument 'bogus'",
        ),
        (
            "{{ tools | tojson(**{1: 2}) }}",
            "non string keys passed to kwargs",
        ),
        (
            "{{ ['a', 'b'] | join(', ', **{1: 2}) }}",
            "non string keys passed to kwargs",
        ),
    ] {
        let state = ChatTemplateState::new(Some(template.to_string())).unwrap();
        let params = ChatTemplateParams {
            tools: Some(&tools),
            ..Default::default()
        };
        let error = state.apply(&messages, params).unwrap_err().to_string();
        assert!(error.contains(expected), "{template}: {error}");
    }
    let state = ChatTemplateState::new(Some(
        "{{ tools | tojson }}|{{ ['a', 'b'] | join(', ') }}".to_string(),
    ))
    .unwrap();
    let params = ChatTemplateParams {
        tools: Some(&tools),
        ..Default::default()
    };
    assert_eq!(
        state.apply(&messages, params).unwrap(),
        "[{\"type\": \"function\", \"function\": {\"name\": \"f\"}}]|a, b"
    );
}

/// The case of the record: a template that loops over content somewhere
/// (the openai content format) and prints `message.content` elsewhere
/// gets a string content as a one-item part list, and prints it the way
/// the engine's prompt holds it.
#[test]
fn a_parts_list_a_template_prints_comes_out_as_the_engine_writes_it() {
    let template = "{%- for m in messages %}\n{%- if m.role == 'system' %}<|system|>\n{{ m.content }}\
                    {%- else %}<|{{ m.role }}|>\n{%- for part in m.content %}{{ part.text }}{%- endfor %}\
                    {%- endif %}{%- endfor %}";
    let state = ChatTemplateState::new(Some(template.to_string())).unwrap();
    assert_eq!(state.content_format(), ChatTemplateContentFormat::OpenAI);
    let rendered = state
        .apply(
            &[
                serde_json::json!({"role": "system", "content": "You are a terse assistant."}),
                serde_json::json!({"role": "user", "content": "Hello."}),
            ],
            ChatTemplateParams::default(),
        )
        .unwrap();
    assert_eq!(
        rendered,
        "<|system|>\n[{'type': 'text', 'text': 'You are a terse assistant.'}]<|user|>Hello."
    );
}

/// A template of the openai content format gets a tool result of text parts
/// alone as one text, its parts joined by a newline, as the engine hands it;
/// a tool result with a part of another kind keeps its parts.
#[test]
fn a_tool_result_of_text_parts_reaches_a_parts_template_as_one_text() {
    let template = "{%- for m in messages %}<|{{ m.role }}|>\
                    {%- if m.content is string %}{{ m.content }}\
                    {%- else %}{%- for part in m.content %}[{{ part.type }}]\
                    {%- if part.type == 'text' %}{{ part.text }}{%- endif %}{%- endfor %}\
                    {%- endif %}{%- endfor %}";
    let state = ChatTemplateState::new(Some(template.to_string())).unwrap();
    assert_eq!(state.content_format(), ChatTemplateContentFormat::OpenAI);
    let render = |content: JsonValue| {
        state
            .apply(
                &[serde_json::json!({"role": "tool", "tool_call_id": "c1", "content": content})],
                ChatTemplateParams::default(),
            )
            .unwrap()
    };
    assert_eq!(
        render(serde_json::json!([
            {"type": "text", "text": "Sunny, "},
            {"type": "text", "text": "21 C"}
        ])),
        "<|tool|>Sunny, \n21 C"
    );
    assert_eq!(
        render(serde_json::json!([
            {"type": "text", "text": "chart"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}
        ])),
        "<|tool|>[text]chart[image_url]"
    );
}

fn reset_small_map_counts() {
    crate::small_map::LINEAR_LOOKUPS.with(|n| n.set(0));
    crate::small_map::HASHED_LOOKUPS.with(|n| n.set(0));
}

fn small_map_counts() -> (usize, usize) {
    (
        crate::small_map::LINEAR_LOOKUPS.with(std::cell::Cell::get),
        crate::small_map::HASHED_LOOKUPS.with(std::cell::Cell::get),
    )
}

fn padded_map(
    width: usize,
    pos: usize,
    targets: &[(&str, JsonValue)],
) -> serde_json::Map<String, JsonValue> {
    let pad = width.saturating_sub(targets.len());
    let before = match pos {
        0 => 0,
        1 => pad / 2,
        _ => pad,
    };
    let mut map = serde_json::Map::with_capacity(width);
    for i in 0..before {
        map.insert(format!("pad{i:02}"), serde_json::json!(i));
    }
    for (k, v) in targets {
        map.insert((*k).to_string(), v.clone());
    }
    for i in before..pad {
        map.insert(format!("pad{i:02}"), serde_json::json!(i));
    }
    map
}

#[test]
fn small_map_get_matches_whole_keys_only() {
    let mut empty = serde_json::Map::new();
    reset_small_map_counts();
    assert_eq!(small_map_get(&empty, "role"), None);
    assert_eq!(small_map_get_mut(&mut empty, "role"), None);
    assert_eq!(small_map_counts(), (2, 0));

    let mut lookalikes = serde_json::Map::new();
    lookalikes.insert("role ".to_string(), serde_json::json!("tool"));
    lookalikes.insert("roles".to_string(), serde_json::json!("tool"));
    lookalikes.insert("Role".to_string(), serde_json::json!("tool"));
    lookalikes.insert(format!("role{}", marks::START), serde_json::json!("tool"));
    lookalikes.insert(format!("role{}", marks::END), serde_json::json!("tool"));
    lookalikes.insert("rol".to_string(), serde_json::json!("tool"));
    assert_eq!(small_map_get(&lookalikes, "role"), None);
    assert_eq!(small_map_get_mut(&mut lookalikes, "role"), None);

    let mut two_fields = serde_json::Map::new();
    two_fields.insert("role".to_string(), serde_json::json!("user"));
    two_fields.insert("content".to_string(), serde_json::json!("hello"));
    assert_eq!(
        small_map_get(&two_fields, "content").and_then(JsonValue::as_str),
        Some("hello")
    );
    let first_slot = small_map_get_mut(&mut two_fields, "role").unwrap();
    assert_eq!(first_slot.as_str(), Some("user"));
    *first_slot = serde_json::json!("assistant");
    let last_slot = small_map_get_mut(&mut two_fields, "content").unwrap();
    assert_eq!(last_slot.as_str(), Some("hello"));
    *last_slot = serde_json::json!("updated");
    assert_eq!(
        small_map_get(&two_fields, "role").and_then(JsonValue::as_str),
        Some("assistant")
    );
    assert_eq!(
        small_map_get(&two_fields, "content").and_then(JsonValue::as_str),
        Some("updated")
    );

    let parsed: JsonValue =
        serde_json::from_str(r#"{"role":"user","role":"developer","content":"x"}"#).unwrap();
    let parsed_map = parsed.as_object().unwrap();
    assert_eq!(parsed_map.len(), 2);
    assert_eq!(
        small_map_get(parsed_map, "role").and_then(JsonValue::as_str),
        Some("developer")
    );
}

#[test]
fn small_map_lookup_threshold_pins_linear_and_hashed_paths() {
    assert_eq!(MESSAGE_PRESCAN_LINEAR_MAX, 16);

    for (width, expect_linear) in [
        (0usize, true),
        (15usize, true),
        (16usize, true),
        (17usize, false),
    ] {
        if width == 0 {
            let mut empty = serde_json::Map::new();
            reset_small_map_counts();
            assert_eq!(small_map_get(&empty, "content"), None, "width=0 get");
            assert_eq!(
                small_map_get_mut(&mut empty, "content"),
                None,
                "width=0 get_mut"
            );
            assert_eq!(small_map_counts(), (2, 0), "width=0 counts");
            continue;
        }
        for pos in 0..3 {
            let expected = format!("v{width}_{pos}");
            let mut map = padded_map(
                width,
                pos,
                &[
                    ("role", serde_json::json!("user")),
                    ("content", serde_json::json!(expected)),
                ],
            );

            reset_small_map_counts();
            assert_eq!(
                small_map_get(&map, "content").and_then(JsonValue::as_str),
                Some(expected.as_str()),
                "width={width} pos={pos} get hit"
            );
            assert_eq!(
                small_map_get(&map, "missing"),
                None,
                "width={width} pos={pos} get miss"
            );
            assert_eq!(
                small_map_counts(),
                if expect_linear { (2, 0) } else { (0, 2) },
                "width={width} pos={pos} expect_linear={expect_linear} get counts"
            );

            reset_small_map_counts();
            let updated = format!("u{width}_{pos}");
            let slot = small_map_get_mut(&mut map, "content")
                .unwrap_or_else(|| panic!("width={width} pos={pos} get_mut missing content"));
            assert_eq!(
                slot.as_str(),
                Some(expected.as_str()),
                "width={width} pos={pos} get_mut value"
            );
            *slot = serde_json::json!(updated);
            assert_eq!(
                small_map_get_mut(&mut map, "missing"),
                None,
                "width={width} pos={pos} get_mut miss"
            );
            assert_eq!(
                small_map_counts(),
                if expect_linear { (2, 0) } else { (0, 2) },
                "width={width} pos={pos} expect_linear={expect_linear} get_mut counts"
            );
            assert_eq!(
                map.get("content").and_then(JsonValue::as_str),
                Some(updated.as_str()),
                "width={width} pos={pos} mutated slot"
            );
            assert_eq!(
                map.get("role").and_then(JsonValue::as_str),
                Some("user"),
                "width={width} pos={pos} preserved role"
            );
        }
    }
}

#[test]
fn needs_text_part_wrap_handles_non_objects_wrong_types_and_wide_messages() {
    for non_obj in [
        JsonValue::Null,
        serde_json::json!("plain"),
        serde_json::json!(42),
        serde_json::json!(["a"]),
    ] {
        assert!(
            !needs_text_part_wrap(&non_obj),
            "non_obj={non_obj:?} must not wrap"
        );
    }

    assert!(!needs_text_part_wrap(
        &serde_json::json!({"role": "tool", "content": "user"})
    ));
    assert!(needs_text_part_wrap(
        &serde_json::json!({"role": "user", "content": "tool"})
    ));
    assert!(needs_text_part_wrap(
        &serde_json::json!({"role": 123, "content": "ok"})
    ));
    assert!(!needs_text_part_wrap(
        &serde_json::json!({"role": 123, "content": [{"type": "text", "text": "a"}]})
    ));
    assert!(!needs_text_part_wrap(
        &serde_json::json!({"role": "user", "content": 99})
    ));
    assert!(!needs_text_part_wrap(
        &serde_json::json!({"role": "tool", "content": [{"type": 1, "text": "a"}]})
    ));
    assert!(!needs_text_part_wrap(
        &serde_json::json!({"role": "tool", "content": [{"type": "thinking", "text": "a"}]})
    ));
    assert!(!needs_text_part_wrap(
        &serde_json::json!({"role": "tool", "content": [{"type": "text", "text": 1}]})
    ));
    assert!(!needs_text_part_wrap(
        &serde_json::json!({"role": "tool", "content": ["raw"]})
    ));

    for (width, expect_linear) in [
        (MESSAGE_PRESCAN_LINEAR_MAX, true),
        (MESSAGE_PRESCAN_LINEAR_MAX + 1, false),
    ] {
        let part1 = JsonValue::Object(padded_map(
            width,
            0,
            &[
                ("type", serde_json::json!("text")),
                ("text", serde_json::json!("joined1")),
            ],
        ));
        let part2 = JsonValue::Object(padded_map(
            width,
            2,
            &[
                ("type", serde_json::json!("text")),
                ("text", serde_json::json!("joined2")),
            ],
        ));
        let non_text_part = JsonValue::Object(padded_map(
            width,
            1,
            &[
                ("type", serde_json::json!("thinking")),
                ("text", serde_json::json!("skip")),
            ],
        ));

        let neg_non_text = JsonValue::Object(padded_map(
            width,
            0,
            &[
                ("role", serde_json::json!("tool")),
                ("content", JsonValue::Array(vec![non_text_part])),
            ],
        ));
        let neg_tool_str = JsonValue::Object(padded_map(
            width,
            1,
            &[
                ("role", serde_json::json!("tool")),
                ("content", serde_json::json!("plain")),
            ],
        ));
        let neg_user_parts = JsonValue::Object(padded_map(
            width,
            2,
            &[
                ("role", serde_json::json!("user")),
                ("content", JsonValue::Array(vec![part1.clone()])),
            ],
        ));

        reset_small_map_counts();
        assert!(
            !needs_text_part_wrap(&neg_non_text),
            "width={width} non-text tool part must not wrap"
        );
        assert!(
            !needs_text_part_wrap(&neg_tool_str),
            "width={width} tool string must not wrap"
        );
        assert!(
            !needs_text_part_wrap(&neg_user_parts),
            "width={width} user parts must not wrap"
        );
        assert_eq!(
            small_map_counts(),
            if expect_linear { (7, 0) } else { (0, 7) },
            "width={width} expect_linear={expect_linear} negative scan counts"
        );

        let mut msgs = vec![
            JsonValue::Object(padded_map(
                width,
                0,
                &[
                    ("content", serde_json::json!("hi")),
                    ("role", serde_json::json!("user")),
                ],
            )),
            JsonValue::Object(padded_map(
                width,
                2,
                &[
                    ("role", serde_json::json!("tool")),
                    ("content", JsonValue::Array(vec![part1, part2])),
                ],
            )),
            JsonValue::Null,
        ];

        reset_small_map_counts();
        assert!(
            needs_text_part_wrap(&msgs[0]),
            "width={width} user string must wrap"
        );
        assert_eq!(
            small_map_counts(),
            if expect_linear { (2, 0) } else { (0, 2) },
            "width={width} user needs_text_part_wrap counts"
        );

        reset_small_map_counts();
        assert!(
            needs_text_part_wrap(&msgs[1]),
            "width={width} tool text parts must wrap"
        );
        assert_eq!(
            small_map_counts(),
            if expect_linear { (6, 0) } else { (0, 6) },
            "width={width} tool needs_text_part_wrap counts"
        );

        reset_small_map_counts();
        wrap_string_content_in_place(&mut msgs);
        assert_eq!(
            small_map_counts(),
            if expect_linear { (12, 0) } else { (0, 12) },
            "width={width} wrap_string_content_in_place counts"
        );
        assert_eq!(
            msgs[0].get("content"),
            Some(&serde_json::json!([{"type": "text", "text": "hi"}])),
            "width={width} wrapped user content"
        );
        assert_eq!(
            msgs[1].get("content"),
            Some(&serde_json::json!("joined1\njoined2")),
            "width={width} joined tool parts"
        );
        assert_eq!(msgs[2], JsonValue::Null, "width={width} null preserved");
    }
}

#[test]
fn small_map_and_scanners_match_map_get_across_widths_and_positions() {
    let ref_needs_wrap = |msg: &JsonValue| -> bool {
        let tool = msg.get("role").and_then(JsonValue::as_str) == Some("tool");
        match msg.get("content") {
            Some(JsonValue::String(_)) => !tool,
            Some(JsonValue::Array(parts)) => {
                tool && parts.iter().all(|p| {
                    p.get("type").and_then(JsonValue::as_str) == Some("text")
                        && p.get("text").is_some_and(JsonValue::is_string)
                })
            }
            _ => false,
        }
    };

    for width in 0..=24 {
        let expect_linear = width <= MESSAGE_PRESCAN_LINEAR_MAX;
        for pos in 0..3 {
            let mut map = if width == 0 {
                serde_json::Map::new()
            } else {
                padded_map(
                    width,
                    pos,
                    &[("target", serde_json::json!(width * 10 + pos))],
                )
            };
            reset_small_map_counts();
            assert_eq!(
                small_map_get(&map, "target"),
                map.get("target"),
                "width={width} pos={pos} get parity"
            );
            assert_eq!(
                small_map_get(&map, "absent"),
                map.get("absent"),
                "width={width} pos={pos} miss parity"
            );
            assert_eq!(
                small_map_counts(),
                if expect_linear { (2, 0) } else { (0, 2) },
                "width={width} pos={pos} oracle get counts"
            );

            let expected_mut = map.get("target").cloned();
            reset_small_map_counts();
            assert_eq!(
                small_map_get_mut(&mut map, "target").cloned(),
                expected_mut,
                "width={width} pos={pos} get_mut parity"
            );
            assert_eq!(
                small_map_counts(),
                if expect_linear { (1, 0) } else { (0, 1) },
                "width={width} pos={pos} oracle get_mut counts"
            );

            if width >= 2 {
                for (role, content) in [
                    ("user", serde_json::json!("hi")),
                    ("tool", serde_json::json!("hi")),
                    ("tool", serde_json::json!([{"type": "text", "text": "ok"}])),
                    ("tool", serde_json::json!([{"type": "image", "text": "no"}])),
                ] {
                    let msg = JsonValue::Object(padded_map(
                        width,
                        pos,
                        &[("role", serde_json::json!(role)), ("content", content)],
                    ));
                    assert_eq!(
                        needs_text_part_wrap(&msg),
                        ref_needs_wrap(&msg),
                        "width={width} pos={pos} role={role} scanner parity"
                    );
                }
            }
        }
    }
}

/// A configuration that ships its templates as a named list is read as
/// transformers reads it: `default` renders a plain request, `tool_use`
/// one that declares tools; a string stays the one template; a replacement
/// template drops the pair.
#[test]
fn a_named_template_list_renders_tool_use_for_a_request_with_tools() {
    let config = serde_json::json!([
        {"name": "default", "template": "default:{{ messages | length }}"},
        {"name": "tool_use", "template": "tool_use:{{ tools | length }}"}
    ]);
    let templates = ConfigChatTemplates::read(Some(&config));
    assert_eq!(
        templates,
        ConfigChatTemplates {
            default: Some("default:{{ messages | length }}".to_string()),
            tool_use: Some("tool_use:{{ tools | length }}".to_string()),
        }
    );
    let mut state = ChatTemplateState::from_config(templates).unwrap();
    let messages = [serde_json::json!({"role": "user", "content": "Hi"})];
    let tools = [serde_json::json!({"type": "function", "function": {"name": "f"}})];
    let with_tools = ChatTemplateParams {
        tools: Some(&tools),
        ..Default::default()
    };
    assert_eq!(
        state
            .apply(&messages, ChatTemplateParams::default())
            .unwrap(),
        "default:1"
    );
    assert_eq!(state.apply(&messages, with_tools).unwrap(), "tool_use:1");

    state.set("alone:{{ tools is none }}".to_string()).unwrap();
    let with_tools = ChatTemplateParams {
        tools: Some(&tools),
        ..Default::default()
    };
    assert_eq!(state.apply(&messages, with_tools).unwrap(), "alone:False");

    assert_eq!(
        ConfigChatTemplates::read(Some(&serde_json::json!("one"))),
        ConfigChatTemplates {
            default: Some("one".to_string()),
            tool_use: None,
        }
    );
    assert!(!ConfigChatTemplates::read(Some(&serde_json::json!({"name": "default"}))).is_some());
    assert!(!ConfigChatTemplates::read(None).is_some());
}

/// A tool set converted once renders as the values it was made of, with
/// and without a continued final message; one made of other values is not
/// read, and the render converts the values it was given.
#[test]
fn prepared_tools_render_as_the_values_they_were_made_of() {
    let state = ChatTemplateState::new(Some(
        "{% for tool in tools %}{{ tool | tojson }};{% endfor %}{{ tools | length }}:\
         {% for message in messages %}{{ message['content'] }}{% endfor %}"
            .to_string(),
    ))
    .unwrap();
    let messages = [
        serde_json::json!({"role": "user", "content": "Hi"}),
        serde_json::json!({"role": "assistant", "content": "The answer is"}),
    ];
    let tools = vec![
        serde_json::json!({"type": "function", "function": {"name": "f", "description": "first",
            "parameters": {"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]}}}),
        serde_json::json!({"type": "function", "function": {"name": "g", "parameters": {}}}),
    ];
    let prepared = PreparedTools::new(tools.clone());
    assert_eq!(prepared.tools(), tools.as_slice());
    fn params<'a>(
        tools: &'a [serde_json::Value],
        prepared_tools: Option<&'a PreparedTools>,
        continue_final_message: bool,
    ) -> ChatTemplateParams<'a> {
        ChatTemplateParams {
            tools: Some(tools),
            prepared_tools,
            add_generation_prompt: !continue_final_message,
            continue_final_message,
            ..Default::default()
        }
    }
    for continued in [false, true] {
        let plain = state
            .apply(&messages, params(&tools, None, continued))
            .unwrap();
        assert!(plain.contains("\"name\": \"f\""), "{plain}");
        assert_eq!(
            state
                .apply(
                    &messages,
                    params(prepared.tools(), Some(&prepared), continued)
                )
                .unwrap(),
            plain,
            "the prepared value renders as the values it was made of"
        );
        let others = [serde_json::json!({"type": "function", "function": {"name": "h"}})];
        let mismatched = state
            .apply(&messages, params(&others, Some(&prepared), continued))
            .unwrap();
        assert_eq!(
            mismatched,
            state
                .apply(&messages, params(&others, None, continued))
                .unwrap(),
            "a prepared value made of other tools is not read"
        );
        assert_ne!(mismatched, plain);
    }
}

/// Every way a template reads a tool of a prepared value answers as the
/// plain map does, on the first render (the texts are written and kept)
/// and on the second (the texts are read); the kept texts are one per
/// argument set of the filter, none for `sort_keys` or a depth > 2 sub-value.
#[test]
fn a_prepared_tool_reads_as_its_map_and_keeps_its_tojson_text_per_argument_set() {
    let state = ChatTemplateState::new(Some(
        "{% for tool in tools %}{{ tool | tojson }}|{{ tool | tojson(indent=4) }}|\
         {{ tool | tojson(ensure_ascii=True) }}|{{ tool | tojson(sort_keys=True) }}|\
         {{ tool | tojson(separators=(',', ':')) }}|{{ tool.function | tojson }}|\
         {{ tool.function.parameters.properties | tojson(indent=2) }}|{{ tool | length }}|\
         {{ tool is mapping }}|{% for k, v in tool | items %}{{ k }}={{ v }};{% endfor %}|\
         {% for k in tool %}{{ k }},{% endfor %}|{{ tool.get('type') }}|{{ tool.keys() | list }}|\
         {{ tool.items() | list }}|{{ 'function' in tool }}|{{ tool == tools[0] }}|\
         {{ tool != tools[1] }}|{{ tool }}|{{ tool | string }}|{{ tool | pprint }}|\
         {{ tool | dictsort | list }}|{% if tool %}truthy{% endif %}|{{ tool['type'] }}\n\
         {% endfor %}{{ tools | tojson }}|{{ tools | tojson(indent=2) }}|{{ tools | length }}|\
         {{ tools[1] | tojson }}|{{ tools | map(attribute='function.name') | list }}|\
         {{ tools | selectattr('function.name', 'eq', 'g') | list | length }}|\
         {{ tools is sequence }}|{{ tools[0] in tools }}"
            .to_string(),
    ))
    .unwrap();
    let messages = [serde_json::json!({"role": "user", "content": "Hi"})];
    let tools = vec![
        serde_json::json!({"type": "function", "function": {"name": "f",
            "description": "naïve résumé 日本 \"quoted\" <tag> & more",
            "parameters": {"type": "object", "properties": {
                "q": {"type": "string", "enum": ["a", "b"]},
                "n": {"type": "integer", "minimum": 1, "maximum": 100},
                "nested": {"type": "object", "properties": {"deep": {"type": "array", "items": {"type": "string"}}}}},
                "required": ["q"], "additionalProperties": false}}}),
        serde_json::json!({"type": "function", "function": {"name": "g", "parameters": {}}}),
    ];
    let params = |tools: &'static [serde_json::Value], prepared: Option<&'static PreparedTools>| {
        ChatTemplateParams {
            tools: Some(tools),
            prepared_tools: prepared,
            add_generation_prompt: true,
            ..Default::default()
        }
    };
    let tools: &'static [serde_json::Value] = Box::leak(tools.into_boxed_slice());
    let prepared: &'static PreparedTools = Box::leak(Box::new(PreparedTools::new(tools.to_vec())));
    let plain = state.apply(&messages, params(tools, None)).unwrap();
    assert!(
        plain.contains("naïve résumé 日本") && plain.contains("\\u65e5\\u672c"),
        "{plain}"
    );
    let budget = compact_json_len(tools) * KEPT_TOJSON_TEXTS_PER_TOOL;
    assert_eq!(prepared.kept_tojson_texts(), vec![0, 0]);
    let first = state
        .apply(&messages, params(prepared.tools(), Some(prepared)))
        .unwrap();
    assert_eq!(
        first, plain,
        "the first render writes the texts and keeps them"
    );
    let after_first = prepared.kept_tojson_texts();
    assert_eq!(after_first, vec![KEPT_TOJSON_TEXTS_PER_TOOL; 2]);
    let charged = prepared.kept_charged_tojson_bytes();
    assert!(charged > 0 && charged <= budget);
    assert_eq!(charged, prepared.used_tojson_bytes());
    let second = state
        .apply(&messages, params(prepared.tools(), Some(prepared)))
        .unwrap();
    assert_eq!(second, plain, "the second render reads the kept texts");
    assert_eq!(prepared.kept_tojson_texts(), after_first);
}

/// A tool keeps up to `KEPT_TOJSON_TEXTS_PER_TOOL` distinct argument sets;
/// extra forms render live with identical bytes without growing the list cache.
#[test]
fn a_prepared_tool_keeps_a_bounded_number_of_tojson_texts() {
    let state = ChatTemplateState::new(Some(
        "{% for tool in tools %}{{ tool | tojson(indent=1) }}{{ tool | tojson(indent=2) }}\
         {{ tool | tojson(indent=3) }}{{ tool | tojson(indent=5) }}{{ tool | tojson(indent=6) }}\
         {{ tool | tojson(indent=1) }}{{ tool | tojson }}{% endfor %}"
            .to_string(),
    ))
    .unwrap();
    let messages = [serde_json::json!({"role": "user", "content": "Hi"})];
    let tools = vec![
        serde_json::json!({"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}),
    ];
    let budget = compact_json_len(&tools) * KEPT_TOJSON_TEXTS_PER_TOOL;
    let prepared = PreparedTools::new(tools.clone());
    let plain = state
        .apply(
            &messages,
            ChatTemplateParams {
                tools: Some(&tools),
                ..Default::default()
            },
        )
        .unwrap();
    for _ in 0..2 {
        let kept = state
            .apply(
                &messages,
                ChatTemplateParams {
                    tools: Some(prepared.tools()),
                    prepared_tools: Some(&prepared),
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(kept, plain);
        assert_eq!(
            prepared.kept_tojson_texts(),
            vec![KEPT_TOJSON_TEXTS_PER_TOOL]
        );
        assert_eq!(prepared.kept_added_tojson_bytes(), 0);
        assert_eq!(prepared.kept_tool_key_bytes(), 1 + 2 + 3 + 5);
        assert!(prepared.kept_charged_tojson_bytes() <= budget);
        assert_eq!(
            prepared.kept_charged_tojson_bytes(),
            prepared.used_tojson_bytes()
        );
    }
}

/// A tool that is not a map (nothing to keep a text for) is the plain
/// value, and a prepared set holding one renders as the values do.
#[test]
fn a_prepared_tool_that_is_not_a_map_is_the_plain_value() {
    let state = ChatTemplateState::new(Some(
        "{% for tool in tools %}{{ tool | tojson }}|{{ tool }}|{% endfor %}{{ tools | tojson }}"
            .to_string(),
    ))
    .unwrap();
    let messages = [serde_json::json!({"role": "user", "content": "Hi"})];
    let tools = vec![
        serde_json::json!("not a map"),
        serde_json::json!(["a", {"b": 1}]),
        serde_json::json!({"type": "function", "function": {"name": "f"}}),
    ];
    let prepared = PreparedTools::new(tools.clone());
    let plain = state
        .apply(
            &messages,
            ChatTemplateParams {
                tools: Some(&tools),
                ..Default::default()
            },
        )
        .unwrap();
    let kept = state
        .apply(
            &messages,
            ChatTemplateParams {
                tools: Some(prepared.tools()),
                prepared_tools: Some(&prepared),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(kept, plain);
    assert_eq!(prepared.kept_tojson_texts(), vec![0, 0, 1]);
}

/// The key-sorted form of a prepared set is the tools with every map's
/// keys sorted at every depth (lists keep their order, a tool that is not
/// a map is as it was), made once and kept; a render with it is the
/// render of the sorted values, with their own kept `tojson` texts.
#[test]
fn a_prepared_set_keeps_its_key_sorted_form_once() {
    let state = ChatTemplateState::new(Some(
        "[{% for tool in tools %}{{ tool | tojson(separators=(',', ':')) }}\
         {% if not loop.last %},{% endif %}{% endfor %}]"
            .to_string(),
    ))
    .unwrap();
    let messages = [serde_json::json!({"role": "user", "content": "Hi"})];
    let tools = vec![
        serde_json::json!({"type": "function", "function": {"name": "f", "description": "d",
            "parameters": {"type": "object", "properties": {
                "b": {"type": "string"}, "a": {"enum": ["z", "a"], "type": "string"}},
                "required": ["b", "a"]}}}),
        serde_json::json!("not a map"),
    ];
    let prepared = PreparedTools::new(tools.clone());
    let sorted = prepared.key_sorted();
    assert!(std::ptr::eq(sorted, prepared.key_sorted()), "made once");
    let sorted_text = concat!(
        r#"[{"function":{"description":"d","name":"f","parameters":{"properties":"#,
        r#"{"a":{"enum":["z","a"],"type":"string"},"b":{"type":"string"}},"#,
        r#""required":["b","a"],"type":"object"}},"type":"function"},"not a map"]"#
    );
    assert_eq!(serde_json::to_string(sorted.tools()).unwrap(), sorted_text);
    assert_eq!(
        serde_json::to_string(PreparedTools::key_sorted_of(&tools).tools()).unwrap(),
        sorted_text
    );
    let render = |tools: &[serde_json::Value], prepared: Option<&PreparedTools>| {
        state
            .apply(
                &messages,
                ChatTemplateParams {
                    tools: Some(tools),
                    prepared_tools: prepared,
                    ..Default::default()
                },
            )
            .unwrap()
    };
    assert_eq!(render(sorted.tools(), Some(sorted)), sorted_text);
    assert_eq!(sorted.kept_tojson_texts(), vec![1, 0]);
    assert_eq!(render(sorted.tools(), Some(sorted)), sorted_text);
    assert_eq!(render(sorted.tools(), None), sorted_text);
    assert!(
        render(prepared.tools(), Some(&prepared)).starts_with(r#"[{"type":"function","#),
        "the plain form is as it was"
    );
    assert_eq!(prepared.kept_tojson_texts(), vec![1, 0]);
}

impl PreparedTools {
    fn kept_list_tojson_texts(&self) -> usize {
        self.value
            .downcast_object_ref::<PreparedToolList>()
            .map_or(0, |list| {
                list.cache
                    .texts
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .len()
            })
    }

    fn kept_tojson_bytes(&self) -> usize {
        self.kept_tool_text_bytes() + self.kept_charged_tojson_bytes()
    }

    fn kept_charged_tojson_bytes(&self) -> usize {
        self.kept_added_tojson_bytes() + self.kept_tool_key_bytes()
    }

    fn kept_tool_text_bytes(&self) -> usize {
        let Some(list) = self.value.downcast_object_ref::<PreparedToolList>() else {
            return 0;
        };
        list.items
            .iter()
            .filter_map(|v| v.downcast_object_ref::<PreparedMap>())
            .filter_map(|m| m.cache.as_ref())
            .map(|c| {
                c.texts
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .iter()
                    .map(|(_, v)| v.as_str().map_or(0, str::len))
                    .sum::<usize>()
            })
            .sum()
    }

    fn kept_tool_key_bytes(&self) -> usize {
        let Some(list) = self.value.downcast_object_ref::<PreparedToolList>() else {
            return 0;
        };
        list.items
            .iter()
            .filter_map(|v| v.downcast_object_ref::<PreparedMap>())
            .filter_map(|m| m.cache.as_ref())
            .map(|c| {
                c.texts
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .iter()
                    .map(|(a, _)| option_bytes(a.indent.as_deref(), &a.separators).unwrap())
                    .sum::<usize>()
            })
            .sum()
    }

    fn kept_added_tojson_bytes(&self) -> usize {
        fn sum_nested(val: &Value, depth: u8) -> usize {
            if depth > MAX_CACHED_MAP_DEPTH {
                return 0;
            }
            if let Some(m) = val.downcast_object_ref::<PreparedMap>() {
                let own = if depth > 0 {
                    m.cache.as_ref().map_or(0, PreparedTools::cache_owned_bytes)
                } else {
                    0
                };
                let children: usize = m
                    .entries()
                    .iter()
                    .map(|(_, v)| sum_nested(v, depth + 1))
                    .sum();
                own + children
            } else if val.kind() == ValueKind::Seq {
                val.try_iter()
                    .into_iter()
                    .flatten()
                    .map(|v| sum_nested(&v, depth + 1))
                    .sum()
            } else {
                0
            }
        }
        let Some(list) = self.value.downcast_object_ref::<PreparedToolList>() else {
            return 0;
        };
        Self::cache_owned_bytes(&list.cache)
            + list.items.iter().map(|v| sum_nested(v, 0)).sum::<usize>()
    }

    fn cache_owned_bytes(c: &TojsonCache) -> usize {
        c.texts
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .map(|(a, v)| {
                option_bytes(a.indent.as_deref(), &a.separators).unwrap()
                    + v.as_str().map_or(0, str::len)
            })
            .sum()
    }

    fn used_tojson_bytes(&self) -> usize {
        self.budget.used.load(Ordering::Relaxed)
    }

    fn remaining_tojson_budget(&self) -> usize {
        let limit = self.budget.exact_limit_opt().unwrap_or_else(|| {
            compact_json_len(&self.budget.tools).saturating_mul(KEPT_TOJSON_TEXTS_PER_TOOL)
        });
        limit.saturating_sub(self.budget.used.load(Ordering::Relaxed))
    }

    fn budget_sized(&self) -> bool {
        self.budget.exact_limit_opt().is_some()
    }

    /// Whether any sizing pass ran: the `min_json_len` walk or the exact one.
    fn budget_touched(&self) -> bool {
        self.budget.limit.load(Ordering::Relaxed) != 0
    }
}

/// Whole-list, top-level tool, and shallow nested `tojson` caches match live
/// output across indents, deeper uncached maps, `sort_keys`, and mutated copies.
#[test]
fn prepared_tools_tojson_cache_matches_live_for_list_tools_and_mutations() {
    let tools = vec![
        serde_json::json!({
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "emoji \u{1F600} search",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "z_key": {"type": "string", "description": "last"},
                        "a_key": {"type": "integer", "description": "first"}
                    },
                    "required": ["z_key"]
                }
            }
        }),
        serde_json::json!({
            "type": "function",
            "function": {
                "name": "ping",
                "description": "health check",
                "parameters": {"type": "object", "properties": {}}
            }
        }),
    ];
    let messages = [serde_json::json!({"role": "user", "content": "Hi"})];
    let store_calls = || TOJSON_STORE_CALLS.with(std::cell::Cell::get);

    // Prove real cache reuse: list/tool populate on render 1 and hit on render 2;
    // nested maps mark on render 1 (0 stores, unsized), populate on 2, hit on 3.
    for (tpl, first_stores, second_stores) in [
        ("{{ tools | tojson }}", 1usize, 0usize),
        ("{% for t in tools %}{{ t | tojson }}{% endfor %}", 2, 0),
        (
            "{% for t in tools %}{{ t.function | tojson }}{% endfor %}",
            0,
            2,
        ),
        (
            "{% for t in tools %}{{ t.function.parameters | tojson }}{% endfor %}",
            0,
            2,
        ),
    ] {
        let prepared = PreparedTools::new(tools.clone());
        let state = ChatTemplateState::new(Some(tpl.to_string())).unwrap();
        let raw = state
            .apply(
                &messages,
                ChatTemplateParams {
                    tools: Some(&tools),
                    ..Default::default()
                },
            )
            .unwrap();
        let before1 = store_calls();
        let first = state
            .apply(
                &messages,
                ChatTemplateParams {
                    tools: Some(prepared.tools()),
                    prepared_tools: Some(&prepared),
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(first, raw, "first render: {tpl}");
        assert_eq!(store_calls() - before1, first_stores, "first render: {tpl}");
        if first_stores == 0 {
            assert!(!prepared.budget_touched(), "first nested use must not size");
            assert_eq!(prepared.used_tojson_bytes(), 0);
        }
        let before2 = store_calls();
        let second = state
            .apply(
                &messages,
                ChatTemplateParams {
                    tools: Some(prepared.tools()),
                    prepared_tools: Some(&prepared),
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(second, raw, "second render: {tpl}");
        assert_eq!(
            store_calls() - before2,
            second_stores,
            "second render: {tpl}"
        );
        let before3 = store_calls();
        let third = state
            .apply(
                &messages,
                ChatTemplateParams {
                    tools: Some(prepared.tools()),
                    prepared_tools: Some(&prepared),
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(third, raw, "third render: {tpl}");
        assert_eq!(
            store_calls() - before3,
            0,
            "third render must hit cache with 0 stores: {tpl}"
        );
    }

    // Verify shallow maps (`tool`, `function`, `parameters`) retain a text after
    // their second use while depth-3 `properties` holds no cache and matches live.
    let nested_prep = PreparedTools::new(tools.clone());
    let nested_tpl = "{% for t in tools %}{{ t | tojson }}|{{ t.function | tojson }}|{{ t.function.parameters | tojson }}|{{ t.function.parameters.properties | tojson }}{% endfor %}";
    let nested_state = ChatTemplateState::new(Some(nested_tpl.to_string())).unwrap();
    let nested_raw = nested_state
        .apply(
            &messages,
            ChatTemplateParams {
                tools: Some(&tools),
                ..Default::default()
            },
        )
        .unwrap();
    let before_n1 = store_calls();
    assert_eq!(
        nested_state
            .apply(
                &messages,
                ChatTemplateParams {
                    tools: Some(nested_prep.tools()),
                    prepared_tools: Some(&nested_prep),
                    ..Default::default()
                },
            )
            .unwrap(),
        nested_raw
    );
    assert_eq!(store_calls() - before_n1, 2);
    let before_n2 = store_calls();
    assert_eq!(
        nested_state
            .apply(
                &messages,
                ChatTemplateParams {
                    tools: Some(nested_prep.tools()),
                    prepared_tools: Some(&nested_prep),
                    ..Default::default()
                },
            )
            .unwrap(),
        nested_raw
    );
    assert_eq!(store_calls() - before_n2, 4);
    let before_n3 = store_calls();
    assert_eq!(
        nested_state
            .apply(
                &messages,
                ChatTemplateParams {
                    tools: Some(nested_prep.tools()),
                    prepared_tools: Some(&nested_prep),
                    ..Default::default()
                },
            )
            .unwrap(),
        nested_raw
    );
    assert_eq!(store_calls() - before_n3, 0);
    assert_eq!(nested_prep.kept_tojson_texts(), vec![1, 1]);
    let tool0 = nested_prep.value.get_item(&Value::from(0)).unwrap();
    let func0 = tool0.get_attr("function").unwrap();
    let params0 = func0.get_attr("parameters").unwrap();
    let props0 = params0.get_attr("properties").unwrap();
    assert_eq!(
        func0
            .downcast_object_ref::<PreparedMap>()
            .unwrap()
            .kept_texts(),
        1
    );
    assert_eq!(
        params0
            .downcast_object_ref::<PreparedMap>()
            .unwrap()
            .kept_texts(),
        1
    );
    assert!(props0
        .downcast_object_ref::<PreparedMap>()
        .unwrap()
        .cache
        .is_none());

    let prepared = PreparedTools::new(tools.clone());
    let templates = [
        "{{ tools | tojson }}",
        "{{ tools | tojson(indent=2) }}",
        "{{ tools | tojson(indent=4) }}",
        "{{ tools | tojson(ensure_ascii=true) }}",
        "{{ tools | tojson(sort_keys=true) }}",
        "{{ (tools[1:]) | tojson }}",
        "{{ (tools + [{'type': 'extra'}]) | tojson }}",
        "{% set copy = dict(tools[0], extra=1) %}{{ copy | tojson }}",
        "{% set ns = namespace(t=dict(tools[0].function, name='changed')) %}{{ ns.t | tojson }}",
    ];
    for tpl in templates {
        let state = ChatTemplateState::new(Some(tpl.to_string())).unwrap();
        let raw = state
            .apply(
                &messages,
                ChatTemplateParams {
                    tools: Some(&tools),
                    ..Default::default()
                },
            )
            .unwrap();
        for _ in 0..2 {
            let cached = state
                .apply(
                    &messages,
                    ChatTemplateParams {
                        tools: Some(prepared.tools()),
                        prepared_tools: Some(&prepared),
                        ..Default::default()
                    },
                )
                .unwrap();
            assert_eq!(cached, raw, "template: {tpl}");
            if tpl.contains("'changed'") {
                assert!(cached.contains("changed"), "mutated copy used cached text");
            }
        }
    }
    assert!(prepared.kept_tojson_bytes() <= compact_json_len(&tools) * KEPT_TOJSON_TEXTS_PER_TOOL);
}

/// Shared byte budget caps retained whole-list texts and owned option keys
/// under concurrent contention while keeping live output exact and len <= 4.
#[test]
fn prepared_tools_shared_byte_budget_caps_list_and_tool_keys_under_race() {
    let messages = [serde_json::json!({"role": "user", "content": "Hi"})];

    // 1. 62 KiB parameter description rendered in 4 formats on list, tool, and
    //    shallow nested maps: list fills most of `budget - reserve`, the first
    //    `parameters` text fits by 11 B, and further nested formats are refused.
    let big_tools = vec![serde_json::json!({
        "type": "function",
        "function": {
            "name": "search",
            "description": "query",
            "parameters": {
                "type": "object",
                "description": "x".repeat(62 * 1024),
                "properties": {"q": {"type": "string"}}
            }
        }
    })];
    let budget = compact_json_len(&big_tools) * KEPT_TOJSON_TEXTS_PER_TOOL;
    let size_before = BUDGET_SIZE_CALLS.with(std::cell::Cell::get);
    let prepared = PreparedTools::new(big_tools.clone());
    assert!(
        !prepared.budget_touched(),
        "PreparedTools::new must not size the byte budget eagerly"
    );
    assert_eq!(
        BUDGET_SIZE_CALLS.with(std::cell::Cell::get) - size_before,
        0
    );
    assert_eq!(prepared.remaining_tojson_budget(), budget);

    let levels = [
        "tools",
        "tools[0]",
        "tools[0].function",
        "tools[0].function.parameters",
    ];
    let formats = [
        "tojson",
        "tojson(ensure_ascii=true)",
        "tojson(separators=[',', ':'])",
        "tojson(indent=2)",
    ];
    for level in levels {
        for fmt in formats {
            let tpl = format!("{{{{ {level} | {fmt} }}}}");
            let state = ChatTemplateState::new(Some(tpl)).unwrap();
            let raw = state
                .apply(
                    &messages,
                    ChatTemplateParams {
                        tools: Some(&big_tools),
                        ..Default::default()
                    },
                )
                .unwrap();
            let got = state
                .apply(
                    &messages,
                    ChatTemplateParams {
                        tools: Some(prepared.tools()),
                        prepared_tools: Some(&prepared),
                        ..Default::default()
                    },
                )
                .unwrap();
            assert_eq!(got, raw, "{level} | {fmt}");
        }
    }
    let kept = prepared.kept_tojson_bytes();
    let charged = prepared.kept_charged_tojson_bytes();
    let added = prepared.kept_added_tojson_bytes();
    let tool_texts = prepared.kept_tool_text_bytes();
    let reserve = big_tools.len() * KEPT_TOJSON_TEXTS_PER_TOOL * RESERVED_TOOL_KEY_BYTES;
    assert!(prepared.budget_sized());
    assert_eq!(
        BUDGET_SIZE_CALLS.with(std::cell::Cell::get) - size_before,
        0,
        "float-free set sizes via lazy min_json_len and compact list without compact_json_len"
    );
    assert!(
        added > 0 && added <= budget.saturating_sub(reserve),
        "added={added} budget={budget} reserve={reserve}"
    );
    assert!(
        charged > 0 && charged <= budget,
        "charged={charged} budget={budget}"
    );
    assert_eq!(charged, prepared.used_tojson_bytes());
    assert_eq!(charged + prepared.remaining_tojson_budget(), budget);
    assert_eq!(kept, tool_texts + charged);

    // 2. 16 threads racing behind a barrier across 200 fresh sets (first-use
    //    marks, second-use stores, and third-use hits) share one capped budget.
    let race_tools = vec![
        serde_json::json!({
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "search query",
                "parameters": {
                    "type": "object",
                    "properties": {"q": {"type": "string", "description": "term"}}
                }
            }
        }),
        serde_json::json!({
            "type": "function",
            "function": {
                "name": "fetch",
                "description": "get url",
                "parameters": {"type": "object", "properties": {"u": {"type": "string"}}}
            }
        }),
    ];
    let race_budget = compact_json_len(&race_tools) * KEPT_TOJSON_TEXTS_PER_TOOL;
    let race_tpls = [
        "{{ tools | tojson }}",
        "{{ tools | tojson(indent=40) }}",
        "{{ tools[0] | tojson(indent=40) }}",
        "{{ tools[0].function | tojson(indent=40) }}",
        "{{ tools[0].function.parameters | tojson(indent=40) }}",
        "{{ tools[1] | tojson(indent=80) }}",
        "{{ tools[1].function | tojson(indent=40) }}",
        "{{ tools[0] | tojson(indent=120) }}",
    ];
    let race_states: Vec<ChatTemplateState> = race_tpls
        .iter()
        .map(|t| ChatTemplateState::new(Some((*t).to_string())).unwrap())
        .collect();
    let race_expected: Vec<String> = race_states
        .iter()
        .map(|st| {
            st.apply(
                &messages,
                ChatTemplateParams {
                    tools: Some(&race_tools),
                    ..Default::default()
                },
            )
            .unwrap()
        })
        .collect();
    let mut max_race_added = 0usize;
    let mut max_race_tool_keys = 0usize;
    for _ in 0..200 {
        let shared = Arc::new(PreparedTools::new(race_tools.clone()));
        assert!(!shared.budget_touched());
        let barrier = Arc::new(std::sync::Barrier::new(16));
        let sized_total = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for tid in 0..16 {
                let shared = Arc::clone(&shared);
                let barrier = Arc::clone(&barrier);
                let st = &race_states[tid % race_states.len()];
                let exp = &race_expected[tid % race_expected.len()];
                let messages = &messages;
                let sized_total = &sized_total;
                scope.spawn(move || {
                    let b0 = BUDGET_SIZE_CALLS.with(std::cell::Cell::get);
                    barrier.wait();
                    for _ in 0..2 {
                        let got = st
                            .apply(
                                messages,
                                ChatTemplateParams {
                                    tools: Some(shared.tools()),
                                    prepared_tools: Some(shared.as_ref()),
                                    ..Default::default()
                                },
                            )
                            .unwrap();
                        assert_eq!(&got, exp);
                    }
                    sized_total.fetch_add(
                        BUDGET_SIZE_CALLS.with(std::cell::Cell::get) - b0,
                        Ordering::Relaxed,
                    );
                });
            }
        });
        let charged_r = shared.kept_charged_tojson_bytes();
        let added_r = shared.kept_added_tojson_bytes();
        let tool_keys_r = shared.kept_tool_key_bytes();
        let tool_texts_r = shared.kept_tool_text_bytes();
        assert_eq!(sized_total.load(Ordering::Relaxed), 1);
        assert!(shared.budget_sized());
        assert!(
            charged_r > 0 && charged_r <= race_budget,
            "charged={charged_r} budget={race_budget}"
        );
        assert_eq!(charged_r, shared.used_tojson_bytes());
        assert_eq!(charged_r + shared.remaining_tojson_budget(), race_budget);
        assert_eq!(shared.kept_tojson_bytes(), tool_texts_r + charged_r);
        max_race_added = max_race_added.max(added_r);
        max_race_tool_keys = max_race_tool_keys.max(tool_keys_r);
    }
    assert!(max_race_added > 0 && max_race_added <= race_budget);
    assert!(max_race_tool_keys > 0 && max_race_tool_keys <= race_budget);

    // 2b. Tight 8-thread contention on `[{"a":1,"pad":"12345678901234567890"}]`
    //     (152 B budget, 32 B tool-key reserve, 120 B list cap): 4 tool indents
    //     (80..83 B) race 4 list indents (7..10 -> 94, 101, 108, 115 B); each fits
    //     alone against its cap, while any pair overflows the 152 B budget.
    let tight_tools = vec![serde_json::json!({"a": 1, "pad": "12345678901234567890"})];
    let tight_budget = compact_json_len(&tight_tools) * KEPT_TOJSON_TEXTS_PER_TOOL;
    assert_eq!(tight_budget, 152);
    let tight_states: Vec<ChatTemplateState> = [
        "{{ tools[0] | tojson(indent=80) }}",
        "{{ tools[0] | tojson(indent=81) }}",
        "{{ tools[0] | tojson(indent=82) }}",
        "{{ tools[0] | tojson(indent=83) }}",
        "{{ tools | tojson(indent=7) }}",
        "{{ tools | tojson(indent=8) }}",
        "{{ tools | tojson(indent=9) }}",
        "{{ tools | tojson(indent=10) }}",
    ]
    .iter()
    .map(|t| ChatTemplateState::new(Some((*t).to_string())).unwrap())
    .collect();
    // Confirm every one of the 8 templates is individually admissible before racing.
    for (idx, (st, want)) in tight_states
        .iter()
        .zip([80usize, 81, 82, 83, 94, 101, 108, 115])
        .enumerate()
    {
        let solo = PreparedTools::new(tight_tools.clone());
        let _ = st
            .apply(
                &messages,
                ChatTemplateParams {
                    tools: Some(solo.tools()),
                    prepared_tools: Some(&solo),
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(
            solo.kept_charged_tojson_bytes(),
            want,
            "tight template #{idx} must fit alone"
        );
    }
    for _ in 0..200 {
        let shared = Arc::new(PreparedTools::new(tight_tools.clone()));
        let barrier = Arc::new(std::sync::Barrier::new(8));
        let sized_total = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for st in &tight_states {
                let shared = Arc::clone(&shared);
                let barrier = Arc::clone(&barrier);
                let messages = &messages;
                let sized_total = &sized_total;
                scope.spawn(move || {
                    let b0 = BUDGET_SIZE_CALLS.with(std::cell::Cell::get);
                    barrier.wait();
                    let _ = st
                        .apply(
                            messages,
                            ChatTemplateParams {
                                tools: Some(shared.tools()),
                                prepared_tools: Some(shared.as_ref()),
                                ..Default::default()
                            },
                        )
                        .unwrap();
                    sized_total.fetch_add(
                        BUDGET_SIZE_CALLS.with(std::cell::Cell::get) - b0,
                        Ordering::Relaxed,
                    );
                });
            }
        });
        let charged_t = shared.kept_charged_tojson_bytes();
        assert_eq!(sized_total.load(Ordering::Relaxed), 1);
        assert!(charged_t > 0 && charged_t <= tight_budget);
        assert_eq!(charged_t, shared.used_tojson_bytes());
        assert_eq!(charged_t + shared.remaining_tojson_budget(), tight_budget);
    }

    // 3. Tiny set whose entire budget is smaller than one indented text keeps 0
    //    bytes and still renders the exact live output.
    let tiny = vec![serde_json::json!({"a": 1})];
    let tiny_budget = compact_json_len(&tiny) * KEPT_TOJSON_TEXTS_PER_TOOL;
    let tiny_prep = PreparedTools::new(tiny.clone());
    let wide_indent = " ".repeat(tiny_budget + 8);
    let tiny_tpl = format!("{{{{ tools | tojson(indent='{wide_indent}') }}}}");
    let tiny_state = ChatTemplateState::new(Some(tiny_tpl)).unwrap();
    let tiny_raw = tiny_state
        .apply(
            &messages,
            ChatTemplateParams {
                tools: Some(&tiny),
                ..Default::default()
            },
        )
        .unwrap();
    let tiny_got = tiny_state
        .apply(
            &messages,
            ChatTemplateParams {
                tools: Some(tiny_prep.tools()),
                prepared_tools: Some(&tiny_prep),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(tiny_got, tiny_raw);
    assert!(tiny_got.len() > tiny_budget);
    assert_eq!(tiny_prep.kept_tojson_bytes(), 0);
    assert_eq!(tiny_prep.kept_list_tojson_texts(), 0);
    assert_eq!(tiny_prep.remaining_tojson_budget(), tiny_budget);

    // 4. Per-cache entry cap (`KEPT_TOJSON_TEXTS_PER_TOOL`) still bounds a tool's
    //    entry count even when kilobytes of shared byte budget remain.
    let cap_tools = vec![serde_json::json!({
        "pad": "p".repeat(4096),
        "tiny": {}
    })];
    let cap_prep = PreparedTools::new(cap_tools.clone());
    for indent in 0..6 {
        let tpl = format!("{{{{ tools[0] | tojson(indent={indent}) }}}}");
        let state = ChatTemplateState::new(Some(tpl)).unwrap();
        let raw = state
            .apply(
                &messages,
                ChatTemplateParams {
                    tools: Some(&cap_tools),
                    ..Default::default()
                },
            )
            .unwrap();
        let got = state
            .apply(
                &messages,
                ChatTemplateParams {
                    tools: Some(cap_prep.tools()),
                    prepared_tools: Some(&cap_prep),
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(got, raw);
    }
    assert_eq!(
        cap_prep.kept_tojson_texts(),
        vec![KEPT_TOJSON_TEXTS_PER_TOOL]
    );
    assert!(cap_prep.remaining_tojson_budget() > 10_000);
}

/// Oversized `indent` and `separators` on empty list, tool, and shallow nested
/// maps are rejected from retention under the shared byte budget with 0 B kept.
#[test]
fn prepared_tools_budget_charges_owned_option_keys_on_empty_maps() {
    let messages = [serde_json::json!({"role": "user", "content": "Hi"})];
    let huge = " ".repeat(4096);
    let option_exprs = [
        format!("tojson(indent='{huge}')"),
        format!("tojson(separators=['{huge}', ':'])"),
        format!("tojson(separators=[',', '{huge}'])"),
    ];
    let cases: &[(&str, Vec<serde_json::Value>, &str)] = &[
        ("empty list", vec![], "tools"),
        ("empty tool", vec![serde_json::json!({})], "tools[0]"),
        (
            "empty nested map (budget refusal)",
            vec![serde_json::json!({
                "type": "function",
                "function": {"name": "f", "parameters": {}}
            })],
            "tools[0].function.parameters",
        ),
        (
            "empty array-nested map (budget refusal)",
            vec![serde_json::json!({"variants": [{}]})],
            "tools[0].variants[0]",
        ),
    ];
    for (label, tools, expr) in cases {
        let prepared = PreparedTools::new(tools.clone());
        for opt in &option_exprs {
            let tpl = format!("{{{{ {expr} | {opt} }}}}");
            let state = ChatTemplateState::new(Some(tpl)).unwrap();
            let raw = state
                .apply(
                    &messages,
                    ChatTemplateParams {
                        tools: Some(tools),
                        ..Default::default()
                    },
                )
                .unwrap();
            let got = state
                .apply(
                    &messages,
                    ChatTemplateParams {
                        tools: Some(prepared.tools()),
                        prepared_tools: Some(&prepared),
                        ..Default::default()
                    },
                )
                .unwrap();
            assert_eq!(got, raw, "{label}");
            assert_eq!(prepared.kept_tojson_bytes(), 0, "{label} retained bytes");
            assert_eq!(prepared.used_tojson_bytes(), 0, "{label} charged bytes");
        }
    }

    // Tight boundary on empty list (`[]`, 8 B budget, 0 B reserve):
    // `2 + key == budget` fits, `budget + 1` does not.
    let empty_list: Vec<JsonValue> = vec![];
    let empty_budget = compact_json_len(&empty_list) * KEPT_TOJSON_TEXTS_PER_TOOL;
    assert_eq!(empty_budget, 8);
    for (key_len, should_keep) in [(empty_budget - 2, true), (empty_budget - 1, false)] {
        let prepared = PreparedTools::new(empty_list.clone());
        let ind = " ".repeat(key_len);
        let tpl = format!("{{{{ tools | tojson(indent='{ind}') }}}}");
        let state = ChatTemplateState::new(Some(tpl)).unwrap();
        let got = state
            .apply(
                &messages,
                ChatTemplateParams {
                    tools: Some(prepared.tools()),
                    prepared_tools: Some(&prepared),
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(got, "[]");
        assert_eq!(
            prepared.kept_tojson_bytes(),
            if should_keep { empty_budget } else { 0 }
        );
    }

    // Shared counter across list and tool keys (`[{"p":"1234567890"}]`, 80 B budget,
    // 32 B tool-key reserve, 48 B list cap): list text + key fits up to 48 B, leaving
    // at least 32 B for tool keys while refusing tool keys past the shared 80 B limit.
    let tools = vec![serde_json::json!({"p": "1234567890"})];
    let budget = compact_json_len(&tools) * KEPT_TOJSON_TEXTS_PER_TOOL;
    let reserve = tools.len() * KEPT_TOJSON_TEXTS_PER_TOOL * RESERVED_TOOL_KEY_BYTES;
    let list_cap = budget - reserve;
    assert_eq!((budget, reserve, list_cap), (80, 32, 48));
    let list_st = ChatTemplateState::new(Some("{{ tools | tojson(indent=4) }}".into())).unwrap();
    let list_raw = list_st
        .apply(
            &messages,
            ChatTemplateParams {
                tools: Some(&tools),
                ..Default::default()
            },
        )
        .unwrap();
    let list_charge = list_raw.len() + 4;
    assert!(list_charge <= list_cap);
    let rem_for_tool = budget - list_charge;
    let tool_over_st = ChatTemplateState::new(Some(format!(
        "{{{{ tools[0] | tojson(indent={}) }}}}",
        rem_for_tool + 1
    )))
    .unwrap();
    let tool_fit_st = ChatTemplateState::new(Some(format!(
        "{{{{ tools[0] | tojson(indent={rem_for_tool}) }}}}"
    )))
    .unwrap();
    let tool_plain_st = ChatTemplateState::new(Some("{{ tools[0] | tojson }}".into())).unwrap();
    let raw_tool_over = tool_over_st
        .apply(
            &messages,
            ChatTemplateParams {
                tools: Some(&tools),
                ..Default::default()
            },
        )
        .unwrap();
    let prep_list_first = PreparedTools::new(tools.clone());
    assert_eq!(
        list_st
            .apply(
                &messages,
                ChatTemplateParams {
                    tools: Some(prep_list_first.tools()),
                    prepared_tools: Some(&prep_list_first),
                    ..Default::default()
                },
            )
            .unwrap(),
        list_raw
    );
    assert_eq!(prep_list_first.kept_charged_tojson_bytes(), list_charge);
    assert_eq!(
        tool_over_st
            .apply(
                &messages,
                ChatTemplateParams {
                    tools: Some(prep_list_first.tools()),
                    prepared_tools: Some(&prep_list_first),
                    ..Default::default()
                },
            )
            .unwrap(),
        raw_tool_over
    );
    assert_eq!(prep_list_first.kept_tojson_texts(), vec![0]);
    assert_eq!(prep_list_first.kept_tool_key_bytes(), 0);
    assert_eq!(prep_list_first.kept_charged_tojson_bytes(), list_charge);
    assert_eq!(prep_list_first.used_tojson_bytes(), list_charge);
    let _ = tool_fit_st
        .apply(
            &messages,
            ChatTemplateParams {
                tools: Some(prep_list_first.tools()),
                prepared_tools: Some(&prep_list_first),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(prep_list_first.kept_tojson_texts(), vec![1]);
    assert_eq!(prep_list_first.kept_charged_tojson_bytes(), budget);
    assert_eq!(prep_list_first.used_tojson_bytes(), budget);
    // A zero-key tool render still stays warm even after the byte budget is full.
    let s0 = TOJSON_STORE_CALLS.with(std::cell::Cell::get);
    let _ = tool_plain_st
        .apply(
            &messages,
            ChatTemplateParams {
                tools: Some(prep_list_first.tools()),
                prepared_tools: Some(&prep_list_first),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(TOJSON_STORE_CALLS.with(std::cell::Cell::get) - s0, 1);
    let s1 = TOJSON_STORE_CALLS.with(std::cell::Cell::get);
    let _ = tool_plain_st
        .apply(
            &messages,
            ChatTemplateParams {
                tools: Some(prep_list_first.tools()),
                prepared_tools: Some(&prep_list_first),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(TOJSON_STORE_CALLS.with(std::cell::Cell::get) - s1, 0);
    assert_eq!(prep_list_first.kept_charged_tojson_bytes(), budget);

    // Reverse order: large tool indent past `list_cap` refuses subsequent list cache entry.
    let prep_tool_first = PreparedTools::new(tools);
    assert_eq!(
        tool_over_st
            .apply(
                &messages,
                ChatTemplateParams {
                    tools: Some(prep_tool_first.tools()),
                    prepared_tools: Some(&prep_tool_first),
                    ..Default::default()
                },
            )
            .unwrap(),
        raw_tool_over
    );
    assert_eq!(
        list_st
            .apply(
                &messages,
                ChatTemplateParams {
                    tools: Some(prep_tool_first.tools()),
                    prepared_tools: Some(&prep_tool_first),
                    ..Default::default()
                },
            )
            .unwrap(),
        list_raw
    );
    assert_eq!(prep_tool_first.kept_tojson_texts(), vec![1]);
    assert_eq!(prep_tool_first.kept_added_tojson_bytes(), 0);
    assert_eq!(
        prep_tool_first.kept_charged_tojson_bytes(),
        rem_for_tool + 1
    );
    assert_eq!(prep_tool_first.used_tojson_bytes(), rem_for_tool + 1);
}

/// Deep schemas, two-model sharing, and saturated list caches keep <= 8 B-key
/// tool hits on sets whose budget covers the reserve while bounding list retention.
#[test]
fn prepared_tools_keeps_main_tool_hits_and_bounds_list_cache() {
    let messages = [serde_json::json!({"role": "user", "content": "Hi"})];
    let store_calls = || TOJSON_STORE_CALLS.with(std::cell::Cell::get);
    let size_calls = || BUDGET_SIZE_CALLS.with(std::cell::Cell::get);

    let create_event: JsonValue = serde_json::from_str(
        r#"{"type":"function","function":{"name":"create_event","description":"Create a calendar event","parameters":{"type":"object","properties":{"title":{"type":"string"},"when":{"type":"object","properties":{"start":{"type":"string","format":"date-time"},"end":{"type":"string","format":"date-time"},"tz":{"type":"string"}},"required":["start"]},"attendees":{"type":"array","items":{"type":"object","properties":{"email":{"type":"string"},"role":{"type":"string","enum":["req","opt","chair"]},"rsvp":{"type":"boolean"}},"required":["email"]}},"priority":{"type":"string","enum":["P0","P1","P2","P3"]},"repeat":{"anyOf":[{"type":"null"},{"type":"object","properties":{"freq":{"type":"string","enum":["D","W","M","Y"]},"n":{"type":"integer","minimum":1}}}]}},"required":["title","when"]}}}"#,
    )
    .unwrap();
    let get_weather = serde_json::json!({
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather for a city",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name"},
                    "units": {"type": "string", "enum": ["c", "f"]}
                },
                "required": ["city"]
            }
        }
    });

    // 1. Single deep `create_event` under `indent=4` (4.05x compact > 4x budget):
    //    top-level tool stays warm (0 stores on 2nd render) and charges only its
    //    4 B key; list cache retains two 867 B forms within `single_budget - 32`.
    let single = vec![create_event.clone()];
    let single_budget = compact_json_len(&single) * KEPT_TOJSON_TEXTS_PER_TOOL;
    let llama_st = ChatTemplateState::new(Some(
        "{% for t in tools %}{{ t | tojson(indent=4) }}{% endfor %}".into(),
    ))
    .unwrap();
    let list_st = ChatTemplateState::new(Some("{{ tools | tojson }}".into())).unwrap();
    let fn_st = ChatTemplateState::new(Some("{{ tools[0].function | tojson }}".into())).unwrap();
    let prep1 = PreparedTools::new(single.clone());
    let raw_llama = llama_st
        .apply(
            &messages,
            ChatTemplateParams {
                tools: Some(&single),
                ..Default::default()
            },
        )
        .unwrap();
    assert!(raw_llama.len() > single_budget);
    let s0 = store_calls();
    assert_eq!(
        llama_st
            .apply(
                &messages,
                ChatTemplateParams {
                    tools: Some(prep1.tools()),
                    prepared_tools: Some(&prep1),
                    ..Default::default()
                },
            )
            .unwrap(),
        raw_llama
    );
    assert_eq!(store_calls() - s0, 1);
    let s1 = store_calls();
    assert_eq!(
        llama_st
            .apply(
                &messages,
                ChatTemplateParams {
                    tools: Some(prep1.tools()),
                    prepared_tools: Some(&prep1),
                    ..Default::default()
                },
            )
            .unwrap(),
        raw_llama
    );
    assert_eq!(
        store_calls() - s1,
        0,
        "create_event indent=4 must hit cache"
    );
    for tpl in [
        "{{ tools | tojson }}",
        "{{ tools | tojson(ensure_ascii=true) }}",
        "{{ tools[0].function | tojson }}",
        "{{ tools[0].function.parameters | tojson }}",
        "{{ tools | tojson(indent=2) }}",
    ] {
        let st = ChatTemplateState::new(Some(tpl.into())).unwrap();
        let _ = st
            .apply(
                &messages,
                ChatTemplateParams {
                    tools: Some(prep1.tools()),
                    prepared_tools: Some(&prep1),
                    ..Default::default()
                },
            )
            .unwrap();
    }
    let charged1 = prep1.kept_charged_tojson_bytes();
    assert!(charged1 > 4 && charged1 <= single_budget);
    assert_eq!(charged1, prep1.used_tojson_bytes());
    assert_eq!(prep1.kept_tool_text_bytes(), raw_llama.len());
    assert_eq!(prep1.kept_tojson_bytes(), raw_llama.len() + charged1);

    // 2. Saturated list cache vs. top-level tool keys on a 2-tool set (1,232 B budget,
    //    64 B reserve, 1,168 B list cap): 2a renders the list forms first then four
    //    8 B-key tool forms; 2b renders Llama `indent=4` first then the list forms.
    let sat_tools = vec![
        serde_json::json!({
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "search query",
                "parameters": {
                    "type": "object",
                    "properties": {"q": {"type": "string", "description": "term"}}
                }
            }
        }),
        serde_json::json!({
            "type": "function",
            "function": {
                "name": "fetch",
                "description": "get url",
                "parameters": {"type": "object", "properties": {"u": {"type": "string"}}}
            }
        }),
    ];
    let sat_budget = compact_json_len(&sat_tools) * KEPT_TOJSON_TEXTS_PER_TOOL;
    let sat_reserve = sat_tools.len() * KEPT_TOJSON_TEXTS_PER_TOOL * RESERVED_TOOL_KEY_BYTES;
    let sat_added_tpls = [
        "{{ tools | tojson }}",
        "{{ tools | tojson(indent=5) }}",
        "{{ tools | tojson(indent=4) }}",
        "{{ tools | tojson(ensure_ascii=true) }}",
    ];
    let sat_added_states: Vec<ChatTemplateState> = sat_added_tpls
        .iter()
        .map(|t| ChatTemplateState::new(Some((*t).into())).unwrap())
        .collect();
    let sat_raw_llama = llama_st
        .apply(
            &messages,
            ChatTemplateParams {
                tools: Some(&sat_tools),
                ..Default::default()
            },
        )
        .unwrap();
    // 2a. List forms first: `tojson` (337 B) + `indent=4` (771 B) = 1,108 B fit
    //     `list_cap` (1,168 B) while `indent=5` (874 B -> 1,211 B) is refused by the
    //     reserve. Four 8 B-key tool forms (2 * 4 * 8 = 64 B) then push charged bytes
    //     to 1,172 B (> 1,168 B list cap and <= 1,232 B budget) with 0 repeat stores.
    let prep_sat_added = PreparedTools::new(sat_tools.clone());
    for st in &sat_added_states {
        let _ = st
            .apply(
                &messages,
                ChatTemplateParams {
                    tools: Some(prep_sat_added.tools()),
                    prepared_tools: Some(&prep_sat_added),
                    ..Default::default()
                },
            )
            .unwrap();
    }
    let sat_list_cap = sat_budget - sat_reserve;
    assert_eq!(prep_sat_added.kept_added_tojson_bytes(), 1108);
    assert!(prep_sat_added.kept_added_tojson_bytes() <= sat_list_cap);
    for tool_8b_tpl in [
        "{% for t in tools %}{{ t | tojson(indent=8) }}{% endfor %}",
        "{% for t in tools %}{{ t | tojson(indent=8, ensure_ascii=true) }}{% endfor %}",
        "{% for t in tools %}{{ t | tojson(indent='\\t\\t\\t\\t\\t\\t\\t\\t') }}{% endfor %}",
        "{% for t in tools %}{{ t | tojson(separators=['    ', '    ']) }}{% endfor %}",
    ] {
        let st = ChatTemplateState::new(Some(tool_8b_tpl.into())).unwrap();
        let raw = st
            .apply(
                &messages,
                ChatTemplateParams {
                    tools: Some(&sat_tools),
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(
            st.apply(
                &messages,
                ChatTemplateParams {
                    tools: Some(prep_sat_added.tools()),
                    prepared_tools: Some(&prep_sat_added),
                    ..Default::default()
                },
            )
            .unwrap(),
            raw
        );
        let s_before = store_calls();
        assert_eq!(
            st.apply(
                &messages,
                ChatTemplateParams {
                    tools: Some(prep_sat_added.tools()),
                    prepared_tools: Some(&prep_sat_added),
                    ..Default::default()
                },
            )
            .unwrap(),
            raw
        );
        assert_eq!(store_calls() - s_before, 0, "{tool_8b_tpl}");
    }
    assert_eq!(
        prep_sat_added.kept_tojson_texts(),
        vec![KEPT_TOJSON_TEXTS_PER_TOOL; 2]
    );
    let sat_charged = prep_sat_added.kept_charged_tojson_bytes();
    assert!(sat_charged > sat_list_cap && sat_charged <= sat_budget);
    assert_eq!(sat_charged, prep_sat_added.used_tojson_bytes());

    // 2b. Reverse order: Llama `indent=4` first, then the 4 list forms.
    let prep_sat_tool = PreparedTools::new(sat_tools);
    assert_eq!(
        llama_st
            .apply(
                &messages,
                ChatTemplateParams {
                    tools: Some(prep_sat_tool.tools()),
                    prepared_tools: Some(&prep_sat_tool),
                    ..Default::default()
                },
            )
            .unwrap(),
        sat_raw_llama
    );
    for st in &sat_added_states {
        let _ = st
            .apply(
                &messages,
                ChatTemplateParams {
                    tools: Some(prep_sat_tool.tools()),
                    prepared_tools: Some(&prep_sat_tool),
                    ..Default::default()
                },
            )
            .unwrap();
    }
    let s_sat2 = store_calls();
    assert_eq!(
        llama_st
            .apply(
                &messages,
                ChatTemplateParams {
                    tools: Some(prep_sat_tool.tools()),
                    prepared_tools: Some(&prep_sat_tool),
                    ..Default::default()
                },
            )
            .unwrap(),
        sat_raw_llama
    );
    assert_eq!(store_calls() - s_sat2, 0);
    assert!(prep_sat_tool.kept_added_tojson_bytes() <= sat_budget - sat_reserve);
    assert!(prep_sat_tool.kept_charged_tojson_bytes() <= sat_budget);
    assert_eq!(
        prep_sat_tool.kept_charged_tojson_bytes(),
        prep_sat_tool.used_tojson_bytes()
    );

    // 3. Sub-reserve degenerate set `[{}]` (`limit = 16 B < reserve = 32 B`): list
    //    admission is 0, `used` never exceeds `limit` (a 3rd 8 B-key tool form
    //    renders live), while four <= 4 B-key tool forms all fit within 16 B.
    let deg = vec![serde_json::json!({})];
    let deg_limit = compact_json_len(&deg) * KEPT_TOJSON_TEXTS_PER_TOOL;
    assert_eq!(deg_limit, 16);
    let prep_deg = PreparedTools::new(deg.clone());
    let _ = list_st
        .apply(
            &messages,
            ChatTemplateParams {
                tools: Some(prep_deg.tools()),
                prepared_tools: Some(&prep_deg),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(prep_deg.kept_added_tojson_bytes(), 0);
    for (tpl, want_stores) in [
        ("{{ tools[0] | tojson(indent=8) }}", 0usize),
        ("{{ tools[0] | tojson(indent=8, ensure_ascii=true) }}", 0),
        (
            "{{ tools[0] | tojson(indent='\\t\\t\\t\\t\\t\\t\\t\\t') }}",
            1,
        ),
    ] {
        let st = ChatTemplateState::new(Some(tpl.into())).unwrap();
        let raw = st
            .apply(
                &messages,
                ChatTemplateParams {
                    tools: Some(&deg),
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(
            st.apply(
                &messages,
                ChatTemplateParams {
                    tools: Some(prep_deg.tools()),
                    prepared_tools: Some(&prep_deg),
                    ..Default::default()
                },
            )
            .unwrap(),
            raw
        );
        let s0 = store_calls();
        assert_eq!(
            st.apply(
                &messages,
                ChatTemplateParams {
                    tools: Some(prep_deg.tools()),
                    prepared_tools: Some(&prep_deg),
                    ..Default::default()
                },
            )
            .unwrap(),
            raw
        );
        assert_eq!(store_calls() - s0, want_stores, "{tpl}");
    }
    assert_eq!(prep_deg.used_tojson_bytes(), deg_limit);
    let prep_deg4 = PreparedTools::new(deg);
    for tpl in [
        "{{ tools[0] | tojson(indent=4) }}",
        "{{ tools[0] | tojson(indent=4, ensure_ascii=true) }}",
        "{{ tools[0] | tojson(indent=2) }}",
        "{{ tools[0] | tojson(separators=[',', ':']) }}",
    ] {
        let st = ChatTemplateState::new(Some(tpl.into())).unwrap();
        let _ = st
            .apply(
                &messages,
                ChatTemplateParams {
                    tools: Some(prep_deg4.tools()),
                    prepared_tools: Some(&prep_deg4),
                    ..Default::default()
                },
            )
            .unwrap();
    }
    assert_eq!(
        prep_deg4.kept_tojson_texts(),
        vec![KEPT_TOJSON_TEXTS_PER_TOOL]
    );
    assert!(prep_deg4.used_tojson_bytes() <= deg_limit);

    // 4. Two-model sharing (`[get_weather, create_event]`): Llama 3.x `indent=4`
    //    then Qwen compact `tojson` both stay warm on second render.
    let pair = vec![get_weather, create_event];
    let pair_budget = compact_json_len(&pair) * KEPT_TOJSON_TEXTS_PER_TOOL;
    let qwen_st = ChatTemplateState::new(Some(
        "{% for t in tools %}{{ t | tojson }}{% endfor %}".into(),
    ))
    .unwrap();
    let prep2 = PreparedTools::new(pair.clone());
    for st in [&llama_st, &qwen_st] {
        let raw = st
            .apply(
                &messages,
                ChatTemplateParams {
                    tools: Some(&pair),
                    ..Default::default()
                },
            )
            .unwrap();
        let a = store_calls();
        assert_eq!(
            st.apply(
                &messages,
                ChatTemplateParams {
                    tools: Some(prep2.tools()),
                    prepared_tools: Some(&prep2),
                    ..Default::default()
                },
            )
            .unwrap(),
            raw
        );
        assert_eq!(store_calls() - a, 2);
        let b = store_calls();
        assert_eq!(
            st.apply(
                &messages,
                ChatTemplateParams {
                    tools: Some(prep2.tools()),
                    prepared_tools: Some(&prep2),
                    ..Default::default()
                },
            )
            .unwrap(),
            raw
        );
        assert_eq!(store_calls() - b, 0);
    }
    assert_eq!(prep2.kept_tojson_texts(), vec![2, 2]);
    assert_eq!(prep2.kept_tool_key_bytes(), 8);
    assert_eq!(prep2.used_tojson_bytes(), 8);
    let _ = list_st
        .apply(
            &messages,
            ChatTemplateParams {
                tools: Some(prep2.tools()),
                prepared_tools: Some(&prep2),
                ..Default::default()
            },
        )
        .unwrap();
    let _ = fn_st
        .apply(
            &messages,
            ChatTemplateParams {
                tools: Some(prep2.tools()),
                prepared_tools: Some(&prep2),
                ..Default::default()
            },
        )
        .unwrap();
    assert!(prep2.kept_charged_tojson_bytes() <= pair_budget);
    assert_eq!(prep2.kept_charged_tojson_bytes(), prep2.used_tojson_bytes());

    // 5. Compact whole-list first store reuses rendered length without a sizing
    //    pass on float-free tools, falls back on floats, and default tool store skips sizing.
    let no_float = vec![serde_json::json!({"type": "function", "n": 42})];
    let compact_st =
        ChatTemplateState::new(Some("{{ tools | tojson(separators=[',', ':']) }}".into())).unwrap();
    let prep_nf = PreparedTools::new(no_float.clone());
    let sz0 = size_calls();
    let out_nf = compact_st
        .apply(
            &messages,
            ChatTemplateParams {
                tools: Some(prep_nf.tools()),
                prepared_tools: Some(&prep_nf),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(size_calls() - sz0, 0);
    assert!(prep_nf.budget_sized());
    assert_eq!(
        prep_nf.budget.exact_limit_opt(),
        Some(compact_json_len(&no_float) * KEPT_TOJSON_TEXTS_PER_TOOL)
    );
    assert_eq!(prep_nf.kept_tojson_bytes(), out_nf.len() + 2);

    let with_float = vec![serde_json::json!({"x": 1e-6})];
    let prep_fl = PreparedTools::new(with_float.clone());
    let sz1 = size_calls();
    let _ = compact_st
        .apply(
            &messages,
            ChatTemplateParams {
                tools: Some(prep_fl.tools()),
                prepared_tools: Some(&prep_fl),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(size_calls() - sz1, 1);
    assert_eq!(
        prep_fl.budget.exact_limit_opt(),
        Some(compact_json_len(&with_float) * KEPT_TOJSON_TEXTS_PER_TOOL)
    );

    let prep_tool_only = PreparedTools::new(no_float);
    let sz2 = size_calls();
    let _ = qwen_st
        .apply(
            &messages,
            ChatTemplateParams {
                tools: Some(prep_tool_only.tools()),
                prepared_tools: Some(&prep_tool_only),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(size_calls() - sz2, 0);
    assert!(!prep_tool_only.budget_touched());
}

/// Prepared maps match `Value::from_serialize` across key order, duplicates,
/// missing/non-string/empty/1000-byte keys, equality, and wide hashed maps.
#[test]
fn prepared_map_matches_serialized_map_semantics_and_crossover() {
    let messages = [serde_json::json!({"role": "user", "content": "Hi"})];
    let long_a = format!("{}a", "k".repeat(999));
    let long_b = format!("{}b", "k".repeat(999));
    let dup_json: JsonValue =
        serde_json::from_str(r#"{"z": 1, "a": 2, "z": 3, "": "empty"}"#).unwrap();

    let make_wide = |n: usize| -> JsonValue {
        let mut map = serde_json::Map::with_capacity(n + 2);
        map.insert(long_a.clone(), serde_json::json!("la"));
        map.insert(long_b.clone(), serde_json::json!("lb"));
        for i in (0..n).rev() {
            map.insert(format!("key_{i:04}"), serde_json::json!(i));
        }
        JsonValue::Object(map)
    };

    let tools = vec![
        dup_json,
        make_wide(1),
        make_wide(22),
        make_wide(23),
        make_wide(200),
    ];
    let prepared = PreparedTools::new(tools.clone());

    // Boundary check: <= LINEAR_MAP_MAX uses linear scan, > LINEAR_MAP_MAX uses hashed map.
    let map_24 = prepared.value.get_item(&Value::from(2)).unwrap();
    let map_25 = prepared.value.get_item(&Value::from(3)).unwrap();
    let map_202 = prepared.value.get_item(&Value::from(4)).unwrap();
    assert!(matches!(
        map_24.downcast_object_ref::<PreparedMap>().unwrap().inner,
        PreparedMapInner::Linear(_)
    ));
    assert!(matches!(
        map_25.downcast_object_ref::<PreparedMap>().unwrap().inner,
        PreparedMapInner::Hashed(_)
    ));
    assert!(matches!(
        map_202.downcast_object_ref::<PreparedMap>().unwrap().inner,
        PreparedMapInner::Hashed(_)
    ));

    let raw_tools = Value::from_serialize(&tools);
    let mut kwargs = HashMap::new();
    kwargs.insert(
        "raw_tools".to_string(),
        serde_json::Value::Array(tools.clone()),
    );
    kwargs.insert("long_a".to_string(), serde_json::Value::String(long_a));
    kwargs.insert("long_b".to_string(), serde_json::Value::String(long_b));

    let tpl = concat!(
        "{%- for t in tools -%}",
        "{{ t is mapping }}|",
        "{{ t == raw_tools[loop.index0] }}|",
        "{{ t | length }}|",
        "{{ t.get('missing', 'fb') }}|",
        "{{ t.get(0, 'ns') }}|",
        "{{ 0 in t }}|",
        "{{ 'z' in t }}|",
        "{{ t[''] | default('none') }}|",
        "{{ t[long_a] | default('none') }}|",
        "{{ t[long_b] | default('none') }}|",
        "{{ t.get('key_0000', 'm') }}|",
        "{{ t.get('key_0199', 'm') }}|",
        "{{ t.keys() | list | join(',') }}|",
        "{{ t | items | length }}|",
        "{{ t | dictsort | length }}|",
        "{%- for k in t -%}{{ k }};{%- endfor -%}",
        "\n{%- endfor -%}"
    )
    .to_string();
    let state = ChatTemplateState::new(Some(tpl)).unwrap();
    let raw_out = state
        .apply(
            &messages,
            ChatTemplateParams {
                tools: Some(&tools),
                template_kwargs: Some(&kwargs),
                ..Default::default()
            },
        )
        .unwrap();
    let prep_out = state
        .apply(
            &messages,
            ChatTemplateParams {
                tools: Some(prepared.tools()),
                prepared_tools: Some(&prepared),
                template_kwargs: Some(&kwargs),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(prep_out, raw_out);
    assert_eq!(prepared.value, raw_tools);
}

/// Hostile schemas (depth 64, 10,000 properties, 1 MB description, `$ref` strings,
/// and 10,000 shallow sibling maps) keep exact output and bounded cache metadata.
#[test]
fn prepared_tools_handles_hostile_deep_wide_large_and_ref_schemas() {
    let mut deep = serde_json::json!({"$ref": "#/definitions/Self"});
    for _ in 0..64 {
        deep = serde_json::json!({"nested": deep});
    }
    let mut props = serde_json::Map::with_capacity(10_000);
    for i in 0..10_000 {
        props.insert(format!("p_{i:05}"), serde_json::json!({"type": "string"}));
    }
    let mut shallow_siblings = serde_json::Map::with_capacity(10_000);
    for i in 0..10_000 {
        shallow_siblings.insert(format!("s_{i:05}"), serde_json::json!({"v": i}));
    }
    let mut budget_siblings = serde_json::Map::new();
    for i in 0..8 {
        budget_siblings.insert(format!("b{i}"), serde_json::json!({"v": i}));
    }
    let tools = vec![
        serde_json::json!({
            "type": "function",
            "function": {
                "name": "hostile",
                "description": "d".repeat(1 << 20),
                "parameters": {
                    "type": "object",
                    "properties": JsonValue::Object(props),
                    "deep": deep,
                    "$ref": "#/definitions/Self"
                }
            }
        }),
        JsonValue::Object(shallow_siblings),
        JsonValue::Object(budget_siblings),
    ];
    let prepared = PreparedTools::new(tools.clone());

    // Hostile tool #1 with 10,000 depth-1 sibling objects falls back to hashed storage
    // without allocating per-sibling caches, and tool #2 caps shallow caches at the budget.
    let sib_root = prepared.value.get_item(&Value::from(1)).unwrap();
    let sib_map = sib_root.downcast_object_ref::<PreparedMap>().unwrap();
    assert!(matches!(sib_map.inner, PreparedMapInner::Hashed(_)));
    let bud_root = prepared.value.get_item(&Value::from(2)).unwrap();
    let bud_map = bud_root.downcast_object_ref::<PreparedMap>().unwrap();
    let PreparedMapInner::Linear(entries) = &bud_map.inner else {
        panic!("expected linear map");
    };
    let cached_children = entries
        .iter()
        .filter(|(_, v)| {
            v.downcast_object_ref::<PreparedMap>()
                .is_some_and(|m| m.cache.is_some())
        })
        .count();
    assert_eq!(cached_children, MAX_CACHED_MAPS_PER_TOOL - 1);
    let wide_props = prepared
        .value
        .get_item(&Value::from(0))
        .unwrap()
        .get_attr("function")
        .unwrap()
        .get_attr("parameters")
        .unwrap()
        .get_attr("properties")
        .unwrap();
    assert!(wide_props.downcast_object_ref::<PreparedMap>().is_none());

    let tpl = concat!(
        "{{ tools[0].function.description | length }}|",
        "{{ tools[0].function.parameters['$ref'] }}|",
        "{{ tools[0].function.parameters.properties | length }}|",
        "{{ tools[0].function.parameters.properties['p_00000']['type'] }}|",
        "{{ tools[0].function.parameters.properties['p_05000']['type'] }}|",
        "{{ tools[0].function.parameters.properties['p_09999']['type'] }}|",
        "{{ tools[0].function.parameters.properties.get('missing', 'ok') }}|",
        "{{ tools[1]['s_09999']['v'] }}"
    );
    let state = ChatTemplateState::new(Some(tpl.to_string())).unwrap();
    let messages = [serde_json::json!({"role": "user", "content": "Hi"})];
    let raw = state
        .apply(
            &messages,
            ChatTemplateParams {
                tools: Some(&tools),
                ..Default::default()
            },
        )
        .unwrap();
    let got = state
        .apply(
            &messages,
            ChatTemplateParams {
                tools: Some(prepared.tools()),
                prepared_tools: Some(&prepared),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(got, raw);
    assert_eq!(
        got,
        "1048576|#/definitions/Self|10000|string|string|string|ok|9999"
    );
}

#[test]
fn prepared_tools_nested_cache_pins_stale_depth_budget_ensure_ascii_and_bounds() {
    let messages = [serde_json::json!({"role": "user", "content": "Hi"})];
    let store_calls = || TOJSON_STORE_CALLS.with(std::cell::Cell::get);

    // 1. Stale-entry guard + `ensure_ascii` key separation on non-ASCII nested maps.
    let base_tools = vec![serde_json::json!({
        "type": "function",
        "function": {
            "name": "resum\u{00E9}_\u{65E5}\u{672C}",
            "parameters": {
                "type": "object",
                "properties": {"\u{03B1}": {"type": "string", "title": "v1"}},
                "required": ["\u{03B1}"]
            }
        }
    })];
    let prep = PreparedTools::new(base_tools.clone());
    let st_raw = ChatTemplateState::new(Some(
        "{{ tools[0].function | tojson(ensure_ascii=false) }}".into(),
    ))
    .unwrap();
    let st_asc = ChatTemplateState::new(Some(
        "{{ tools[0].function | tojson(ensure_ascii=true) }}".into(),
    ))
    .unwrap();
    let raw_utf8 = st_raw
        .apply(
            &messages,
            ChatTemplateParams {
                tools: Some(&base_tools),
                ..Default::default()
            },
        )
        .unwrap();
    let raw_ascii = st_asc
        .apply(
            &messages,
            ChatTemplateParams {
                tools: Some(&base_tools),
                ..Default::default()
            },
        )
        .unwrap();
    assert_ne!(raw_utf8, raw_ascii);
    assert!(raw_utf8.contains("resum\u{00E9}_\u{65E5}\u{672C}"));
    assert!(raw_ascii.contains("\\u00e9_\\u65e5\\u672c"));
    // `seen` costs 0 B: `TojsonCache` is as large as its layout without it,
    // whatever size std's locks have on the target.
    assert_eq!(
        size_of::<TojsonCache>(),
        size_of::<(
            Mutex<Vec<(TojsonArgs, Value)>>,
            Arc<TojsonBudget>,
            CacheKind
        )>()
    );
    // `OnceLock<usize>` stands in for `limit` + `sizing`: two words when `Mutex<()>` fits in one.
    match size_of::<Mutex<()>>().cmp(&size_of::<usize>()) {
        // `marks: AtomicU8` adds one word where `Mutex<()>` fills a full word.
        std::cmp::Ordering::Equal => assert_eq!(
            size_of::<TojsonBudget>(),
            size_of::<(Vec<JsonValue>, OnceLock<usize>, AtomicUsize, AtomicU8)>()
        ),
        // `marks: AtomicU8` fits in padding where `Mutex<()>` is smaller than a word.
        std::cmp::Ordering::Less => assert_eq!(
            size_of::<TojsonBudget>(),
            size_of::<(Vec<JsonValue>, OnceLock<usize>, AtomicUsize)>()
        ),
        // A `Mutex<()>` wider than a word grows `TojsonBudget` past both layouts.
        std::cmp::Ordering::Greater => {}
    }

    let s_mark = store_calls();
    assert_eq!(
        st_raw
            .apply(
                &messages,
                ChatTemplateParams {
                    tools: Some(prep.tools()),
                    prepared_tools: Some(&prep),
                    ..Default::default()
                },
            )
            .unwrap(),
        raw_utf8
    );
    assert_eq!(store_calls() - s_mark, 0);
    assert!(!prep.budget_touched());
    assert_eq!(prep.used_tojson_bytes(), 0);

    let s0 = store_calls();
    assert_eq!(
        st_raw
            .apply(
                &messages,
                ChatTemplateParams {
                    tools: Some(prep.tools()),
                    prepared_tools: Some(&prep),
                    ..Default::default()
                },
            )
            .unwrap(),
        raw_utf8
    );
    assert_eq!(
        st_asc
            .apply(
                &messages,
                ChatTemplateParams {
                    tools: Some(prep.tools()),
                    prepared_tools: Some(&prep),
                    ..Default::default()
                },
            )
            .unwrap(),
        raw_ascii
    );
    assert_eq!(store_calls() - s0, 2);
    let s1 = store_calls();
    assert_eq!(
        st_raw
            .apply(
                &messages,
                ChatTemplateParams {
                    tools: Some(prep.tools()),
                    prepared_tools: Some(&prep),
                    ..Default::default()
                },
            )
            .unwrap(),
        raw_utf8
    );
    assert_eq!(
        st_asc
            .apply(
                &messages,
                ChatTemplateParams {
                    tools: Some(prep.tools()),
                    prepared_tools: Some(&prep),
                    ..Default::default()
                },
            )
            .unwrap(),
        raw_ascii
    );
    assert_eq!(store_calls() - s1, 0);

    // Mutated caller slice passed beside an older `PreparedTools` must bypass the
    // cache (`is_of` pointer guard) and never serve stale bytes.
    let mut mutated = base_tools.clone();
    mutated[0]["function"]["name"] = serde_json::json!("mutated_v2");
    let got_mut = st_raw
        .apply(
            &messages,
            ChatTemplateParams {
                tools: Some(&mutated),
                prepared_tools: Some(&prep),
                ..Default::default()
            },
        )
        .unwrap();
    assert!(got_mut.contains("mutated_v2"), "served stale: {got_mut}");
    assert!(
        !got_mut.contains("resum\u{00E9}"),
        "served stale: {got_mut}"
    );

    // 2. Depth bound (`<= 2` cached, `== 3` uncached) including array-nested depth 2.
    let arr_tools = vec![serde_json::json!({"variants": [{"kind": "a"}]})];
    let arr_st =
        ChatTemplateState::new(Some("{{ tools[0].variants[0] | tojson }}".into())).unwrap();
    let prep_arr = PreparedTools::new(arr_tools.clone());
    let raw_arr = arr_st
        .apply(
            &messages,
            ChatTemplateParams {
                tools: Some(&arr_tools),
                ..Default::default()
            },
        )
        .unwrap();
    let sa0 = store_calls();
    assert_eq!(
        arr_st
            .apply(
                &messages,
                ChatTemplateParams {
                    tools: Some(prep_arr.tools()),
                    prepared_tools: Some(&prep_arr),
                    ..Default::default()
                },
            )
            .unwrap(),
        raw_arr
    );
    assert_eq!(store_calls() - sa0, 0);
    assert_eq!(prep_arr.used_tojson_bytes(), 0);
    let sa1 = store_calls();
    assert_eq!(
        arr_st
            .apply(
                &messages,
                ChatTemplateParams {
                    tools: Some(prep_arr.tools()),
                    prepared_tools: Some(&prep_arr),
                    ..Default::default()
                },
            )
            .unwrap(),
        raw_arr
    );
    assert_eq!(store_calls() - sa1, 1);
    let sa2 = store_calls();
    assert_eq!(
        arr_st
            .apply(
                &messages,
                ChatTemplateParams {
                    tools: Some(prep_arr.tools()),
                    prepared_tools: Some(&prep_arr),
                    ..Default::default()
                },
            )
            .unwrap(),
        raw_arr
    );
    assert_eq!(store_calls() - sa2, 0);
    assert_eq!(prep_arr.kept_added_tojson_bytes(), raw_arr.len());
    assert_eq!(prep_arr.used_tojson_bytes(), raw_arr.len());

    // Depth-3 map reached only because the enclosing array increments depth must
    // hold no cache and invoke 0 store calls even across two uses.
    let deep_arr = vec![serde_json::json!({"function": {"examples": [{"a": 1}]}})];
    let deep_arr_st =
        ChatTemplateState::new(Some("{{ tools[0].function.examples[0] | tojson }}".into()))
            .unwrap();
    let prep_deep = PreparedTools::new(deep_arr.clone());
    let raw_deep = deep_arr_st
        .apply(
            &messages,
            ChatTemplateParams {
                tools: Some(&deep_arr),
                ..Default::default()
            },
        )
        .unwrap();
    let sd0 = store_calls();
    for _ in 0..2 {
        let got_deep = deep_arr_st
            .apply(
                &messages,
                ChatTemplateParams {
                    tools: Some(prep_deep.tools()),
                    prepared_tools: Some(&prep_deep),
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(got_deep, raw_deep);
    }
    assert_eq!(store_calls() - sd0, 0);
    let deep_map = prep_deep
        .value
        .get_item(&Value::from(0))
        .unwrap()
        .get_attr("function")
        .unwrap()
        .get_attr("examples")
        .unwrap()
        .get_item(&Value::from(0))
        .unwrap();
    assert!(deep_map
        .downcast_object_ref::<PreparedMap>()
        .unwrap()
        .cache
        .is_none());

    // 3. Tight budget boundary on empty nested map: first use marks (0 B),
    //    second use keeps `2 + key == added_cap` and refuses `added_cap + 1`.
    let tight = vec![serde_json::json!({"p": {}})];
    let budget = compact_json_len(&tight) * KEPT_TOJSON_TEXTS_PER_TOOL;
    let reserve = tight.len() * KEPT_TOJSON_TEXTS_PER_TOOL * RESERVED_TOOL_KEY_BYTES;
    let added_cap = budget - reserve;
    assert_eq!((budget, reserve, added_cap), (40, 32, 8));
    for (key_len, should_keep) in [(added_cap - 2, true), (added_cap - 1, false)] {
        let p = PreparedTools::new(tight.clone());
        let ind = " ".repeat(key_len);
        let st = ChatTemplateState::new(Some(format!(
            "{{{{ tools[0].p | tojson(indent='{ind}') }}}}"
        )))
        .unwrap();
        assert_eq!(
            st.apply(
                &messages,
                ChatTemplateParams {
                    tools: Some(p.tools()),
                    prepared_tools: Some(&p),
                    ..Default::default()
                },
            )
            .unwrap(),
            "{}",
            "first render key_len={key_len} should_keep={should_keep}"
        );
        assert_eq!(p.used_tojson_bytes(), 0);
        assert_eq!(
            st.apply(
                &messages,
                ChatTemplateParams {
                    tools: Some(p.tools()),
                    prepared_tools: Some(&p),
                    ..Default::default()
                },
            )
            .unwrap(),
            "{}",
            "second render key_len={key_len} should_keep={should_keep}"
        );
        assert_eq!(
            p.kept_added_tojson_bytes(),
            if should_keep { added_cap } else { 0 },
            "key_len={key_len} should_keep={should_keep}"
        );
        assert_eq!(p.used_tojson_bytes(), p.kept_added_tojson_bytes());
    }

    // 3b. Provisional lower-bound overflow upgrades to exact cap and retries charge:
    //     `[{"p":{},"n":10000}]` has provisional cap 32 B (< 34 B charge) and exact cap 48 B.
    let retry_tools = vec![serde_json::json!({"p": {}, "n": 10000})];
    let retry_prep = PreparedTools::new(retry_tools.clone());
    let retry_st =
        ChatTemplateState::new(Some("{{ tools[0].p | tojson(indent=32) }}".into())).unwrap();
    let retry_params = || ChatTemplateParams {
        tools: Some(retry_prep.tools()),
        prepared_tools: Some(&retry_prep),
        ..Default::default()
    };
    let s_r1 = store_calls();
    assert_eq!(retry_st.apply(&messages, retry_params()).unwrap(), "{}");
    assert_eq!(store_calls() - s_r1, 0);
    assert!(!retry_prep.budget_touched());
    let s_r2 = store_calls();
    assert_eq!(retry_st.apply(&messages, retry_params()).unwrap(), "{}");
    assert_eq!(store_calls() - s_r2, 1);
    assert!(retry_prep.budget_sized());
    assert_eq!(retry_prep.kept_added_tojson_bytes(), 34);
    assert_eq!(retry_prep.used_tojson_bytes(), 34);
    let s_r3 = store_calls();
    assert_eq!(retry_st.apply(&messages, retry_params()).unwrap(), "{}");
    assert_eq!(store_calls() - s_r3, 0);

    // 4. 1 MB `parameters` schema: first (request-only) render skips nested
    //    retention and sizing; reused renders stay bounded by `budget - reserve`,
    //    and a follow-up whole-list render is refused while returning exact live output.
    let big_param = vec![serde_json::json!({
        "type": "function",
        "function": {
            "name": "big",
            "parameters": {"type": "object", "description": "x".repeat(1 << 20)}
        }
    })];
    let big_prep = PreparedTools::new(big_param.clone());
    let big_limit = compact_json_len(&big_param) * KEPT_TOJSON_TEXTS_PER_TOOL;
    let big_reserve = big_param.len() * KEPT_TOJSON_TEXTS_PER_TOOL * RESERVED_TOOL_KEY_BYTES;
    let big_nested_cap = big_limit.saturating_sub(big_reserve);
    let big_def_st =
        ChatTemplateState::new(Some("{{ tools[0].function.parameters | tojson }}".into())).unwrap();
    let sz_big0 = BUDGET_SIZE_CALLS.with(std::cell::Cell::get);
    let big_raw0 = big_def_st
        .apply(
            &messages,
            ChatTemplateParams {
                tools: Some(&big_param),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(
        big_def_st
            .apply(
                &messages,
                ChatTemplateParams {
                    tools: Some(big_prep.tools()),
                    prepared_tools: Some(&big_prep),
                    ..Default::default()
                },
            )
            .unwrap(),
        big_raw0
    );
    assert_eq!(big_prep.used_tojson_bytes(), 0);
    assert_eq!(BUDGET_SIZE_CALLS.with(std::cell::Cell::get) - sz_big0, 0);
    assert!(!big_prep.budget_touched());
    for fmt in [
        "tojson",
        "tojson(indent=2)",
        "tojson(indent=4)",
        "tojson(ensure_ascii=true)",
    ] {
        let st = ChatTemplateState::new(Some(format!(
            "{{{{ tools[0].function.parameters | {fmt} }}}}"
        )))
        .unwrap();
        let raw = st
            .apply(
                &messages,
                ChatTemplateParams {
                    tools: Some(&big_param),
                    ..Default::default()
                },
            )
            .unwrap();
        let got = st
            .apply(
                &messages,
                ChatTemplateParams {
                    tools: Some(big_prep.tools()),
                    prepared_tools: Some(&big_prep),
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(got, raw, "1 MB parameters fmt={fmt}");
    }
    assert!(big_prep.used_tojson_bytes() <= big_nested_cap);
    assert_eq!(
        big_prep.kept_charged_tojson_bytes(),
        big_prep.used_tojson_bytes()
    );
    // All four formats fit under `4 * min_json_len - reserve` without exact sizing.
    assert_eq!(BUDGET_SIZE_CALLS.with(std::cell::Cell::get) - sz_big0, 0);
    assert!(!big_prep.budget_sized());
    let list_st = ChatTemplateState::new(Some("{{ tools | tojson }}".into())).unwrap();
    let list_raw = list_st
        .apply(
            &messages,
            ChatTemplateParams {
                tools: Some(&big_param),
                ..Default::default()
            },
        )
        .unwrap();
    let list_got = list_st
        .apply(
            &messages,
            ChatTemplateParams {
                tools: Some(big_prep.tools()),
                prepared_tools: Some(&big_prep),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(list_got, list_raw);
    assert_eq!(
        big_prep.kept_list_tojson_texts(),
        0,
        "list render must be refused once nested texts fill the shared budget"
    );
    assert_eq!(BUDGET_SIZE_CALLS.with(std::cell::Cell::get) - sz_big0, 1);
    assert!(big_prep.budget_sized());
    assert!(big_prep.used_tojson_bytes() <= big_nested_cap);
    assert_eq!(
        big_prep.kept_charged_tojson_bytes(),
        big_prep.used_tojson_bytes()
    );

    // 5. Shallow nested width threshold (24 linear cached vs 25 unwrapped) at depths 1 and 2,
    //    plus `sort_keys=true` on a 25-key hashed top-level tool and a cached nested map.
    let make_obj = |n: usize| -> serde_json::Value {
        let mut m = serde_json::Map::with_capacity(n);
        for i in (0..n).rev() {
            m.insert(format!("k{i:02}"), serde_json::json!(i));
        }
        serde_json::Value::Object(m)
    };
    let width_tools = vec![
        serde_json::json!({"type": "function", "function": make_obj(LINEAR_MAP_MAX)}),
        serde_json::json!({"type": "function", "function": make_obj(LINEAR_MAP_MAX + 1)}),
        serde_json::json!({"type": "function", "function": {"parameters": make_obj(LINEAR_MAP_MAX)}}),
        serde_json::json!({"type": "function", "function": {"parameters": make_obj(LINEAR_MAP_MAX + 1)}}),
        make_obj(LINEAR_MAP_MAX + 1),
    ];
    let width_prep = PreparedTools::new(width_tools.clone());
    let sz_w0 = BUDGET_SIZE_CALLS.with(std::cell::Cell::get);
    let list_val = &width_prep.value;
    let d1_24 = list_val
        .get_item_by_index(0)
        .unwrap()
        .get_attr("function")
        .unwrap();
    let d1_25 = list_val
        .get_item_by_index(1)
        .unwrap()
        .get_attr("function")
        .unwrap();
    let d2_24 = list_val
        .get_item_by_index(2)
        .unwrap()
        .get_attr("function")
        .unwrap()
        .get_attr("parameters")
        .unwrap();
    let d2_25 = list_val
        .get_item_by_index(3)
        .unwrap()
        .get_attr("function")
        .unwrap()
        .get_attr("parameters")
        .unwrap();
    assert!(
        d1_24
            .downcast_object_ref::<PreparedMap>()
            .is_some_and(|m| m.cache.is_some()),
        "depth-1 24-key map must be a cached PreparedMap"
    );
    assert!(
        d1_25.downcast_object_ref::<PreparedMap>().is_none(),
        "depth-1 25-key map must stay unwrapped"
    );
    assert!(
        d2_24
            .downcast_object_ref::<PreparedMap>()
            .is_some_and(|m| m.cache.is_some()),
        "depth-2 24-key map must be a cached PreparedMap"
    );
    assert!(
        d2_25.downcast_object_ref::<PreparedMap>().is_none(),
        "depth-2 25-key map must stay unwrapped"
    );

    let st_hashed_sorted =
        ChatTemplateState::new(Some("{{ tools[4] | tojson(sort_keys=true) }}".into())).unwrap();
    let raw_hashed_sorted = st_hashed_sorted
        .apply(
            &messages,
            ChatTemplateParams {
                tools: Some(&width_tools),
                ..Default::default()
            },
        )
        .unwrap();
    let got_hashed_sorted = st_hashed_sorted
        .apply(
            &messages,
            ChatTemplateParams {
                tools: Some(width_prep.tools()),
                prepared_tools: Some(&width_prep),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(got_hashed_sorted, raw_hashed_sorted, "hashed sort_keys");

    let st_fn_unsorted =
        ChatTemplateState::new(Some("{{ tools[0].function | tojson }}".into())).unwrap();
    let st_fn_sorted = ChatTemplateState::new(Some(
        "{{ tools[0].function | tojson(sort_keys=true) }}".into(),
    ))
    .unwrap();
    let raw_fn_sorted = st_fn_sorted
        .apply(
            &messages,
            ChatTemplateParams {
                tools: Some(&width_tools),
                ..Default::default()
            },
        )
        .unwrap();
    let wp = || ChatTemplateParams {
        tools: Some(width_prep.tools()),
        prepared_tools: Some(&width_prep),
        ..Default::default()
    };
    for _ in 0..3 {
        let _ = st_fn_unsorted.apply(&messages, wp()).unwrap();
    }
    for pass in 0..3 {
        assert_eq!(
            st_fn_sorted.apply(&messages, wp()).unwrap(),
            raw_fn_sorted,
            "cached nested sort_keys pass={pass}"
        );
    }
    assert_eq!(
        BUDGET_SIZE_CALLS.with(std::cell::Cell::get) - sz_w0,
        0,
        "width_prep nested store must fit under min_json_len without exact sizing"
    );
    assert!(
        !width_prep.budget_sized(),
        "width_prep must stay lazily sized"
    );
}

fn assert_tojson_cache_separates(
    tools: &[serde_json::Value],
    a: (&ChatTemplateState, &str),
    b: (&ChatTemplateState, &str),
) {
    let messages = [serde_json::json!({"role": "user", "content": "hi"})];
    for rev in [false, true] {
        let prep = PreparedTools::new(tools.to_vec());
        let order = if rev { [b, a] } else { [a, b] };
        let p = || ChatTemplateParams {
            tools: Some(prep.tools()),
            prepared_tools: Some(&prep),
            ..Default::default()
        };
        for (slot, (st, exp)) in order.iter().enumerate() {
            for pass in 0..3 {
                assert_eq!(
                    st.apply(&messages, p()).unwrap(),
                    *exp,
                    "rev={rev} slot={slot} marked={} pass={pass}",
                    st.marked()
                );
            }
            let func0 = prep
                .value
                .get_item(&Value::from(0))
                .unwrap()
                .get_attr("function")
                .unwrap();
            assert_eq!(
                func0
                    .downcast_object_ref::<PreparedMap>()
                    .unwrap()
                    .kept_texts(),
                slot + 1,
                "rev={rev} slot={slot} marked={} must retain kept text",
                st.marked()
            );
            let s0 = TOJSON_STORE_CALLS.with(std::cell::Cell::get);
            assert_eq!(
                st.apply(&messages, p()).unwrap(),
                *exp,
                "rev={rev} slot={slot} marked={} hit",
                st.marked()
            );
            assert_eq!(
                TOJSON_STORE_CALLS.with(std::cell::Cell::get),
                s0,
                "rev={rev} slot={slot} marked={} stored on hit",
                st.marked()
            );
        }
        // Re-render `order[0]` after `order[1]` stored so a 1-slot overwrite fails.
        let s0 = TOJSON_STORE_CALLS.with(std::cell::Cell::get);
        assert_eq!(
            order[0].0.apply(&messages, p()).unwrap(),
            *order[0].1,
            "rev={rev} order[0] coexist replay"
        );
        assert_eq!(
            TOJSON_STORE_CALLS.with(std::cell::Cell::get),
            s0,
            "rev={rev} order[0] evicted by order[1]"
        );
    }
}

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
fn qwen4_template_translates_openai_efforts_and_reports_on_off_words() {
    let mut state = ChatTemplateState::new(Some(QWEN4_TEST_TEMPLATE.to_string())).unwrap();
    assert_eq!(
        state.native_reasoning_effort_values(),
        &["minimal", "low", "medium", "high", "xhigh", "max", "ultra"]
    );
    assert_eq!(state.native_reasoning_effort_off_values(), &["none", "off"]);

    let messages = [serde_json::json!({"role": "user", "content": "hi"})];
    for (input, thinking, expected) in [
        ("none", Some(false), "effort=off:hi:<think></think>"),
        ("off", None, "effort=off:hi:<think></think>"),
        ("minimal", Some(false), "effort=low:hi:<think>"),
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
            .unwrap_or_else(|e| panic!("{input}: {e}"));
        assert_eq!(rendered, expected, "{input}");
    }

    for kwargs in [
        HashMap::from([("reasoning_effort".to_string(), serde_json::json!("bogus"))]),
        HashMap::from([
            ("enable_thinking".to_string(), serde_json::json!(false)),
            ("reasoning_effort".to_string(), serde_json::json!("minimal")),
        ]),
        HashMap::from([
            ("enable_thinking".to_string(), serde_json::json!(true)),
            ("reasoning_effort".to_string(), serde_json::json!("none")),
        ]),
    ] {
        assert!(
            state
                .apply(
                    &messages,
                    ChatTemplateParams {
                        add_generation_prompt: true,
                        template_kwargs: Some(&kwargs),
                        ..Default::default()
                    },
                )
                .is_err(),
            "{kwargs:?}"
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
fn qwen4_detector_requires_template_refusal_not_runtime_failure() {
    const BROKEN_MEDIUM: &str = "\
{%- set enable_thinking = enable_thinking | default(none) -%}\
{%- set reasoning_effort = reasoning_effort | default(none) -%}\
{%- if reasoning_effort == 'medium' -%}{{ reasoning_effort | no_such_filter }}\
{%- elif reasoning_effort is not none and reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}\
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
effort={{ effort }}:<think>{% if effort == 'off' %}</think>{% endif %}";

    let state = ChatTemplateState::new(Some(BROKEN_MEDIUM.to_string())).unwrap();
    assert!(state.native_reasoning_effort_values().is_empty());
    let messages = [serde_json::json!({"role": "user", "content": "hi"})];
    let kwargs = HashMap::from([("reasoning_effort".to_string(), serde_json::json!("medium"))]);
    assert!(state
        .apply(
            &messages,
            ChatTemplateParams {
                add_generation_prompt: true,
                template_kwargs: Some(&kwargs),
                ..Default::default()
            },
        )
        .is_err());
}

#[test]
fn qwen4_detector_skips_templates_that_accept_ultra() {
    const WITH_ULTRA: &str = "\
{%- set enable_thinking = enable_thinking | default(none) -%}\
{%- set reasoning_effort = reasoning_effort | default(none) -%}\
{%- if reasoning_effort is not none and reasoning_effort not in ('ultra', 'xhigh', 'high', 'low', 'off') -%}\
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
effort={{ effort }}:<think>{% if effort == 'off' %}</think>{% endif %}";

    let state = ChatTemplateState::new(Some(WITH_ULTRA.to_string())).unwrap();
    assert!(state.native_reasoning_effort_values().is_empty());
    let messages = [serde_json::json!({"role": "user", "content": "hi"})];
    let kwargs = HashMap::from([("reasoning_effort".to_string(), serde_json::json!("ultra"))]);
    assert_eq!(
        state
            .apply(
                &messages,
                ChatTemplateParams {
                    add_generation_prompt: true,
                    template_kwargs: Some(&kwargs),
                    ..Default::default()
                },
            )
            .unwrap(),
        "effort=ultra:<think>"
    );
}

#[test]
fn qwen4_detector_skips_effort_only_templates_without_thinking_toggle() {
    const EFFORT_ONLY: &str = "\
{%- set reasoning_effort = reasoning_effort | default('high') -%}\
{%- if reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}\
{{- raise_exception('Unexpected reasoning effort ' ~ reasoning_effort) -}}\
{%- endif -%}effort={{ reasoning_effort }}:<think>{% if reasoning_effort == 'off' %}</think>{% endif %}";

    let state = ChatTemplateState::new(Some(EFFORT_ONLY.to_string())).unwrap();
    assert_eq!(state.thinking_toggle(), ThinkingToggle::None);
    assert!(state.native_reasoning_effort_values().is_empty());
    assert!(state.native_reasoning_effort_off_values().is_empty());
    let messages = [serde_json::json!({"role": "user", "content": "hi"})];
    let kwargs = HashMap::from([("reasoning_effort".to_string(), serde_json::json!("none"))]);
    assert!(state
        .apply(
            &messages,
            ChatTemplateParams {
                add_generation_prompt: true,
                template_kwargs: Some(&kwargs),
                ..Default::default()
            },
        )
        .is_err());
}

#[test]
fn qwen4_detector_skips_templates_where_effort_does_not_control_thinking() {
    const DEFAULT_OFF: &str = "\
{%- set enable_thinking = enable_thinking | default(false) -%}\
{%- set reasoning_effort = reasoning_effort | default('high') -%}\
{%- if reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}\
{{- raise_exception('Unexpected reasoning effort ' ~ reasoning_effort) -}}\
{%- endif -%}effort={{ reasoning_effort }}:{% if enable_thinking %}<think>{% endif %}";
    const DEFAULT_ON_INDEPENDENT: &str = "\
{%- set enable_thinking = enable_thinking | default(true) -%}\
{%- set reasoning_effort = reasoning_effort | default('high') -%}\
{%- if reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}\
{{- raise_exception('Unexpected reasoning effort ' ~ reasoning_effort) -}}\
{%- endif -%}effort={{ reasoning_effort }}:{% if enable_thinking %}<think>{% else %}<think></think>{% endif %}";

    let messages = [serde_json::json!({"role": "user", "content": "hi"})];
    let kwargs = HashMap::from([("reasoning_effort".to_string(), serde_json::json!("high"))]);
    for (source, thinking, expected) in [
        (DEFAULT_OFF, Some(true), "effort=high:<think>"),
        (
            DEFAULT_ON_INDEPENDENT,
            Some(false),
            "effort=high:<think></think>",
        ),
    ] {
        let state = ChatTemplateState::new(Some(source.to_string())).unwrap();
        assert!(
            state.native_reasoning_effort_values().is_empty(),
            "{source}"
        );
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
            .unwrap();
        assert_eq!(rendered, expected, "{source}");
    }
}

#[test]
fn qwen4_detector_requires_all_four_native_efforts_pairwise_distinct() {
    const XHIGH_EQUALS_OFF: &str = "\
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
{%- if effort in ('off', 'xhigh') -%}<think></think>{%- else -%}effort={{ effort }}:<think>{%- endif -%}";

    let state = ChatTemplateState::new(Some(XHIGH_EQUALS_OFF.to_string())).unwrap();
    assert!(state.native_reasoning_effort_values().is_empty());
    let messages = [serde_json::json!({"role": "user", "content": "hi"})];
    let kwargs = HashMap::from([("reasoning_effort".to_string(), serde_json::json!("max"))]);
    assert!(state
        .apply(
            &messages,
            ChatTemplateParams {
                add_generation_prompt: true,
                template_kwargs: Some(&kwargs),
                ..Default::default()
            },
        )
        .is_err());
}

#[test]
fn qwen4_named_pair_requires_every_template_to_match() {
    let messages = [serde_json::json!({"role": "user", "content": "hi"})];
    let tools = [serde_json::json!({"type": "function", "function": {"name": "f"}})];
    let boolean_tool_use =
        "{%- if enable_thinking is defined and not enable_thinking -%}off{%- else -%}on{%- endif -%}";
    let explicit_on_forces_high = "\
{%- set enable_thinking = enable_thinking | default(none) -%}\
{%- set reasoning_effort = reasoning_effort | default(none) -%}\
{%- if reasoning_effort is not none and reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}\
{{- raise_exception('Unexpected reasoning effort ' ~ reasoning_effort) -}}\
{%- endif -%}\
{%- if enable_thinking is none -%}\
{%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}\
{%- elif enable_thinking -%}\
{%- set effort = 'high' -%}\
{%- else -%}\
{%- set effort = 'off' -%}\
{%- endif -%}effort={{ effort }}";
    let call =
        |state: &ChatTemplateState, with_tools: bool, effort: &str, thinking: Option<bool>| {
            let kwargs =
                HashMap::from([("reasoning_effort".to_string(), serde_json::json!(effort))]);
            state.apply(
                &messages,
                ChatTemplateParams {
                    add_generation_prompt: true,
                    tools: with_tools.then_some(tools.as_slice()),
                    template_kwargs: Some(&kwargs),
                    thinking,
                    ..Default::default()
                },
            )
        };

    // Both default and tool_use match Qwen4: both map efforts.
    let both = ChatTemplateState::from_config(ConfigChatTemplates {
        default: Some(QWEN4_TEST_TEMPLATE.to_string()),
        tool_use: Some(format!("tool:{QWEN4_TEST_TEMPLATE}")),
    })
    .unwrap();
    assert!(!both.native_reasoning_effort_values().is_empty());
    assert_eq!(
        call(&both, false, "minimal", Some(false)).unwrap(),
        "effort=low:hi:<think>"
    );
    assert_eq!(
        call(&both, true, "minimal", Some(false)).unwrap(),
        "tool:effort=low:hi:<think>"
    );
    assert_eq!(
        call(&both, true, "none", Some(false)).unwrap(),
        "tool:effort=off:hi:<think></think>"
    );

    // Default matches Qwen4, boolean tool_use does not: neither maps nor infers.
    let mixed_bool = ChatTemplateState::from_config(ConfigChatTemplates {
        default: Some(QWEN4_TEST_TEMPLATE.to_string()),
        tool_use: Some(boolean_tool_use.to_string()),
    })
    .unwrap();
    assert!(mixed_bool.native_reasoning_effort_values().is_empty());
    assert!(mixed_bool.native_reasoning_effort_off_values().is_empty());
    assert!(call(&mixed_bool, false, "none", Some(false)).is_err());
    assert_eq!(
        call(&mixed_bool, true, "minimal", Some(false)).unwrap(),
        "off"
    );

    // Default matches Qwen4, tool_use variant does not: low must not become high.
    let mixed_variant = ChatTemplateState::from_config(ConfigChatTemplates {
        default: Some(QWEN4_TEST_TEMPLATE.to_string()),
        tool_use: Some(explicit_on_forces_high.to_string()),
    })
    .unwrap();
    assert!(mixed_variant.native_reasoning_effort_values().is_empty());
    assert_eq!(
        call(&mixed_variant, true, "low", None).unwrap(),
        "effort=low"
    );

    // Non-Qwen4 or absent default with Qwen4 tool_use: neither maps.
    for default in [Some(boolean_tool_use.to_string()), None] {
        let state = ChatTemplateState::from_config(ConfigChatTemplates {
            default,
            tool_use: Some(QWEN4_TEST_TEMPLATE.to_string()),
        })
        .unwrap();
        assert!(state.native_reasoning_effort_values().is_empty());
        assert!(call(&state, true, "none", Some(false)).is_err());
        assert!(call(&state, true, "minimal", Some(false)).is_err());
        assert_eq!(
            call(&state, true, "off", None).unwrap(),
            "effort=off:hi:<think></think>"
        );
    }
}

#[test]
fn prepared_tools_tojson_cache_separates_marked_and_unmarked_templates() {
    let specs = [crate::native::Added::plain("<|im_start|>".to_owned(), 1)];
    let controls = AddedTokens::build(&specs).unwrap().unwrap();
    let messages = [serde_json::json!({"role": "user", "content": "hi"})];
    let make_pair = |expr: &str| {
        let src = format!("{{{{ {expr} }}}}");
        let unmarked = ChatTemplateState::new(Some(src.clone())).unwrap();
        let mut marked = ChatTemplateState::new(Some(src)).unwrap();
        marked.mark_controls(&controls).unwrap();
        assert!(!unmarked.marked() && marked.marked());
        (unmarked, marked)
    };
    let ascii_ctrl_tools = vec![serde_json::json!({
        "type": "function",
        "function": {"name": "f", "description": "\u{FDD0}<|ctrl|>\u{FDD1}"}
    })];
    let (u_asc, m_asc) = make_pair("tools[0].function | tojson(ensure_ascii=true)");
    let raw_u = u_asc
        .apply(
            &messages,
            ChatTemplateParams {
                tools: Some(&ascii_ctrl_tools),
                ..Default::default()
            },
        )
        .unwrap();
    let raw_m = m_asc
        .apply(
            &messages,
            ChatTemplateParams {
                tools: Some(&ascii_ctrl_tools),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(
        raw_u,
        r#"{"name": "f", "description": "\ufdd0<|ctrl|>\ufdd1"}"#
    );
    assert_eq!(
        raw_m,
        "{\"name\": \"f\", \"description\": \"\u{FDD0}<|ctrl|>\u{FDD1}\"}"
    );
    assert_tojson_cache_separates(&ascii_ctrl_tools, (&u_asc, &raw_u), (&m_asc, &raw_m));

    let err_cases = [
        (
            vec![serde_json::json!({
                "type": "function",
                "function": {"name": "f", "description": "\u{FDD0}a\"b\u{FDD1}"}
            })],
            "tools[0].function | tojson",
            "cannot escape characters inside a control token",
        ),
        (
            vec![serde_json::json!({
                "type": "function",
                "function": {"name": "f", "description": "\u{FDD0}日本語\u{FDD1}"}
            })],
            "tools[0].function | tojson(ensure_ascii=true)",
            "cannot escape non-ASCII control token",
        ),
    ];
    for (tools, expr, err_needle) in err_cases {
        let (st_u, st_m) = make_pair(expr);
        let raw_ok = st_u
            .apply(
                &messages,
                ChatTemplateParams {
                    tools: Some(&tools),
                    ..Default::default()
                },
            )
            .unwrap();
        let raw_err = st_m
            .apply(
                &messages,
                ChatTemplateParams {
                    tools: Some(&tools),
                    ..Default::default()
                },
            )
            .unwrap_err()
            .to_string();
        assert!(raw_err.contains(err_needle), "expr={expr} err={raw_err}");

        // Success cached first, then marked error still raised.
        let prep_ok_first = PreparedTools::new(tools.clone());
        let p1 = || ChatTemplateParams {
            tools: Some(prep_ok_first.tools()),
            prepared_tools: Some(&prep_ok_first),
            ..Default::default()
        };
        for pass in 0..3 {
            assert_eq!(
                st_u.apply(&messages, p1()).unwrap(),
                raw_ok,
                "ok-first expr={expr} pass={pass}"
            );
        }
        assert_eq!(
            st_m.apply(&messages, p1()).unwrap_err().to_string(),
            raw_err,
            "ok-first marked err expr={expr}"
        );

        // Marked error twice (crossing `seen` into `store`), then unmarked success still works.
        let prep_err_first = PreparedTools::new(tools);
        let p2 = || ChatTemplateParams {
            tools: Some(prep_err_first.tools()),
            prepared_tools: Some(&prep_err_first),
            ..Default::default()
        };
        for pass in 0..2 {
            assert_eq!(
                st_m.apply(&messages, p2()).unwrap_err().to_string(),
                raw_err,
                "err-first expr={expr} pass={pass}"
            );
        }
        for pass in 0..3 {
            assert_eq!(
                st_u.apply(&messages, p2()).unwrap(),
                raw_ok,
                "err-first unmarked ok expr={expr} pass={pass}"
            );
        }
    }
}

#[test]
fn prepared_tools_tojson_cache_separates_item_separator() {
    let tools = vec![serde_json::json!({
        "type": "function",
        "function": {"name": "f", "description": "d"}
    })];
    let messages = [serde_json::json!({"role": "user", "content": "hi"})];
    let a = ChatTemplateState::new(Some(
        "{{ tools[0].function | tojson(separators=[',', ': ']) }}".to_owned(),
    ))
    .unwrap();
    let b = ChatTemplateState::new(Some(
        "{{ tools[0].function | tojson(separators=[', ', ': ']) }}".to_owned(),
    ))
    .unwrap();
    let raw_a = a
        .apply(
            &messages,
            ChatTemplateParams {
                tools: Some(&tools),
                ..Default::default()
            },
        )
        .unwrap();
    let raw_b = b
        .apply(
            &messages,
            ChatTemplateParams {
                tools: Some(&tools),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(raw_a, r#"{"name": "f","description": "d"}"#);
    assert_eq!(raw_b, r#"{"name": "f", "description": "d"}"#);
    assert_tojson_cache_separates(&tools, (&a, &raw_a), (&b, &raw_b));
}

#[test]
fn prepared_tools_tojson_cache_separates_key_separator() {
    let tools = vec![serde_json::json!({
        "type": "function",
        "function": {"name": "f", "description": "d"}
    })];
    let messages = [serde_json::json!({"role": "user", "content": "hi"})];
    let a = ChatTemplateState::new(Some(
        "{{ tools[0].function | tojson(separators=[', ', ':']) }}".to_owned(),
    ))
    .unwrap();
    let b = ChatTemplateState::new(Some(
        "{{ tools[0].function | tojson(separators=[', ', ': ']) }}".to_owned(),
    ))
    .unwrap();
    let raw_a = a
        .apply(
            &messages,
            ChatTemplateParams {
                tools: Some(&tools),
                ..Default::default()
            },
        )
        .unwrap();
    let raw_b = b
        .apply(
            &messages,
            ChatTemplateParams {
                tools: Some(&tools),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(raw_a, r#"{"name":"f", "description":"d"}"#);
    assert_eq!(raw_b, r#"{"name": "f", "description": "d"}"#);
    assert_tojson_cache_separates(&tools, (&a, &raw_a), (&b, &raw_b));
}

#[test]
fn min_json_len_never_exceeds_compact_json_len_across_generated_values() {
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }
        fn pick(&mut self, n: usize) -> usize {
            (self.next() as usize) % n
        }
    }
    const STRS: &[&str] = &[
        "",
        "a",
        "\"\\",
        "\n\r\t\x08\x0c",
        "\x00\x01\x1f",
        "resum\u{00E9}",
        "\u{65E5}\u{672C}\u{8A9E}",
        "\u{1F600}\u{2028}\u{2029}",
        "plain_ascii_key_with_quotes\"and\\slash",
    ];
    let nums: Vec<JsonValue> = vec![
        serde_json::json!(0),
        serde_json::json!(-1),
        serde_json::json!(i64::MIN),
        serde_json::json!(i64::MAX),
        serde_json::json!(u64::MAX),
        serde_json::json!(0.0),
        serde_json::json!(-0.0),
        serde_json::json!(1e-10),
        serde_json::json!(1e-6),
        serde_json::json!(1e-4),
        serde_json::json!(1e20),
        serde_json::json!(12.345_678_901_234_567),
    ];
    fn gen_val(rng: &mut Rng, nums: &[JsonValue], depth: usize) -> JsonValue {
        if depth == 0 {
            return match rng.pick(5) {
                0 => JsonValue::Null,
                1 => JsonValue::Bool(rng.pick(2) == 0),
                2 => nums[rng.pick(nums.len())].clone(),
                3 => JsonValue::String(STRS[rng.pick(STRS.len())].to_string()),
                _ => serde_json::json!({}),
            };
        }
        match rng.pick(7) {
            0 => JsonValue::Null,
            1 => JsonValue::Bool(rng.pick(2) == 0),
            2 => nums[rng.pick(nums.len())].clone(),
            3 => JsonValue::String(STRS[rng.pick(STRS.len())].to_string()),
            4 => {
                let len = rng.pick(5);
                JsonValue::Array((0..len).map(|_| gen_val(rng, nums, depth - 1)).collect())
            }
            5 => {
                let len = rng.pick(5);
                let mut m = serde_json::Map::new();
                for i in 0..len {
                    let k = format!("{}_{i}", STRS[rng.pick(STRS.len())]);
                    m.insert(k, gen_val(rng, nums, depth - 1));
                }
                JsonValue::Object(m)
            }
            _ => serde_json::json!([]),
        }
    }

    // Fixed edge cases: empty containers, all 32 control bytes, deep nesting, wide 100-key map.
    let all_ctrl: String = (0u8..=0x1f).map(char::from).collect();
    let mut deep = serde_json::json!(1);
    for _ in 0..20 {
        deep = serde_json::json!({"d": [deep]});
    }
    let mut wide = serde_json::Map::new();
    for i in 0..100 {
        wide.insert(format!("k_{i}"), serde_json::json!(i));
    }
    let mut fixed_sets: Vec<Vec<JsonValue>> = vec![
        vec![],
        vec![serde_json::json!({})],
        vec![serde_json::json!([])],
        vec![serde_json::json!({"": ""})],
        vec![serde_json::json!({"ctrl": all_ctrl})],
        vec![deep],
        vec![JsonValue::Object(wide)],
    ];
    for n in &nums {
        fixed_sets.push(vec![n.clone()]);
    }
    for s in STRS {
        fixed_sets.push(vec![JsonValue::String((*s).to_string())]);
    }
    for (idx, set) in fixed_sets.iter().enumerate() {
        let min_l = min_json_len(set);
        let exact_utf8 = compact_json_len(set);
        let exact_ascii = serialize_with_python_json(set, None, JsonSeparators::compact(), true)
            .unwrap()
            .len();
        assert!(
            min_l <= exact_utf8,
            "fixed idx={idx}: min={min_l} > utf8={exact_utf8}"
        );
        assert!(
            min_l <= exact_ascii,
            "fixed idx={idx}: min={min_l} > ascii={exact_ascii}"
        );
    }

    let mut rng = Rng(0x0132_222b_2026_1220);
    for i in 0..10_000 {
        let n = rng.pick(4);
        let set: Vec<JsonValue> = (0..n).map(|_| gen_val(&mut rng, &nums, 3)).collect();
        let min_l = min_json_len(&set);
        let exact_utf8 = compact_json_len(&set);
        let exact_ascii = serialize_with_python_json(&set, None, JsonSeparators::compact(), true)
            .unwrap()
            .len();
        assert!(
            min_l <= exact_utf8,
            "gen i={i}: min={min_l} > utf8={exact_utf8}"
        );
        assert!(
            min_l <= exact_ascii,
            "gen i={i}: min={min_l} > ascii={exact_ascii}"
        );
    }
}

#[test]
fn prepared_tools_min_json_len_runs_once_across_16_nodes() {
    let tools: Vec<serde_json::Value> = (0..16)
        .map(|i| {
            serde_json::json!({
                "type": "function",
                "function": {
                    "name": format!("f{i}"),
                    "description": "x".repeat(4096),
                    "parameters": {"type": "object", "properties": {"a": {"type": "string"}}}
                }
            })
        })
        .collect();
    let messages = vec![serde_json::json!({"role": "user", "content": "hi"})];
    let states: Vec<_> = (0..16)
        .map(|i| {
            ChatTemplateState::new(Some(format!("{{{{ tools[{i}].function | tojson }}}}"))).unwrap()
        })
        .collect();
    for _ in 0..10 {
        let prep = Arc::new(PreparedTools::new(tools.clone()));
        for st in &states {
            let _ = st
                .apply(
                    &messages,
                    ChatTemplateParams {
                        tools: Some(prep.tools()),
                        prepared_tools: Some(&prep),
                        ..Default::default()
                    },
                )
                .unwrap();
        }
        assert!(!prep.budget_touched());
        let barrier = Arc::new(std::sync::Barrier::new(16));
        let walks: usize = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..16)
                .map(|i| {
                    let prep = Arc::clone(&prep);
                    let barrier = Arc::clone(&barrier);
                    let st = &states[i];
                    let messages = &messages;
                    scope.spawn(move || {
                        MIN_SIZE_CALLS.with(|c| c.set(0));
                        barrier.wait();
                        let _ = st
                            .apply(
                                messages,
                                ChatTemplateParams {
                                    tools: Some(prep.tools()),
                                    prepared_tools: Some(&prep),
                                    ..Default::default()
                                },
                            )
                            .unwrap();
                        MIN_SIZE_CALLS.with(std::cell::Cell::get)
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).sum()
        });
        assert_eq!(
            walks, 1,
            "min_json_len walked {walks} times across 16 nodes"
        );
        assert!(prep.budget_touched());
    }
}

#[test]
fn prepared_tools_nested_first_use_barrier_hits_on_third_render() {
    let tools = vec![serde_json::json!({
        "type": "function",
        "function": {
            "name": "solo",
            "description": "y".repeat(4096),
            "parameters": {"type": "object"}
        }
    })];
    let messages = vec![serde_json::json!({"role": "user", "content": "hi"})];
    let st = ChatTemplateState::new(Some("{{ tools[0].function | tojson }}".into())).unwrap();
    let expected = st
        .apply(
            &messages,
            ChatTemplateParams {
                tools: Some(&tools),
                ..Default::default()
            },
        )
        .unwrap();
    for _ in 0..1_200 {
        let prep = Arc::new(PreparedTools::new(tools.clone()));
        let barrier = Arc::new(std::sync::Barrier::new(2));
        let worker_stores: usize = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..2)
                .map(|_| {
                    let prep = Arc::clone(&prep);
                    let barrier = Arc::clone(&barrier);
                    let st = &st;
                    let messages = &messages;
                    let expected = &expected;
                    scope.spawn(move || {
                        let s0 = TOJSON_STORE_CALLS.with(std::cell::Cell::get);
                        barrier.wait();
                        let got = st
                            .apply(
                                messages,
                                ChatTemplateParams {
                                    tools: Some(prep.tools()),
                                    prepared_tools: Some(&prep),
                                    ..Default::default()
                                },
                            )
                            .unwrap();
                        assert_eq!(got, *expected);
                        TOJSON_STORE_CALLS.with(std::cell::Cell::get) - s0
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).sum()
        });
        assert_eq!(
            worker_stores, 1,
            "exactly one concurrent first render must store, got {worker_stores}"
        );
        let s3 = TOJSON_STORE_CALLS.with(std::cell::Cell::get);
        let third = st
            .apply(
                &messages,
                ChatTemplateParams {
                    tools: Some(prep.tools()),
                    prepared_tools: Some(&prep),
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(third, expected);
        assert_eq!(
            TOJSON_STORE_CALLS.with(std::cell::Cell::get) - s3,
            0,
            "third render must hit after two concurrent first renders"
        );
    }
}

/// Prepared tools match raw serialization across owned/borrowed messages,
/// `add_generation_prompt` both ways, `template_kwargs`, and `PreparedMap` methods.
#[test]
fn prepared_tools_match_raw_across_entry_modes_and_map_methods() {
    let tools = vec![serde_json::json!({
        "type": "function",
        "function": {
            "name": "query",
            "description": "run query",
            "parameters": {
                "type": "object",
                "properties": {"q": {"type": "string"}},
                "required": ["q"]
            }
        }
    })];
    let prepared = PreparedTools::new(tools.clone());
    let tpl = concat!(
        "{% if tools %}",
        "{{ tools | tojson }}|",
        "{{ tools[0].function.keys() | list | join(',') }}|",
        "{{ tools[0].function.values() | list | length }}|",
        "{{ tools[0].function.items() | list | length }}|",
        "{{ tools[0].function.get('name') }}|",
        "{{ tools[0].function.get('nope', 'd') }}",
        "{% endif %}|",
        "{{ add_generation_prompt }}|{{ tag | default('none') }}|",
        "{% for m in messages %}{{ m.role }}:{{ m.content }};{% endfor %}"
    );
    let state = ChatTemplateState::new(Some(tpl.to_string())).unwrap();
    let messages = vec![
        serde_json::json!({"role": "user", "content": "hi"}),
        serde_json::json!({"role": "assistant", "content": "ok"}),
    ];
    let mut kwargs = HashMap::new();
    kwargs.insert("tag".to_string(), serde_json::json!("k"));

    for add_gen in [false, true] {
        for with_tools in [false, true] {
            for with_kw in [false, true] {
                let raw_borrowed = state
                    .apply_messages(
                        Cow::Borrowed(&messages),
                        ChatTemplateParams {
                            add_generation_prompt: add_gen,
                            tools: with_tools.then_some(tools.as_slice()),
                            template_kwargs: with_kw.then_some(&kwargs),
                            ..Default::default()
                        },
                        WideOwnedMessage::Lazy,
                    )
                    .unwrap();
                let prep_borrowed = state
                    .apply_messages(
                        Cow::Borrowed(&messages),
                        ChatTemplateParams {
                            add_generation_prompt: add_gen,
                            tools: with_tools.then_some(prepared.tools()),
                            prepared_tools: with_tools.then_some(&prepared),
                            template_kwargs: with_kw.then_some(&kwargs),
                            ..Default::default()
                        },
                        WideOwnedMessage::Lazy,
                    )
                    .unwrap();
                assert_eq!(prep_borrowed, raw_borrowed);
                let prep_owned = state
                    .apply_messages(
                        Cow::Owned(messages.clone()),
                        ChatTemplateParams {
                            add_generation_prompt: add_gen,
                            tools: with_tools.then_some(prepared.tools()),
                            prepared_tools: with_tools.then_some(&prepared),
                            template_kwargs: with_kw.then_some(&kwargs),
                            ..Default::default()
                        },
                        WideOwnedMessage::Lazy,
                    )
                    .unwrap();
                assert_eq!(prep_owned, raw_borrowed);
            }
        }
    }
}

/// Direct `PreparedMap::call_method` matches `pycompat` across 0/1/24 (linear) and
/// 25 (hashed) key maps for every value probe and error on `get`/`keys`/`values`/`items`.
#[test]
fn prepared_map_call_method_matches_pycompat_across_linear_and_hashed_forms() {
    let make_map = |n: usize| -> JsonValue {
        let mut map = serde_json::Map::with_capacity(n);
        if n > 0 {
            map.insert("a".to_string(), serde_json::json!("alpha"));
        }
        for i in 1..n {
            map.insert(format!("k{i:02}"), serde_json::json!(i));
        }
        JsonValue::Object(map)
    };
    let tools = vec![make_map(0), make_map(1), make_map(24), make_map(25)];
    let prepared = PreparedTools::new(tools.clone());
    assert!(matches!(
        prepared
            .value
            .get_item(&Value::from(0))
            .unwrap()
            .downcast_object_ref::<PreparedMap>()
            .unwrap()
            .inner,
        PreparedMapInner::Linear(_)
    ));
    assert!(matches!(
        prepared
            .value
            .get_item(&Value::from(2))
            .unwrap()
            .downcast_object_ref::<PreparedMap>()
            .unwrap()
            .inner,
        PreparedMapInner::Linear(_)
    ));
    assert!(matches!(
        prepared
            .value
            .get_item(&Value::from(3))
            .unwrap()
            .downcast_object_ref::<PreparedMap>()
            .unwrap()
            .inner,
        PreparedMapInner::Hashed(_)
    ));

    let value_cases = [
        "m.get('a')",
        "m.get('missing')",
        "m.get('missing', no_such_var)",
        "m.get('a', no_such_var)",
        "m.get('missing', none)",
        "m.get('missing', false)",
        "m.get('missing', 0)",
        "m.get('missing', '')",
        "m.get('missing', 'fb')",
        "m.get('missing', [1, 2])",
        "m.get(no_such_var)",
        "m.get(no_such_var, no_such_var)",
        "m.get(no_such_var, 'fb')",
        "m.get(none)",
        "m.get(none, 'fb')",
        "m.get(0)",
        "m.get(0, 'fb')",
        "m.get([1, 2], 'fb')",
        "m.keys() | list",
        "m.values() | list",
        "m.items() | list",
    ];
    let error_cases = [
        "m.get()",
        "m.get('a', 'b', 'c')",
        "m.get(key='a')",
        "m.get('a', default='b')",
        "m.keys(1)",
        "m.keys(no_such_var)",
        "m.keys(a=1)",
        "m.values(1)",
        "m.values(none)",
        "m.items(1)",
        "m.items(a=1)",
        "m.pop('a')",
    ];

    let messages = [serde_json::json!({"role": "user", "content": "Hi"})];
    for idx in 0..tools.len() {
        for expr in value_cases {
            let tpl = format!(
                "{{%- set m = tools[{idx}] -%}}\
                 {{%- set r = {expr} -%}}\
                 none={{{{ r is none }}}}|\
                 def={{{{ r is defined }}}}|\
                 undef={{{{ r is undefined }}}}|\
                 truth={{{{ true if r else false }}}}|\
                 str={{{{ r | string }}}}|\
                 json={{{{ r | tojson }}}}|\
                 eqnone={{{{ r == none }}}}"
            );
            let state = ChatTemplateState::new(Some(tpl)).unwrap();
            let raw = state
                .apply(
                    &messages,
                    ChatTemplateParams {
                        tools: Some(&tools),
                        ..Default::default()
                    },
                )
                .unwrap();
            let got = state
                .apply(
                    &messages,
                    ChatTemplateParams {
                        tools: Some(prepared.tools()),
                        prepared_tools: Some(&prepared),
                        ..Default::default()
                    },
                )
                .unwrap();
            assert_eq!(got, raw, "size_idx={idx} expr={expr}");
            if expr == "m.get('missing', no_such_var)" {
                assert_eq!(
                    got,
                    "none=True|def=True|undef=False|truth=False|str=None|json=null|eqnone=True"
                );
            }
        }
        for expr in error_cases {
            let tpl = format!(
                "{{%- set m = tools[{idx}] -%}}\
                 {{%- set r = {expr} -%}}\
                 none={{{{ r is none }}}}|def={{{{ r is defined }}}}|str={{{{ r | string }}}}|json={{{{ r | tojson }}}}"
            );
            let state = ChatTemplateState::new(Some(tpl)).unwrap();
            let raw = state.apply(
                &messages,
                ChatTemplateParams {
                    tools: Some(&tools),
                    ..Default::default()
                },
            );
            let got = state.apply(
                &messages,
                ChatTemplateParams {
                    tools: Some(prepared.tools()),
                    prepared_tools: Some(&prepared),
                    ..Default::default()
                },
            );
            match (raw, got) {
                (Ok(r), Ok(g)) => assert_eq!(g, r, "size_idx={idx} ok expr={expr}"),
                (Err(r), Err(g)) => {
                    assert_eq!(
                        g.to_string(),
                        r.to_string(),
                        "size_idx={idx} err expr={expr}"
                    );
                }
                (r, g) => panic!("size_idx={idx} expr={expr} mismatch: raw={r:?} got={g:?}"),
            }
        }
    }
}

/// A checkpoint's processor template renders the requests that declare no
/// tools and the configuration's templates the ones that do, as the
/// engine's server resolves them; the content format answers for the
/// template selected. One equal to the default template, or one beside a
/// configuration without any template, is not kept; one beside a
/// configuration that names only a `tool_use` template is its default; a
/// replacement template drops it.
#[test]
fn a_checkpoint_s_processor_template_renders_a_request_without_tools() {
    let default = "default:{{ messages[0]['content'] }}";
    let processor = "processor:{% for message in messages %}\
         {% for part in message['content'] %}{{ part['text'] }}{% endfor %}{% endfor %}";
    let messages = [serde_json::json!({"role": "user", "content": "Hi"})];
    let tools = [serde_json::json!({"type": "function", "function": {"name": "f"}})];
    let with_tools = || ChatTemplateParams {
        tools: Some(&tools),
        ..Default::default()
    };
    let templates = || ConfigChatTemplates {
        default: Some(default.to_string()),
        tool_use: Some("tool_use:{{ tools | length }}".to_string()),
    };

    let mut state =
        ChatTemplateState::from_checkpoint(templates(), Some(processor.to_string())).unwrap();
    assert!(format!("{state:?}").contains("has_processor: true"));
    assert_eq!(
        state
            .apply(&messages, ChatTemplateParams::default())
            .unwrap(),
        "processor:Hi"
    );
    assert_eq!(state.apply(&messages, with_tools()).unwrap(), "tool_use:1");
    assert_eq!(
        state.content_format_for_tools(false),
        ChatTemplateContentFormat::OpenAI
    );
    assert_eq!(
        state.content_format_for_tools(true),
        ChatTemplateContentFormat::String
    );
    assert_eq!(state.content_format(), ChatTemplateContentFormat::String);
    state.set("alone:{{ tools is none }}".to_string()).unwrap();
    assert!(format!("{state:?}").contains("has_processor: false"));
    assert_eq!(
        state
            .apply(&messages, ChatTemplateParams::default())
            .unwrap(),
        "alone:True"
    );

    let equal = ChatTemplateState::from_checkpoint(templates(), Some(default.to_string())).unwrap();
    assert!(format!("{equal:?}").contains("has_processor: false"));
    assert_eq!(
        equal
            .apply(&messages, ChatTemplateParams::default())
            .unwrap(),
        "default:Hi"
    );

    // Beside a configuration that names only a `tool_use` template, the
    // processor's is the default: a request without tools renders through
    // it, one with tools through `tool_use`. One that does not compile
    // leaves the configuration's template as it is: none for a request
    // without tools. Beside a configuration without any template it is not
    // kept.
    let processor_plain = "processor:{{ messages[0]['content'] }}";
    let tool_use_only = || ConfigChatTemplates {
        default: None,
        tool_use: Some("tool_use:{{ tools | length }}".to_string()),
    };
    let without_default =
        ChatTemplateState::from_checkpoint(tool_use_only(), Some(processor_plain.to_string()))
            .unwrap();
    assert!(format!("{without_default:?}").contains("has_processor: false"));
    assert_eq!(
        without_default
            .apply(&messages, ChatTemplateParams::default())
            .unwrap(),
        "processor:Hi"
    );
    assert_eq!(
        without_default.apply(&messages, with_tools()).unwrap(),
        "tool_use:1"
    );
    let without_any = ChatTemplateState::from_checkpoint(
        ConfigChatTemplates::default(),
        Some(processor.to_string()),
    )
    .unwrap();
    assert!(format!("{without_any:?}").contains("has_processor: false"));
    assert!(without_any
        .apply(&messages, ChatTemplateParams::default())
        .is_err());
    let broken_without_default =
        ChatTemplateState::from_checkpoint(tool_use_only(), Some("{{".to_string())).unwrap();
    assert!(broken_without_default
        .apply(&messages, ChatTemplateParams::default())
        .is_err());
    assert_eq!(
        broken_without_default
            .apply(&messages, with_tools())
            .unwrap(),
        "tool_use:1"
    );
    assert!(ChatTemplateState::from_checkpoint(tool_use_only(), None)
        .unwrap()
        .apply(&messages, ChatTemplateParams::default())
        .is_err());

    // Taken as the default, the processor's template prepares every
    // request, so it is taken only when it agrees with `tool_use` on how a
    // request's thinking is prepared and read (here: a toggle `tool_use`
    // has none of) and on how a history tool call's arguments are written
    // (here: `tool_use` concatenates them, the processor's quotes them
    // again); one that disagrees is not used either.
    let thinking_processor =
        "processor:{% if enable_thinking %}<think>{% endif %}{{ messages[0]['content'] }}";
    let disagreeing_on_thinking =
        ChatTemplateState::from_checkpoint(tool_use_only(), Some(thinking_processor.to_string()))
            .unwrap();
    assert!(disagreeing_on_thinking
        .apply(&messages, ChatTemplateParams::default())
        .is_err());
    assert_eq!(
        disagreeing_on_thinking
            .apply(&messages, with_tools())
            .unwrap(),
        "tool_use:1"
    );
    let arguments_concatenated = "{% for m in messages %}{% for c in m.tool_calls or [] %}\
                                  {{ 'args=' + c.function.arguments }}{% endfor %}{% endfor %}";
    let concatenating_tool_use = || ConfigChatTemplates {
        default: None,
        tool_use: Some(arguments_concatenated.to_string()),
    };
    let quoting = ChatTemplateState::from_checkpoint(
        concatenating_tool_use(),
        Some(
            "{% for m in messages %}{% for c in m.tool_calls or [] %}\
             {{ c.function.arguments | tojson }}{% endfor %}{% endfor %}"
                .to_string(),
        ),
    )
    .unwrap();
    assert!(quoting.raw_tool_call_arguments());
    assert!(quoting
        .apply(&messages, ChatTemplateParams::default())
        .is_err());
    let concatenating_too = ChatTemplateState::from_checkpoint(
        concatenating_tool_use(),
        Some(format!("processor:{arguments_concatenated}")),
    )
    .unwrap();
    assert!(concatenating_too.raw_tool_call_arguments());
    assert!(concatenating_too
        .apply(&messages, ChatTemplateParams::default())
        .is_ok());

    // One that agrees prepares requests of both shapes by its answers,
    // where the configuration alone answered none (no toggle): a request
    // with tools is prepared for the switch both templates read. The
    // content format still follows the template selected.
    let switching_processor = format!("{{% if enable_thinking %}}<think>{{% endif %}}{processor}");
    let switching_tool_use = ConfigChatTemplates {
        default: None,
        tool_use: Some(
            "{% if enable_thinking %}<think>{% endif %}tool_use:\
             {% if tools %}{{ tools | length }}{% endif %}"
                .to_string(),
        ),
    };
    let switching_alone = ChatTemplateState::from_checkpoint(
        ConfigChatTemplates {
            default: None,
            tool_use: switching_tool_use.tool_use.clone(),
        },
        None,
    )
    .unwrap();
    assert_eq!(switching_alone.thinking_toggle(), ThinkingToggle::None);
    let switching =
        ChatTemplateState::from_checkpoint(switching_tool_use, Some(switching_processor.clone()))
            .unwrap();
    let processor_alone = ChatTemplateState::new(Some(switching_processor)).unwrap();
    assert_ne!(processor_alone.thinking_toggle(), ThinkingToggle::None);
    assert_eq!(
        switching.thinking_toggle(),
        processor_alone.thinking_toggle()
    );
    assert_eq!(
        switching.thinking_key_name(),
        processor_alone.thinking_key_name()
    );
    assert_eq!(
        switching.content_format_for_tools(false),
        ChatTemplateContentFormat::OpenAI
    );
    assert_eq!(
        switching.content_format_for_tools(true),
        ChatTemplateContentFormat::String
    );

    // A processor template that disagrees with the default one on how a
    // request's thinking is prepared (here: a toggle the default has
    // none of) is not used: the render would not match the parse.
    let thinking = "{% if enable_thinking %}<think>{% endif %}{{ messages[0]['content'] }}";
    let disagreeing =
        ChatTemplateState::from_checkpoint(templates(), Some(thinking.to_string())).unwrap();
    assert!(format!("{disagreeing:?}").contains("has_processor: false"));
    assert_eq!(
        disagreeing
            .apply(&messages, ChatTemplateParams::default())
            .unwrap(),
        "default:Hi"
    );
    let agreeing = ChatTemplateState::from_checkpoint(
        ConfigChatTemplates {
            default: Some(thinking.to_string()),
            tool_use: None,
        },
        Some(
            "processor:{{ messages[0]['content'] }}{% if enable_thinking %}<think>{% endif %}"
                .to_string(),
        ),
    )
    .unwrap();
    assert!(format!("{agreeing:?}").contains("has_processor: true"));

    // The raw-arguments answer compared is the one the gateway reads: in
    // a named pair the `tool_use` template's, not the default's.
    let concatenating = "{% for m in messages %}{% for c in m.tool_calls or [] %}\
                         {{ 'args=' + c.function.arguments }}{% endfor %}{% endfor %}";
    let named_pair = || ConfigChatTemplates {
        default: Some("{{ messages | length }}".to_string()),
        tool_use: Some(concatenating.to_string()),
    };
    let kept = ChatTemplateState::from_checkpoint(
        named_pair(),
        Some(format!("processor:{concatenating}")),
    )
    .unwrap();
    assert!(kept.raw_tool_call_arguments());
    assert!(format!("{kept:?}").contains("has_processor: true"));
    let dropped = ChatTemplateState::from_checkpoint(
        named_pair(),
        Some(
            "{% for m in messages %}{% for c in m.tool_calls or [] %}\
             {{ c.function.arguments | tojson }}{% endfor %}{% endfor %}"
                .to_string(),
        ),
    )
    .unwrap();
    assert!(format!("{dropped:?}").contains("has_processor: false"));

    // A processor template that does not compile leaves the tokenizer's
    // templates serving every request; the configuration's own still
    // fails the load, as before.
    let broken = ChatTemplateState::from_checkpoint(templates(), Some("{{".to_string())).unwrap();
    assert!(format!("{broken:?}").contains("has_processor: false"));
    assert_eq!(
        broken
            .apply(&messages, ChatTemplateParams::default())
            .unwrap(),
        "default:Hi"
    );
    assert!(ChatTemplateState::from_checkpoint(
        ConfigChatTemplates {
            default: Some("{{".to_string()),
            tool_use: None,
        },
        None,
    )
    .is_err());
}

/// The answer to how a history tool call's arguments are written comes
/// from the `tool_use` template of a named pair: the default one has no
/// tool-call branch to ask.
#[test]
fn a_named_pair_answers_tool_call_arguments_from_the_tool_use_template() {
    let concatenating = "{% for m in messages %}{% for c in m.tool_calls or [] %}\
                         {{ 'args=' + c.function.arguments }}{% endfor %}{% endfor %}";
    let alone = ChatTemplateState::new(Some(concatenating.to_string())).unwrap();
    assert!(alone.raw_tool_call_arguments());
    let pair = ChatTemplateState::from_config(ConfigChatTemplates {
        default: Some("{{ messages | length }}".to_string()),
        tool_use: Some(concatenating.to_string()),
    })
    .unwrap();
    assert!(pair.raw_tool_call_arguments());
    let plain = ChatTemplateState::from_config(ConfigChatTemplates {
        default: Some("{{ messages | length }}".to_string()),
        tool_use: Some("{{ tools | tojson }}".to_string()),
    })
    .unwrap();
    assert!(!plain.raw_tool_call_arguments());
}

/// A template file is read as written: a newline before its first block
/// is the template's and reaches the prompt, as it does through the
/// engine's chat utils, which read the file whole; exactly one trailing
/// newline of the source is dropped, as Jinja2 drops it.
#[test]
fn a_template_file_keeps_the_newline_it_opens_with() {
    let dir = tempfile::tempdir().unwrap();
    let render = |source: &str| {
        let path = dir.path().join("chat_template.jinja");
        fs::write(&path, source).unwrap();
        let template = load_chat_template_from_file(path.to_str().unwrap())
            .unwrap()
            .unwrap();
        let state = ChatTemplateState::new(Some(template)).unwrap();
        state
            .apply(
                &[serde_json::json!({"role": "user", "content": "Hi"})],
                ChatTemplateParams::default(),
            )
            .unwrap()
    };
    // Text around the blocks, as the templates of the record open (a `{%-`
    // tag strips the whitespace before it, and `trim_blocks` the newline
    // after a tag, in both engines alike).
    let body = "<s>{% for m in messages %}<|{{ m.role }}|>{{ m.content }}{% endfor %}</s>";
    assert_eq!(render(&format!("\n{body}")), "\n<s><|user|>Hi</s>");
    assert_eq!(render(&format!("\n{body}\n")), "\n<s><|user|>Hi</s>");
    assert_eq!(render(&format!("\n{body}\n\n")), "\n<s><|user|>Hi</s>\n");
    assert_eq!(render(&format!("  {body}  ")), "  <s><|user|>Hi</s>  ");
}

/// The load warning counts a backslash-n in the template's text, not one
/// inside a tag (a string literal the template engine's escape turns into a
/// newline), and a real newline is no such pair.
#[test]
fn a_backslash_n_counts_only_outside_the_template_s_tags() {
    assert!(text_outside_tags_holds_backslash_n(
        "<|im_start|>system<|im_end|>\\n{{ messages[0].content }}"
    ));
    assert!(text_outside_tags_holds_backslash_n(
        "{%- for m in messages %}{{ m.content }}{%- endfor %}\\n"
    ));
    assert!(!text_outside_tags_holds_backslash_n(
        "{{ '\\n' }}{% set nl = \"\\n\" %}{# a \\n in a note #}plain text"
    ));
    assert!(!text_outside_tags_holds_backslash_n("line one\nline two\n"));
}

/// A backslash followed by an `n` in a template file's text is the two
/// characters it is, as the engine's chat utils read the file (a file
/// that is one escaped line renders as that line); inside a Jinja string
/// literal the template engine's own escape makes a newline of it, in
/// both engines alike.
#[test]
fn a_template_file_s_backslash_n_stays_the_two_characters_it_is() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("chat_template.jinja");
    fs::write(
        &path,
        "<|im_start|>system<|im_end|>\\n{% for m in messages %}{{ m.content }}{{ '\\n' }}{% endfor %}",
    )
    .unwrap();
    let template = load_chat_template_from_file(path.to_str().unwrap())
        .unwrap()
        .unwrap();
    assert_eq!(
        template,
        "<|im_start|>system<|im_end|>\\n{% for m in messages %}{{ m.content }}{{ '\\n' }}{% endfor %}"
    );
    let state = ChatTemplateState::new(Some(template)).unwrap();
    let rendered = state
        .apply(
            &[serde_json::json!({"role": "user", "content": "Hi"})],
            ChatTemplateParams::default(),
        )
        .unwrap();
    assert_eq!(rendered, "<|im_start|>system<|im_end|>\\nHi\n");
}

/// The rewrite keeps each tag's whitespace modifiers and leaves a template
/// without the block untouched.
#[test]
fn generation_tags_are_rewritten_with_their_modifiers() {
    assert_eq!(
        plain_generation_blocks(
            "{%- generation -%}x{% endgeneration %}y{%+ generation %}z{%-endgeneration-%}"
        ),
        "{%- if true -%}x{% endif %}y{%+ if true %}z{%- endif -%}"
    );
    assert!(matches!(
        plain_generation_blocks("{% if add_generation_prompt %}a{% endif %}"),
        Cow::Borrowed(_)
    ));
}

/// transformers' `strftime_now(format)`: the render's instant written with
/// the format; a template may guard it with `is defined`; a render that
/// names no instant writes today; an invalid format is an error.
#[test]
fn strftime_now_writes_the_render_instant() {
    let template = "{%- if strftime_now is defined -%}Current date: \
                    {{ strftime_now('%Y-%m-%d') }}. {{ strftime_now('%H:%M') }}{%- endif -%}";
    let processor = ChatTemplateProcessor::new(template.to_string()).unwrap();
    let messages: [serde_json::Value; 0] = [];
    let now = DateTime::parse_from_rfc3339("2026-10-07T09:30:00+02:00").unwrap();
    let params = ChatTemplateParams {
        now: Some(now),
        ..Default::default()
    };
    let rendered = processor.apply_chat_template(&messages, params).unwrap();
    assert_eq!(rendered, "Current date: 2026-10-07. 09:30");

    let today = processor
        .apply_chat_template(&messages, ChatTemplateParams::default())
        .unwrap();
    assert_eq!(
        today.len(),
        "Current date: 2026-10-07. 09:30".len(),
        "{today}"
    );

    let invalid = ChatTemplateProcessor::new("{{ strftime_now('%Q') }}".to_string()).unwrap();
    let error = invalid
        .apply_chat_template(&messages, ChatTemplateParams::default())
        .unwrap_err()
        .to_string();
    assert!(error.contains("strftime_now"), "{error}");
}

/// A render that names no instant reads the clock when the template first
/// writes it, once: every `strftime_now` of the render writes the same
/// instant, down to the nanosecond.
#[test]
fn strftime_now_reads_one_instant_per_render() {
    let template = "{{ strftime_now('%s.%f') }}|{{ strftime_now('%s.%f') }}";
    let processor = ChatTemplateProcessor::new(template.to_string()).unwrap();
    let messages: [serde_json::Value; 0] = [];
    let rendered = processor
        .apply_chat_template(&messages, ChatTemplateParams::default())
        .unwrap();
    let (first, second) = rendered.split_once('|').unwrap();
    assert_eq!(first, second, "{rendered}");
    assert!(first.contains('.'), "{rendered}");
}

/// Jinja2's `dict()` is Python's: it builds a map from nothing, from a
/// mapping or from an iterable of key/value pairs, keyword arguments are
/// written over the result, and a repeated key keeps its first position
/// with its last value. A template merges a schema's `$defs` entry into
/// the property that references it as `dict((a | items | list) + (b |
/// items | list))`; the engine's own `dict` takes a mapping only.
#[test]
fn dict_builds_a_map_from_pairs_as_python_does() {
    let template = "{{ dict([('a', 1), ('b', 2), ('a', 3)]) | tojson }}|\
                    {{ dict({'x': 1}, y=2) | tojson }}|{{ dict() | tojson }}|\
                    {{ dict((messages[0].defs | items | list) + \
                    (messages[0].spec | items | rejectattr('0', 'equalto', '$ref') | list)) | tojson }}";
    let messages = [serde_json::json!({
        "role": "user",
        "defs": {"type": "string", "pattern": "^[A-Z]{3}$"},
        "spec": {"$ref": "#/$defs/airport", "description": "IATA code"},
    })];
    let processor = ChatTemplateProcessor::new(template.to_string()).unwrap();
    let rendered = processor
        .apply_chat_template(&messages, ChatTemplateParams::default())
        .unwrap();
    assert_eq!(
        rendered,
        r#"{"a": 3, "b": 2}|{"x": 1, "y": 2}|{}|{"type": "string", "pattern": "^[A-Z]{3}$", "description": "IATA code"}"#
    );

    // An element that is not a key/value pair is an error, as in Python.
    let processor = ChatTemplateProcessor::new("{{ dict([['a']]) }}".to_string()).unwrap();
    let error = processor
        .apply_chat_template(&[], ChatTemplateParams::default())
        .unwrap_err()
        .to_string();
    assert!(error.contains("2 is required"), "{error}");
}

/// `tojson` spells a float of a message as Python's `json.dumps` does:
/// an exponent with a sign and two digits at least from 1e16 up and under
/// 1e-4, positional between.
#[test]
fn tojson_spells_a_float_as_python_does() {
    let messages = [serde_json::json!({
        "role": "user",
        "spec": {"maximum": 1e16, "minimum": 1e-5, "step": 1.5e-7, "unit": 0.25},
    })];
    let processor =
        ChatTemplateProcessor::new("{{ messages[0].spec | tojson }}".to_string()).unwrap();
    let rendered = processor
        .apply_chat_template(&messages, ChatTemplateParams::default())
        .unwrap();
    assert_eq!(
        rendered,
        r#"{"maximum": 1e+16, "minimum": 1e-05, "step": 1.5e-07, "unit": 0.25}"#
    );
}

/// A float that lies halfway between the two shortest spellings that read
/// back to it takes the even last digit, in `tojson` and in a printed list
/// alike: the strings `python3 -c 'print(repr([...]))'` writes.
#[test]
fn a_float_halfway_between_two_spellings_takes_the_even_digit() {
    let messages = [serde_json::json!({
        "role": "user",
        // Exactly 1658206780088562.25, 1658206780088562.75,
        // -1052730259603333.25 and 233115890514796.125.
        "spec": [1658206780088562.2, 1658206780088562.8, -1052730259603333.2, 233115890514796.12],
    })];
    let processor = ChatTemplateProcessor::new(
        "{{ messages[0].spec | tojson }}|{{ messages[0].spec }}".to_string(),
    )
    .unwrap();
    let rendered = processor
        .apply_chat_template(&messages, ChatTemplateParams::default())
        .unwrap();
    assert_eq!(
        rendered,
        "[1658206780088562.2, 1658206780088562.8, -1052730259603333.2, 233115890514796.12]|\
         [1658206780088562.2, 1658206780088562.8, -1052730259603333.2, 233115890514796.12]"
    );
}

/// `tojson` writes the template value straight into its text; the text is
/// Python's `json.dumps` of the value under each option, and the same as
/// a `serde_json::Value` built from the template value would serialize
/// as (the path the sorted form still takes).
#[test]
fn tojson_writes_the_value_as_python_and_as_its_tree_would() {
    let value = serde_json::json!({
        "name": "Zoë", "n": 1, "big": 18446744073709551615u64, "neg": -5, "f": 1.5,
        "whole": 2.0, "t": true, "none": null,
        "list": [1, "two", [3.25, {"k": "v"}]],
        "nested": {"b": 1, "a": {"c": [], "d": {}}},
        "esc": "quote\" back\\ tab\t nl\n ctl\u{1} emoji😀",
    });
    let template = "{{ messages[0].v | tojson }}\n\
                    {{ messages[0].v | tojson(ensure_ascii=True) }}\n\
                    {{ messages[0].v | tojson(indent=2) }}\n\
                    {{ messages[0].v | tojson(separators=(',', ':')) }}\n\
                    {{ messages[0].v | tojson(sort_keys=True) }}";
    let messages = [serde_json::json!({"role": "user", "v": value})];
    let processor = ChatTemplateProcessor::new(template.to_string()).unwrap();
    let rendered = processor
        .apply_chat_template(&messages, ChatTemplateParams::default())
        .unwrap();
    // Each line is `json.dumps(v, ensure_ascii=False, ...)` with that option.
    let want = [
        r#"{"name": "Zoë", "n": 1, "big": 18446744073709551615, "neg": -5, "f": 1.5, "whole": 2.0, "t": true, "none": null, "list": [1, "two", [3.25, {"k": "v"}]], "nested": {"b": 1, "a": {"c": [], "d": {}}}, "esc": "quote\" back\\ tab\t nl\n ctl\u0001 emoji😀"}"#,
        r#"{"name": "Zo\u00eb", "n": 1, "big": 18446744073709551615, "neg": -5, "f": 1.5, "whole": 2.0, "t": true, "none": null, "list": [1, "two", [3.25, {"k": "v"}]], "nested": {"b": 1, "a": {"c": [], "d": {}}}, "esc": "quote\" back\\ tab\t nl\n ctl\u0001 emoji\ud83d\ude00"}"#,
        "{\n  \"name\": \"Zoë\",\n  \"n\": 1,\n  \"big\": 18446744073709551615,\n  \"neg\": -5,\n  \"f\": 1.5,\n  \"whole\": 2.0,\n  \"t\": true,\n  \"none\": null,\n  \"list\": [\n    1,\n    \"two\",\n    [\n      3.25,\n      {\n        \"k\": \"v\"\n      }\n    ]\n  ],\n  \"nested\": {\n    \"b\": 1,\n    \"a\": {\n      \"c\": [],\n      \"d\": {}\n    }\n  },\n  \"esc\": \"quote\\\" back\\\\ tab\\t nl\\n ctl\\u0001 emoji😀\"\n}",
        r#"{"name":"Zoë","n":1,"big":18446744073709551615,"neg":-5,"f":1.5,"whole":2.0,"t":true,"none":null,"list":[1,"two",[3.25,{"k":"v"}]],"nested":{"b":1,"a":{"c":[],"d":{}}},"esc":"quote\" back\\ tab\t nl\n ctl\u0001 emoji😀"}"#,
        r#"{"big": 18446744073709551615, "esc": "quote\" back\\ tab\t nl\n ctl\u0001 emoji😀", "f": 1.5, "list": [1, "two", [3.25, {"k": "v"}]], "n": 1, "name": "Zoë", "neg": -5, "nested": {"a": {"c": [], "d": {}}, "b": 1}, "none": null, "t": true, "whole": 2.0}"#,
    ];
    assert_eq!(rendered, want.join("\n"));

    // The direct write and the write of the tree agree byte for byte.
    let given = Value::from_serialize(&messages[0]["v"]);
    for (indent, ensure_ascii) in [
        (None, false),
        (None, true),
        (Some(&b"  "[..]), false),
        (Some(&b""[..]), true),
    ] {
        let direct = serialize_with_python_json(
            &given,
            indent,
            JsonSeparators::python_default(indent.is_some()),
            ensure_ascii,
        )
        .unwrap();
        let tree: serde_json::Value = serde_json::to_value(&given).unwrap();
        let through_tree = serialize_with_python_json(
            &tree,
            indent,
            JsonSeparators::python_default(indent.is_some()),
            ensure_ascii,
        )
        .unwrap();
        assert_eq!(
            direct, through_tree,
            "indent {indent:?} ensure_ascii {ensure_ascii}"
        );
    }
}

/// `tojson(indent=...)` renders as Python's `json.dumps(indent=...)` for
/// every kind of indent a template may write: an integer is that many
/// spaces, zero and a negative integer break the lines and indent nothing,
/// a bool is the integer it is in Python, a string is the literal indent
/// (a tab, two spaces, any text, the empty string), and the item separator
/// is the pretty one (`,`) whenever an indent was given, empty or not; a
/// float is refused, as Python refuses it. The expectations are Python
/// 3.12's `json.dumps(value, indent=indent, ensure_ascii=False)`.
#[test]
fn tojson_indent_renders_as_python_for_every_kind_of_indent() {
    let value = serde_json::json!({"a": [1, {"b": 2}], "c": {}, "d": [], "e": "x"});
    let newlines_only =
        "{\n\"a\": [\n1,\n{\n\"b\": 2\n}\n],\n\"c\": {},\n\"d\": [],\n\"e\": \"x\"\n}";
    let one_space = "{\n \"a\": [\n  1,\n  {\n   \"b\": 2\n  }\n ],\n \"c\": {},\n \"d\": [],\n \"e\": \"x\"\n}";
    let two_spaces = "{\n  \"a\": [\n    1,\n    {\n      \"b\": 2\n    }\n  ],\n  \"c\": {},\n  \"d\": [],\n  \"e\": \"x\"\n}";
    let oracle: [(serde_json::Value, &str); 13] = [
        (serde_json::Value::Null, r#"{"a": [1, {"b": 2}], "c": {}, "d": [], "e": "x"}"#),
        (serde_json::json!(0), newlines_only),
        (serde_json::json!(-1), newlines_only),
        (serde_json::json!(-5), newlines_only),
        (serde_json::json!(1), one_space),
        (serde_json::json!(2), two_spaces),
        (serde_json::json!(true), one_space),
        (serde_json::json!(false), newlines_only),
        (serde_json::json!(""), newlines_only),
        (serde_json::json!(" "), one_space),
        (serde_json::json!("  "), two_spaces),
        (
            serde_json::json!("\t"),
            "{\n\t\"a\": [\n\t\t1,\n\t\t{\n\t\t\t\"b\": 2\n\t\t}\n\t],\n\t\"c\": {},\n\t\"d\": [],\n\t\"e\": \"x\"\n}",
        ),
        (
            serde_json::json!("ab"),
            "{\nab\"a\": [\nabab1,\nabab{\nababab\"b\": 2\nabab}\nab],\nab\"c\": {},\nab\"d\": [],\nab\"e\": \"x\"\n}",
        ),
    ];
    let processor = ChatTemplateProcessor::new(
        "{{ messages[0].v | tojson(indent=messages[0].i) }}".to_string(),
    )
    .unwrap();
    for (indent, want) in &oracle {
        let messages = [serde_json::json!({"role": "user", "v": value, "i": indent})];
        let rendered = processor
            .apply_chat_template(&messages, ChatTemplateParams::default())
            .unwrap();
        assert_eq!(&rendered, want, "indent {indent}");
    }
    // Keys sorted under a string indent, and empty containers on one line.
    let processor = ChatTemplateProcessor::new(
        "{{ messages[0].v | tojson(indent=messages[0].i, sort_keys=True) }}".to_string(),
    )
    .unwrap();
    let messages = [serde_json::json!({
        "role": "user", "v": {"b": 1, "a": {"d": [], "c": 2}}, "i": "\t"
    })];
    let rendered = processor
        .apply_chat_template(&messages, ChatTemplateParams::default())
        .unwrap();
    assert_eq!(
        rendered,
        "{\n\t\"a\": {\n\t\t\"c\": 2,\n\t\t\"d\": []\n\t},\n\t\"b\": 1\n}"
    );
    // A float is no indent, in Python either.
    let processor = ChatTemplateProcessor::new(
        "{{ messages[0].v | tojson(indent=messages[0].i) }}".to_string(),
    )
    .unwrap();
    let messages = [serde_json::json!({"role": "user", "v": value, "i": 2.0})];
    let error = processor
        .apply_chat_template(&messages, ChatTemplateParams::default())
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("indent must be an integer or a string"),
        "{error}"
    );
}

/// transformers renders with `tools=None` and `documents=None` when the
/// request carries none, so a template that tests `tools is none` (Olmo 3)
/// takes its no-tools branch, and one that guards with `is defined and
/// tools` does too.
#[test]
fn absent_tools_and_documents_are_none_as_transformers_passes_them() {
    let template = "{% if tools is none %}no tools{% else %}{{ tools | tojson }}{% endif %}|\
                    {% if tools is defined and tools %}has tools{% else %}none{% endif %}|\
                    {% if tools is iterable and tools | length > 0 %}iterable{% else %}not iterable{% endif %}|\
                    {% if documents is none %}no documents{% endif %}";
    let processor = ChatTemplateProcessor::new(template.to_string()).unwrap();
    let messages: [serde_json::Value; 0] = [];
    let rendered = processor
        .apply_chat_template(&messages, ChatTemplateParams::default())
        .unwrap();
    assert_eq!(rendered, "no tools|none|not iterable|no documents");

    let tools = [serde_json::json!({"type": "function", "function": {"name": "f"}})];
    let params = ChatTemplateParams {
        tools: Some(&tools),
        ..Default::default()
    };
    let rendered = processor.apply_chat_template(&messages, params).unwrap();
    assert_eq!(
        rendered,
        "[{\"type\": \"function\", \"function\": {\"name\": \"f\"}}]|has tools|iterable|no documents"
    );
}

#[test]
fn test_chat_template_state_no_template() {
    let state = ChatTemplateState::new(None).unwrap();
    assert_eq!(state.content_format(), ChatTemplateContentFormat::String);
    let result = state.apply(&[], ChatTemplateParams::default());
    assert!(result.is_err());
}

#[test]
fn test_chat_template_state_set() {
    let mut state = ChatTemplateState::new(None).unwrap();
    state.set("{{ messages }}".to_string()).unwrap();
    assert_eq!(state.content_format(), ChatTemplateContentFormat::String);
}

/// The root and developer steps find a message's role wherever it stands
/// among the message's entries, not only first.
#[test]
fn a_role_after_the_content_still_renders_as_the_system_message() {
    let template = "{% for m in messages %}{% if m.role == 'system' %}<sys>{{ m.content }}</sys>\
                    {% elif m.role == 'user' %}<usr>{{ m.content }}</usr>{% endif %}{% endfor %}";
    let state = ChatTemplateState::new(Some(template.to_string())).unwrap();
    let messages = vec![
        serde_json::json!({"content": "Rules.", "role": "root"}),
        serde_json::json!({"content": "Be terse.", "role": "developer"}),
        serde_json::json!({"content": "hi", "role": "user"}),
    ];
    let rendered = state
        .apply(&messages, ChatTemplateParams::default())
        .unwrap();
    assert_eq!(rendered, "<sys>Rules.\n\nBe terse.</sys><usr>hi</usr>");
}

#[test]
fn developer_message_renders_as_system_when_the_template_has_no_developer_branch() {
    // The template names system/user/assistant only: a developer message
    // would render nothing. The engine's renderer turns it into a system message.
    let template = "{% for m in messages %}{% if m.role == 'system' %}<sys>{{ m.content }}</sys>\
                    {% elif m.role == 'user' %}<usr>{{ m.content }}</usr>{% endif %}{% endfor %}\
                    {% if messages[0].tools is defined %}TOOLS{% endif %}";
    let state = ChatTemplateState::new(Some(template.to_string())).unwrap();
    let messages = vec![
        serde_json::json!({"role": "developer", "content": "Be terse.", "tools": [{"name": "t"}]}),
        serde_json::json!({"role": "user", "content": "hi"}),
    ];
    let rendered = state
        .apply(&messages, ChatTemplateParams::default())
        .unwrap();
    assert_eq!(rendered, "<sys>Be terse.</sys><usr>hi</usr>");
}

/// With a system message of its own in the request, the rewritten
/// developer message is no longer the first message: the two merge into
/// one system turn at the front, as the engine's renderer merges them.
#[test]
fn a_developer_message_after_a_system_message_merges_into_one_system_turn() {
    let template = "{% for m in messages %}{% if m.role == 'system' %}<sys>{{ m.content }}</sys>\
                    {% elif m.role == 'user' %}<usr>{{ m.content }}</usr>{% endif %}{% endfor %}";
    let state = ChatTemplateState::new(Some(template.to_string())).unwrap();
    let messages = vec![
        serde_json::json!({"role": "system", "content": "You are terse."}),
        serde_json::json!({"role": "developer", "content": "Answer in French."}),
        serde_json::json!({"role": "user", "content": "hi"}),
    ];
    let rendered = state
        .apply(&messages, ChatTemplateParams::default())
        .unwrap();
    assert_eq!(
        rendered,
        "<sys>You are terse.\n\nAnswer in French.</sys><usr>hi</usr>"
    );
}

/// A developer message in the middle of the conversation becomes the
/// system turn at the front; the other messages keep their order, and a
/// parts list contributes its text parts.
#[test]
fn a_developer_message_after_an_assistant_turn_moves_to_the_front() {
    let template = "{% for m in messages %}{% if m.role == 'system' %}<sys>{{ m.content }}</sys>\
                    {% elif m.role == 'user' %}<usr>{{ m.content }}</usr>\
                    {% elif m.role == 'assistant' %}<ast>{{ m.content }}</ast>{% endif %}{% endfor %}";
    let state = ChatTemplateState::new(Some(template.to_string())).unwrap();
    let messages = vec![
        serde_json::json!({"role": "user", "content": "hi"}),
        serde_json::json!({"role": "assistant", "content": "hello"}),
        serde_json::json!({"role": "developer", "content": [
            {"type": "text", "text": "Be brief."},
            {"type": "text", "text": "No lists."},
        ]}),
        serde_json::json!({"role": "user", "content": "go on"}),
    ];
    let rendered = state
        .apply(&messages, ChatTemplateParams::default())
        .unwrap();
    assert_eq!(
        rendered,
        "<sys>Be brief.\nNo lists.</sys><usr>hi</usr><ast>hello</ast><usr>go on</usr>"
    );
}

/// A template that never names the `root` role (the MiniMax templates
/// before M3 read `messages[0].role == "system"` only) would drop a root
/// message: it gets the message as the leading system message instead.
#[test]
fn a_root_message_renders_as_the_system_message_when_the_template_has_no_root_branch() {
    let template = "{% for m in messages %}{% if m.role == 'system' %}<sys>{{ m.content }}</sys>\
                    {% elif m.role == 'user' %}<usr>{{ m.content }}</usr>{% endif %}{% endfor %}";
    let state = ChatTemplateState::new(Some(template.to_string())).unwrap();
    let messages = vec![
        serde_json::json!({"role": "root", "content": "Answer in French."}),
        serde_json::json!({"role": "user", "content": "hi"}),
    ];
    let rendered = state
        .apply(&messages, ChatTemplateParams::default())
        .unwrap();
    assert_eq!(rendered, "<sys>Answer in French.</sys><usr>hi</usr>");
}

/// A system message after the root is not lost on such a template: the
/// two merge into one system turn, the root's text first.
#[test]
fn a_system_message_after_a_root_merges_into_one_system_turn_without_a_root_branch() {
    let template = "{% for m in messages %}{% if m.role == 'system' %}<sys>{{ m.content }}</sys>\
                    {% elif m.role == 'user' %}<usr>{{ m.content }}</usr>{% endif %}{% endfor %}";
    let state = ChatTemplateState::new(Some(template.to_string())).unwrap();
    let messages = vec![
        serde_json::json!({"role": "root", "content": "Answer in French."}),
        serde_json::json!({"role": "system", "content": "You are terse."}),
        serde_json::json!({"role": "user", "content": "hi"}),
    ];
    let rendered = state
        .apply(&messages, ChatTemplateParams::default())
        .unwrap();
    assert_eq!(
        rendered,
        "<sys>Answer in French.\n\nYou are terse.</sys><usr>hi</usr>"
    );
}

/// A root followed by a developer message on a template with neither
/// branch: both become the one system turn, the root's text first.
#[test]
fn a_root_and_a_developer_message_merge_root_first_without_either_branch() {
    let template = "{% for m in messages %}{% if m.role == 'system' %}<sys>{{ m.content }}</sys>\
                    {% elif m.role == 'user' %}<usr>{{ m.content }}</usr>{% endif %}{% endfor %}";
    let state = ChatTemplateState::new(Some(template.to_string())).unwrap();
    let messages = vec![
        serde_json::json!({"role": "root", "content": "Answer in French."}),
        serde_json::json!({"role": "developer", "content": "Be brief."}),
        serde_json::json!({"role": "user", "content": "hi"}),
    ];
    let rendered = state
        .apply(&messages, ChatTemplateParams::default())
        .unwrap();
    assert_eq!(
        rendered,
        "<sys>Answer in French.\n\nBe brief.</sys><usr>hi</usr>"
    );
}

#[test]
fn role_rewriters_and_consolidate_handle_wide_non_object_and_wrong_typed_messages() {
    let mut marked_role_sys = serde_json::Map::new();
    marked_role_sys.insert(format!("role{}", marks::END), serde_json::json!("system"));
    marked_role_sys.insert("content".to_string(), serde_json::json!("ignored"));

    let lookalikes = vec![
        JsonValue::Null,
        serde_json::json!("not-an-object"),
        serde_json::json!({"role": 7, "content": "developer"}),
        serde_json::json!({"role ": "developer", "content": "a"}),
        serde_json::json!({"roles": "root", "content": "b"}),
        serde_json::json!({"Role": "developer", "content": "c"}),
        serde_json::json!({"role ": "system", "content": "d"}),
        JsonValue::Object(marked_role_sys),
        serde_json::json!({"role": "user", "content": "developer"}),
        serde_json::json!({"role": "user", "content": "root"}),
        serde_json::json!({"role": "user", "content": "system"}),
    ];
    assert!(developer_messages_as_system(&lookalikes).is_none());
    assert!(root_messages_as_system(&lookalikes).is_none());
    assert_eq!(consolidate_system_messages(lookalikes.clone()), lookalikes);

    let mut lookalike_content = serde_json::Map::new();
    lookalike_content.insert("role".to_string(), serde_json::json!("system"));
    lookalike_content.insert("content ".to_string(), serde_json::json!("bad-space"));
    lookalike_content.insert(
        format!("content{}", marks::START),
        serde_json::json!("bad-mark"),
    );

    let mut lookalike_part = serde_json::Map::new();
    lookalike_part.insert("type".to_string(), serde_json::json!("text"));
    lookalike_part.insert("text ".to_string(), serde_json::json!("bad-space"));
    lookalike_part.insert(format!("text{}", marks::END), serde_json::json!("bad-mark"));

    let consolidate_lookalikes = vec![
        serde_json::json!({"role": "user", "content": "hi"}),
        JsonValue::Object(lookalike_content),
        serde_json::json!({
            "role": "system",
            "content": [
                JsonValue::Object(lookalike_part),
                {"type": "text", "text": "real-part"}
            ]
        }),
    ];
    reset_small_map_counts();
    let merged_lookalikes = consolidate_system_messages(consolidate_lookalikes);
    assert_eq!(
        small_map_counts(),
        (4, 0),
        "consolidate lookalikes must use linear path"
    );
    assert_eq!(
        merged_lookalikes,
        vec![
            serde_json::json!({"role": "system", "content": "real-part"}),
            serde_json::json!({"role": "user", "content": "hi"}),
        ]
    );

    for (width, expect_linear) in [
        (MESSAGE_PRESCAN_LINEAR_MAX, true),
        (MESSAGE_PRESCAN_LINEAR_MAX + 1, false),
    ] {
        let wide_part = JsonValue::Object(padded_map(
            width,
            1,
            &[
                ("type", serde_json::json!("text")),
                ("text", serde_json::json!("part-text")),
            ],
        ));
        let wrong_part = JsonValue::Object(padded_map(
            width,
            0,
            &[
                ("type", serde_json::json!("text")),
                ("text", serde_json::json!(42)),
            ],
        ));

        let dev_msgs = vec![
            JsonValue::Object(padded_map(
                width,
                0,
                &[
                    ("role", serde_json::json!("user")),
                    ("content", serde_json::json!("hello")),
                ],
            )),
            JsonValue::Object(padded_map(
                width,
                1,
                &[
                    ("role", serde_json::json!("developer")),
                    (
                        "content",
                        JsonValue::Array(vec![
                            wide_part,
                            wrong_part,
                            serde_json::json!("raw-str"),
                            JsonValue::Null,
                        ]),
                    ),
                ],
            )),
            JsonValue::Object(padded_map(
                width,
                2,
                &[
                    ("role", serde_json::json!("system")),
                    ("content", serde_json::json!(123)),
                ],
            )),
        ];
        reset_small_map_counts();
        let rewritten_dev = developer_messages_as_system(&dev_msgs).unwrap();
        assert_eq!(
            small_map_counts(),
            if expect_linear { (4, 0) } else { (0, 4) },
            "width={width} expect_linear={expect_linear} developer consolidate counts"
        );
        assert_eq!(rewritten_dev.len(), 2, "width={width} dev len");
        assert_eq!(
            rewritten_dev[0],
            serde_json::json!({"role": "system", "content": "part-text\nraw-str"}),
            "width={width} dev merged system"
        );
        assert_eq!(rewritten_dev[1], dev_msgs[0], "width={width} dev user");

        let root_msgs = vec![
            JsonValue::Null,
            JsonValue::Object(padded_map(
                width,
                0,
                &[
                    ("role", serde_json::json!("root")),
                    ("content", serde_json::json!("root-rule")),
                ],
            )),
            JsonValue::Object(padded_map(
                width,
                2,
                &[
                    ("role", serde_json::json!("system")),
                    ("content", serde_json::json!("sys-rule")),
                ],
            )),
        ];
        reset_small_map_counts();
        let rewritten_root = root_messages_as_system(&root_msgs).unwrap();
        assert_eq!(
            small_map_counts(),
            if expect_linear { (2, 0) } else { (0, 2) },
            "width={width} expect_linear={expect_linear} root consolidate counts"
        );
        assert_eq!(rewritten_root.len(), 2, "width={width} root len");
        assert_eq!(
            rewritten_root[0],
            serde_json::json!({"role": "system", "content": "root-rule\n\nsys-rule"}),
            "width={width} root merged system"
        );
        assert_eq!(
            rewritten_root[1],
            JsonValue::Null,
            "width={width} root null"
        );
    }
}

/// A template handed one string a message, with a branch for a developer
/// message, a root message, both or neither.
fn string_template(developer: bool, root: bool) -> String {
    let mut template =
        "{% for m in messages %}{% if m.role == 'system' %}<sys>{{ m.content }}</sys>\
                        {% elif m.role == 'user' %}<usr>{{ m.content }}</usr>"
            .to_string();
    if developer {
        template.push_str("{% elif m.role == 'developer' %}<dev>{{ m.content }}</dev>");
    }
    if root {
        template.push_str("{% elif m.role == 'root' %}<root>{{ m.content }}</root>");
    }
    template + "{% endif %}{% endfor %}"
}

/// A template that takes a parts list and writes `[id]` for an image part;
/// it writes every role, and names the developer and the root role where
/// it is to count as having their branch.
fn parts_template(developer: bool, root: bool) -> String {
    let mut template = "{% for message in messages %}<{{ message['role'] }}>\
                        {% if message['content'] is string %}{{ message['content'] }}{% else %}\
                        {% for part in message['content'] %}{% if part['type'] == 'image' %}\
                        [{{ part['id'] }}]{% elif part['type'] == 'text' %}{{ part['text'] }}\
                        {% endif %}{% endfor %}{% endif %}{% endfor %}"
        .to_string();
    if developer {
        template.push_str("{# 'developer' #}");
    }
    if root {
        template.push_str("{# 'root' #}");
    }
    template
}

/// The places a prompt names as `[place]`, in the order it names them.
fn places_named(prompt: &str) -> Vec<usize> {
    prompt
        .split('[')
        .skip(1)
        .filter_map(|rest| rest.split(']').next()?.parse().ok())
        .collect()
}

/// Where a developer or root message is merged into the system turn at the
/// front, the media of the merged messages stand first in a prompt whose
/// messages are strings, in the order of the merged texts; the composed
/// case merges the root step first, then the developer step.
#[test]
fn the_media_of_merged_messages_stand_first_in_the_order_of_their_texts() {
    let state = ChatTemplateState::new(Some(string_template(false, false))).unwrap();
    let order = |roles: &[&str]| state.rendered_message_order(roles, false);
    assert_eq!(order(&["developer", "user", "system"]), Some(vec![0, 2, 1]));
    assert_eq!(order(&["user", "developer"]), Some(vec![1, 0]));
    assert_eq!(
        order(&["developer", "root", "system", "user"]),
        Some(vec![1, 2, 0, 3])
    );
    // Nothing is rewritten, the rewritten message stays first, or the merge
    // keeps the request order: the request order holds.
    assert_eq!(order(&["user", "system"]), None);
    assert_eq!(order(&["system", "user"]), None);
    assert_eq!(order(&["developer", "user"]), None);
    assert_eq!(order(&["system", "developer", "user"]), None);
    // A template with both branches rewrites nothing.
    let state = ChatTemplateState::new(Some(string_template(true, true))).unwrap();
    assert_eq!(
        state.rendered_message_order(&["developer", "root", "system", "user"], false),
        None
    );
}

/// A template that takes a parts list gets the merged system turn as its
/// texts alone, so the media of a merged message reach no prompt: their
/// places are left out, also where one stands ahead of a kept one.
#[test]
fn a_parts_list_template_holds_no_media_of_a_merged_message() {
    let state = ChatTemplateState::new(Some(parts_template(false, false))).unwrap();
    assert_eq!(state.content_format(), ChatTemplateContentFormat::OpenAI);
    let order = |roles: &[&str]| state.rendered_message_order(roles, false);
    assert_eq!(order(&["developer", "user", "system"]), Some(vec![1]));
    assert_eq!(order(&["user", "developer"]), Some(vec![0]));
    assert_eq!(order(&["system", "developer", "user"]), Some(vec![2]));
    assert_eq!(order(&["user", "system"]), None);
    assert_eq!(order(&["system", "user"]), None);
    assert_eq!(order(&["developer", "user"]), None);
}

/// The order answered is the order rendered: for every conversation of up to
/// four system, user, developer and root messages, on string and parts-list
/// templates with and without the two branches, the prompt names the places
/// of the messages whose media it holds in the order the answer gives (the
/// request order where it gives none).
#[test]
fn the_order_answered_is_the_order_rendered() {
    use crate::encoders::kimi_k25_tools::apply_kimi_k25_tools;
    const ROLES: [&str; 4] = ["system", "user", "developer", "root"];
    let tools = [serde_json::json!({"type": "function", "function": {
        "name": "lookup",
        "description": "Look a word up",
        "parameters": {"type": "object", "properties": {"word": {"type": "string"}}},
    }})];
    let mut reordered = 0;
    for parts in [false, true] {
        for (developer, root) in [(false, false), (false, true), (true, false), (true, true)] {
            let template = if parts {
                parts_template(developer, root)
            } else {
                string_template(developer, root)
            };
            let state = ChatTemplateState::new(Some(template.clone())).unwrap();
            let expected_format = if parts {
                ChatTemplateContentFormat::OpenAI
            } else {
                ChatTemplateContentFormat::String
            };
            assert_eq!(state.content_format(), expected_format, "{template}");
            for len in 1..=4_u32 {
                for code in 0..4_usize.pow(len) {
                    let roles: Vec<&str> = (0..len)
                        .map(|place| ROLES[code / 4_usize.pow(place) % 4])
                        .collect();
                    let messages: Vec<serde_json::Value> = roles
                        .iter()
                        .enumerate()
                        .map(|(place, role)| {
                            if parts {
                                serde_json::json!({"role": role, "content": [
                                    {"type": "text", "text": "t"},
                                    {"type": "image", "id": place},
                                ]})
                            } else {
                                serde_json::json!({"role": role, "content": format!("[{place}]")})
                            }
                        })
                        .collect();
                    let prompt = state
                        .apply(&messages, ChatTemplateParams::default())
                        .unwrap();
                    let answered = state.rendered_message_order(&roles, false);
                    reordered += usize::from(answered.is_some());
                    // A renderer that hands its template the tools as one
                    // more keyword adds no message: the prompt of a request
                    // with a tool names the same places.
                    let (with_tool, _) = apply_kimi_k25_tools(
                        &state,
                        Cow::Borrowed(&messages),
                        ChatTemplateParams {
                            tools: Some(&tools),
                            ..ChatTemplateParams::default()
                        },
                        WideOwnedMessage::Lazy,
                    )
                    .unwrap();
                    assert_eq!(
                        state.rendered_message_order(&roles, true),
                        answered,
                        "{roles:?}"
                    );
                    assert_eq!(
                        places_named(&with_tool),
                        places_named(&prompt),
                        "{roles:?} on {template}"
                    );
                    assert!(
                        answered.is_none() || !(developer && root),
                        "{roles:?}: a template with both branches merges nothing"
                    );
                    assert_eq!(
                        places_named(&prompt),
                        answered.unwrap_or_else(|| (0..roles.len()).collect()),
                        "{roles:?} on {template}: {prompt}"
                    );
                }
            }
        }
    }
    assert!(reordered > 0, "no conversation was merged");
}

#[test]
fn a_root_message_reaches_a_template_that_handles_the_role() {
    let template = "{% for m in messages %}{% if m.role == 'root' %}<root>{{ m.content }}</root>\
                    {% elif m.role == 'system' %}<sys>{{ m.content }}</sys>\
                    {% elif m.role == 'user' %}<usr>{{ m.content }}</usr>{% endif %}{% endfor %}";
    let state = ChatTemplateState::new(Some(template.to_string())).unwrap();
    let messages = vec![
        serde_json::json!({"role": "root", "content": "Answer in French."}),
        serde_json::json!({"role": "system", "content": "You are terse."}),
        serde_json::json!({"role": "user", "content": "hi"}),
    ];
    let rendered = state
        .apply(&messages, ChatTemplateParams::default())
        .unwrap();
    assert_eq!(
        rendered,
        "<root>Answer in French.</root><sys>You are terse.</sys><usr>hi</usr>"
    );
}

#[test]
fn developer_message_reaches_a_template_that_handles_the_role() {
    let template =
        "{% for m in messages %}{% if m.role == 'developer' %}<dev>{{ m.content }}</dev>\
                    {% elif m.role == 'system' %}<sys>{{ m.content }}</sys>\
                    {% elif m.role == 'user' %}<usr>{{ m.content }}</usr>{% endif %}{% endfor %}";
    let state = ChatTemplateState::new(Some(template.to_string())).unwrap();
    let messages = vec![
        serde_json::json!({"role": "developer", "content": "Be terse."}),
        serde_json::json!({"role": "user", "content": "hi"}),
    ];
    let rendered = state
        .apply(&messages, ChatTemplateParams::default())
        .unwrap();
    assert_eq!(rendered, "<dev>Be terse.</dev><usr>hi</usr>");
}

/// A non-thinking template without a switch whose generation prompt
/// writes an empty, closed think block: `<think>` is in the prefill, but
/// the completion starts in content, so the parser must not be armed.
#[test]
fn a_closed_think_block_in_the_generation_prompt_does_not_open_reasoning() {
    let closed = "{%- for m in messages -%}{{ m.content }}{%- endfor -%}\
                  {%- if add_generation_prompt -%}<|im_start|>assistant\n<think>\n\n</think>\n\n{%- endif -%}";
    let state = ChatTemplateState::new(Some(closed.to_string())).unwrap();
    assert_eq!(state.thinking_toggle(), ThinkingToggle::None);
    assert!(
        state.think_in_prefill(),
        "the loose flag still sees the tag"
    );
    assert!(!state.prefill_opens_think_block());

    // Opened in one branch, closed in another: the open branch counts.
    let branched = "{%- for m in messages -%}{{ m.content }}{%- endfor -%}\
                    {%- if add_generation_prompt -%}<|assistant|>\
                    {%- if clear_thinking is defined and clear_thinking -%}<think></think>\
                    {%- else -%}<think>{%- endif -%}{%- endif -%}";
    let state = ChatTemplateState::new(Some(branched.to_string())).unwrap();
    assert!(state.prefill_opens_think_block());

    // Both branches open a block and the prompt closes it after them.
    let closed_after_branches = "{%- for m in messages -%}{{ m.content }}{%- endfor -%}\
                    {%- if add_generation_prompt -%}<|assistant|>\
                    {%- if clear_thinking is defined and clear_thinking -%}<think>\
                    {%- else -%}<think>\n{%- endif -%}</think>{%- endif -%}";
    let state = ChatTemplateState::new(Some(closed_after_branches.to_string())).unwrap();
    assert!(!state.prefill_opens_think_block());

    // A block opened only when there is no generation prompt is not the
    // prompt's; the else branch of that condition is.
    let not_prompt = "{%- for m in messages -%}{{ m.content }}{%- endfor -%}\
                    {%- if not add_generation_prompt -%}<think>{%- endif -%}";
    let state = ChatTemplateState::new(Some(not_prompt.to_string())).unwrap();
    assert!(!state.prefill_opens_think_block());
    let else_prompt = "{%- for m in messages -%}{{ m.content }}{%- endfor -%}\
                    {%- if not add_generation_prompt -%}done{%- else -%}<|assistant|><think>{%- endif -%}";
    let state = ChatTemplateState::new(Some(else_prompt.to_string())).unwrap();
    assert!(state.prefill_opens_think_block());

    // A comparison is not a positive reference either: this true body
    // runs without a generation prompt.
    let compared = "{%- for m in messages -%}{{ m.content }}{%- endfor -%}\
                    {%- if add_generation_prompt == false -%}<think>{%- endif -%}";
    let state = ChatTemplateState::new(Some(compared.to_string())).unwrap();
    assert!(!state.prefill_opens_think_block());
    let conjunction = "{%- for m in messages -%}{{ m.content }}{%- endfor -%}\
                    {%- if add_generation_prompt and messages -%}<|assistant|><think>{%- endif -%}";
    let state = ChatTemplateState::new(Some(conjunction.to_string())).unwrap();
    assert!(state.prefill_opens_think_block());

    // The prompt written in two generation-prompt blocks: the second may
    // close what the first opened, or open what the first left closed.
    let open_then_closed = "{%- for m in messages -%}{{ m.content }}{%- endfor -%}\
                    {%- if add_generation_prompt -%}<|assistant|><think>{%- endif -%}\
                    {%- if add_generation_prompt -%}\n\n</think>{%- endif -%}";
    let state = ChatTemplateState::new(Some(open_then_closed.to_string())).unwrap();
    assert!(!state.prefill_opens_think_block());
    let closed_then_open = "{%- for m in messages -%}{{ m.content }}{%- endfor -%}\
                    {%- if add_generation_prompt -%}<|assistant|><think></think>{%- endif -%}\
                    {%- if add_generation_prompt -%}<think>{%- endif -%}";
    let state = ChatTemplateState::new(Some(closed_then_open.to_string())).unwrap();
    assert!(state.prefill_opens_think_block());

    // Two blocks that run on different requests (a conjunction each):
    // either may leave the block open, so the prompt counts as opening
    // whichever order they come in; a block that always runs still closes
    // what an earlier one opened.
    let exclusive = "{%- for m in messages -%}{{ m.content }}{%- endfor -%}\
                    {%- if add_generation_prompt and thinking -%}<|assistant|><think>{%- endif -%}\
                    {%- if add_generation_prompt and not thinking -%}<|assistant|><think></think>{%- endif -%}";
    let state = ChatTemplateState::new(Some(exclusive.to_string())).unwrap();
    assert!(state.prefill_opens_think_block());
    let maybe_then_closed = "{%- for m in messages -%}{{ m.content }}{%- endfor -%}\
                    {%- if add_generation_prompt and thinking -%}<|assistant|><think>{%- endif -%}\
                    {%- if add_generation_prompt -%}</think>{%- endif -%}";
    let state = ChatTemplateState::new(Some(maybe_then_closed.to_string())).unwrap();
    assert!(!state.prefill_opens_think_block());

    // Conditions the variable alone decides: `not (add_generation_prompt
    // == false)` (the parse of the unparenthesised form) and
    // `add_generation_prompt == true` run their true body for a
    // generation prompt; `add_generation_prompt or x` always runs too, so
    // it closes what an earlier block opened; `not (add_generation_prompt
    // or x)` always runs its false body.
    let negated_comparison = "{%- for m in messages -%}{{ m.content }}{%- endfor -%}\
                    {%- if not add_generation_prompt == false -%}<think>{%- endif -%}";
    let state = ChatTemplateState::new(Some(negated_comparison.to_string())).unwrap();
    assert!(state.prefill_opens_think_block());
    let eq_true = "{%- for m in messages -%}{{ m.content }}{%- endfor -%}\
                    {%- if add_generation_prompt == true -%}<|assistant|><think>{%- endif -%}";
    let state = ChatTemplateState::new(Some(eq_true.to_string())).unwrap();
    assert!(state.prefill_opens_think_block());
    let or_closes = "{%- for m in messages -%}{{ m.content }}{%- endfor -%}\
                    {%- if add_generation_prompt -%}<|assistant|><think>{%- endif -%}\
                    {%- if add_generation_prompt or continue_final_message -%}</think>{%- endif -%}";
    let state = ChatTemplateState::new(Some(or_closes.to_string())).unwrap();
    assert!(!state.prefill_opens_think_block());
    let not_or = "{%- for m in messages -%}{{ m.content }}{%- endfor -%}\
                    {%- if not (add_generation_prompt or continue_final_message) -%}done\
                    {%- else -%}<|assistant|><think>{%- endif -%}";
    let state = ChatTemplateState::new(Some(not_or.to_string())).unwrap();
    assert!(state.prefill_opens_think_block());

    // A test on the variable inside a condition something else also
    // decides: the block may run, so what it opens counts.
    let is_true_and = "{%- for m in messages -%}{{ m.content }}{%- endfor -%}\
                    {%- if add_generation_prompt is true and not tools -%}<|assistant|><think>{%- endif -%}";
    let state = ChatTemplateState::new(Some(is_true_and.to_string())).unwrap();
    assert!(state.prefill_opens_think_block());
}

#[test]
fn clear_thinking_is_not_a_thinking_switch() {
    // GLM-5.3: the template reads `clear_thinking` and `reasoning_effort`
    // and always opens the think block; it has no switch.
    let template =
        "{%- set clear_thinking = clear_thinking if clear_thinking is defined else false -%}\
                    {%- for m in messages -%}{{ m.content }}{%- endfor -%}\
                    {%- if add_generation_prompt -%}<|assistant|><think>{%- endif -%}";
    assert_eq!(
        detect_thinking_toggle(template),
        (ThinkingToggle::None, None)
    );
    let state = ChatTemplateState::new(Some(template.to_string())).unwrap();
    assert_eq!(state.thinking_toggle(), ThinkingToggle::None);
    assert!(state.think_in_prefill());
    assert!(state.prefill_opens_think_block());

    // A real `thinking` variable is still a switch, in each spelling.
    for template in [
        "{% if thinking is defined and not thinking %}off{% endif %}",
        "{% if thinking == false %}off{% endif %}",
        "{% if thinking %}on{% endif %}",
        "{% set thinking = thinking %}",
    ] {
        assert_eq!(
            detect_thinking_toggle(template),
            (ThinkingToggle::DefaultOn, Some(ThinkingKeyName::Thinking)),
            "{template}"
        );
    }
}

/// The word `thinking` in what a template prints is not a switch: the
/// MiniMax M3.1 template's system prose ("When thinking is enabled, wrap your
/// reasoning in ...") stands in a string literal, and the template branches
/// on no thinking variable, where the M3 template branched on
/// `thinking_mode`. A comment or the raw text outside the blocks is not a
/// switch either; the same words as code are.
#[test]
fn thinking_in_prose_or_a_comment_is_not_a_thinking_switch() {
    let m31_shape = "{{- 'You have a thinking capability that allows you to reason step by step \
                     before responding. When thinking is enabled, wrap your reasoning in ' ~ \
                     think_begin_token ~ ' and ' ~ think_end_token }}\
                     {%- for m in messages -%}{{ m.content }}{%- endfor -%}\
                     {%- if add_generation_prompt -%}<|assistant|>{%- endif -%}";
    for template in [
        m31_shape,
        "{{ \"When thinking is enabled, think.\" }}{% for m in messages %}{{ m.content }}{% endfor %}",
        "{% set note = 'if thinking == true' %}{{ note }}",
        "{# if thinking is defined #}{{ messages | length }}",
        "When thinking is enabled, think.{% for m in messages %}{{ m.content }}{% endfor %}",
        // A raw block prints its text as it is, switch-looking words included.
        "{% raw %}{% if thinking %}on{% endif %}{% endraw %}{{ messages | length }}",
    ] {
        assert_eq!(
            detect_thinking_toggle(template),
            (ThinkingToggle::None, None),
            "{template}"
        );
    }
    let state = ChatTemplateState::new(Some(m31_shape.to_string())).unwrap();
    assert_eq!(state.thinking_toggle(), ThinkingToggle::None);
    assert_eq!(state.thinking_key_name(), None);
    assert!(!state.prefill_opens_think_block());

    // The same words as code are the switch, after a literal and after a
    // literal with an escaped quote in it.
    for template in [
        "{% if thinking is defined and thinking %}<think>{% endif %}",
        "{{ 'When thinking is enabled' }}{% if thinking %}<think>{% endif %}",
        "{{ 'it\\'s thinking' }}{% if thinking == true %}<think>{% endif %}",
        "{{ \"a 'quoted' word\" }}{% set thinking = thinking %}",
        // A nested dict literal's `}}` does not end the block before the switch.
        "{{ {'a': {'b': '<think>'}}['a']['b'] if thinking else '' }}",
    ] {
        assert_eq!(
            detect_thinking_toggle(template),
            (ThinkingToggle::DefaultOn, Some(ThinkingKeyName::Thinking)),
            "{template}"
        );
    }
    // The M3 shape keeps its tri-state switch.
    assert_eq!(
        detect_thinking_toggle(
            "{{- 'When thinking is enabled, wrap your reasoning.' }}\
             {%- if thinking_mode is defined and thinking_mode == \"enabled\" -%}<think>{%- endif -%}"
        ),
        (
            ThinkingToggle::DefaultOff,
            Some(ThinkingKeyName::ThinkingMode)
        )
    );
}

#[test]
fn test_chat_template_state_invalid_template() {
    let result = ChatTemplateState::new(Some("{% invalid".to_string()));
    assert!(result.is_err());
    let err = result.unwrap_err().to_string();
    assert!(
        err.contains("Failed to add template"),
        "Error should explain parse failure, got: {err}"
    );
}

#[test]
fn test_chat_template_processor_invalid_template() {
    let result = ChatTemplateProcessor::new("{% invalid".to_string());
    assert!(result.is_err());
}

#[test]
fn test_raise_exception_surfaces_template_validation_message() {
    let state = ChatTemplateState::new(Some(
        "{{ raise_exception('reasoning_effort is invalid') }}".to_string(),
    ))
    .unwrap();

    let error = state
        .apply(&[], ChatTemplateParams::default())
        .unwrap_err()
        .to_string();

    assert!(error.contains("reasoning_effort is invalid"), "{error}");
}

/// A template's own `raise_exception` is typed as the template's refusal, from
/// inside a macro too, under the text every render failure reads; an operation
/// the template could not run is a render failure and no refusal.
#[test]
fn a_templates_own_refusal_is_typed_and_another_render_failure_is_not() {
    let failure = |template: &str| {
        ChatTemplateState::new(Some(template.to_string()))
            .unwrap()
            .apply(
                &[serde_json::json!({"role": "user", "content": []})],
                ChatTemplateParams::default(),
            )
            .unwrap_err()
    };

    let refused = failure("{{ raise_exception('the roles must alternate') }}");
    assert!(TemplateRefusal::is(&refused), "{refused:#}");
    assert!(
        refused
            .to_string()
            .starts_with("Failed to render template: invalid operation: the roles must alternate"),
        "{refused}"
    );
    let in_a_macro =
        failure("{% macro check() %}{{ raise_exception('no') }}{% endmacro %}{{ check() }}");
    assert!(TemplateRefusal::is(&in_a_macro), "{in_a_macro:#}");

    let failed = failure("{{ 'user: ' + messages[0]['content'] }}");
    assert!(!TemplateRefusal::is(&failed), "{failed:#}");
    assert!(
        failed
            .to_string()
            .starts_with("Failed to render template: invalid operation: "),
        "{failed}"
    );

    // A continued message whose reasoning the fallback would lose says so
    // after the failure of its render, which is typed as it was: the
    // template's refusal a refusal, a render that stops on a value neither.
    let thinking = [
        serde_json::json!({"role": "user", "content": "hi"}),
        serde_json::json!({
            "role": "assistant",
            "content": "Partial",
            "reasoning_content": "still thinking"
        }),
    ];
    let continued = |template: &str| {
        let failed = render_failure(template, &thinking, serde_json::json!({}), true);
        assert!(
            failed
                .to_string()
                .ends_with("its reasoning_content would be lost"),
            "{template}: {failed}"
        );
        failed
    };
    let refused = continued("{{ raise_exception('the roles must alternate') }}");
    assert!(TemplateRefusal::is(&refused), "{refused:#}");
    assert!(
        refused
            .to_string()
            .starts_with("Failed to render template: invalid operation: the roles must alternate"),
        "{refused}"
    );
    let failed = continued("{{ messages[2]['content'] }}");
    assert!(!TemplateRefusal::is(&failed), "{failed:#}");
    assert!(!TemplateFailure::is(&failed), "{failed:#}");
    assert!(
        failed
            .to_string()
            .starts_with("Failed to render template: undefined value"),
        "{failed}"
    );
}

/// The classes of the engine's error kinds, a kind at a time: the template's
/// own where the template's source alone raises the kind, a plain failure
/// where a value can. Three kinds are the template's own on a condition.
/// Another template that is not there, where the source spells every name it
/// asks for. A called name nothing defines, where the error names it and the
/// source binds it nowhere. A filter or a test the engine does not have,
/// where the source names it: looked up from an argument's value, the error
/// has no detail.
#[test]
fn each_error_kind_is_classed_by_whether_a_value_can_raise_it() {
    let environment = |source: &str| build_environment(source.to_string()).unwrap();
    let spells = environment("{% include 'tools.jinja' %}{% macro helper() %}{% endmacro %}");
    let reads = environment("{% include 'tools.jinja' %}{% include fragments %}");
    let own = |environment: &Environment<'_>, error: MinijinjaError| {
        is_the_templates_own(&error, &environment.get_template("chat").unwrap())
    };
    for kind in [
        ErrorKind::SyntaxError,
        ErrorKind::BadEscape,
        ErrorKind::TemplateNotFound,
        ErrorKind::UnknownBlock,
        ErrorKind::UnknownFilter,
        ErrorKind::UnknownTest,
        ErrorKind::WriteFailure,
    ] {
        assert!(
            own(&spells, MinijinjaError::new(kind, "a detail")),
            "{kind:?}"
        );
    }
    for kind in [
        ErrorKind::InvalidOperation,
        ErrorKind::UnknownMethod,
        ErrorKind::UndefinedError,
        ErrorKind::TooManyArguments,
        ErrorKind::MissingArgument,
        ErrorKind::CannotUnpack,
        ErrorKind::BadSerialization,
        ErrorKind::CannotDeserialize,
        ErrorKind::NonPrimitive,
        ErrorKind::NonKey,
        ErrorKind::BadInclude,
        ErrorKind::EvalBlock,
    ] {
        assert!(
            !own(&spells, MinijinjaError::new(kind, "a detail")),
            "{kind:?}"
        );
    }

    assert!(
        !own(
            &reads,
            MinijinjaError::new(ErrorKind::TemplateNotFound, "a detail")
        ),
        "a template name read from a value"
    );
    let unknown = |detail: &'static str| MinijinjaError::new(ErrorKind::UnknownFunction, detail);
    assert!(own(&spells, unknown("late is unknown")));
    for (error, why) in [
        (unknown("helper is unknown"), "a name the source binds"),
        (unknown("loop is unknown"), "a name the engine binds"),
        (unknown("caller is unknown"), "a name the engine binds"),
        (unknown("macro not found"), "a detail that names nothing"),
        (ErrorKind::UnknownFunction.into(), "no detail"),
        (ErrorKind::UnknownFilter.into(), "no detail"),
        (ErrorKind::UnknownTest.into(), "no detail"),
    ] {
        assert!(!own(&spells, error), "{why}");
    }
}

/// `conversation` rendered through `template` with `kwargs` as the caller's
/// template arguments.
fn rendered_with(
    template: &str,
    conversation: &[serde_json::Value],
    kwargs: serde_json::Value,
    continue_final_message: bool,
) -> Result<String> {
    let kwargs: HashMap<String, serde_json::Value> = serde_json::from_value(kwargs).unwrap();
    ChatTemplateState::new(Some(template.to_string()))
        .unwrap()
        .apply(
            conversation,
            ChatTemplateParams {
                template_kwargs: Some(&kwargs),
                continue_final_message,
                ..Default::default()
            },
        )
}

/// The failure of that render ([`rendered_with`]).
fn render_failure(
    template: &str,
    conversation: &[serde_json::Value],
    kwargs: serde_json::Value,
    continue_final_message: bool,
) -> anyhow::Error {
    rendered_with(template, conversation, kwargs, continue_final_message).unwrap_err()
}

/// A render that stops on something the template's source alone decides is
/// typed as the template's failure, under the text every render failure
/// reads, a kind of the engine's at a time: another template it asks for,
/// and a filter, a test, a function and a block the engine does not have. So
/// is a template that is not there to look up. A continued render types it
/// the same, and so does one of a message whose reasoning the fallback would
/// lose, which says so after the failure.
#[test]
fn a_render_failure_the_templates_source_alone_decides_is_typed_as_the_templates() {
    let user = serde_json::json!({"role": "user", "content": "hi"});
    let partial = serde_json::json!({"role": "assistant", "content": "Partial"});
    let thinking = serde_json::json!({
        "role": "assistant",
        "content": "Partial",
        "reasoning_content": "still thinking"
    });
    let conversation = [user.clone(), partial.clone()];
    for (template, kind) in [
        ("{% include 'tools.jinja' %}", "template not found"),
        ("{% extends 'base.jinja' %}", "template not found"),
        (
            "{% import 'macros.jinja' as macros %}",
            "template not found",
        ),
        (
            "{% from 'macros.jinja' import helper %}",
            "template not found",
        ),
        (
            "{% include ['tools.jinja', 'functions.jinja'] %}",
            "template not found",
        ),
        ("{{ messages | no_such_filter }}", "unknown filter"),
        (
            "{% if messages is no_such_test %}x{% endif %}",
            "unknown test",
        ),
        ("{{ no_such_function() }}", "unknown function"),
        ("{{ self.no_such_block() }}", "unknown block"),
    ] {
        for (last, continued) in [(&partial, false), (&partial, true), (&thinking, true)] {
            let conversation = [user.clone(), last.clone()];
            let failed = render_failure(template, &conversation, serde_json::json!({}), continued);
            assert!(TemplateFailure::is(&failed), "{template}: {failed:#}");
            assert!(!TemplateRefusal::is(&failed), "{template}: {failed:#}");
            assert!(
                failed
                    .to_string()
                    .starts_with(&format!("Failed to render template: {kind}: ")),
                "{template}: {failed}"
            );
            assert_eq!(
                failed.to_string().ends_with(
                    ": only its text could follow the generation prompt, and its \
                     reasoning_content would be lost"
                ),
                std::ptr::eq(last, &thinking),
                "{template}: {failed}"
            );
        }
    }

    // A block is the template's wherever its statement stands, under a
    // branch that does not run too: no value makes a block the source has
    // unknown.
    let block_under_a_branch = "{% if messages | length > 2 %}{% block late %}here{% endblock %}\
                                {% endif %}{{ self.late() }}";
    assert_eq!(
        rendered_with(
            block_under_a_branch,
            &conversation,
            serde_json::json!({}),
            false
        )
        .unwrap(),
        "here"
    );

    let unnamed = render_messages(
        &Environment::new(),
        conversation.iter(),
        ChatTemplateParams::default(),
        &RenderedLength::default(),
    )
    .unwrap_err();
    assert!(TemplateFailure::is(&unnamed), "{unnamed:#}");
    assert!(
        unnamed
            .to_string()
            .starts_with("Failed to get template: template not found: "),
        "{unnamed}"
    );

    // A template whose source does not compile is refused when it loads,
    // under the compiler's two kinds: no render meets either.
    for (template, kind) in [
        ("{% if %}", "syntax error"),
        (r#"{{ "\uzzzz" }}"#, "bad string escape"),
    ] {
        let refused = ChatTemplateState::new(Some(template.to_string()))
            .expect_err("a template that does not compile");
        assert!(
            refused
                .to_string()
                .starts_with(&format!("Failed to add template: {kind}")),
            "{template}: {refused}"
        );
    }
}

/// A render that stops on a value stays the plain failure it was, neither
/// the template's failure nor its refusal, a kind of the engine's at a time.
/// A caller's template argument can break a sound template this way: one of
/// the wrong kind, or one that takes the name of a function the template
/// calls, its own `raise_exception` among them. A template that breaks on
/// every conversation (it iterates over a number) fails with the same kind,
/// which the render cannot tell from a caller's value, and stays plain too.
/// So does a function the engine does not have where a macro calls it: the
/// engine fails that call as an operation on an undefined value.
#[test]
fn a_render_failure_a_value_can_bring_about_stays_plain() {
    let one_turn = [serde_json::json!({"role": "user", "content": "hi"})];
    let parts = [serde_json::json!({"role": "user", "content": []})];
    let none = || serde_json::json!({});
    let calls_namespace = "{% set ns = namespace(found=false) %}{{ ns.found }}";
    let refuses = "{{ raise_exception('the roles must alternate') }}";
    let writes_a_date = "{{ 'Today Date: ' + date_string }}";
    let cases = [
        // A caller's template argument under the name of a function.
        (
            calls_namespace,
            &one_turn[..],
            serde_json::json!({"namespace": 0}),
            "invalid operation",
        ),
        (
            calls_namespace,
            &one_turn[..],
            serde_json::json!({"namespace": null}),
            "invalid operation",
        ),
        (
            refuses,
            &one_turn[..],
            serde_json::json!({"raise_exception": 0}),
            "invalid operation",
        ),
        // A caller's template argument of the wrong kind.
        (
            writes_a_date,
            &one_turn[..],
            serde_json::json!({"date_string": 20_261_120}),
            "invalid operation",
        ),
        // Content of a shape the template does not take.
        (
            "{{ 'user: ' + messages[0]['content'] }}",
            &parts[..],
            none(),
            "invalid operation",
        ),
        // The template's own bug, on every conversation.
        (
            "{% for part in 42 %}{{ part }}{% endfor %}",
            &one_turn[..],
            none(),
            "invalid operation",
        ),
        (
            "{{ messages[0]['content'].no_such_method() }}",
            &one_turn[..],
            none(),
            "unknown method",
        ),
        // A second message the conversation does not have.
        (
            "{{ messages[1]['content'] }}",
            &one_turn[..],
            none(),
            "undefined value",
        ),
        (
            "{{ raise_exception() }}",
            &one_turn[..],
            none(),
            "missing argument",
        ),
        (
            "{{ raise_exception('a', 'b') }}",
            &one_turn[..],
            none(),
            "too many arguments",
        ),
        (
            "{% for a, b, c in messages %}{% endfor %}",
            &one_turn[..],
            none(),
            "cannot unpack",
        ),
        // The template includes itself: the wrapper around whatever stopped
        // the included render.
        (
            "{% include 'chat' %}",
            &one_turn[..],
            none(),
            "could not render include",
        ),
        // A function the engine does not have, called in a macro: the engine
        // hands a macro each name it reads, this one as an undefined value.
        (
            "{% macro helper() %}{{ no_such_function() }}{% endmacro %}{{ helper() }}",
            &one_turn[..],
            none(),
            "invalid operation",
        ),
        // A filter and a test named by an argument's value.
        (
            "{{ messages | map('no_such_filter') | list }}",
            &one_turn[..],
            none(),
            "unknown filter",
        ),
        (
            "{{ messages | select('no_such_test') | list }}",
            &one_turn[..],
            none(),
            "unknown test",
        ),
    ];
    for (template, conversation, kwargs, kind) in cases {
        let failed = render_failure(template, conversation, kwargs.clone(), false);
        assert!(
            !TemplateFailure::is(&failed),
            "{template} {kwargs}: {failed:#}"
        );
        assert!(
            !TemplateRefusal::is(&failed),
            "{template} {kwargs}: {failed:#}"
        );
        assert!(
            failed
                .to_string()
                .starts_with(&format!("Failed to render template: {kind}")),
            "{template} {kwargs}: {failed}"
        );
    }

    // Without the argument that broke them, the templates above are sound:
    // two render, and the third refuses in its own words.
    let sound = |template: &str, kwargs: serde_json::Value| {
        rendered_with(template, &one_turn, kwargs, false)
    };
    assert_eq!(sound(calls_namespace, none()).unwrap(), "False");
    assert_eq!(
        sound(
            writes_a_date,
            serde_json::json!({"date_string": "20 Nov 2026"})
        )
        .unwrap(),
        "Today Date: 20 Nov 2026"
    );
    assert!(TemplateRefusal::is(&sound(refuses, none()).unwrap_err()));
}

/// Another template that is not there is the template's failure only where
/// the source spells every name it asks for. A name read from a value is the
/// caller's to get wrong, and an empty list of them renders. The error does
/// not say which statement raised it, so one statement that reads its name
/// keeps the failure plain: a value can hand it a name the source spells in
/// another statement, one that did not run.
#[test]
fn a_missing_template_a_value_can_name_stays_plain() {
    let one_turn = [serde_json::json!({"role": "user", "content": "hi"})];
    let includes_fragments = "{% include fragments %}";
    for (template, kwargs) in [
        (
            includes_fragments,
            serde_json::json!({"fragments": ["missing.jinja"]}),
        ),
        (
            includes_fragments,
            serde_json::json!({"fragments": "missing.jinja"}),
        ),
        (
            "{% extends parent %}",
            serde_json::json!({"parent": "base.jinja"}),
        ),
        (
            "{% import helpers as helper %}",
            serde_json::json!({"helpers": "macros.jinja"}),
        ),
        (
            "{% from helpers import helper %}",
            serde_json::json!({"helpers": "macros.jinja"}),
        ),
        (
            "{% if messages | length > 1 %}{% include 'tools.jinja' %}{% endif %}\
             {% include fragments %}",
            serde_json::json!({"fragments": ["tools.jinja"]}),
        ),
    ] {
        let failed = render_failure(template, &one_turn, kwargs.clone(), false);
        assert!(
            !TemplateFailure::is(&failed),
            "{template} {kwargs}: {failed:#}"
        );
        assert!(
            failed
                .to_string()
                .starts_with("Failed to render template: template not found: "),
            "{template} {kwargs}: {failed}"
        );
    }
    let no_fragments = serde_json::json!({"fragments": []});
    assert_eq!(
        rendered_with(includes_fragments, &one_turn, no_fragments, false).unwrap(),
        ""
    );
}

/// A call of a name nothing defines is the template's failure only where the
/// source binds the name on no branch. Where a macro, a `set`, a loop, a
/// `with`, an import or a parameter binds it somewhere, a value decides
/// whether the binding ran before the call, and the failure stays plain: the
/// first template renders a conversation that opens with `hello` and fails
/// any other. `loop` and `caller` are the engine's to bind and stay plain too.
#[test]
fn a_call_of_a_name_the_source_binds_on_some_branch_stays_plain() {
    let greets_hello = "{% if messages[0].content == 'hello' %}{% macro greet() %}hi there\
                        {% endmacro %}{% endif %}{{ greet() }}";
    let one_turn = |content: &str| [serde_json::json!({"role": "user", "content": content})];
    let none = || serde_json::json!({});
    assert_eq!(
        rendered_with(greets_hello, &one_turn("hello"), none(), false).unwrap(),
        "hi there"
    );
    let long = "messages | length > 1";
    let bound_somewhere = [
        greets_hello.to_string(),
        format!("{{% if {long} %}}{{% set late = namespace %}}{{% endif %}}{{{{ late() }}}}"),
        format!("{{% if {long} %}}{{% set late %}}x{{% endset %}}{{% endif %}}{{{{ late() }}}}"),
        format!("{{% if {long} %}}{{% set late, other = 1, 2 %}}{{% endif %}}{{{{ late() }}}}"),
        "{% for late in messages %}{% endfor %}{{ late() }}".to_string(),
        "{% for role, late in [] %}{% endfor %}{{ late() }}".to_string(),
        "{% with late = namespace %}{% endwith %}{{ late() }}".to_string(),
        "{% macro helper(late) %}{% endmacro %}{{ late() }}".to_string(),
        "{% macro helper() %}{{ caller(1) }}{% endmacro %}\
         {% call(late) helper() %}{% endcall %}{{ late() }}"
            .to_string(),
        format!("{{% if {long} %}}{{% import 'chat' as late %}}{{% endif %}}{{{{ late() }}}}"),
        format!("{{% if {long} %}}{{% from 'chat' import late %}}{{% endif %}}{{{{ late() }}}}"),
        "{% block body %}{% set late = namespace %}{% endblock %}{{ late() }}".to_string(),
        "{{ loop(messages) }}".to_string(),
        "{{ caller() }}".to_string(),
    ];
    for template in &bound_somewhere {
        let failed = render_failure(template, &one_turn("hi"), none(), false);
        assert!(!TemplateFailure::is(&failed), "{template}: {failed:#}");
        assert!(
            failed
                .to_string()
                .starts_with("Failed to render template: unknown function: "),
            "{template}: {failed}"
        );
    }

    // A name the source binds nowhere is the template's own to call, beside
    // a binding of another name and under a branch a value picks.
    for template in [
        format!("{{% if {long} %}}{{% set other = namespace %}}{{% endif %}}{{{{ late() }}}}"),
        "{% if messages[0].content != 'hello' %}{{ late() }}{% endif %}".to_string(),
    ] {
        let failed = render_failure(&template, &one_turn("hi"), none(), false);
        assert!(TemplateFailure::is(&failed), "{template}: {failed:#}");
        assert!(
            failed
                .to_string()
                .starts_with("Failed to render template: unknown function: late is unknown"),
            "{template}: {failed}"
        );
    }
}

/// The render's own checks of the request are not the template's failure,
/// and not its refusal: a continuation asked for beside a generation prompt,
/// one with no message to continue, and one of a message whose reasoning
/// the fallback would lose, because the message has no text or because the
/// template never writes it. A caller answers each as a request it could not
/// render.
#[test]
fn the_renders_checks_of_the_request_are_not_typed_as_the_templates_failure() {
    let state = |template: &str| ChatTemplateState::new(Some(template.to_string())).unwrap();
    let every_turn = state("{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}");
    let user_turns = state(
        "{% for m in messages %}{% if m.role == 'user' %}{{ m.content }}\n{% endif %}{% endfor %}",
    );
    let continuing = || ChatTemplateParams {
        continue_final_message: true,
        ..Default::default()
    };
    let user = serde_json::json!({"role": "user", "content": "hi"});
    let thinking = |content: serde_json::Value| {
        serde_json::json!({
            "role": "assistant",
            "content": content,
            "reasoning_content": "still thinking"
        })
    };
    let lost = "only its text could follow the generation prompt, and its reasoning_content \
                would be lost";
    let cases = [
        (
            &every_turn,
            vec![user.clone(), thinking("Partial".into())],
            ChatTemplateParams {
                add_generation_prompt: true,
                ..continuing()
            },
            "continue_final_message and add_generation_prompt are not compatible".to_string(),
        ),
        (
            &every_turn,
            vec![],
            continuing(),
            "no final message to continue".to_string(),
        ),
        (
            &every_turn,
            vec![user.clone(), thinking(serde_json::Value::Null)],
            continuing(),
            format!("the final message has no text to continue: {lost}"),
        ),
        (
            &user_turns,
            vec![user.clone(), thinking("Partial".into())],
            continuing(),
            format!("the final message does not appear in the rendered chat: {lost}"),
        ),
    ];
    for (state, messages, params, expected) in cases {
        let error = state.apply(&messages, params).unwrap_err();
        assert_eq!(error.to_string(), expected);
        assert!(!TemplateFailure::is(&error), "{expected}");
        assert!(!TemplateRefusal::is(&error), "{expected}");
    }
}

#[test]
fn test_special_tokens_injected_into_context() {
    let template = "{{ bos_token }}{% for message in messages %}{{ message.content }}{% endfor %}{{ eos_token }}";
    let state = ChatTemplateState::new(Some(template.to_string())).unwrap();

    let messages = vec![serde_json::json!({"role": "user", "content": "hello"})];
    let special_tokens = SpecialTokens {
        bos_token: Some("<s>".to_string()),
        eos_token: Some("</s>".to_string()),
        ..Default::default()
    };

    let result = state
        .apply(
            &messages,
            ChatTemplateParams {
                special_tokens: Some(&special_tokens),
                ..Default::default()
            },
        )
        .unwrap();

    assert_eq!(result, "<s>hello</s>");
}

#[test]
fn test_special_tokens_undefined_when_not_provided() {
    let template = "{% if bos_token is defined %}{{ bos_token }}{% endif %}hello";
    let state = ChatTemplateState::new(Some(template.to_string())).unwrap();

    let result = state.apply(&[], ChatTemplateParams::default()).unwrap();
    assert_eq!(result, "hello");
}

#[test]
fn test_special_tokens_partial() {
    let template = "{{ bos_token }}hello{% if eos_token is defined %}{{ eos_token }}{% endif %}";
    let state = ChatTemplateState::new(Some(template.to_string())).unwrap();

    let special_tokens = SpecialTokens {
        bos_token: Some("<s>".to_string()),
        eos_token: None,
        ..Default::default()
    };

    let result = state
        .apply(
            &[],
            ChatTemplateParams {
                special_tokens: Some(&special_tokens),
                ..Default::default()
            },
        )
        .unwrap();

    assert_eq!(result, "<s>hello");
}

#[test]
fn thinking_param_sets_template_key_and_explicit_wins() {
    use std::collections::HashMap;

    // Template echoes the enable_thinking value so we can observe what was set.
    let state = ChatTemplateState::new(Some("{{ enable_thinking }}".to_string())).unwrap();
    assert_eq!(
        state.thinking_key_name(),
        Some(ThinkingKeyName::EnableThinking)
    );

    // thinking = Some(false) injects enable_thinking=false under the model's key.
    // Rendered Python-style: transformers evaluates these templates under
    // Jinja2, where `{{ False }}` is "False", so a template that echoes the
    // flag into the prompt must produce the same bytes we would there.
    let out = state
        .apply(
            &[],
            ChatTemplateParams {
                thinking: Some(false),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(out, "False");

    // An explicit template_kwargs entry overrides the injected default.
    let mut kwargs: HashMap<String, serde_json::Value> = HashMap::new();
    kwargs.insert("enable_thinking".to_string(), serde_json::Value::Bool(true));
    let out = state
        .apply(
            &[],
            ChatTemplateParams {
                thinking: Some(false),
                template_kwargs: Some(&kwargs),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(out, "True");
}

#[test]
fn gemma4_filter_default_keeps_thinking_off() {
    let template = "{%- set enable_thinking = enable_thinking | default(false) -%}{% if enable_thinking %}<|channel>thought\n{% endif %}";
    let state = ChatTemplateState::new(Some(template.to_string())).unwrap();
    assert_eq!(state.thinking_toggle(), ThinkingToggle::DefaultOff);
    assert_eq!(
        state.thinking_key_name(),
        Some(ThinkingKeyName::EnableThinking)
    );
    for (thinking, expected) in [
        (None, ""),
        (Some(false), ""),
        (Some(true), "<|channel>thought\n"),
    ] {
        assert_eq!(
            state
                .apply(
                    &[],
                    ChatTemplateParams {
                        thinking,
                        ..Default::default()
                    }
                )
                .unwrap(),
            expected
        );
    }
}

#[test]
fn thinking_filter_on_other_values_does_not_change_the_switch_default() {
    for template in [
        "{{ message.thinking | default(false) }}{% if enable_thinking %}<think>{% endif %}",
        "{{ other_thinking | default(false) }}{% if thinking %}<think>{% endif %}",
    ] {
        assert_eq!(
            detect_thinking_toggle(template).0,
            ThinkingToggle::DefaultOn
        );
    }
    assert_eq!(
        detect_thinking_toggle(
            "{% set thinking = thinking | default(false) %}{% if thinking %}<think>{% endif %}"
        ),
        (ThinkingToggle::DefaultOff, Some(ThinkingKeyName::Thinking))
    );
}

/// A template's thinking default is what it renders with the switch absent,
/// whatever its source spells. A template that opens the thought, or asks
/// for it, only where the switch is true defaults off: an undefined switch
/// is not true. The text matcher knows two spellings of a default off and
/// calls each of these three on.
#[test]
fn the_thinking_default_is_what_the_template_renders_with_the_switch_absent() {
    let defined_and_true = "{%- for m in messages -%}<|user|>{{ m.content }}{%- endfor -%}\
                            {%- if add_generation_prompt -%}<|assistant|>\
                            {%- if enable_thinking is defined and enable_thinking is true -%}\
                            {{- '<think>\\n' -}}{%- else -%}{{- '<think>\\n\\n</think>\\n\\n' -}}\
                            {%- endif -%}{%- endif -%}";
    let truthy = "{%- for m in messages -%}<|user|>{{ m.content }}{%- endfor -%}\
                  {%- if add_generation_prompt -%}<|assistant|>\
                  {%- if enable_thinking -%}<think>{%- endif -%}{%- endif -%}";
    let in_the_system_prompt = "{%- if thinking -%}<|system|>Think before you answer.\
                                {%- else -%}<|system|>Answer.{%- endif -%}\
                                {%- for m in messages -%}<|user|>{{ m.content }}{%- endfor -%}\
                                {%- if add_generation_prompt -%}<|assistant|>{%- endif -%}";
    for (template, key) in [
        (defined_and_true, ThinkingKeyName::EnableThinking),
        (truthy, ThinkingKeyName::EnableThinking),
        (in_the_system_prompt, ThinkingKeyName::Thinking),
    ] {
        assert_eq!(
            detect_thinking_toggle(template),
            (ThinkingToggle::DefaultOn, Some(key)),
            "the text matcher: {template}"
        );
        let state = ChatTemplateState::new(Some(template.to_string())).unwrap();
        assert_eq!(
            state.thinking_toggle(),
            ThinkingToggle::DefaultOff,
            "{template}"
        );
        assert_eq!(state.thinking_key_name(), Some(key));
    }

    // A template that closes the thought only where the switch is false
    // defaults on, and one the matcher reads as off renders off: both as
    // before.
    let defined_and_false = "{%- for m in messages -%}<|user|>{{ m.content }}{%- endfor -%}\
                             {%- if add_generation_prompt -%}<|assistant|>\
                             {%- if enable_thinking is defined and enable_thinking is false -%}\
                             {{- '<think>\\n\\n</think>\\n\\n' -}}{%- else -%}{{- '<think>\\n' -}}\
                             {%- endif -%}{%- endif -%}";
    let set_false = "{%- if enable_thinking is not defined -%}\
                     {%- set enable_thinking = false -%}{%- endif -%}\
                     {%- for m in messages -%}<|user|>{{ m.content }}{%- endfor -%}\
                     {%- if add_generation_prompt -%}<|assistant|>\
                     {%- if enable_thinking -%}<think>{%- endif -%}{%- endif -%}";
    for (template, default) in [
        (defined_and_false, ThinkingToggle::DefaultOn),
        (set_false, ThinkingToggle::DefaultOff),
    ] {
        assert_eq!(detect_thinking_toggle(template).0, default, "{template}");
        let state = ChatTemplateState::new(Some(template.to_string())).unwrap();
        assert_eq!(state.thinking_toggle(), default, "{template}");
    }

    // A replacement template answers for itself.
    let mut state = ChatTemplateState::new(Some(defined_and_false.to_string())).unwrap();
    assert_eq!(state.thinking_toggle(), ThinkingToggle::DefaultOn);
    state.set(truthy.to_string()).unwrap();
    assert_eq!(state.thinking_toggle(), ThinkingToggle::DefaultOff);
}

/// The three probe renders share one instant. A template that writes the
/// time would otherwise separate them by the clock alone, and its default
/// would fall back to the text matcher's answer: here the time is written to
/// the nanosecond, so three reads of the clock never agree.
#[test]
fn the_probe_renders_share_one_instant() {
    let writes_the_time = "{{- strftime_now('%H:%M:%S.%f') -}}\
                           {%- for m in messages -%}<|user|>{{ m.content }}{%- endfor -%}\
                           {%- if add_generation_prompt -%}<|assistant|>\
                           {%- if enable_thinking -%}<think>{%- endif -%}{%- endif -%}";
    assert_eq!(
        detect_thinking_toggle(writes_the_time),
        (
            ThinkingToggle::DefaultOn,
            Some(ThinkingKeyName::EnableThinking)
        ),
        "the text matcher"
    );
    let state = ChatTemplateState::new(Some(writes_the_time.to_string())).unwrap();
    assert_eq!(state.thinking_toggle(), ThinkingToggle::DefaultOff);
}

/// Where the renders do not say, the text matcher's answer stands: a bare
/// turn that does not render, a switch that moves nothing on a bare turn,
/// and an absent render that equals neither the on nor the off render.
#[test]
fn the_text_matcher_answers_where_the_renders_do_not_say() {
    // The template refuses a conversation with no system message.
    let refuses = "{%- if messages[0].role != 'system' -%}\
                   {{- raise_exception('a system message is required') -}}{%- endif -%}\
                   {%- for m in messages -%}{{ m.content }}{%- endfor -%}\
                   {%- if add_generation_prompt -%}<|assistant|>\
                   {%- if enable_thinking -%}<think>{%- endif -%}{%- endif -%}";
    // The switch only shapes an assistant message of the history.
    let history_only = "{%- for m in messages -%}\
                        {%- if m.role == 'assistant' and enable_thinking -%}\
                        <think>{{ m.reasoning_content }}</think>{%- endif -%}\
                        {{ m.content }}{%- endfor -%}\
                        {%- if add_generation_prompt -%}<|assistant|>{%- endif -%}";
    // No thought marker with the switch absent; true opens the thought and
    // false closes it.
    let third = "{%- for m in messages -%}<|user|>{{ m.content }}{%- endfor -%}\
                 {%- if add_generation_prompt -%}<|assistant|>\
                 {%- if enable_thinking is defined and enable_thinking is true -%}\
                 {{- '<think>\\n' -}}\
                 {%- elif enable_thinking is defined and enable_thinking is false -%}\
                 {{- '<think>\\n\\n</think>\\n\\n' -}}{%- endif -%}{%- endif -%}";
    for template in [refuses, history_only, third] {
        let matched = detect_thinking_toggle(template);
        assert_eq!(
            matched,
            (
                ThinkingToggle::DefaultOn,
                Some(ThinkingKeyName::EnableThinking)
            ),
            "{template}"
        );
        let state = ChatTemplateState::new(Some(template.to_string())).unwrap();
        assert_eq!(state.thinking_toggle(), matched.0, "{template}");
    }
    let bare = [serde_json::json!({"role": "user", "content": "probe"})];
    let params = || ChatTemplateParams {
        add_generation_prompt: true,
        ..Default::default()
    };
    let state = ChatTemplateState::new(Some(refuses.to_string())).unwrap();
    assert!(state.apply(&bare, params()).is_err(), "the bare turn");
}

/// DeepSeek-V4.1's templates (1017, 1214) branch on a `thinking_mode` whose
/// words are `"thinking"` and `"chat"`, and take the `thinking` and
/// `enable_thinking` booleans too. They are read through the boolean, so a
/// switched-off request renders chat mode instead of a refused `"disabled"`:
/// keyed on `thinking`, the one they check first, on by default, with
/// `enable_thinking` read as its alias and a `thinking_mode` of `"thinking"`
/// or `"chat"` ahead of both, so the gateway reads each kwarg as the
/// template does. The text alone reads the tri-state switch; the template's
/// renders set it aside. The excerpt is the switch of
/// DeepSeek-V4.1-Flash-1214's template.
#[test]
fn a_template_with_thinking_and_chat_modes_takes_the_boolean() {
    let excerpt = r#"{%- if thinking_mode is not defined -%}
    {%- if thinking is defined and thinking is not none -%}
        {%- set thinking_mode = "thinking" if thinking else "chat" -%}
    {%- elif enable_thinking is defined and enable_thinking is not none -%}
        {%- set thinking_mode = "thinking" if enable_thinking else "chat" -%}
    {%- else -%}
        {%- set thinking_mode = "chat" if (reasoning_effort is defined and reasoning_effort == "none") else "thinking" -%}
    {%- endif -%}
{%- endif -%}
{%- if thinking_mode not in ["chat", "thinking"] -%}
    {{- raise_exception("Invalid thinking_mode `" ~ thinking_mode ~ "`, should be \"chat\" or \"thinking\"") -}}
{%- endif -%}
{{- thinking_mode -}}"#;
    assert_eq!(
        detect_thinking_toggle(excerpt),
        (
            ThinkingToggle::DefaultOff,
            Some(ThinkingKeyName::ThinkingMode)
        )
    );
    let state = ChatTemplateState::new(Some(excerpt.to_string())).unwrap();
    assert_eq!(state.thinking_toggle(), ThinkingToggle::DefaultOn);
    assert_eq!(state.thinking_key_name(), Some(ThinkingKeyName::Thinking));
    assert!(state.takes_enable_thinking_alias());
    assert!(state.takes_thinking_mode_words());
    for key in ["thinking", "enable_thinking"] {
        let kwargs = HashMap::from([(key.to_string(), serde_json::json!(false))]);
        let out = state
            .apply(
                &[],
                ChatTemplateParams {
                    template_kwargs: Some(&kwargs),
                    ..Default::default()
                },
            )
            .expect("the template renders the switch");
        assert_eq!(out, "chat", "{key}");
    }
    for (thinking, rendered) in [(true, "thinking"), (false, "chat")] {
        let out = state
            .apply(
                &[],
                ChatTemplateParams {
                    thinking: Some(thinking),
                    ..Default::default()
                },
            )
            .expect("the template renders the switch");
        assert_eq!(out, rendered, "{thinking}");
        // A boolean `enable_thinking` the caller set is not overruled by the
        // resolved preference: no `thinking` is handed against it.
        let kwargs = HashMap::from([("enable_thinking".to_string(), serde_json::json!(thinking))]);
        let out = state
            .apply(
                &[],
                ChatTemplateParams {
                    template_kwargs: Some(&kwargs),
                    thinking: Some(!thinking),
                    ..Default::default()
                },
            )
            .expect("the template renders the switch");
        assert_eq!(out, rendered, "enable_thinking {thinking}");
    }
}

/// The thinking key, its alias and the mode words are the ones the
/// template's renders follow, as Jinja scopes the names, whatever its text
/// says:
/// - an initializer that reads `thinking` before the loop or `with` block
///   binds the name: keyed on `thinking`, `enable_thinking` its alias;
/// - an `enable_thinking` bound from `thinking`, in a `with` block or by an
///   unconditional `set`: keyed on `thinking`, no alias;
/// - a `thinking` read that moves nothing beside an `enable_thinking`
///   switch: keyed on `enable_thinking`;
/// - a `thinking_mode` switch whose other assignment filters the words
///   `chat` and `thinking`: the tri-state switch stays.
#[test]
fn the_thinking_key_is_the_one_the_templates_renders_follow() {
    let open_on =
        |test: &str| format!("{{%- if {test} -%}}<think>{{%- else -%}}</think>{{%- endif -%}}");
    let state = |template: &str| ChatTemplateState::new(Some(template.to_string())).unwrap();
    let render = |state: &ChatTemplateState, kwargs: serde_json::Value, thinking: Option<bool>| {
        let kwargs: HashMap<String, serde_json::Value> = serde_json::from_value(kwargs).unwrap();
        state
            .apply(
                &[],
                ChatTemplateParams {
                    template_kwargs: Some(&kwargs),
                    thinking,
                    ..Default::default()
                },
            )
            .unwrap()
    };

    let looped = format!(
        "{{%- for thinking in [thinking | default(enable_thinking | default(true))] -%}}{}{{%- endfor -%}}",
        open_on("thinking")
    );
    let with_block = format!(
        "{{%- with thinking = thinking | default(enable_thinking | default(true)) -%}}{}{{%- endwith -%}}",
        open_on("thinking")
    );
    for template in [&looped, &with_block] {
        let state = state(template);
        assert_eq!(
            state.thinking_key_name(),
            Some(ThinkingKeyName::Thinking),
            "{template}"
        );
        assert!(state.takes_enable_thinking_alias(), "{template}");
        assert_eq!(
            render(&state, serde_json::json!({"thinking": false}), None),
            "</think>"
        );
    }

    let bound_with = "{%- set thinking = thinking | default(true) -%}\
        {%- with enable_thinking = thinking -%}{{ enable_thinking }}{%- endwith -%}";
    let bound_set = format!(
        "{{%- set thinking = thinking | default(true) -%}}{{%- set enable_thinking = thinking -%}}{}",
        open_on("enable_thinking")
    );
    for template in [bound_with, &bound_set] {
        let state = state(template);
        assert_eq!(
            state.thinking_key_name(),
            Some(ThinkingKeyName::Thinking),
            "{template}"
        );
        assert!(!state.takes_enable_thinking_alias(), "{template}");
        // A request switched off, with an `enable_thinking` the template
        // overwrites, renders off.
        let out = render(
            &state,
            serde_json::json!({"enable_thinking": false}),
            Some(false),
        );
        assert!(out == "False" || out == "</think>", "{template}: {out}");
    }

    let first_read_moves_nothing = format!(
        "{{%- if thinking is defined -%}}tag{{%- endif -%}}{}",
        open_on("enable_thinking")
    );
    let state_ = state(&first_read_moves_nothing);
    assert_eq!(
        state_.thinking_key_name(),
        Some(ThinkingKeyName::EnableThinking)
    );
    assert_eq!(
        render(&state_, serde_json::json!({}), Some(true)),
        "<think>"
    );

    let filtered_words =
        "{%- if thinking_mode is defined and thinking_mode == 'enabled' -%}<think>{%- endif -%}\
        {%- if thinking -%}x{%- endif -%}\
        {%- set thinking_mode = 'adaptive' | replace('chat', 'thinking') -%}";
    let state_ = state(filtered_words);
    assert_eq!(
        state_.thinking_key_name(),
        Some(ThinkingKeyName::ThinkingMode)
    );
    assert!(!state_.takes_thinking_mode_words());
    assert_eq!(
        render(&state_, serde_json::json!({}), Some(true)),
        "<think>"
    );

    // Neither MiniMax M3's tri-state switch nor a plain boolean takes the
    // DeepSeek-V4.1 mode words.
    let m3 = state(include_str!(
        "../../../tests/fixtures/minimax_m3/chat_template.jinja"
    ));
    assert_eq!(m3.thinking_key_name(), Some(ThinkingKeyName::ThinkingMode));
    assert!(!m3.takes_thinking_mode_words());
    let plain = state(&open_on("enable_thinking"));
    assert_eq!(
        plain.thinking_key_name(),
        Some(ThinkingKeyName::EnableThinking)
    );
    assert!(!plain.takes_thinking_mode_words() && !plain.takes_enable_thinking_alias());
}

/// A named `tool_use` template renders a request's thinking switch as the
/// gateway reads it, by the default template's answers: with a default
/// template keyed on `thinking` alone, a tool request's `enable_thinking`
/// is not read, so the resolved preference reaches a `tool_use` template
/// that would read it; with a default template that takes the alias, the
/// alias's value reaches a `tool_use` template that would not.
#[test]
fn a_tool_use_template_renders_the_switch_the_default_templates_answers_read() {
    let thinking_only =
        "{%- if thinking is defined and not thinking -%}chat{%- else -%}thinking{%- endif -%}";
    let with_alias = "{%- if thinking is defined and thinking is not none -%}\
        {{- 'thinking' if thinking else 'chat' -}}\
        {%- elif enable_thinking is defined and enable_thinking is not none -%}\
        {{- 'thinking' if enable_thinking else 'chat' -}}\
        {%- else -%}thinking{%- endif -%}";
    let tools = [serde_json::json!({"type": "function", "function": {"name": "f"}})];
    let render = |default: &str, tool_use: &str, alias: bool, thinking: Option<bool>| {
        let state = ChatTemplateState::from_config(ConfigChatTemplates {
            default: Some(default.to_string()),
            tool_use: Some(format!("tool_use:{tool_use}")),
        })
        .unwrap();
        let kwargs = HashMap::from([("enable_thinking".to_string(), serde_json::json!(alias))]);
        state
            .apply(
                &[],
                ChatTemplateParams {
                    tools: Some(&tools),
                    template_kwargs: Some(&kwargs),
                    thinking,
                    ..Default::default()
                },
            )
            .unwrap()
    };

    // `reasoning_effort: "none"` resolved off, `enable_thinking: true` given.
    assert_eq!(
        render(thinking_only, with_alias, true, Some(false)),
        "tool_use:chat"
    );
    // `enable_thinking: false` given, no request-level switch.
    assert_eq!(
        render(with_alias, thinking_only, false, None),
        "tool_use:chat"
    );
}

/// A processor template keyed on `thinking` alone disagrees with a default
/// template that takes `enable_thinking` as that key's alias: the gateway
/// reads a request's `enable_thinking` by the default template's answer, so
/// a tool-less request rendered through such a processor template would
/// think where the parser was told it does not. It is not used, nor one
/// that takes a `thinking_mode` word the default template does not.
#[test]
fn a_processor_template_without_the_enable_thinking_alias_is_not_used() {
    let default = r#"{%- if thinking is defined and thinking is not none -%}{%- set mode = "thinking" if thinking else "chat" -%}{%- elif enable_thinking is defined and enable_thinking is not none -%}{%- set mode = "thinking" if enable_thinking else "chat" -%}{%- else -%}{%- set mode = "thinking" -%}{%- endif -%}default:{{ mode }}"#;
    let without_alias = r"{%- if thinking is defined and thinking is not none and not thinking -%}processor:chat{%- else -%}processor:thinking{%- endif -%}";
    let with_alias = format!("processor:{default}");
    let templates = || ConfigChatTemplates {
        default: Some(default.to_string()),
        tool_use: None,
    };
    let kwargs = HashMap::from([("enable_thinking".to_string(), serde_json::json!(false))]);
    let switched_off = || ChatTemplateParams {
        template_kwargs: Some(&kwargs),
        ..Default::default()
    };

    let state =
        ChatTemplateState::from_checkpoint(templates(), Some(without_alias.to_string())).unwrap();
    assert!(state.takes_enable_thinking_alias());
    assert!(format!("{state:?}").contains("has_processor: false"));
    assert_eq!(state.apply(&[], switched_off()).unwrap(), "default:chat");

    let state = ChatTemplateState::from_checkpoint(templates(), Some(with_alias)).unwrap();
    assert!(format!("{state:?}").contains("has_processor: true"));
    assert_eq!(
        state.apply(&[], switched_off()).unwrap(),
        "processor:default:chat"
    );

    // Nor is one that takes a `thinking_mode` word ahead of its switch beside
    // a default template that does not: the gateway would not read the word.
    let with_words =
        "{%- if thinking_mode is defined and thinking_mode in ['chat', 'thinking'] -%}\
        processor:{{ thinking_mode }}{%- else -%}{{ without_alias }}{%- endif -%}";
    let with_words = with_words.replace("{{ without_alias }}", without_alias);
    let state = ChatTemplateState::new(Some(with_words.clone())).unwrap();
    assert!(state.takes_thinking_mode_words(), "{with_words}");
    let state = ChatTemplateState::from_checkpoint(
        ConfigChatTemplates {
            default: Some(without_alias.replace("processor:", "default:")),
            tool_use: None,
        },
        Some(with_words),
    )
    .unwrap();
    assert!(format!("{state:?}").contains("has_processor: false"));
}

/// A template that only binds the name `thinking` and switches on
/// `enable_thinking` is keyed on `enable_thinking`: a `set` target, a
/// macro's parameter and the parameter read inside the macro, a keyword
/// argument's name and a loop variable are not reads of the `thinking`
/// variable a render is handed, wherever they stand. Keyed on `thinking`,
/// the gateway would hand `thinking: false` to a template that overwrites
/// it from `enable_thinking` and opens the think block.
#[test]
fn a_template_that_binds_thinking_from_enable_thinking_is_keyed_on_enable_thinking() {
    let tail = r"{%- for m in messages -%}{{ m.content }}{%- endfor -%}
{%- if add_generation_prompt -%}{%- if thinking -%}<think>{%- else -%}</think>{%- endif -%}{%- endif -%}";
    let set = format!("{{%- set thinking = enable_thinking | default(true) -%}}\n{tail}");
    let opens = r"{%- macro opens(thinking) -%}{%- if thinking -%}<think>{%- else -%}</think>{%- endif -%}{%- endmacro -%}
{%- for m in messages -%}{{ m.content }}{%- endfor -%}
{%- if add_generation_prompt -%}{{ opens(enable_thinking | default(true)) }}{%- endif -%}";
    let by_keyword = opens.replace(
        "opens(enable_thinking | default(true))",
        "opens(thinking=enable_thinking | default(true))",
    );
    let looped = r"{%- for m in messages -%}{{ m.content }}{%- endfor -%}
{%- if add_generation_prompt -%}{%- for thinking in [enable_thinking | default(true)] -%}{%- if thinking -%}<think>{%- else -%}</think>{%- endif -%}{%- endfor -%}{%- endif -%}";
    for template in [set.as_str(), opens, &by_keyword, looped] {
        assert_eq!(
            detect_thinking_toggle(template),
            (
                ThinkingToggle::DefaultOn,
                Some(ThinkingKeyName::EnableThinking)
            ),
            "{template}"
        );
        let state = ChatTemplateState::new(Some(template.to_string())).unwrap();
        assert!(!state.takes_enable_thinking_alias(), "{template}");
        let messages = [serde_json::json!({"role": "user", "content": "q"})];
        let out = state
            .apply(
                &messages,
                ChatTemplateParams {
                    add_generation_prompt: true,
                    thinking: Some(false),
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(out, "q</think>", "{template}");
    }
}

/// A tri-state `thinking_mode` switch stays one when the words `"chat"`
/// and `"thinking"` stand only in a comment or in the text it prints:
/// MiniMax M3's template with such a comment ahead of it keeps its switch.
/// Only a `thinking_mode` the code sets or tests with both words, in a
/// template that reads a thinking boolean, is read through the boolean.
#[test]
fn chat_and_thinking_words_outside_the_modes_code_keep_the_tristate_switch() {
    let m3 = include_str!("../../../tests/fixtures/minimax_m3/chat_template.jinja");
    let tristate = (
        ThinkingToggle::DefaultOff,
        Some(ThinkingKeyName::ThinkingMode),
    );
    assert_eq!(detect_thinking_toggle(m3), tristate);
    for preface in [
        "{# \"chat\" and \"thinking\" #}",
        "{# thinking_mode not in [\"chat\", \"thinking\"] #}",
        "Modes: \"chat\" and \"thinking\".",
    ] {
        let template = format!("{preface}{m3}");
        assert_eq!(detect_thinking_toggle(&template), tristate, "{preface}");
        let state = ChatTemplateState::new(Some(template)).unwrap();
        assert_eq!(
            state.thinking_key_name(),
            Some(ThinkingKeyName::ThinkingMode),
            "{preface}"
        );
        assert_eq!(
            state.thinking_toggle(),
            ThinkingToggle::DefaultOff,
            "{preface}"
        );
    }

    // The words in the mode's own code, but no thinking boolean read: the
    // tri-state switch still.
    let without_boolean = r#"{%- if thinking_mode == "thinking" -%}<think>{%- elif thinking_mode == "chat" -%}</think>{%- endif -%}"#;
    assert_eq!(detect_thinking_toggle(without_boolean), tristate);
}

#[test]
fn thinking_mode_detects_tristate_and_injects_strings() {
    // MiniMax M3-style tri-state toggle.
    let template = r#"{%- if thinking_mode is defined and thinking_mode == "enabled" -%}<mm:think>{%- endif -%}"#;
    assert_eq!(
        detect_thinking_toggle(template),
        (
            ThinkingToggle::DefaultOff,
            Some(ThinkingKeyName::ThinkingMode)
        )
    );

    // Mentioning the variable without branching on it must not trigger
    // tri-state detection.
    assert_eq!(
        detect_thinking_toggle("{{ enable_thinking }}{# thinking_mode note #}"),
        (
            ThinkingToggle::DefaultOn,
            Some(ThinkingKeyName::EnableThinking)
        )
    );

    // The resolved boolean preference injects the template's string values.
    let state = ChatTemplateState::new(Some(
        "{% if thinking_mode is defined %}{{ thinking_mode }}{% endif %}".to_string(),
    ))
    .unwrap();
    assert_eq!(
        state.thinking_key_name(),
        Some(ThinkingKeyName::ThinkingMode)
    );
    for (thinking, rendered) in [(true, "enabled"), (false, "disabled")] {
        let out = state
            .apply(
                &[],
                ChatTemplateParams {
                    thinking: Some(thinking),
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(out, rendered);
    }
}

/// Regression: a conditional expression used as a keyword-argument value.
/// Jinja2 accepts it, so published chat templates use it — Muse-Glimmer's
/// does, in a `namespace(...)` call — but minijinja rejected it before
/// 2.24, which made the whole template uncompilable and left the model
/// unservable rather than merely mis-rendered.
#[test]
fn conditional_expression_in_keyword_argument_compiles() {
    let template = "{%- set r = namespace(name=x if x else '') -%}{{ r.name }}";
    let state = ChatTemplateState::new(Some(template.to_string()))
        .expect("conditional kwargs must compile");
    let out = state.apply(&[], ChatTemplateParams::default()).unwrap();
    assert_eq!(out, "");
}

/// None renders Python-style too, for the same Jinja2-parity reason.
#[test]
fn none_renders_python_style() {
    let state = ChatTemplateState::new(Some("{{ undefined_value }}".to_string())).unwrap();
    let out = state.apply(&[], ChatTemplateParams::default()).unwrap();
    assert_eq!(out, "");
}

/// A template that does to a message everything a map answers: prints it,
/// dumps it as it stands and sorted, sorts its items, reverses its keys,
/// compares it, loops its keys and its items, asks its length, a key, its
/// type.
const WALKS_A_MESSAGE: &str = "{%- for message in messages %}{{ message | tojson }}|{{ message }}|\
    {{ message | tojson(indent=2, sort_keys=true) }}|{{ message | dictsort }}|\
    {{ message | reverse | list }}|{{ message == messages[0] }}|\
    {%- for key in message %}{{ key }}={{ message[key] }};{%- endfor %}|\
    {%- for key, value in message | items %}{{ key }}:{{ value }},{%- endfor %}|\
    {%- for key, value in message.items() %}{{ key }}:{{ value }},{%- endfor %}|\
    {{ message | length }}|{{ 'role' in message }}|{{ 'name' in message }}|\
    {{ message is mapping }}|{{ message.role }}|{{ message['content'] }}|\
    {{ message.get('name', 'nobody') }}|{{ message.missing is defined }}\n\
    {%- endfor %}";

fn a_tool_conversation() -> Vec<JsonValue> {
    vec![
        serde_json::json!({"role": "system", "content": "Be brief."}),
        serde_json::json!({"role": "user", "content": [{"type": "text", "text": "Paris?"}]}),
        serde_json::json!({"role": "assistant", "content": null, "tool_calls": [{
            "id": "call_1", "type": "function",
            "function": {"name": "lookup", "arguments": {"city": "Paris", "days": 2}}
        }]}),
        serde_json::json!({"role": "tool", "tool_call_id": "call_1", "content": "{\"sky\": 1.5}"}),
        serde_json::json!({"role": "assistant", "content": "Clear.", "name": "guide"}),
    ]
}

/// A message handed to the template as an object that owns its JSON reads
/// as the map the conversion builds: every answer of the walk is the same
/// text, in the same key order.
#[test]
fn a_message_that_owns_its_json_reads_as_the_converted_map_does() {
    let state = ChatTemplateState::new(Some(WALKS_A_MESSAGE.to_string())).unwrap();
    let env = state.env.as_ref().unwrap();
    let messages = a_tool_conversation();
    let converted = render_messages(
        env,
        messages.iter(),
        ChatTemplateParams::default(),
        &state.output_len,
    )
    .unwrap();
    let owned = render_values(
        env,
        messages
            .into_iter()
            .map(|m| OwnedMessage::value(m, WideOwnedMessage::Lazy))
            .collect(),
        ChatTemplateParams::default(),
        &state.output_len,
    )
    .unwrap();
    assert_eq!(owned, converted);
    assert!(
        converted.0.contains("role=system;content=Be brief.;|")
            && converted
                .0
                .ends_with("|3|True|True|True|assistant|Clear.|guide|False"),
        "the walk reads every message: {}",
        converted.0
    );

    // An empty message is as false as the empty map.
    let state = ChatTemplateState::new(Some(
        "{%- for message in messages %}{{ 'y' if message else 'n' }}{%- endfor %}".to_string(),
    ))
    .unwrap();
    let env = state.env.as_ref().unwrap();
    let messages = vec![serde_json::json!({}), serde_json::json!({"role": "user"})];
    let converted = render_messages(
        env,
        messages.iter(),
        ChatTemplateParams::default(),
        &state.output_len,
    )
    .unwrap();
    let owned = render_values(
        env,
        messages
            .into_iter()
            .map(|m| OwnedMessage::value(m, WideOwnedMessage::Lazy))
            .collect(),
        ChatTemplateParams::default(),
        &state.output_len,
    )
    .unwrap();
    assert_eq!(owned, converted);
    assert_eq!(converted.0, "ny");
}

/// An entry of a message that owns its JSON converts at its first read, by key
/// or pair walk, as the serializer does across inline (<= 2) and boxed (>= 3) storage.
#[test]
fn an_entry_of_a_message_that_owns_its_json_converts_as_the_serializer_does() {
    let entries = [
        ("short", serde_json::json!("Be brief.")),
        ("empty", serde_json::json!("")),
        ("long", serde_json::json!("lorem ipsum ".repeat(40))),
        ("wide", serde_json::json!("\u{4f60}\u{597d} \u{1f600}")),
        ("negative", serde_json::json!(-3)),
        ("positive", serde_json::json!(7)),
        ("float", serde_json::json!(1.5)),
        ("flag", serde_json::json!(true)),
        ("none", serde_json::json!(null)),
        ("list", serde_json::json!(["a", 1])),
        ("map", serde_json::json!({"key": "value"})),
    ];
    let boxed: serde_json::Map<String, JsonValue> = entries
        .iter()
        .map(|(k, v)| ((*k).to_string(), v.clone()))
        .collect();
    let boxed_three: serde_json::Map<String, JsonValue> = entries[..=OWNED_MESSAGE_INLINE_MAX]
        .iter()
        .map(|(k, v)| ((*k).to_string(), v.clone()))
        .collect();
    let mut table: Vec<(bool, JsonValue)> = vec![
        (true, serde_json::json!({})),
        (false, JsonValue::Object(boxed_three)),
        (false, JsonValue::Object(boxed)),
    ];
    for pair in entries.chunks(OWNED_MESSAGE_INLINE_MAX) {
        let map: serde_json::Map<String, JsonValue> = pair
            .iter()
            .map(|(k, v)| ((*k).to_string(), v.clone()))
            .collect();
        table.push((true, JsonValue::Object(map)));
    }
    for (expect_inline, message) in table {
        let fields = message.as_object().unwrap();
        let read = OwnedMessage::value(message.clone(), WideOwnedMessage::Lazy);
        assert_eq!(
            read.downcast_object_ref::<OwnedMessage<[OnceLock<Value>; OWNED_MESSAGE_INLINE_MAX]>>()
                .is_some(),
            expect_inline,
            "field count {}",
            fields.len()
        );
        assert_eq!(
            read.downcast_object_ref::<OwnedMessage>().is_some(),
            !expect_inline,
            "field count {}",
            fields.len()
        );
        let walked: Vec<(Value, Value)> =
            OwnedMessage::value(message.clone(), WideOwnedMessage::Lazy)
                .as_object()
                .unwrap()
                .try_iter_pairs()
                .unwrap()
                .collect();
        assert_eq!(walked.len(), fields.len());
        for ((key, json), (walked_key, walked_value)) in fields.iter().zip(walked) {
            assert_eq!(walked_key.as_str(), Some(key.as_str()));
            let expected = Value::from_serialize(json);
            for value in [read.get_attr(key).unwrap(), walked_value] {
                assert_eq!(value, expected, "len={} key={key}", fields.len());
                assert_eq!(
                    value.kind(),
                    expected.kind(),
                    "len={} key={key}",
                    fields.len()
                );
                assert_eq!(
                    value.is_safe(),
                    expected.is_safe(),
                    "len={} key={key}",
                    fields.len()
                );
                assert_eq!(
                    value.to_string(),
                    expected.to_string(),
                    "len={} key={key}",
                    fields.len()
                );
            }
        }
    }
}

/// Messages handed over render the prompt of the borrowed slice whichever
/// rewrite the render makes first: none, string content wrapped as text
/// parts, a root or a developer message turned into the system message, a
/// continued final message.
#[test]
fn messages_handed_over_render_as_the_borrowed_slice_does() {
    let parts = "{%- for message in messages %}<{{ message.role }}>\
                 {%- if message.content is string %}{{ message.content }}\
                 {%- else %}{%- for part in message.content %}[{{ part.text }}]{%- endfor %}\
                 {%- endif %}{{ message | tojson }}\n{%- endfor %}";
    let with_roles = |first: &str| {
        let mut messages = a_tool_conversation();
        messages.insert(
            2,
            serde_json::json!({"role": first, "content": "Be terse."}),
        );
        messages
    };
    let continued = || ChatTemplateParams {
        continue_final_message: true,
        ..ChatTemplateParams::default()
    };
    for (template, messages, params) in [
        (
            WALKS_A_MESSAGE,
            a_tool_conversation(),
            ChatTemplateParams::default(),
        ),
        (
            WALKS_A_MESSAGE,
            with_roles("developer"),
            ChatTemplateParams::default(),
        ),
        (
            WALKS_A_MESSAGE,
            with_roles("root"),
            ChatTemplateParams::default(),
        ),
        (WALKS_A_MESSAGE, a_tool_conversation(), continued()),
        (
            parts,
            with_roles("developer"),
            ChatTemplateParams::default(),
        ),
        (parts, a_tool_conversation(), continued()),
    ] {
        let state = ChatTemplateState::new(Some(template.to_string())).unwrap();
        let borrowed = state
            .apply_with_continuation(&messages, ChatTemplateParams { ..params })
            .unwrap();
        let owned = state
            .apply_messages(Cow::Owned(messages), params, WideOwnedMessage::Lazy)
            .unwrap();
        assert_eq!(owned, borrowed, "{template}");
    }
    let state = ChatTemplateState::new(Some(parts.to_string())).unwrap();
    assert_eq!(state.content_format(), ChatTemplateContentFormat::OpenAI);
    assert_eq!(
        state
            .apply_messages(
                Cow::Owned(vec![
                    serde_json::json!({"role": "developer", "content": "Be terse."})
                ]),
                ChatTemplateParams::default(),
                WideOwnedMessage::Lazy,
            )
            .unwrap()
            .0,
        "<system>[Be terse.]{\"role\": \"system\", \"content\": [{\"type\": \"text\", \"text\": \"Be terse.\"}]}",
    );
}

/// MiniMax M2's template builds its generation prompt by concatenation
/// (`']~b]ai' ~ '\n' ~ '<think>' ~ '\n'`), and ERNIE 4.5 21B A3B Thinking's
/// writes `<think>` after its loop, outside any `add_generation_prompt`
/// branch: the source walk reads neither, but both prompts open the thought,
/// so a prefill the bare turn's render shows open is open.
#[test]
fn a_prefill_the_rendered_bare_turn_opens_is_open() {
    for (name, template) in [
        (
            "MiniMax M2",
            include_str!("../../../tests/fixtures/minimax_m2/chat_template.jinja"),
        ),
        (
            "ERNIE 4.5 21B A3B Thinking",
            include_str!("../../../tests/fixtures/ernie45_thinking/chat_template.jinja"),
        ),
    ] {
        let state = ChatTemplateState::new(Some(template.to_string())).unwrap();
        assert_eq!(state.thinking_toggle(), ThinkingToggle::None, "{name}");
        assert!(state.prefill_opens_think_block(), "{name}");
    }
}
