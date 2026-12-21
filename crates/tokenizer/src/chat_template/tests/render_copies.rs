use super::*;

fn apply_owned(
    state: &ChatTemplateState,
    messages: &[JsonValue],
    params: ChatTemplateParams,
) -> Result<String> {
    state
        .apply_messages(
            Cow::Owned(messages.to_vec()),
            params,
            WideOwnedMessage::Lazy,
        )
        .map(|(s, _)| s)
}

fn render_with_mode(
    template: &str,
    messages: &[JsonValue],
    params: ChatTemplateParams,
    owned: bool,
) -> Result<String> {
    let state = ChatTemplateState::new(Some(template.to_owned()))?;
    if owned {
        apply_owned(&state, messages, params)
    } else {
        state.apply(messages, params)
    }
}

/// Checks every observable template property of a filter's result.
#[test]
fn zero_copy_filters_preserve_value_semantics_and_python_edges() {
    let probe = concat!(
        "{% macro check(v) %}",
        "{{ v is string }}|{{ v is safe }}|{{ v | length }}|",
        "{{ 'T' if v else 'F' }}|{{ v | tojson }}|{{ '[' ~ v ~ ']' }}",
        "{% endmacro %}",
        "{{ check(messages[0].content | trim) }}\n",
        "{{ check(messages[0].content | trim('xy')) }}\n",
        "{{ check(messages[0].content | trim('abcdefghijklmnopqrst')) }}\n",
        "{{ check(messages[0].content | trim('')) }}\n",
        "{{ check(messages[0].content | replace('missing', 'Z')) }}\n",
        "{{ check(messages[0].content | replace('a', 'a')) }}\n",
        "{{ check(messages[0].content | replace('a', 'Z', 0)) }}\n",
        "{{ check(messages[0].content | replace('a', 'Z', -1)) }}\n",
        "{{ check(messages[0].content | replace('a', 'Z', 1)) }}\n",
        "{{ check(messages[0].content | replace('', '-')) }}\n",
        "{{ check(messages[0].content | replace('', '-', 2)) }}\n",
        "{{ check(messages[0].content | upper) }}\n",
        "{{ check(messages[0].content | lower) }}\n",
        "{{ check(messages[0].items | join(',')) }}\n",
        "{{ check(messages[0].attrs | join(':', attribute='0.k')) }}\n",
        "{% autoescape true %}{{ (messages[0].html | safe) | trim }}|",
        "{{ (messages[0].html | safe) | upper }}|",
        "{{ (messages[0].html | safe) | lower }}|",
        "{{ (messages[0].html | safe) | replace('z', 'y') }}|",
        "{{ [messages[0].html | safe] | join(',') }}{% endautoescape %}",
    );

    let cases: &[(JsonValue, &str)] = &[
        (
            serde_json::json!({
                "role": "user", "content": "HELLO_123", "items": ["only"],
                "attrs": [[{"k": "solo"}]], "html": "<b>"
            }),
            concat!(
                "True|False|9|T|\"HELLO_123\"|[HELLO_123]\n",
                "True|False|9|T|\"HELLO_123\"|[HELLO_123]\n",
                "True|False|9|T|\"HELLO_123\"|[HELLO_123]\n",
                "True|False|9|T|\"HELLO_123\"|[HELLO_123]\n",
                "True|False|9|T|\"HELLO_123\"|[HELLO_123]\n",
                "True|False|9|T|\"HELLO_123\"|[HELLO_123]\n",
                "True|False|9|T|\"HELLO_123\"|[HELLO_123]\n",
                "True|False|9|T|\"HELLO_123\"|[HELLO_123]\n",
                "True|False|9|T|\"HELLO_123\"|[HELLO_123]\n",
                "True|False|19|T|\"-H-E-L-L-O-_-1-2-3-\"|[-H-E-L-L-O-_-1-2-3-]\n",
                "True|False|11|T|\"-H-ELLO_123\"|[-H-ELLO_123]\n",
                "True|False|9|T|\"HELLO_123\"|[HELLO_123]\n",
                "True|False|9|T|\"hello_123\"|[hello_123]\n",
                "True|False|4|T|\"only\"|[only]\n",
                "True|False|4|T|\"solo\"|[solo]\n",
                "&lt;b&gt;|&lt;B&gt;|&lt;b&gt;|&lt;b&gt;|&lt;b&gt;",
            ),
        ),
        (
            serde_json::json!({
                "role": "user", "content": "already_lower_123", "items": [],
                "attrs": [], "html": "<B>"
            }),
            concat!(
                "True|False|17|T|\"already_lower_123\"|[already_lower_123]\n",
                "True|False|17|T|\"already_lower_123\"|[already_lower_123]\n",
                "True|False|11|T|\"y_lower_123\"|[y_lower_123]\n",
                "True|False|17|T|\"already_lower_123\"|[already_lower_123]\n",
                "True|False|17|T|\"already_lower_123\"|[already_lower_123]\n",
                "True|False|17|T|\"already_lower_123\"|[already_lower_123]\n",
                "True|False|17|T|\"already_lower_123\"|[already_lower_123]\n",
                "True|False|17|T|\"ZlreZdy_lower_123\"|[ZlreZdy_lower_123]\n",
                "True|False|17|T|\"Zlready_lower_123\"|[Zlready_lower_123]\n",
                "True|False|35|T|\"-a-l-r-e-a-d-y-_-l-o-w-e-r-_-1-2-3-\"|[-a-l-r-e-a-d-y-_-l-o-w-e-r-_-1-2-3-]\n",
                "True|False|19|T|\"-a-lready_lower_123\"|[-a-lready_lower_123]\n",
                "True|False|17|T|\"ALREADY_LOWER_123\"|[ALREADY_LOWER_123]\n",
                "True|False|17|T|\"already_lower_123\"|[already_lower_123]\n",
                "True|False|0|F|\"\"|[]\n",
                "True|False|0|F|\"\"|[]\n",
                "&lt;B&gt;|&lt;B&gt;|&lt;b&gt;|&lt;B&gt;|&lt;B&gt;",
            ),
        ),
        (
            serde_json::json!({
                "role": "user", "content": "  xabacay  ", "items": [1, true, {"a": 2}],
                "attrs": [[{"k": "p"}], [{"k": 7}]], "html": "<a>"
            }),
            concat!(
                "True|False|7|T|\"xabacay\"|[xabacay]\n",
                "True|False|11|T|\"  xabacay  \"|[  xabacay  ]\n",
                "True|False|11|T|\"  xabacay  \"|[  xabacay  ]\n",
                "True|False|11|T|\"  xabacay  \"|[  xabacay  ]\n",
                "True|False|11|T|\"  xabacay  \"|[  xabacay  ]\n",
                "True|False|11|T|\"  xabacay  \"|[  xabacay  ]\n",
                "True|False|11|T|\"  xabacay  \"|[  xabacay  ]\n",
                "True|False|11|T|\"  xZbZcZy  \"|[  xZbZcZy  ]\n",
                "True|False|11|T|\"  xZbacay  \"|[  xZbacay  ]\n",
                "True|False|23|T|\"- - -x-a-b-a-c-a-y- - -\"|[- - -x-a-b-a-c-a-y- - -]\n",
                "True|False|13|T|\"- - xabacay  \"|[- - xabacay  ]\n",
                "True|False|11|T|\"  XABACAY  \"|[  XABACAY  ]\n",
                "True|False|11|T|\"  xabacay  \"|[  xabacay  ]\n",
                "True|False|15|T|\"1,True,{'a': 2}\"|[1,True,{'a': 2}]\n",
                "True|False|3|T|\"p:7\"|[p:7]\n",
                "&lt;a&gt;|&lt;A&gt;|&lt;a&gt;|&lt;a&gt;|&lt;a&gt;",
            ),
        ),
        (
            serde_json::json!({
                "role": "user", "content": "straße İSTANBUL ΟΣ", "items": [42],
                "attrs": [[{"k": "x"}]], "html": "<i>"
            }),
            concat!(
                "True|False|18|T|\"straße İSTANBUL ΟΣ\"|[straße İSTANBUL ΟΣ]\n",
                "True|False|18|T|\"straße İSTANBUL ΟΣ\"|[straße İSTANBUL ΟΣ]\n",
                "True|False|14|T|\"ße İSTANBUL ΟΣ\"|[ße İSTANBUL ΟΣ]\n",
                "True|False|18|T|\"straße İSTANBUL ΟΣ\"|[straße İSTANBUL ΟΣ]\n",
                "True|False|18|T|\"straße İSTANBUL ΟΣ\"|[straße İSTANBUL ΟΣ]\n",
                "True|False|18|T|\"straße İSTANBUL ΟΣ\"|[straße İSTANBUL ΟΣ]\n",
                "True|False|18|T|\"straße İSTANBUL ΟΣ\"|[straße İSTANBUL ΟΣ]\n",
                "True|False|18|T|\"strZße İSTANBUL ΟΣ\"|[strZße İSTANBUL ΟΣ]\n",
                "True|False|18|T|\"strZße İSTANBUL ΟΣ\"|[strZße İSTANBUL ΟΣ]\n",
                "True|False|37|T|\"-s-t-r-a-ß-e- -İ-S-T-A-N-B-U-L- -Ο-Σ-\"|[-s-t-r-a-ß-e- -İ-S-T-A-N-B-U-L- -Ο-Σ-]\n",
                "True|False|20|T|\"-s-traße İSTANBUL ΟΣ\"|[-s-traße İSTANBUL ΟΣ]\n",
                "True|False|19|T|\"STRASSE İSTANBUL ΟΣ\"|[STRASSE İSTANBUL ΟΣ]\n",
                "True|False|19|T|\"straße i\u{307}stanbul ος\"|[straße i\u{307}stanbul ος]\n",
                "True|False|2|T|\"42\"|[42]\n",
                "True|False|1|T|\"x\"|[x]\n",
                "&lt;i&gt;|&lt;I&gt;|&lt;i&gt;|&lt;i&gt;|&lt;i&gt;",
            ),
        ),
        (
            serde_json::json!({
                "role": "user", "content": [1, "a"], "items": ["x", "y"],
                "attrs": [[{"k": "m"}], [{"k": "n"}]], "html": "<p>"
            }),
            concat!(
                "True|False|8|T|\"[1, 'a']\"|[[1, 'a']]\n",
                "True|False|8|T|\"[1, 'a']\"|[[1, 'a']]\n",
                "True|False|8|T|\"[1, 'a']\"|[[1, 'a']]\n",
                "True|False|8|T|\"[1, 'a']\"|[[1, 'a']]\n",
                "True|False|8|T|\"[1, 'a']\"|[[1, 'a']]\n",
                "True|False|8|T|\"[1, 'a']\"|[[1, 'a']]\n",
                "True|False|8|T|\"[1, 'a']\"|[[1, 'a']]\n",
                "True|False|8|T|\"[1, 'Z']\"|[[1, 'Z']]\n",
                "True|False|8|T|\"[1, 'Z']\"|[[1, 'Z']]\n",
                "True|False|17|T|\"-[-1-,- -'-a-'-]-\"|[-[-1-,- -'-a-'-]-]\n",
                "True|False|10|T|\"-[-1, 'a']\"|[-[-1, 'a']]\n",
                "True|False|8|T|\"[1, 'A']\"|[[1, 'A']]\n",
                "True|False|8|T|\"[1, 'a']\"|[[1, 'a']]\n",
                "True|False|3|T|\"x,y\"|[x,y]\n",
                "True|False|3|T|\"m:n\"|[m:n]\n",
                "&lt;p&gt;|&lt;P&gt;|&lt;p&gt;|&lt;p&gt;|&lt;p&gt;",
            ),
        ),
    ];

    for (idx, (msg, expected)) in cases.iter().enumerate() {
        let borrowed = render_with_mode(
            probe,
            std::slice::from_ref(msg),
            ChatTemplateParams::default(),
            false,
        )
        .unwrap();
        let owned = render_with_mode(
            probe,
            std::slice::from_ref(msg),
            ChatTemplateParams::default(),
            true,
        )
        .unwrap();
        assert_eq!(borrowed, *expected, "borrowed case {idx}");
        assert_eq!(owned, *expected, "owned case {idx}");
    }

    let edge_msg = [serde_json::json!({
        "role": "user",
        "content": "straße İSTANBUL ΟΣ",
        "items": ["solo"],
        "attrs": [[{"k": "a"}], [{"k": "b"}]],
        "html": "<b>"
    })];
    let rendered = render_with_mode(probe, &edge_msg, ChatTemplateParams::default(), true).unwrap();
    let lines: Vec<&str> = rendered.lines().collect();
    assert!(lines[11].contains("STRASSE"), "{}", lines[11]);
    assert!(lines[12].contains("i\u{307}stanbul"), "{}", lines[12]);
    assert!(lines[12].contains("ος"), "{}", lines[12]);
    assert_eq!(
        lines[15],
        "&lt;b&gt;|&lt;B&gt;|&lt;b&gt;|&lt;b&gt;|&lt;b&gt;"
    );

    let rep_tmpl = "{{ 'ab' | replace('', '-') }}|{{ 'ab' | replace('', '-', 2) }}|\
                    {{ 'aaa' | replace('a', 'b', -1) }}|{{ 'aaa' | replace('a', 'b', 0) }}";
    assert_eq!(
        render_with_mode(rep_tmpl, &edge_msg, ChatTemplateParams::default(), true).unwrap(),
        "-a-b-|-a-b|bbb|aaa"
    );

    let plain = Value::from("HELLO");
    assert!(!python_trim_filter(plain.clone(), None).unwrap().is_safe());
    assert_eq!(python_trim_filter(plain.clone(), None).unwrap(), plain);
    assert_eq!(python_upper_filter(plain.clone()).unwrap(), plain);
    assert_eq!(
        python_lower_filter(Value::from("hello")).unwrap(),
        Value::from("hello")
    );
    assert_eq!(
        python_upper_filter(Value::from("ß")).unwrap(),
        Value::from("SS")
    );
    assert_eq!(
        python_lower_filter(Value::from("İ")).unwrap(),
        Value::from("i\u{307}")
    );
    assert_eq!(
        python_lower_filter(Value::from("ΟΣ")).unwrap(),
        Value::from("ος")
    );
    assert!(
        !python_trim_filter(Value::from_safe_string("HELLO".to_owned()), None)
            .unwrap()
            .is_safe()
    );
}

/// Each filter's fast path hands back the input's own buffer rather than allocating a copy.
#[test]
fn zero_copy_filters_return_the_input_buffer() {
    // Longer than MiniJinja's 22-byte inline strings, so each sits in a shared `Arc<str>`.
    let upper = Value::from("ALREADY_UPPER_CASE_TEXT_123");
    let lower = Value::from("already_lower_case_text_123");
    let same = |name: &str, input: &Value, out: Value| {
        assert_eq!(
            out.as_str().unwrap().as_ptr(),
            input.as_str().unwrap().as_ptr(),
            "{name} allocated a copy instead of returning the input buffer"
        );
    };
    same("upper", &upper, python_upper_filter(upper.clone()).unwrap());
    same("lower", &lower, python_lower_filter(lower.clone()).unwrap());
    same(
        "trim",
        &lower,
        python_trim_filter(lower.clone(), None).unwrap(),
    );
    same(
        "replace",
        &lower,
        python_replace_filter(lower.clone(), "missing".into(), "x".into(), None).unwrap(),
    );
    let no_kwargs = Kwargs::from_iter(iter::empty::<(&str, Value)>());
    let joined = python_join_filter(
        Value::from(vec![lower.clone()]),
        Some(",".into()),
        no_kwargs,
    );
    same("join", &lower, joined.unwrap());
}

/// `strftime_now` reads the clock per render and preserves injected clocks and format errors.
#[test]
fn strftime_now_reads_clock_on_call_and_preserves_errors() {
    let state =
        ChatTemplateState::new(Some("{{ strftime_now('%Y-%m-%d %H:%M:%S') }}".to_owned())).unwrap();
    let msg = [serde_json::json!({"role": "user", "content": "hi"})];

    let t1 = DateTime::parse_from_rfc3339("2026-01-02T03:04:05+00:00").unwrap();
    let t2 = DateTime::parse_from_rfc3339("2026-06-07T08:09:10+00:00").unwrap();
    let p1 = ChatTemplateParams {
        now: Some(t1),
        ..Default::default()
    };
    let p2 = ChatTemplateParams {
        now: Some(t2),
        ..Default::default()
    };
    assert_eq!(state.apply(&msg, p1).unwrap(), "2026-01-02 03:04:05");
    assert_eq!(
        apply_owned(&state, &msg, p2).unwrap(),
        "2026-06-07 08:09:10"
    );

    let default_ts = state.apply(&msg, ChatTemplateParams::default()).unwrap();
    assert_eq!(default_ts.len(), "2026-01-02 03:04:05".len());

    let bad = ChatTemplateState::new(Some("{{ strftime_now('%Q') }}".to_owned())).unwrap();
    let err_b = bad.apply(&msg, ChatTemplateParams::default()).unwrap_err();
    let err_o = apply_owned(&bad, &msg, ChatTemplateParams::default()).unwrap_err();
    assert_eq!(err_b.to_string(), err_o.to_string());
    assert!(err_o
        .to_string()
        .contains("strftime_now: \"%Q\" is not a valid strftime format"));
}

/// Output buffer hint bounds tiny, large, and overflow inputs while keeping `RenderedLength`.
#[test]
fn rendered_buffer_hint_bounds_tiny_large_and_overflow_inputs() {
    assert_eq!(rendered_buffer_hint(150, 20), 150);
    assert_eq!(rendered_buffer_hint(0, 128), 128);
    assert_eq!(
        rendered_buffer_hint(RENDERED_LENGTH_CAP, 102_400),
        102_400 + LARGE_INPUT_SLACK
    );
    assert_eq!(
        rendered_buffer_hint(0, 100 * 1024 * 1024),
        RENDERED_INPUT_CAP
    );
    assert_eq!(rendered_buffer_hint(0, usize::MAX), RENDERED_INPUT_CAP);

    let state = ChatTemplateState::new(Some("{{ messages[0].content }}".to_owned())).unwrap();
    let big = [serde_json::json!({"role": "user", "content": "x".repeat(100_000)})];
    let out = apply_owned(&state, &big, ChatTemplateParams::default()).unwrap();
    assert_eq!(out.len(), 100_000);
    assert_eq!(state.output_len.hint(), RENDERED_LENGTH_CAP);
}

/// Input byte estimation caps at `RENDERED_INPUT_CAP` and stops nested and outer walks.
#[test]
fn estimate_messages_bytes_stops_walking_past_input_cap() {
    let filler = "x".repeat(RENDERED_INPUT_CAP);
    let mut tail_parts: Vec<JsonValue> = (0..128)
        .map(|i| serde_json::json!({"type": "text", "text": format!("part-{i}")}))
        .collect();
    let mut parts = Vec::with_capacity(129);
    parts.push(serde_json::json!({"type": "text", "text": filler}));
    parts.append(&mut tail_parts);

    // 1. Nested array/object walk stops as soon as the first part spends the budget.
    ESTIMATED_NODES.with(|n| n.set(0));
    let nested_msgs = [serde_json::json!({"role": "user", "content": parts})];
    assert_eq!(estimate_messages_bytes(&nested_msgs), RENDERED_INPUT_CAP);
    let nested_nodes = ESTIMATED_NODES.with(std::cell::Cell::get);
    assert!(
        nested_nodes <= 16,
        "nested walk should stop at cap, visited {nested_nodes} nodes"
    );

    // 2. Outer message walk stops without visiting trailing messages.
    let mut outer_msgs = Vec::with_capacity(101);
    outer_msgs.push(serde_json::json!({"role": "user", "content": "y".repeat(RENDERED_INPUT_CAP)}));
    for i in 0..100 {
        outer_msgs.push(serde_json::json!({"role": "user", "content": format!("msg-{i}")}));
    }
    ESTIMATED_NODES.with(|n| n.set(0));
    assert_eq!(estimate_messages_bytes(&outer_msgs), RENDERED_INPUT_CAP);
    let outer_nodes = ESTIMATED_NODES.with(std::cell::Cell::get);
    assert!(
        outer_nodes <= 8,
        "outer walk should stop at cap, visited {outer_nodes} nodes"
    );
}

/// Nested content parts, tool calls, numbers, nulls, and >16-key maps match `from_serialize`.
#[test]
fn nested_owned_and_borrowed_values_match_from_serialize() {
    let mut big_args = serde_json::Map::new();
    for i in 0..20 {
        big_args.insert(format!("k{i:02}"), JsonValue::from(i as i64));
    }
    let msg = serde_json::json!({
        "role": "assistant",
        "content": [
            {"type": "text", "text": "hello \"world\"\nline2"},
            {"type": "meta", "n_u64": u64::MAX, "n_i64": -9_007_199_254_740_993i64,
             "n_f": 1e-5, "n_zero": 0.0, "flag": true, "empty": null}
        ],
        "tool_calls": [{
            "id": "call_1",
            "type": "function",
            "function": {
                "name": "lookup",
                "arguments": {"b": 2, "a": [1, null, false], "big": JsonValue::Object(big_args)}
            }
        }]
    });

    let tmpl = concat!(
        "{% set m = messages[0] %}",
        "keys={{ m.content[1] | list | tojson }}\n",
        "rev={{ m.content[1] | list | reverse | list | tojson }}\n",
        "def={{ m.content[1].missing is defined }}|{{ m.content[1].empty is none }}\n",
        "nums={{ m.content[1].n_u64 }}|{{ m.content[1].n_i64 }}|{{ m.content[1].n_f }}|{{ m.content[1].n_zero }}\n",
        "json={{ m.tool_calls | tojson }}\n",
        "sorted={{ m.tool_calls | tojson(sort_keys=true, ensure_ascii=true) }}\n",
        "big={{ m.tool_calls[0].function.arguments.big.k19 }}|{{ m.tool_calls[0].function.arguments.big | length }}",
    );
    let state = ChatTemplateState::new(Some(tmpl.to_owned())).unwrap();
    let env = state.env.as_ref().unwrap();
    let via_serialize = render_values(
        env,
        vec![Value::from_serialize(&msg)],
        ChatTemplateParams::default(),
        &state.output_len,
    )
    .unwrap()
    .0;
    let via_borrowed = state
        .apply(std::slice::from_ref(&msg), ChatTemplateParams::default())
        .unwrap();
    let via_owned = apply_owned(
        &state,
        std::slice::from_ref(&msg),
        ChatTemplateParams::default(),
    )
    .unwrap();
    assert_eq!(via_borrowed, via_serialize);
    assert_eq!(via_owned, via_serialize);
}

/// Template refusals, undefined failures, and wrong-type filter errors match across entries.
#[test]
fn errors_keep_exact_variant_and_message_across_entries() {
    let msg = [serde_json::json!({"role": "user", "content": "hi"})];

    let ref_state =
        ChatTemplateState::new(Some("{{ raise_exception('bad role') }}".to_owned())).unwrap();
    for owned in [false, true] {
        let err = if owned {
            apply_owned(&ref_state, &msg, ChatTemplateParams::default())
        } else {
            ref_state.apply(&msg, ChatTemplateParams::default())
        }
        .unwrap_err();
        assert!(
            err.is::<TemplateRefusal>(),
            "expected TemplateRefusal: {err:?}"
        );
        assert!(err.to_string().contains("bad role"));
    }

    let type_state = ChatTemplateState::new(Some("{{ 123 | join(',') }}".to_owned())).unwrap();
    let eb = type_state
        .apply(&msg, ChatTemplateParams::default())
        .unwrap_err();
    let eo = apply_owned(&type_state, &msg, ChatTemplateParams::default()).unwrap_err();
    assert_eq!(eb.to_string(), eo.to_string());
    assert_eq!(eb.is::<TemplateFailure>(), eo.is::<TemplateFailure>());

    let kw_state =
        ChatTemplateState::new(Some("{{ ['a'] | join(',', bogus=1) }}".to_owned())).unwrap();
    let kb = kw_state
        .apply(&msg, ChatTemplateParams::default())
        .unwrap_err();
    let ko = apply_owned(&kw_state, &msg, ChatTemplateParams::default()).unwrap_err();
    assert_eq!(kb.to_string(), ko.to_string());
    assert!(!kb.is::<TemplateRefusal>() && !ko.is::<TemplateRefusal>());
    assert_eq!(kb.is::<TemplateFailure>(), ko.is::<TemplateFailure>());

    let fn_state = ChatTemplateState::new(Some("{{ no_such_fn() }}".to_owned())).unwrap();
    let fn_b = fn_state
        .apply(&msg, ChatTemplateParams::default())
        .unwrap_err();
    let fn_o = apply_owned(&fn_state, &msg, ChatTemplateParams::default()).unwrap_err();
    assert_eq!(fn_b.to_string(), fn_o.to_string());
    assert!(fn_b.is::<TemplateFailure>() && fn_o.is::<TemplateFailure>());

    let undef_state = ChatTemplateState::new(Some("{{ missing_var['x'] }}".to_owned())).unwrap();
    let ub = undef_state
        .apply(&msg, ChatTemplateParams::default())
        .unwrap_err();
    let uo = apply_owned(&undef_state, &msg, ChatTemplateParams::default()).unwrap_err();
    assert_eq!(ub.to_string(), uo.to_string());
    assert_eq!(ub.is::<TemplateFailure>(), uo.is::<TemplateFailure>());
}

#[test]
fn owned_message_inline_preserves_order_and_parity() {
    use serde_json::json;

    let tpl = "{% for m in messages %}\
               R={{ m.get('role', '-') }}|M={{ m.get('missing', 'none') }}|\
               K={% for k, v in m|items %}{{ k }}={{ v }},{% endfor %}|\
               REV={{ m|reverse|list }}|D={{ m }}\n\
               {% endfor %}";
    let state = ChatTemplateState::new(Some(tpl.to_owned())).unwrap();
    let messages = vec![
        json!({}),
        json!({ "role": "system" }),
        json!({ "role": "user", "content": "hi" }),
        json!({ "role": "user", "unused": [1, 2, 3] }),
        json!({ "role": "assistant", "content": "ok", "extra": { "a": 1 } }),
    ];
    let borrowed = state
        .apply(&messages, ChatTemplateParams::default())
        .unwrap();
    let owned = apply_owned(&state, &messages, ChatTemplateParams::default()).unwrap();
    assert_eq!(owned, borrowed);
}

#[test]
fn owned_message_inline_converts_fields_lazily() {
    use serde_json::json;

    let count_converted_inline = |tpl: &str, expected_out: &str| -> usize {
        let state = ChatTemplateState::new(Some(tpl.to_owned())).unwrap();
        let env = state.env.as_ref().unwrap();
        let msg = OwnedMessage::value(
            json!({
                "role": "user",
                "unused": { "a": [1, 2, 3] },
            }),
            WideOwnedMessage::Lazy,
        );
        let inline = msg
            .downcast_object_ref::<OwnedMessage<[OnceLock<Value>; OWNED_MESSAGE_INLINE_MAX]>>()
            .expect("two-field message uses inline OwnedMessage");
        let (out, _) = render_values(
            env,
            vec![msg.clone()],
            ChatTemplateParams::default(),
            &state.output_len,
        )
        .unwrap();
        assert_eq!(out, expected_out);
        inline
            .values
            .iter()
            .filter(|cell| cell.get().is_some())
            .count()
    };

    assert_eq!(
        count_converted_inline("{% for m in messages %}x{% endfor %}", "x"),
        0
    );
    assert_eq!(
        count_converted_inline("{% for m in messages %}{{ m.role }}{% endfor %}", "user"),
        1
    );

    let role_only = ChatTemplateState::new(Some(
        "{% for m in messages %}{{ m.role }}:{% endfor %}".to_owned(),
    ))
    .unwrap();
    let boxed_msg = OwnedMessage::value(
        json!({ "role": "assistant", "content": "x", "never_read": { "nested": [1, 2, 3] } }),
        WideOwnedMessage::Lazy,
    );
    let boxed = boxed_msg
        .downcast_object_ref::<OwnedMessage>()
        .expect("three-field message uses boxed OwnedMessage");
    let (out, _) = render_values(
        role_only.env.as_ref().unwrap(),
        vec![boxed_msg.clone()],
        ChatTemplateParams::default(),
        &role_only.output_len,
    )
    .unwrap();
    assert_eq!(out, "assistant:");
    assert_eq!(
        boxed
            .values
            .iter()
            .filter(|cell| cell.get().is_some())
            .count(),
        1,
        "only the read role field of a 3-field OwnedMessage converts"
    );
    assert!(
        boxed.values[2].get().is_none(),
        "unread third field must remain unconverted"
    );
    let too_many: serde_json::Map<String, serde_json::Value> = (0..3)
        .map(|i| (format!("k{i}"), serde_json::json!(i)))
        .collect();
    assert!(
        std::panic::catch_unwind(|| {
            OwnedMessage::new(
                too_many,
                [const { OnceLock::new() }; OWNED_MESSAGE_INLINE_MAX],
            )
        })
        .is_err(),
        "OwnedMessage::new must reject slot storage shorter than fields"
    );
}

#[test]
fn owned_message_wide_fields_fall_back_to_hashed_map() {
    let make_wide = |n: usize| -> serde_json::Value {
        let map: serde_json::Map<String, serde_json::Value> = (0..n)
            .map(|i| (format!("f{i}"), serde_json::Value::from(i)))
            .collect();
        serde_json::Value::Object(map)
    };

    let at_cap = OwnedMessage::value(make_wide(OWNED_MAP_LINEAR_MAX), WideOwnedMessage::Hashed);
    assert!(
        at_cap.downcast_object_ref::<OwnedMessage>().is_some(),
        "messages at OWNED_MAP_LINEAR_MAX keep boxed OwnedMessage"
    );
    let above_cap_hashed = OwnedMessage::value(
        make_wide(OWNED_MAP_LINEAR_MAX + 1),
        WideOwnedMessage::Hashed,
    );
    assert!(
        above_cap_hashed
            .downcast_object_ref::<OwnedMessage>()
            .is_none()
            && above_cap_hashed
                .downcast_object_ref::<OwnedMessage<[OnceLock<Value>; OWNED_MESSAGE_INLINE_MAX]>>()
                .is_none(),
        "Hashed mode falls back to a hashed map above OWNED_MAP_LINEAR_MAX"
    );
    let above_cap_lazy =
        OwnedMessage::value(make_wide(OWNED_MAP_LINEAR_MAX + 1), WideOwnedMessage::Lazy);
    assert!(
        above_cap_lazy
            .downcast_object_ref::<OwnedMessage>()
            .is_some(),
        "Lazy mode keeps boxed OwnedMessage above OWNED_MAP_LINEAR_MAX"
    );

    let tpl = "{% for m in messages %}{% for k in m %}{{ k }}={{ m[k] }};{% endfor %}{% endfor %}";
    let state = ChatTemplateState::new(Some(tpl.to_owned())).unwrap();
    let messages = vec![make_wide(64)];
    let borrowed = state
        .apply(&messages, ChatTemplateParams::default())
        .unwrap();
    let owned_lazy = apply_owned(&state, &messages, ChatTemplateParams::default()).unwrap();
    let owned_hashed = state
        .apply_messages(
            Cow::Owned(messages),
            ChatTemplateParams::default(),
            WideOwnedMessage::Hashed,
        )
        .unwrap()
        .0;
    assert_eq!(owned_lazy, borrowed);
    assert_eq!(owned_hashed, borrowed);
    assert!(owned_hashed.starts_with("f0=0;f1=1;") && owned_hashed.ends_with("f63=63;"));
}

#[test]
fn prepared_tools_and_wide_owned_messages_match_across_thresholds() {
    let make_msg = |n_fields: usize| -> serde_json::Value {
        let mut map = serde_json::Map::with_capacity(n_fields);
        map.insert("role".to_string(), serde_json::json!("user"));
        map.insert(
            "content".to_string(),
            serde_json::json!(format!("w{n_fields}")),
        );
        for i in 2..n_fields {
            map.insert(
                format!("f{i:02}"),
                serde_json::json!(format!("v{n_fields}_{i}")),
            );
        }
        serde_json::Value::Object(map)
    };
    let make_tools = |over_cap: bool| -> Vec<serde_json::Value> {
        let n_props = if over_cap { LINEAR_MAP_MAX + 1 } else { 4 };
        let desc = if over_cap {
            "x".repeat(400)
        } else {
            "ok".to_string()
        };
        let mut props = serde_json::Map::with_capacity(n_props);
        for i in 0..n_props {
            props.insert(
                format!("p{i:02}"),
                serde_json::json!({ "type": "string", "description": format!("{desc}_{i}") }),
            );
        }
        vec![serde_json::json!({
            "type": "function",
            "function": {
                "name": if over_cap { "wide_fn" } else { "small_fn" },
                "parameters": { "type": "object", "properties": serde_json::Value::Object(props) }
            }
        })]
    };

    let tpl_under = concat!(
        "{{ tools | tojson }}|{{ tools[0] | tojson }}|",
        "{{ tools[0].function.parameters.properties.keys() | list | join(',') }}|",
        "{{ tools[0].function.parameters.properties.get('p00').type }}|",
        "{% for m in messages %}",
        "LAST={{ m[last_key] }}|",
        "{% for k in m %}{{ k }}={{ m[k] }};{% endfor %}",
        "{% endfor %}"
    );
    let tpl_over = concat!(
        "{{ tools | tojson }}|{{ tools | tojson(indent=1) }}|",
        "{{ tools | tojson(indent=2) }}|{{ tools | tojson(indent=3) }}|",
        "{{ tools | tojson(indent=4) }}|",
        "{{ tools[0] | tojson }}|{{ tools[0] | tojson(indent=1) }}|",
        "{{ tools[0] | tojson(indent=2) }}|{{ tools[0] | tojson(indent=3) }}|",
        "{{ tools[0] | tojson(indent=4) }}|",
        "{{ tools[0].function.parameters.properties.keys() | list | join(',') }}|",
        "{{ tools[0].function.parameters.properties.get('p24').type }}|",
        "{% for m in messages %}",
        "LAST={{ m[last_key] }}|",
        "{% for k in m %}{{ k }}={{ m[k] }};{% endfor %}",
        "{% endfor %}"
    );

    let widths = [
        OWNED_MESSAGE_INLINE_MAX,
        OWNED_MESSAGE_INLINE_MAX + 1,
        OWNED_MAP_LINEAR_MAX,
        OWNED_MAP_LINEAR_MAX + 1,
        40,
    ];
    let py_json = |v: &serde_json::Value, indent: Option<&[u8]>| -> String {
        serialize_with_python_json(
            v,
            indent,
            JsonSeparators {
                item: Cow::Borrowed(if indent.is_some() {
                    b",".as_slice()
                } else {
                    b", ".as_slice()
                }),
                key: Cow::Borrowed(b": ".as_slice()),
            },
            true,
        )
        .unwrap()
    };

    for (over_cap, tpl) in [(false, tpl_under), (true, tpl_over)] {
        let state = ChatTemplateState::new(Some(tpl.to_owned())).unwrap();
        let raw_tools = make_tools(over_cap);
        let reused = PreparedTools::new(raw_tools.clone());
        assert_eq!(reused.kept_tojson_texts(), vec![0]);

        let tools_val = serde_json::Value::Array(raw_tools.clone());
        let props_keys = raw_tools[0]["function"]["parameters"]["properties"]
            .as_object()
            .unwrap()
            .keys()
            .cloned()
            .collect::<Vec<_>>()
            .join(",");
        let tools_prefix = if over_cap {
            format!(
                "{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|string|",
                py_json(&tools_val, None),
                py_json(&tools_val, Some(b" ")),
                py_json(&tools_val, Some(b"  ")),
                py_json(&tools_val, Some(b"   ")),
                py_json(&tools_val, Some(b"    ")),
                py_json(&raw_tools[0], None),
                py_json(&raw_tools[0], Some(b" ")),
                py_json(&raw_tools[0], Some(b"  ")),
                py_json(&raw_tools[0], Some(b"   ")),
                py_json(&raw_tools[0], Some(b"    ")),
                props_keys,
            )
        } else {
            format!(
                "{}|{}|{}|string|",
                py_json(&tools_val, None),
                py_json(&raw_tools[0], None),
                props_keys,
            )
        };

        for width in widths {
            let msg = make_msg(width);
            let obj = msg.as_object().unwrap();
            let last_key = obj.keys().next_back().unwrap().clone();
            let last_val = obj[&last_key].as_str().unwrap();
            let mut plain = format!("{tools_prefix}LAST={last_val}|");
            for (k, v) in obj {
                plain.push_str(&format!("{k}={};", v.as_str().unwrap()));
            }
            let messages = vec![msg];
            let mut kw = HashMap::new();
            kw.insert("last_key".to_string(), serde_json::json!(last_key));

            let expected_kept = vec![if over_cap {
                KEPT_TOJSON_TEXTS_PER_TOOL
            } else {
                1
            }];
            let raw_params = || ChatTemplateParams {
                tools: Some(&raw_tools),
                template_kwargs: Some(&kw),
                ..Default::default()
            };
            fn prep_params<'a>(
                p: &'a PreparedTools,
                kw: &'a HashMap<String, serde_json::Value>,
            ) -> ChatTemplateParams<'a> {
                ChatTemplateParams {
                    tools: Some(p.tools()),
                    prepared_tools: Some(p),
                    template_kwargs: Some(kw),
                    ..Default::default()
                }
            }

            let bor_raw = state
                .apply_messages(
                    Cow::Borrowed(&messages),
                    raw_params(),
                    WideOwnedMessage::Lazy,
                )
                .unwrap()
                .0;
            let bor_hits_before = TOJSON_HIT_CALLS.with(std::cell::Cell::get);
            let bor_reused = state
                .apply_messages(
                    Cow::Borrowed(&messages),
                    prep_params(&reused, &kw),
                    WideOwnedMessage::Lazy,
                )
                .unwrap()
                .0;
            if !over_cap && width > 2 {
                assert_eq!(
                    TOJSON_HIT_CALLS.with(std::cell::Cell::get) - bor_hits_before,
                    2,
                    "over={over_cap} width={width} bor_reused must hit list and tool caches"
                );
            }
            assert_eq!(
                reused.kept_tojson_texts(),
                expected_kept,
                "over={over_cap} width={width} bor_reused"
            );
            let fresh_bor = PreparedTools::new(raw_tools.clone());
            assert_eq!(fresh_bor.kept_tojson_texts(), vec![0]);
            let bor_fresh = state
                .apply_messages(
                    Cow::Borrowed(&messages),
                    prep_params(&fresh_bor, &kw),
                    WideOwnedMessage::Lazy,
                )
                .unwrap()
                .0;
            assert_eq!(
                fresh_bor.kept_tojson_texts(),
                expected_kept,
                "over={over_cap} width={width} bor_fresh"
            );
            assert_eq!(bor_raw, plain, "over={over_cap} width={width} bor_raw");
            assert_eq!(
                bor_reused, plain,
                "over={over_cap} width={width} bor_reused"
            );
            assert_eq!(bor_fresh, plain, "over={over_cap} width={width} bor_fresh");

            for wide in [WideOwnedMessage::Lazy, WideOwnedMessage::Hashed] {
                let own_raw = state
                    .apply_messages(Cow::Owned(messages.clone()), raw_params(), wide)
                    .unwrap()
                    .0;
                let stores_before = TOJSON_STORE_CALLS.with(std::cell::Cell::get);
                let hits_before = TOJSON_HIT_CALLS.with(std::cell::Cell::get);
                let own_reused = state
                    .apply_messages(
                        Cow::Owned(messages.clone()),
                        prep_params(&reused, &kw),
                        wide,
                    )
                    .unwrap()
                    .0;
                if !over_cap {
                    assert_eq!(
                        TOJSON_STORE_CALLS.with(std::cell::Cell::get),
                        stores_before,
                        "over={over_cap} width={width} wide={wide:?} own_reused must not store"
                    );
                    assert_eq!(
                        TOJSON_HIT_CALLS.with(std::cell::Cell::get) - hits_before,
                        2,
                        "over={over_cap} width={width} wide={wide:?} own_reused must hit list and tool caches"
                    );
                }
                let fresh_own = PreparedTools::new(raw_tools.clone());
                assert_eq!(fresh_own.kept_tojson_texts(), vec![0]);
                let own_fresh = state
                    .apply_messages(
                        Cow::Owned(messages.clone()),
                        prep_params(&fresh_own, &kw),
                        wide,
                    )
                    .unwrap()
                    .0;
                assert_eq!(
                    fresh_own.kept_tojson_texts(),
                    expected_kept,
                    "over={over_cap} width={width} wide={wide:?} own_fresh"
                );
                assert_eq!(
                    own_raw, plain,
                    "over={over_cap} width={width} wide={wide:?} own_raw"
                );
                assert_eq!(
                    own_reused, plain,
                    "over={over_cap} width={width} wide={wide:?} own_reused"
                );
                assert_eq!(
                    own_fresh, plain,
                    "over={over_cap} width={width} wide={wide:?} own_fresh"
                );
            }
        }

        if over_cap {
            assert_eq!(reused.kept_tojson_texts(), vec![KEPT_TOJSON_TEXTS_PER_TOOL]);
        } else {
            assert_eq!(reused.kept_tojson_texts(), vec![1]);
        }
    }
}
