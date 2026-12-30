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

fn eval_method_pair(
    receiver: &Value,
    method: &str,
    args: &[Value],
) -> (
    std::result::Result<Value, MinijinjaError>,
    std::result::Result<Value, MinijinjaError>,
) {
    let mut env = Environment::new();
    env.add_template("t", "").unwrap();
    let tmpl = env.get_template("t").unwrap();
    let captured = tmpl.render_captured(Value::UNDEFINED).unwrap();
    let state = captured.state();
    let ours = python_method_callback(state, receiver, method, args);
    let fallback =
        minijinja_contrib::pycompat::unknown_method_callback(state, receiver, method, args);
    (ours, fallback)
}

fn assert_value_eq_strict(ours: &Value, fallback: &Value, label: &str) {
    assert_eq!(ours.kind(), fallback.kind(), "kind mismatch: {label}");
    assert_eq!(ours.is_safe(), fallback.is_safe(), "safe mismatch: {label}");
    assert_eq!(ours, fallback, "content mismatch: {label}");
    if ours.kind() == ValueKind::Seq {
        let a: Vec<Value> = ours.try_iter().unwrap().collect();
        let b: Vec<Value> = fallback.try_iter().unwrap().collect();
        assert_eq!(a.len(), b.len(), "seq len mismatch: {label}");
        for (i, (x, y)) in a.iter().zip(&b).enumerate() {
            assert_eq!(x.kind(), y.kind(), "seq[{i}] kind: {label}");
            assert_eq!(x.is_safe(), y.is_safe(), "seq[{i}] safe: {label}");
            assert_eq!(x, y, "seq[{i}] val: {label}");
        }
    }
}

#[test]
fn python_string_methods_match_pycompat_across_edges_and_errors() {
    let c15 = "abcdefghijklmno";
    let c16 = "abcdefghijklmnop";
    let c17 = "abcdefghijklmnopq";
    let mb15 = "αβγδεζηθικλμνξο";
    let mb16 = "αβγδεζηθικλμνξοπ";
    let mb17 = "αβγδεζηθικλμνξοπρ";
    let plain = Value::from("hello,world");
    let safe = Value::from_safe_string("<b>hello</b>".to_owned());
    let kw = Value::from(Kwargs::from_iter([("k", Value::from(1))]));
    let cases: Vec<(Value, &str, Vec<Value>, bool)> = vec![
        (
            plain.clone(),
            "split",
            vec![Value::from("<channel|>")],
            true,
        ),
        (plain.clone(), "split", vec![Value::from(",")], true),
        (
            plain.clone(),
            "split",
            vec![Value::from(","), Value::from(0)],
            true,
        ),
        (
            plain.clone(),
            "split",
            vec![Value::from(","), Value::from(1)],
            true,
        ),
        (
            plain.clone(),
            "split",
            vec![Value::from(","), Value::from(-1)],
            true,
        ),
        (
            plain.clone(),
            "split",
            vec![Value::from(","), Value::from(())],
            true,
        ),
        (
            plain.clone(),
            "split",
            vec![Value::from(","), Value::UNDEFINED],
            true,
        ),
        (
            plain.clone(),
            "split",
            vec![Value::from(","), Value::from(false)],
            true,
        ),
        (
            plain.clone(),
            "split",
            vec![Value::from(","), Value::from(true)],
            true,
        ),
        (
            plain.clone(),
            "split",
            vec![Value::from(","), Value::from(0.0f64)],
            true,
        ),
        (
            plain.clone(),
            "split",
            vec![Value::from(","), Value::from(u64::MAX)],
            false,
        ),
        (plain.clone(), "split", vec![kw.clone()], false),
        (
            plain.clone(),
            "split",
            vec![Value::from(","), kw.clone()],
            false,
        ),
        (
            plain.clone(),
            "split",
            vec![Value::from(","), Value::from(0), kw.clone()],
            false,
        ),
        (Value::from(",abc"), "split", vec![Value::from(",")], true),
        (Value::from("abc,"), "split", vec![Value::from(",")], true),
        (Value::from(",abc,"), "split", vec![Value::from(",")], true),
        (Value::from("a,,b"), "split", vec![Value::from(",")], true),
        (Value::from(","), "split", vec![Value::from(",")], true),
        (Value::from(",,"), "split", vec![Value::from(",")], true),
        (Value::from(",,a,,"), "split", vec![Value::from(",")], true),
        (
            Value::from("αβaαβbαβ"),
            "split",
            vec![Value::from("αβ")],
            true,
        ),
        (Value::from("αβ"), "split", vec![Value::from("αβ")], true),
        (
            Value::from("a,b,c"),
            "split",
            vec![Value::from(","), Value::from(2)],
            true,
        ),
        (
            Value::from("a,b,c"),
            "split",
            vec![Value::from(","), Value::from(5)],
            true,
        ),
        (
            Value::from("a,b,c"),
            "split",
            vec![Value::from(","), Value::from(i64::MAX)],
            true,
        ),
        (
            Value::from_safe_string("<b>a</b><b>b</b>".to_owned()),
            "split",
            vec![Value::from("</b>")],
            true,
        ),
        (Value::from(""), "split", vec![Value::from(",")], true),
        (Value::from("ab"), "split", vec![Value::from("")], true),
        (
            Value::from("ab"),
            "split",
            vec![Value::from(""), Value::from(0)],
            true,
        ),
        (
            Value::from("ab"),
            "split",
            vec![Value::from(""), Value::from(1)],
            true,
        ),
        (Value::from("  a  b  "), "split", vec![], true),
        (
            Value::from("  a  b  "),
            "split",
            vec![Value::from(())],
            true,
        ),
        (
            Value::from("  a  b  "),
            "split",
            vec![Value::UNDEFINED],
            true,
        ),
        (
            Value::from("  a  b  "),
            "split",
            vec![Value::from(()), Value::from(0)],
            true,
        ),
        (safe.clone(), "split", vec![Value::from("<channel|>")], true),
        (safe.clone(), "split", vec![Value::from("e")], true),
        (
            plain.clone(),
            "split",
            vec![Value::from(","), Value::from("bad")],
            false,
        ),
        (
            plain.clone(),
            "split",
            vec![Value::from(","), Value::from(1.5)],
            false,
        ),
        (plain.clone(), "split", vec![Value::from(123)], false),
        (
            plain.clone(),
            "split",
            vec![Value::from(","), Value::from(1), Value::from(2)],
            false,
        ),
        (Value::from("clean"), "strip", vec![], true),
        (Value::from("clean"), "strip", vec![Value::from(())], true),
        (Value::from("clean"), "strip", vec![Value::UNDEFINED], true),
        (Value::from("  pad  "), "strip", vec![], true),
        (Value::from("  pad  "), "lstrip", vec![], true),
        (Value::from("  pad  "), "rstrip", vec![], true),
        (
            Value::from("\u{001c}\u{001d}mid\u{001e}\u{001f}"),
            "strip",
            vec![],
            true,
        ),
        (
            Value::from("\u{001c}\u{001d}mid\u{001e}\u{001f}"),
            "lstrip",
            vec![],
            true,
        ),
        (
            Value::from("\u{001c}\u{001d}mid\u{001e}\u{001f}"),
            "rstrip",
            vec![],
            true,
        ),
        (Value::from("  pad  "), "strip", vec![Value::from("")], true),
        (
            Value::from("\0clean\0"),
            "strip",
            vec![Value::from("xy")],
            true,
        ),
        (
            Value::from("\0clean\0"),
            "lstrip",
            vec![Value::from("xy")],
            true,
        ),
        (
            Value::from("\0clean\0"),
            "rstrip",
            vec![Value::from("xy")],
            true,
        ),
        (
            Value::from("clean"),
            "strip",
            vec![Value::from("xyz")],
            true,
        ),
        (
            Value::from("clean"),
            "lstrip",
            vec![Value::from("xyz")],
            true,
        ),
        (
            Value::from("clean"),
            "rstrip",
            vec![Value::from("xyz")],
            true,
        ),
        (
            Value::from("xycleanxy"),
            "strip",
            vec![Value::from("xy")],
            true,
        ),
        (
            Value::from("xycleanxy"),
            "lstrip",
            vec![Value::from("xy")],
            true,
        ),
        (
            Value::from("xycleanxy"),
            "rstrip",
            vec![Value::from("xy")],
            true,
        ),
        (Value::from("ZZZZ"), "strip", vec![Value::from(c15)], true),
        (Value::from("ZZZZ"), "strip", vec![Value::from(c16)], true),
        (Value::from("ZZZZ"), "strip", vec![Value::from(c17)], true),
        (Value::from("abZop"), "strip", vec![Value::from(c15)], true),
        (Value::from("apZpa"), "strip", vec![Value::from(c16)], true),
        (Value::from("aqZqa"), "strip", vec![Value::from(c17)], true),
        (Value::from("aqZqa"), "lstrip", vec![Value::from(c17)], true),
        (Value::from("aqZqa"), "rstrip", vec![Value::from(c17)], true),
        (Value::from("αοZοα"), "strip", vec![Value::from(mb15)], true),
        (
            Value::from("αοZοα"),
            "lstrip",
            vec![Value::from(mb15)],
            true,
        ),
        (
            Value::from("αοZοα"),
            "rstrip",
            vec![Value::from(mb15)],
            true,
        ),
        (Value::from("απZπα"), "strip", vec![Value::from(mb16)], true),
        (
            Value::from("απZπα"),
            "lstrip",
            vec![Value::from(mb16)],
            true,
        ),
        (
            Value::from("απZπα"),
            "rstrip",
            vec![Value::from(mb16)],
            true,
        ),
        (Value::from("αρZρα"), "strip", vec![Value::from(mb17)], true),
        (
            Value::from("αρZρα"),
            "lstrip",
            vec![Value::from(mb17)],
            true,
        ),
        (
            Value::from("αρZρα"),
            "rstrip",
            vec![Value::from(mb17)],
            true,
        ),
        (safe.clone(), "strip", vec![], true),
        (safe.clone(), "lstrip", vec![], true),
        (safe.clone(), "rstrip", vec![], true),
        (plain.clone(), "strip", vec![Value::from(42)], false),
        (plain.clone(), "strip", vec![kw.clone()], false),
        (plain.clone(), "lstrip", vec![kw.clone()], false),
        (plain.clone(), "rstrip", vec![kw.clone()], false),
        (
            plain.clone(),
            "strip",
            vec![Value::from("a"), kw.clone()],
            false,
        ),
        (
            plain.clone(),
            "strip",
            vec![Value::from("a"), Value::from("b")],
            false,
        ),
        (
            plain.clone(),
            "replace",
            vec![Value::from("z"), Value::from("Z")],
            true,
        ),
        (
            plain.clone(),
            "replace",
            vec![Value::from("l"), Value::from("l")],
            true,
        ),
        (
            plain.clone(),
            "replace",
            vec![Value::from("l"), Value::from("L"), Value::from(0)],
            true,
        ),
        (
            plain.clone(),
            "replace",
            vec![Value::from("l"), Value::from("L"), Value::from(false)],
            true,
        ),
        (
            plain.clone(),
            "replace",
            vec![Value::from("l"), Value::from("L"), Value::from(true)],
            true,
        ),
        (
            plain.clone(),
            "replace",
            vec![Value::from("l"), Value::from("L"), Value::from(0.0f64)],
            true,
        ),
        (
            plain.clone(),
            "replace",
            vec![Value::from("l"), Value::from("L"), Value::from(u64::MAX)],
            false,
        ),
        (
            plain.clone(),
            "replace",
            vec![Value::from("l"), Value::from("L"), Value::from(1)],
            true,
        ),
        (
            plain.clone(),
            "replace",
            vec![Value::from("l"), Value::from("L"), Value::from(-1)],
            true,
        ),
        (
            plain.clone(),
            "replace",
            vec![Value::from("l"), Value::from("L"), Value::from(())],
            true,
        ),
        (
            plain.clone(),
            "replace",
            vec![Value::from("l"), Value::from("L"), Value::UNDEFINED],
            true,
        ),
        (
            Value::from("ab"),
            "replace",
            vec![Value::from(""), Value::from("-")],
            true,
        ),
        (
            Value::from(""),
            "replace",
            vec![Value::from(""), Value::from("-")],
            true,
        ),
        (
            Value::from("ab"),
            "replace",
            vec![Value::from(""), Value::from("-"), Value::from(2)],
            true,
        ),
        (
            Value::from("ab"),
            "replace",
            vec![Value::from(""), Value::from("-"), Value::from(0)],
            true,
        ),
        (
            Value::from("ab"),
            "replace",
            vec![Value::from(""), Value::from("")],
            true,
        ),
        (
            Value::from("aaa"),
            "replace",
            vec![Value::from("aa"), Value::from("b")],
            true,
        ),
        (
            Value::from("aaaa"),
            "replace",
            vec![Value::from("aa"), Value::from("b")],
            true,
        ),
        (
            Value::from("aaaa"),
            "replace",
            vec![Value::from("aa"), Value::from("b"), Value::from(1)],
            true,
        ),
        (
            Value::from("abab"),
            "replace",
            vec![Value::from("ab"), Value::from("X")],
            true,
        ),
        (
            Value::from("abab"),
            "replace",
            vec![Value::from("ab"), Value::from("X"), Value::from(2)],
            true,
        ),
        (
            Value::from("abab"),
            "replace",
            vec![Value::from("ab"), Value::from("X"), Value::from(5)],
            true,
        ),
        (
            Value::from("abab"),
            "replace",
            vec![Value::from("ab"), Value::from("X"), Value::from(-5)],
            true,
        ),
        (
            Value::from("abab"),
            "replace",
            vec![Value::from("ab"), Value::from("X"), Value::from(i32::MIN)],
            true,
        ),
        (
            Value::from("aXbX"),
            "replace",
            vec![Value::from("X"), Value::from("")],
            true,
        ),
        (
            Value::from("x"),
            "replace",
            vec![Value::from("x"), Value::from("yyyyy")],
            true,
        ),
        (
            Value::from("αβγ"),
            "replace",
            vec![Value::from("β"), Value::from("Β")],
            true,
        ),
        (
            safe.clone(),
            "replace",
            vec![Value::from("z"), Value::from("Z")],
            true,
        ),
        (
            safe.clone(),
            "replace",
            vec![Value::from("hello"), Value::from("HI")],
            true,
        ),
        (
            plain.clone(),
            "replace",
            vec![
                Value::from("z"),
                Value::from("Z"),
                Value::from(5_000_000_000i64),
            ],
            false,
        ),
        (
            plain.clone(),
            "replace",
            vec![Value::from("z"), Value::from("Z"), Value::from("bad")],
            false,
        ),
        (
            plain.clone(),
            "replace",
            vec![Value::from("z"), Value::from("Z"), kw.clone()],
            false,
        ),
        (
            plain.clone(),
            "replace",
            vec![Value::from("z"), Value::from("Z"), Value::from(0), kw],
            false,
        ),
        (plain.clone(), "replace", vec![Value::from("z")], false),
        (
            plain.clone(),
            "replace",
            vec![Value::from(1), Value::from("Z")],
            false,
        ),
    ];

    for (idx, (recv, method, args, expect_ok)) in cases.iter().enumerate() {
        let label = format!("case {idx} {method}({args:?}) on {recv:?}");
        let (ours, fallback) = eval_method_pair(recv, method, args);
        assert_eq!(fallback.is_ok(), *expect_ok, "fixture expectation: {label}");
        match (ours, fallback) {
            (Ok(a), Ok(b)) => assert_value_eq_strict(&a, &b, &label),
            (Err(a), Err(b)) => {
                assert_eq!(a.kind(), b.kind(), "err kind: {label}");
                assert_eq!(a.to_string(), b.to_string(), "err msg: {label}");
            }
            (a, b) => panic!("result mismatch on {label}: ours={a:?} fallback={b:?}"),
        }
    }

    let non_strings = [
        Value::UNDEFINED,
        Value::from(()),
        Value::from(42),
        Value::from_bytes(b"hello".to_vec()),
        Value::from(vec!["a"]),
        Value::from_serialize(serde_json::json!({"a": 1})),
    ];
    for recv in &non_strings {
        for (method, args) in [
            ("split", vec![Value::from(",")]),
            ("strip", vec![]),
            ("lstrip", vec![]),
            ("rstrip", vec![]),
            ("replace", vec![Value::from("a"), Value::from("b")]),
        ] {
            let ctx = format!("{method} on {recv:?}");
            let (ours, fallback) = eval_method_pair(recv, method, &args);
            let fb_err = fallback
                .err()
                .unwrap_or_else(|| panic!("fallback must fail for {ctx}"));
            let our_err = ours
                .err()
                .unwrap_or_else(|| panic!("ours must match fallback error for {ctx}"));
            assert_eq!(our_err.kind(), fb_err.kind(), "err kind for {ctx}");
            assert_eq!(our_err.to_string(), fb_err.to_string(), "err msg for {ctx}");
        }
    }

    let sf = memchr::memmem::Finder::new(b",");
    assert_eq!(
        split_from_first("a,b,c", false, Some(0), 1, &sf),
        Value::from(vec![Value::from("a"), Value::from("b,c")])
    );
    let rf = memchr::memmem::Finder::new(b"aa");
    assert_eq!(
        replace_from_first("aaaa", "X", 0, 0, &rf),
        Value::from("Xaa")
    );
}

#[test]
fn python_string_methods_seeded_sweep_matches_pycompat() {
    let mut env = Environment::new();
    env.add_template("t", "").unwrap();
    let tmpl = env.get_template("t").unwrap();
    let captured = tmpl.render_captured(Value::UNDEFINED).unwrap();
    let state = captured.state();

    let alphabet = [
        "a",
        "aa",
        "b",
        ",",
        " ",
        "\n",
        "\0",
        "\u{001c}",
        "\u{001f}",
        "\u{0085}",
        "\u{200b}",
        "α",
        "αβ",
        "日",
        "\u{fdd0}",
        "\u{fdd1}",
        "<channel|>",
    ];
    let hit_patterns = ["a", "aa", ",", "α", "αβ", "<channel|>", ""];
    let methods = ["split", "strip", "lstrip", "rstrip", "replace"];
    let mut rng = 0x5EED_CAFE_1234_5678u64;
    let next = |r: &mut u64| {
        *r ^= *r << 13;
        *r ^= *r >> 7;
        *r ^= *r << 17;
        *r
    };
    let rand_str = |r: &mut u64, max_pieces: usize| {
        let n = (next(r) as usize) % (max_pieces + 1);
        let mut s = String::new();
        for _ in 0..n {
            s.push_str(alphabet[(next(r) as usize) % alphabet.len()]);
        }
        s
    };
    let kw = Value::from(Kwargs::from_iter([("k", Value::from(1))]));

    for step in 0..300_000usize {
        let method = methods[(next(&mut rng) as usize) % methods.len()];
        let mut seeded_hit: Option<&str> = None;
        let recv = match (next(&mut rng) as usize) % 10 {
            0..=3 => Value::from(rand_str(&mut rng, 8)),
            4..=5 => {
                let pat = hit_patterns[(next(&mut rng) as usize) % hit_patterns.len()];
                seeded_hit = Some(pat);
                let base = rand_str(&mut rng, 5);
                let s = match (next(&mut rng) as usize) % 4 {
                    0 => format!("{pat}{base}"),
                    1 => format!("{base}{pat}{pat}"),
                    2 => format!("{base}{pat}"),
                    _ => format!("{pat}{base}{pat}"),
                };
                Value::from(s)
            }
            6 => Value::from_safe_string(rand_str(&mut rng, 6)),
            7 => Value::from(format!("{}{}", "x".repeat(26), rand_str(&mut rng, 4))),
            8 => Value::from_bytes(rand_str(&mut rng, 4).into_bytes()),
            _ => match (next(&mut rng) as usize) % 4 {
                0 => Value::UNDEFINED,
                1 => Value::from(()),
                2 => Value::from(7),
                _ => Value::from(vec!["a"]),
            },
        };
        let arity = if seeded_hit.is_some() && matches!(method, "split" | "replace") {
            match method {
                "split" => 1 + ((next(&mut rng) as usize) % 2),
                _ => 2 + ((next(&mut rng) as usize) % 2),
            }
        } else {
            (next(&mut rng) as usize) % 4
        };
        let mut args = Vec::with_capacity(arity);
        for arg_idx in 0..arity {
            let v = if arg_idx == 0 {
                if let Some(pat) = seeded_hit {
                    Value::from(pat)
                } else {
                    Value::from(rand_str(&mut rng, 4))
                }
            } else {
                match (next(&mut rng) as usize) % 14 {
                    0..=4 => Value::from(rand_str(&mut rng, 4)),
                    5 => Value::from(()),
                    6 => Value::UNDEFINED,
                    7 => Value::from(0i64),
                    8 => Value::from(-1i64),
                    9 => Value::from(2i64),
                    10 => Value::from((next(&mut rng) & 1) == 0),
                    11 => Value::from(0.0f64),
                    12 => Value::from(u64::MAX),
                    _ => kw.clone(),
                }
            };
            args.push(v);
        }
        let ours = python_method_callback(state, &recv, method, &args);
        let fallback =
            minijinja_contrib::pycompat::unknown_method_callback(state, &recv, method, &args);
        match (ours, fallback) {
            (Ok(a), Ok(b)) => {
                if a != b || a.kind() != b.kind() || a.is_safe() != b.is_safe() {
                    let label = format!("step={step} {method}({args:?}) on {recv:?}");
                    assert_value_eq_strict(&a, &b, &label);
                } else if a.kind() == ValueKind::Seq {
                    assert_value_eq_strict(&a, &b, "seq item kind/safe");
                }
            }
            (Err(a), Err(b)) => {
                assert_eq!(
                    a.kind(),
                    b.kind(),
                    "step={step} {method}({args:?}) on {recv:?}"
                );
                assert_eq!(
                    a.to_string(),
                    b.to_string(),
                    "step={step} {method}({args:?}) on {recv:?}"
                );
            }
            (a, b) => panic!(
                "mismatch step={step} {method}({args:?}) on {recv:?}: ours={a:?} fallback={b:?}"
            ),
        }
    }
}

#[test]
fn zero_copy_string_methods_return_the_input_buffer() {
    // Longer than MiniJinja's 22-byte SmallStr so the buffer lives in a shared `Arc<str>`.
    let long = Value::from("unchanged_shared_arc_string_payload_12345");
    let safe_long = Value::from_safe_string("<b>unchanged_safe_arc_payload_12345</b>".to_owned());
    let c17 = "ABCDEFGHIJKLMNOPQ";
    let ptr_of = |v: &Value| v.as_str().unwrap().as_ptr();
    let check_same = |name: &str, input: &Value, method: &str, args: &[Value]| {
        let (ours, fallback) = eval_method_pair(input, method, args);
        let ours = ours.unwrap();
        let fallback = fallback.unwrap();
        assert_value_eq_strict(&ours, &fallback, name);
        let elem = if method == "split" {
            ours.get_item(&Value::from(0)).unwrap()
        } else {
            ours
        };
        assert_eq!(
            ptr_of(&elem),
            ptr_of(input),
            "{name} copied the input buffer"
        );
    };
    check_same("split absent", &long, "split", &[Value::from("<channel|>")]);
    check_same(
        "split maxsplit=0",
        &long,
        "split",
        &[Value::from("_"), Value::from(0)],
    );
    check_same(
        "split maxsplit=None",
        &long,
        "split",
        &[Value::from("<channel|>"), Value::from(())],
    );
    check_same(
        "split maxsplit=undef",
        &long,
        "split",
        &[Value::from("<channel|>"), Value::UNDEFINED],
    );
    check_same(
        "split safe",
        &safe_long,
        "split",
        &[Value::from("<channel|>")],
    );
    check_same("strip", &long, "strip", &[]);
    check_same("strip None", &long, "strip", &[Value::from(())]);
    check_same("strip undef", &long, "strip", &[Value::UNDEFINED]);
    check_same("strip c17", &long, "strip", &[Value::from(c17)]);
    check_same("lstrip", &long, "lstrip", &[Value::from("xyz")]);
    check_same("lstrip None", &long, "lstrip", &[Value::from(())]);
    check_same("lstrip undef", &long, "lstrip", &[Value::UNDEFINED]);
    check_same("rstrip empty", &long, "rstrip", &[Value::from("")]);
    check_same("rstrip chars", &long, "rstrip", &[Value::from("xyz")]);
    check_same("rstrip None", &long, "rstrip", &[Value::from(())]);
    check_same("rstrip undef", &long, "rstrip", &[Value::UNDEFINED]);
    check_same(
        "replace absent",
        &long,
        "replace",
        &[Value::from("missing"), Value::from("X")],
    );
    check_same(
        "replace same",
        &long,
        "replace",
        &[Value::from("arc"), Value::from("arc")],
    );
    check_same(
        "replace count=0",
        &long,
        "replace",
        &[Value::from("arc"), Value::from("X"), Value::from(0)],
    );
    check_same(
        "replace count=None",
        &long,
        "replace",
        &[Value::from("missing"), Value::from("X"), Value::from(())],
    );
    check_same(
        "replace count=undef",
        &long,
        "replace",
        &[Value::from("missing"), Value::from("X"), Value::UNDEFINED],
    );
}

#[test]
fn marked_strings_keep_control_marks_through_python_string_methods() {
    let specs = [crate::native::Added::plain("<|ctrl|>".to_owned(), 100)];
    let controls = AddedTokens::build(&specs).unwrap().unwrap();
    let tmpl = concat!(
        "{% set m = '<|ctrl|>' ~ messages[0].content %}",
        "{{ m.split('<channel|>')[0] }}|",
        "{{ m.split('h')[0] }}|",
        "{{ m.strip() }}|{{ m.lstrip() }}|{{ m.rstrip() }}|",
        "{{ m.replace('missing', 'X') }}|",
        "{{ m.replace('hi', 'HI') }}|",
        "{{ m.replace('<|ctrl|>', 'REPL') }}|",
        "{{ m.replace('ctrl', 'CTRL') }}",
    );
    let mut state = ChatTemplateState::new(Some(tmpl.to_owned())).unwrap();
    state.mark_controls(&controls).unwrap();
    let msg = [serde_json::json!({"role": "user", "content": "hi"})];
    let rendered = state.apply(&msg, ChatTemplateParams::default()).unwrap();
    let marked = format!("{}<|ctrl|>{}", marks::START, marks::END);
    let expected = format!(
        "{marked}hi|{marked}|{marked}hi|{marked}hi|{marked}hi|{marked}hi|{marked}HI|REPLhi|<|CTRL|>hi"
    );
    assert_eq!(rendered, expected);
}

#[test]
fn python_formatter_matches_escape_formatter_across_autoescape_modes() {
    let mut env = Environment::new();
    env.add_template("t", "").unwrap();
    let tmpl = env.get_template("t").unwrap();
    let captured = tmpl.render_captured(Value::UNDEFINED).unwrap();
    let state = captured.state();
    let marked = format!("{}<|ctrl|>{}hi", marks::START, marks::END);
    let plain_values = [
        Value::from(""),
        Value::from("plain text"),
        Value::from("42"),
        Value::from("3.14"),
        Value::from("nan"),
        Value::from("1e-05"),
        Value::from("<b>a & \"b\"</b>"),
        Value::from_safe_string("<b>safe</b>".to_owned()),
        Value::from(marked),
        Value::from_bytes(b"utf8-bytes".to_vec()),
        Value::from_bytes(vec![0xff, b'a']),
        Value::from(42),
        Value::from(true),
        Value::from(()),
        Value::UNDEFINED,
    ];
    for val in &plain_values {
        let mut ours = String::new();
        let mut base = String::new();
        let mut out_ours = make_string_output(&mut ours);
        let mut out_base = make_string_output(&mut base);
        python_formatter(&mut out_ours, state, val).unwrap();
        minijinja::escape_formatter(&mut out_base, state, val).unwrap();
        assert_eq!(ours, base, "AutoEscape::None mismatch for {val:?}");
    }

    let auto_tmpl = concat!(
        "{% autoescape true %}",
        "{{ messages[0].html }}|{{ messages[0].html | safe }}|",
        "{{ (messages[0].html | safe).split('missing')[0] }}|",
        "{{ (messages[0].html | safe).strip() }}|",
        "{{ (messages[0].html | safe).lstrip() }}|",
        "{{ (messages[0].html | safe).rstrip() }}|",
        "{{ (messages[0].html | safe).replace('z', 'y') }}",
        "{% endautoescape %}|",
        "{% autoescape 'json' %}{{ messages[0].quoted }}{% endautoescape %}",
    );
    let msg = [serde_json::json!({
        "role": "user",
        "content": "ok",
        "html": "<b>a & b</b>",
        "quoted": "hi \"there\""
    })];
    let escaped = render_with_mode(auto_tmpl, &msg, ChatTemplateParams::default(), true).unwrap();
    let html_esc = "&lt;b&gt;a &amp; b&lt;&#x2f;b&gt;";
    assert_eq!(
        escaped,
        format!(
            "{html_esc}|<b>a & b</b>|<b>a & b</b>|{html_esc}|{html_esc}|{html_esc}|{html_esc}|\"hi \\\"there\\\"\""
        )
    );

    let mut custom_env = Environment::new();
    custom_env.set_auto_escape_callback(|_| AutoEscape::Custom("custom"));
    custom_env.set_formatter(python_formatter);
    custom_env.add_template("c", "{{ x }}").unwrap();
    let custom_err = custom_env
        .get_template("c")
        .unwrap()
        .render(minijinja::context!(x => "<b>"))
        .unwrap_err();
    let mut base_custom_env = Environment::new();
    base_custom_env.set_auto_escape_callback(|_| AutoEscape::Custom("custom"));
    base_custom_env.add_template("c", "{{ x }}").unwrap();
    let base_custom_err = base_custom_env
        .get_template("c")
        .unwrap()
        .render(minijinja::context!(x => "<b>"))
        .unwrap_err();
    assert_eq!(custom_err.kind(), base_custom_err.kind());
    assert_eq!(custom_err.to_string(), base_custom_err.to_string());

    struct FailIoWriter;
    impl io::Write for FailIoWriter {
        fn write(&mut self, _: &[u8]) -> io::Result<usize> {
            Err(io::Error::other("sink full"))
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
    let mut ours_env = Environment::new();
    ours_env.set_formatter(python_formatter);
    ours_env.add_template("w", "{{ x }}").unwrap();
    let mut base_env = Environment::new();
    base_env.add_template("w", "{{ x }}").unwrap();
    let ours_err = ours_env
        .get_template("w")
        .unwrap()
        .render_captured_to(minijinja::context!(x => "hello"), FailIoWriter)
        .unwrap_err();
    let base_err = base_env
        .get_template("w")
        .unwrap()
        .render_captured_to(minijinja::context!(x => "hello"), FailIoWriter)
        .unwrap_err();
    assert_eq!(ours_err.kind(), ErrorKind::WriteFailure);
    assert_eq!(ours_err.kind(), base_err.kind());
    assert_eq!(ours_err.to_string(), base_err.to_string());
}

#[test]
fn all_render_entries_agree_on_string_methods_and_formatter() {
    let tmpl = concat!(
        "{% if tools %}[T:{{ tools | length }}]{% endif %}",
        "{% for m in messages %}",
        "{{ m.role }}:{{ m.content.split('<channel|>')[0].strip().lstrip('!').rstrip('?').replace('missing', 'X') }}",
        "{% if m[wide_key] is defined %}/{{ m[wide_key].split('<channel|>')[0].strip().lstrip('!').rstrip('?').replace('missing', 'X') }}{% endif %};",
        "{% endfor %}",
        "{% if tag is defined %}[K:{{ tag }}]{% endif %}",
        "{% if add_generation_prompt %}<gen>{% endif %}",
    );
    let state = ChatTemplateState::new(Some(tmpl.to_owned())).unwrap();
    const {
        assert!(OWNED_MESSAGE_INLINE_MAX >= 2 && OWNED_MESSAGE_INLINE_MAX < OWNED_MAP_LINEAR_MAX);
    };
    let make_msg = |role: &str, content: &str, width: usize| {
        let mut map = serde_json::Map::new();
        map.insert("role".to_owned(), serde_json::json!(role));
        map.insert("content".to_owned(), serde_json::json!(content));
        for i in 0..(width - 2) {
            map.insert(format!("f{i}"), serde_json::json!(format!("  !tail{i}?  ")));
        }
        JsonValue::Object(map)
    };
    let wide_width = OWNED_MAP_LINEAR_MAX + 1;
    let wide_last = OWNED_MAP_LINEAR_MAX - 2;
    let messages = vec![
        make_msg("user", "  !hello?  ", OWNED_MESSAGE_INLINE_MAX),
        make_msg("assistant", "  !box?  ", OWNED_MESSAGE_INLINE_MAX + 1),
        make_msg("assistant", "pref", wide_width),
    ];
    let tools = vec![serde_json::json!({"type": "function", "function": {"name": "f"}})];
    let prep = PreparedTools::new(tools.clone());
    let mut kw = HashMap::new();
    kw.insert("tag".to_owned(), serde_json::json!("v1"));
    kw.insert(
        "wide_key".to_owned(),
        serde_json::json!(format!("f{wide_last}")),
    );

    for add_gen in [false, true] {
        for use_tools in [false, true] {
            let expected = format!(
                "{}user:hello;assistant:box;assistant:pref/tail{wide_last};[K:v1]{}",
                if use_tools { "[T:1]" } else { "" },
                if add_gen { "<gen>" } else { "" },
            );
            let mk_raw = || ChatTemplateParams {
                add_generation_prompt: add_gen,
                tools: use_tools.then_some(&tools),
                template_kwargs: Some(&kw),
                ..Default::default()
            };
            let params_prep = ChatTemplateParams {
                add_generation_prompt: add_gen,
                tools: use_tools.then_some(prep.tools()),
                prepared_tools: use_tools.then_some(&prep),
                template_kwargs: Some(&kw),
                ..Default::default()
            };
            assert_eq!(
                state.apply(&messages, mk_raw()).unwrap(),
                expected,
                "apply add_gen={add_gen} use_tools={use_tools}"
            );

            let (in0, bx0, hs0) = (
                OWNED_MESSAGE_INLINE_CALLS.with(std::cell::Cell::get),
                OWNED_MESSAGE_BOXED_CALLS.with(std::cell::Cell::get),
                OWNED_MESSAGE_HASHED_CALLS.with(std::cell::Cell::get),
            );
            assert_eq!(
                state
                    .apply_messages(
                        Cow::Owned(messages.clone()),
                        params_prep,
                        WideOwnedMessage::Lazy
                    )
                    .unwrap()
                    .0,
                expected,
                "Lazy add_gen={add_gen} use_tools={use_tools}"
            );
            assert_eq!(
                OWNED_MESSAGE_INLINE_CALLS.with(std::cell::Cell::get) - in0,
                1,
                "Lazy inline count add_gen={add_gen} use_tools={use_tools}"
            );
            assert_eq!(
                OWNED_MESSAGE_BOXED_CALLS.with(std::cell::Cell::get) - bx0,
                2,
                "Lazy boxed count add_gen={add_gen} use_tools={use_tools}"
            );
            assert_eq!(
                OWNED_MESSAGE_HASHED_CALLS.with(std::cell::Cell::get) - hs0,
                0,
                "Lazy hashed count add_gen={add_gen} use_tools={use_tools}"
            );

            let (in1, bx1, hs1) = (
                OWNED_MESSAGE_INLINE_CALLS.with(std::cell::Cell::get),
                OWNED_MESSAGE_BOXED_CALLS.with(std::cell::Cell::get),
                OWNED_MESSAGE_HASHED_CALLS.with(std::cell::Cell::get),
            );
            assert_eq!(
                state
                    .apply_messages(
                        Cow::Owned(messages.clone()),
                        mk_raw(),
                        WideOwnedMessage::Hashed
                    )
                    .unwrap()
                    .0,
                expected,
                "Hashed add_gen={add_gen} use_tools={use_tools}"
            );
            assert_eq!(
                OWNED_MESSAGE_INLINE_CALLS.with(std::cell::Cell::get) - in1,
                1,
                "Hashed inline count add_gen={add_gen} use_tools={use_tools}"
            );
            assert_eq!(
                OWNED_MESSAGE_BOXED_CALLS.with(std::cell::Cell::get) - bx1,
                1,
                "Hashed boxed count add_gen={add_gen} use_tools={use_tools}"
            );
            assert_eq!(
                OWNED_MESSAGE_HASHED_CALLS.with(std::cell::Cell::get) - hs1,
                1,
                "Hashed hashed count add_gen={add_gen} use_tools={use_tools}"
            );
        }
    }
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
    let inline4_msg = OwnedMessage::value(
        json!({ "role": "assistant", "content": "x", "name": "a", "never_read": { "nested": [1, 2, 3] } }),
        WideOwnedMessage::Lazy,
    );
    let inline4 = inline4_msg
        .downcast_object_ref::<OwnedMessage<[OnceLock<Value>; OWNED_MESSAGE_INLINE_MAX]>>()
        .expect("four-field message uses inline OwnedMessage");
    let (out, _) = render_values(
        role_only.env.as_ref().unwrap(),
        vec![inline4_msg.clone()],
        ChatTemplateParams::default(),
        &role_only.output_len,
    )
    .unwrap();
    assert_eq!(out, "assistant:");
    assert_eq!(
        inline4.values.iter().filter(|c| c.get().is_some()).count(),
        1,
        "only the read role field of a 4-field inline OwnedMessage converts"
    );
    assert!(inline4.values[3].get().is_none());

    let boxed_msg = OwnedMessage::value(
        json!({ "role": "assistant", "content": "x", "name": "a", "id": "1", "never_read": { "nested": [1, 2, 3] } }),
        WideOwnedMessage::Lazy,
    );
    let boxed = boxed_msg
        .downcast_object_ref::<OwnedMessage>()
        .expect("five-field message uses boxed OwnedMessage");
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
        "only the read role field of a 5-field boxed OwnedMessage converts"
    );
    assert!(
        boxed.values[4].get().is_none(),
        "unread fifth field must remain unconverted"
    );
    let too_many: serde_json::Map<String, serde_json::Value> = (0..=OWNED_MESSAGE_INLINE_MAX)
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
fn owned_move_bounds_static_pairs_and_engine_observables() {
    use serde_json::json;

    // 1. Sequence bounds: 0 (singleton), 1, 2 -> SmallSeq; 3 -> Vec<Value>.
    let s0_a = json_to_value(&json!([]));
    let s0_b = json_to_value(&json!([]));
    assert!(std::ptr::eq(
        s0_a.downcast_object_ref::<SmallSeq>().unwrap(),
        s0_b.downcast_object_ref::<SmallSeq>().unwrap(),
    ));
    assert!(json_to_value(&json!([1]))
        .downcast_object_ref::<SmallSeq>()
        .is_some());
    assert!(json_to_value(&json!([1, 2]))
        .downcast_object_ref::<SmallSeq>()
        .is_some());
    let s3 = json_to_value(&json!([1, 2, 3]));
    assert!(s3.downcast_object_ref::<SmallSeq>().is_none());
    assert!(s3.downcast_object_ref::<Vec<Value>>().is_some());

    // 2. Map bounds: 0 (singleton), 1..=2 inline OwnedMap, 3 boxed OwnedMap, 17 hashed.
    let m0_a = json_to_value(&json!({}));
    let m0_b = json_to_value(&json!({}));
    assert!(m0_a.downcast_object_ref::<OwnedMap>().unwrap().is_inline());
    assert!(std::ptr::eq(
        m0_a.downcast_object_ref::<OwnedMap>().unwrap(),
        m0_b.downcast_object_ref::<OwnedMap>().unwrap(),
    ));
    for n in 1..=OWNED_MAP_INLINE_MAX {
        let map: serde_json::Map<String, JsonValue> =
            (0..n).map(|i| (format!("k{i}"), json!(i))).collect();
        let v = json_to_value(&JsonValue::Object(map));
        assert!(
            v.downcast_object_ref::<OwnedMap>()
                .expect("inline OwnedMap")
                .is_inline(),
            "map len={n} must be inline"
        );
    }
    let mut non_static_pair = serde_json::Map::new();
    non_static_pair.insert("zeta".into(), json!(1));
    non_static_pair.insert("alpha".into(), json!(2));
    let expected_order: Vec<String> = non_static_pair.keys().cloned().collect();
    let v_non_static = json_to_value(&JsonValue::Object(non_static_pair));
    assert!(v_non_static
        .downcast_object_ref::<OwnedMap>()
        .is_some_and(OwnedMap::is_inline));
    let actual_order: Vec<String> = v_non_static
        .try_iter()
        .unwrap()
        .map(|k| k.as_str().unwrap().to_owned())
        .collect();
    assert_eq!(actual_order, expected_order);
    let map_over: serde_json::Map<String, JsonValue> = (0..=OWNED_MAP_INLINE_MAX)
        .map(|i| (format!("k{i}"), json!(i)))
        .collect();
    let m_over = json_to_value(&JsonValue::Object(map_over));
    assert!(!m_over
        .downcast_object_ref::<OwnedMap>()
        .expect("boxed OwnedMap above inline bound")
        .is_inline());

    // 3. Two-key fast-path messages: all 3 pairs in both orders, and 3rd key exits fast path.
    for (k0, k1) in [
        ("role", "content"),
        ("content", "role"),
        ("type", "text"),
        ("text", "type"),
        ("name", "arguments"),
        ("arguments", "name"),
    ] {
        let mut pair = serde_json::Map::new();
        pair.insert(k0.into(), json!("first_v"));
        pair.insert(k1.into(), json!("second_v_past_twenty_two_bytes"));
        let v_map = json_to_value(&JsonValue::Object(pair.clone()));
        assert!(
            v_map
                .downcast_object_ref::<OwnedMap>()
                .is_some_and(OwnedMap::is_static_pair),
            "({k0}, {k1}) must use static pair OwnedMap"
        );
        let keys: Vec<String> = v_map
            .try_iter()
            .unwrap()
            .map(|k| k.as_str().unwrap().to_owned())
            .collect();
        assert_eq!(keys, vec![k0, k1], "({k0}, {k1}) key order");
        assert_eq!(v_map.get_attr(k0).unwrap().as_str(), Some("first_v"));
        assert_eq!(
            v_map.get_attr(k1).unwrap().as_str(),
            Some("second_v_past_twenty_two_bytes")
        );
        let v_msg = OwnedMessage::value(JsonValue::Object(pair.clone()), WideOwnedMessage::Lazy);
        assert!(v_msg
            .downcast_object_ref::<OwnedMap>()
            .is_some_and(OwnedMap::is_static_pair));

        pair.insert("extra".into(), json!(true));
        let v3_map = json_to_value(&JsonValue::Object(pair.clone()));
        assert!(!v3_map
            .downcast_object_ref::<OwnedMap>()
            .unwrap()
            .is_static_pair());
        assert!(!v3_map
            .downcast_object_ref::<OwnedMap>()
            .unwrap()
            .is_inline());
        let v3_msg = OwnedMessage::value(JsonValue::Object(pair), WideOwnedMessage::Lazy);
        assert!(v3_msg.downcast_object_ref::<OwnedMap>().is_none());
        assert!(v3_msg
            .downcast_object_ref::<OwnedMessage<[OnceLock<Value>; OWNED_MESSAGE_INLINE_MAX]>>()
            .is_some());
    }

    // Two-key non-static-pair fallback stays inline OwnedMessage; non-string
    // content on static-pair messages stays OwnedMap(Pair) with exact values.
    let non_static_msg = OwnedMessage::value(
        json!({"role": "assistant", "tool_calls": []}),
        WideOwnedMessage::Lazy,
    );
    assert!(non_static_msg.downcast_object_ref::<OwnedMap>().is_none());
    assert!(non_static_msg
        .downcast_object_ref::<OwnedMessage<[OnceLock<Value>; OWNED_MESSAGE_INLINE_MAX]>>()
        .is_some());
    let non_static_keys: Vec<String> = non_static_msg
        .try_iter()
        .unwrap()
        .map(|k| k.as_str().unwrap().to_owned())
        .collect();
    assert_eq!(non_static_keys, vec!["role", "tool_calls"]);
    assert_eq!(
        non_static_msg.get_attr("role").unwrap().as_str(),
        Some("assistant")
    );
    assert_eq!(
        non_static_msg.get_attr("tool_calls").unwrap().len(),
        Some(0)
    );

    for content in [json!(null), json!(42), json!({"k": [1, 2]})] {
        let raw = json!({"role": "user", "content": content});
        let expected = Value::from_serialize(&raw);
        let got = OwnedMessage::value(raw, WideOwnedMessage::Lazy);
        assert!(got
            .downcast_object_ref::<OwnedMap>()
            .is_some_and(OwnedMap::is_static_pair));
        assert_eq!(got, expected);
        assert_eq!(
            got.get_attr("content").unwrap(),
            expected.get_attr("content").unwrap()
        );
    }

    // Pin process-wide singleton layout sizes (2x OnceLock<Value> + Arc<SmallSeq> + Arc<OwnedMap>).
    assert_eq!(size_of::<OnceLock<Value>>(), 32);
    assert_eq!(size_of::<SmallSeq>(), 48);
    assert_eq!(size_of::<OwnedMap>(), 104);

    // 4. All engine observables through build_environment, pinned against
    // literal outputs recorded on main plus Value::from_serialize.
    let s22 = "a".repeat(22);
    let s23 = "b".repeat(23);
    let probe_tpl = "\
K={{ v is mapping }}/{{ v is sequence }}/{{ v is iterable }}/{{ v is string }}/{{ v is number }}/{{ v is boolean }}/{{ v is none }}|\
P={{ v }}|\
L={{ v|length if (v is mapping or v is sequence or v is string) else -1 }}|\
E={{ v == ref_v }}/{{ v != ref_v }}|\
J={{ v|tojson }}/{{ v|tojson(sort_keys=true) }}|\
{% if v is mapping %}\
O={% for k in v %}{{ k }}={{ v[k] }},{% endfor %}|\
R={% for k in v|reverse %}{{ k }},{% endfor %}|\
I={% for k, x in v.items() %}{{ k }}:{{ x }},{% endfor %}|\
A={{ v.role is defined }}/{{ v['role'] is defined }}/{{ v.missing is undefined }}/{{ v['missing'] is undefined }}|\
N={{ 1 in v }}/{{ v[1] is undefined }}|\
G={{ v.get('missing') is none }}/{{ v.get('missing', 'd') }}/{{ 'role' in v }}/{{ 'missing' in v }}\
{% elif v is sequence %}\
O={% for x in v %}{{ x }},{% endfor %}|\
R={% for x in v|reverse %}{{ x }},{% endfor %}|\
X={{ v[0] if v|length > 0 else '' }}/{{ v[-1] if v|length > 0 else '' }}/{{ v[1:]|tojson }}/{{ 1 in v }}|\
B={{ v['0'] is undefined }}/{{ v[-99] is undefined }}/{{ v[99] is undefined }}\
{% endif %}";
    let env = build_environment(probe_tpl.to_owned()).unwrap();
    let tmpl = env.get_template("chat").unwrap();

    let mut rev_pair = serde_json::Map::new();
    rev_pair.insert("content".into(), json!([{"text": s23, "type": "text"}]));
    rev_pair.insert("role".into(), json!("user"));
    let mut four_ord = serde_json::Map::new();
    four_ord.insert("z".into(), json!(null));
    four_ord.insert("a".into(), json!(i64::MIN));
    four_ord.insert("m".into(), json!(u64::MAX));
    four_ord.insert("b".into(), json!(s22));
    let mut five_ord = four_ord.clone();
    five_ord.insert("u".into(), json!("日本語\u{1f600}"));

    let cases: [(JsonValue, &str); 11] = [
        (
            json!([]),
            "K=False/True/True/False/False/False/False|P=[]|L=0|E=True/False|J=[]/[]|O=|R=|X=//[]/False|B=True/True/True",
        ),
        (
            json!([1]),
            "K=False/True/True/False/False/False/False|P=[1]|L=1|E=True/False|J=[1]/[1]|O=1,|R=1,|X=1/1/[]/True|B=True/True/True",
        ),
        (
            json!([1, "two"]),
            "K=False/True/True/False/False/False/False|P=[1, 'two']|L=2|E=True/False|J=[1, \"two\"]/[1, \"two\"]|O=1,two,|R=two,1,|X=1/two/[\"two\"]/True|B=True/True/True",
        ),
        (
            json!([1, 2, 3, 4, 5]),
            "K=False/True/True/False/False/False/False|P=[1, 2, 3, 4, 5]|L=5|E=True/False|J=[1, 2, 3, 4, 5]/[1, 2, 3, 4, 5]|O=1,2,3,4,5,|R=5,4,3,2,1,|X=1/5/[2, 3, 4, 5]/True|B=True/True/True",
        ),
        (
            json!({}),
            "K=True/False/True/False/False/False/False|P={}|L=0|E=True/False|J={}/{}|O=|R=|I=|A=False/False/True/True|N=False/True|G=True/d/False/False",
        ),
        (
            json!({"only": ""}),
            "K=True/False/True/False/False/False/False|P={'only': ''}|L=1|E=True/False|J={\"only\": \"\"}/{\"only\": \"\"}|O=only=,|R=only,|I=only:,|A=False/False/True/True|N=False/True|G=True/d/False/False",
        ),
        (
            json!({"role": "user", "content": [{"type": "text", "text": s22}]}),
            "K=True/False/True/False/False/False/False|P={'role': 'user', 'content': [{'type': 'text', 'text': 'aaaaaaaaaaaaaaaaaaaaaa'}]}|L=2|E=True/False|J={\"role\": \"user\", \"content\": [{\"type\": \"text\", \"text\": \"aaaaaaaaaaaaaaaaaaaaaa\"}]}/{\"content\": [{\"text\": \"aaaaaaaaaaaaaaaaaaaaaa\", \"type\": \"text\"}], \"role\": \"user\"}|O=role=user,content=[{'type': 'text', 'text': 'aaaaaaaaaaaaaaaaaaaaaa'}],|R=role,content,|I=role:user,content:[{'type': 'text', 'text': 'aaaaaaaaaaaaaaaaaaaaaa'}],|A=True/True/True/True|N=False/True|G=True/d/True/False",
        ),
        (
            JsonValue::Object(rev_pair),
            "K=True/False/True/False/False/False/False|P={'content': [{'text': 'bbbbbbbbbbbbbbbbbbbbbbb', 'type': 'text'}], 'role': 'user'}|L=2|E=True/False|J={\"content\": [{\"text\": \"bbbbbbbbbbbbbbbbbbbbbbb\", \"type\": \"text\"}], \"role\": \"user\"}/{\"content\": [{\"text\": \"bbbbbbbbbbbbbbbbbbbbbbb\", \"type\": \"text\"}], \"role\": \"user\"}|O=content=[{'text': 'bbbbbbbbbbbbbbbbbbbbbbb', 'type': 'text'}],role=user,|R=content,role,|I=content:[{'text': 'bbbbbbbbbbbbbbbbbbbbbbb', 'type': 'text'}],role:user,|A=True/True/True/True|N=False/True|G=True/d/True/False",
        ),
        (
            json!({"name": "fn_x", "arguments": {"p": 1.5, "n": -1, "ok": false}}),
            "K=True/False/True/False/False/False/False|P={'name': 'fn_x', 'arguments': {'p': 1.5, 'n': -1, 'ok': False}}|L=2|E=True/False|J={\"name\": \"fn_x\", \"arguments\": {\"p\": 1.5, \"n\": -1, \"ok\": false}}/{\"arguments\": {\"n\": -1, \"ok\": false, \"p\": 1.5}, \"name\": \"fn_x\"}|O=name=fn_x,arguments={'p': 1.5, 'n': -1, 'ok': False},|R=name,arguments,|I=name:fn_x,arguments:{'p': 1.5, 'n': -1, 'ok': False},|A=False/False/True/True|N=False/True|G=True/d/False/False",
        ),
        (
            JsonValue::Object(four_ord),
            "K=True/False/True/False/False/False/False|P={'z': None, 'a': -9223372036854775808, 'm': 18446744073709551615, 'b': 'aaaaaaaaaaaaaaaaaaaaaa'}|L=4|E=True/False|J={\"z\": null, \"a\": -9223372036854775808, \"m\": 18446744073709551615, \"b\": \"aaaaaaaaaaaaaaaaaaaaaa\"}/{\"a\": -9223372036854775808, \"b\": \"aaaaaaaaaaaaaaaaaaaaaa\", \"m\": 18446744073709551615, \"z\": null}|O=z=None,a=-9223372036854775808,m=18446744073709551615,b=aaaaaaaaaaaaaaaaaaaaaa,|R=z,a,m,b,|I=z:None,a:-9223372036854775808,m:18446744073709551615,b:aaaaaaaaaaaaaaaaaaaaaa,|A=False/False/True/True|N=False/True|G=True/d/False/False",
        ),
        (
            JsonValue::Object(five_ord),
            "K=True/False/True/False/False/False/False|P={'z': None, 'a': -9223372036854775808, 'm': 18446744073709551615, 'b': 'aaaaaaaaaaaaaaaaaaaaaa', 'u': '日本語😀'}|L=5|E=True/False|J={\"z\": null, \"a\": -9223372036854775808, \"m\": 18446744073709551615, \"b\": \"aaaaaaaaaaaaaaaaaaaaaa\", \"u\": \"日本語😀\"}/{\"a\": -9223372036854775808, \"b\": \"aaaaaaaaaaaaaaaaaaaaaa\", \"m\": 18446744073709551615, \"u\": \"日本語😀\", \"z\": null}|O=z=None,a=-9223372036854775808,m=18446744073709551615,b=aaaaaaaaaaaaaaaaaaaaaa,u=日本語😀,|R=z,a,m,b,u,|I=z:None,a:-9223372036854775808,m:18446744073709551615,b:aaaaaaaaaaaaaaaaaaaaaa,u:日本語😀,|A=False/False/True/True|N=False/True|G=True/d/False/False",
        ),
    ];
    for (idx, (raw, expected_literal)) in cases.into_iter().enumerate() {
        let ref_v = Value::from_serialize(&raw);
        for (label, got_v) in [
            ("borrowed", json_to_value(&raw)),
            ("msg", OwnedMessage::value(raw, WideOwnedMessage::Lazy)),
        ] {
            let got = tmpl
                .render(minijinja::context!(v => got_v.clone(), ref_v => ref_v.clone()))
                .unwrap();
            let want = tmpl
                .render(minijinja::context!(v => ref_v.clone(), ref_v => ref_v.clone()))
                .unwrap();
            assert_eq!(
                got, expected_literal,
                "case {idx} ({label}) literal mismatch"
            );
            assert_eq!(got, want, "case {idx} ({label}) observable mismatch");
            assert_eq!(
                format!("{got_v:?}"),
                format!("{ref_v:?}"),
                "case {idx} ({label}) Debug mismatch"
            );
        }
    }

    // Method-name key collisions, cross-carrier OwnedMap(Pair) == OwnedMessage,
    // |unique (Hash), and |sort (Ord) pinned to literal recorded from main.
    let extra_tpl = "\
C4={{ col.items }}/{{ col['items'] }}/{{ col.keys }}/{{ col.values }}/{{ col.get }}/{{ col.items()|list|tojson }}/{{ col.get('items') }}|\
C2={{ col2.items }}/{{ col2['get'] }}/{{ col2.items()|list|tojson }}/{{ col2.get('get') }}|\
EQ={{ pair_v == msg_v }}/{{ pair_v == ref_v }}|\
U={{ dup_maps|unique|tojson }}/{{ dup_seqs|unique|tojson }}|\
S={{ sort_maps|sort|tojson }}/{{ sort_seqs|sort|tojson }}";
    let env2 = build_environment(extra_tpl.to_owned()).unwrap();
    let tmpl2 = env2.get_template("chat").unwrap();
    let col = json_to_value(&json!({"items": 1, "keys": 2, "values": 3, "get": 4}));
    let col2 = json_to_value(&json!({"items": "iv", "get": "gv"}));
    let mut pair_fields = serde_json::Map::new();
    pair_fields.insert("role".into(), json!("user"));
    pair_fields.insert("content".into(), json!("hi"));
    let pair_raw = JsonValue::Object(pair_fields.clone());
    let pair_v = json_to_value(&pair_raw);
    let msg_v = Value::from_object(OwnedMessage::new(
        pair_fields,
        [const { OnceLock::new() }; OWNED_MESSAGE_INLINE_MAX],
    ));
    let ref_v = Value::from_serialize(&pair_raw);
    let dup_maps = json_to_value(&json!([
        {"role": "user", "content": "a"},
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": "b"},
        {"k": 1},
        {"k": 1}
    ]));
    let dup_seqs = json_to_value(&json!([[1, 2], [1, 2], [1], [], []]));
    let sort_maps = json_to_value(&json!([
        {"role": "user", "content": "z"},
        {"role": "assistant", "content": "a"},
        {"role": "user", "content": "a"}
    ]));
    let sort_seqs = json_to_value(&json!([[2, 1], [1], [1, 2], []]));
    let got_extra = tmpl2
        .render(minijinja::context!(
            col => col,
            col2 => col2,
            pair_v => pair_v,
            msg_v => msg_v,
            ref_v => ref_v,
            dup_maps => dup_maps,
            dup_seqs => dup_seqs,
            sort_maps => sort_maps,
            sort_seqs => sort_seqs
        ))
        .unwrap();
    assert_eq!(
        got_extra,
        "C4=1/1/2/3/4/[[\"items\", 1], [\"keys\", 2], [\"values\", 3], [\"get\", 4]]/1|C2=iv/gv/[[\"items\", \"iv\"], [\"get\", \"gv\"]]/gv|EQ=True/True|U=[{\"role\": \"user\", \"content\": \"a\"}, {\"role\": \"assistant\", \"content\": \"b\"}, {\"k\": 1}]/[[1, 2], [1], []]|S=[{\"role\": \"assistant\", \"content\": \"a\"}, {\"role\": \"user\", \"content\": \"a\"}, {\"role\": \"user\", \"content\": \"z\"}]/[[], [1], [1, 2], [2, 1]]"
    );
}

#[test]
fn owned_static_pair_rejects_case_whitespace_and_cross_pair_near_misses() {
    let probe_tpl = "\
R={{ v.role is defined }}/{{ v['role'] is defined }}|\
C={{ v.content is defined }}/{{ v['content'] is defined }}|\
T={{ v.type is defined }}/{{ v.text is defined }}|\
N={{ v.name is defined }}/{{ v.arguments is defined }}|\
K={% for k in v %}{{ k }}={{ v[k] }},{% endfor %}|\
P={{ v }}|J={{ v|tojson }}";
    let env = build_environment(probe_tpl.to_owned()).unwrap();
    let tmpl = env.get_template("chat").unwrap();

    // Case-folded, whitespace-padded, prefixed, and cross-pair near-misses
    // pinned against exact literals recorded on base through build_environment.
    let near_misses: [(&str, &str, &str); 13] = [
        (
            "Role",
            "Content",
            "R=False/False|C=False/False|T=False/False|N=False/False|K=Role=v0,Content=v1,|P={'Role': 'v0', 'Content': 'v1'}|J={\"Role\": \"v0\", \"Content\": \"v1\"}",
        ),
        (
            "Content",
            "Role",
            "R=False/False|C=False/False|T=False/False|N=False/False|K=Content=v0,Role=v1,|P={'Content': 'v0', 'Role': 'v1'}|J={\"Content\": \"v0\", \"Role\": \"v1\"}",
        ),
        (
            "role",
            "Content",
            "R=True/True|C=False/False|T=False/False|N=False/False|K=role=v0,Content=v1,|P={'role': 'v0', 'Content': 'v1'}|J={\"role\": \"v0\", \"Content\": \"v1\"}",
        ),
        (
            "Type",
            "Text",
            "R=False/False|C=False/False|T=False/False|N=False/False|K=Type=v0,Text=v1,|P={'Type': 'v0', 'Text': 'v1'}|J={\"Type\": \"v0\", \"Text\": \"v1\"}",
        ),
        (
            "Text",
            "Type",
            "R=False/False|C=False/False|T=False/False|N=False/False|K=Text=v0,Type=v1,|P={'Text': 'v0', 'Type': 'v1'}|J={\"Text\": \"v0\", \"Type\": \"v1\"}",
        ),
        (
            "Name",
            "Arguments",
            "R=False/False|C=False/False|T=False/False|N=False/False|K=Name=v0,Arguments=v1,|P={'Name': 'v0', 'Arguments': 'v1'}|J={\"Name\": \"v0\", \"Arguments\": \"v1\"}",
        ),
        (
            "Arguments",
            "Name",
            "R=False/False|C=False/False|T=False/False|N=False/False|K=Arguments=v0,Name=v1,|P={'Arguments': 'v0', 'Name': 'v1'}|J={\"Arguments\": \"v0\", \"Name\": \"v1\"}",
        ),
        (
            "role ",
            "content",
            "R=False/False|C=True/True|T=False/False|N=False/False|K=role =v0,content=v1,|P={'role ': 'v0', 'content': 'v1'}|J={\"role \": \"v0\", \"content\": \"v1\"}",
        ),
        (
            "role",
            " content",
            "R=True/True|C=False/False|T=False/False|N=False/False|K=role=v0, content=v1,|P={'role': 'v0', ' content': 'v1'}|J={\"role\": \"v0\", \" content\": \"v1\"}",
        ),
        (
            "role_id",
            "content_extra",
            "R=False/False|C=False/False|T=False/False|N=False/False|K=role_id=v0,content_extra=v1,|P={'role_id': 'v0', 'content_extra': 'v1'}|J={\"role_id\": \"v0\", \"content_extra\": \"v1\"}",
        ),
        (
            "role",
            "text",
            "R=True/True|C=False/False|T=False/True|N=False/False|K=role=v0,text=v1,|P={'role': 'v0', 'text': 'v1'}|J={\"role\": \"v0\", \"text\": \"v1\"}",
        ),
        (
            "type",
            "content",
            "R=False/False|C=True/True|T=True/False|N=False/False|K=type=v0,content=v1,|P={'type': 'v0', 'content': 'v1'}|J={\"type\": \"v0\", \"content\": \"v1\"}",
        ),
        (
            "name",
            "role",
            "R=True/True|C=False/False|T=False/False|N=True/False|K=name=v0,role=v1,|P={'name': 'v0', 'role': 'v1'}|J={\"name\": \"v0\", \"role\": \"v1\"}",
        ),
    ];

    for (k0, k1, expected_literal) in near_misses {
        let mut map = serde_json::Map::new();
        map.insert(k0.into(), JsonValue::String("v0".into()));
        map.insert(k1.into(), JsonValue::String("v1".into()));
        let raw = JsonValue::Object(map);

        let v_map = json_to_value(&raw);
        let om = v_map
            .downcast_object_ref::<OwnedMap>()
            .expect("2-key near-miss must use inline OwnedMap");
        assert!(
            !om.is_static_pair(),
            "({k0:?}, {k1:?}) must not match static_pair_keys via json_to_value"
        );
        assert!(om.is_inline());

        let v_msg = OwnedMessage::value(raw.clone(), WideOwnedMessage::Lazy);
        assert!(
            v_msg.downcast_object_ref::<OwnedMap>().is_none(),
            "({k0:?}, {k1:?}) must not take OwnedMap static-pair path in OwnedMessage::value"
        );
        assert!(v_msg
            .downcast_object_ref::<OwnedMessage<[OnceLock<Value>; OWNED_MESSAGE_INLINE_MAX]>>()
            .is_some());

        let ref_v = Value::from_serialize(&raw);
        for (label, got_v) in [("borrowed", v_map), ("msg", v_msg)] {
            let got = tmpl.render(minijinja::context!(v => got_v)).unwrap();
            let want = tmpl
                .render(minijinja::context!(v => ref_v.clone()))
                .unwrap();
            assert_eq!(got, expected_literal, "({k0:?}, {k1:?}) {label} literal");
            assert_eq!(got, want, "({k0:?}, {k1:?}) {label} from_serialize");
        }
    }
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
            if !over_cap && width > OWNED_MESSAGE_INLINE_MAX {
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
