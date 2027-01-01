use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};

use minijinja::{
    context,
    value::{Object, Value},
};
use serde_json::json;

use super::super::{
    build_environment, build_environment_with_lowered, emit_split, macro_inline,
    plain_generation_blocks, ChatTemplateParams, ChatTemplateProcessor, ChatTemplateState,
};

const GLM53_V2: &str = include_str!("../../../tests/fixtures/glm53/chat_template_flash_v2.jinja");
const GLM53_V1: &str = include_str!("../../../tests/fixtures/glm53/chat_template_flash.jinja");
const MINIMAX_M3: &str = include_str!("../../../tests/fixtures/minimax_m3/chat_template.jinja");
const MINIMAX_M31: &str = include_str!("../../../tests/fixtures/minimax_m31/chat_template.jinja");
const MIMO_V26: &str = include_str!("../../../tests/fixtures/mimo_v26_flash/chat_template.jinja");

const KNOWN_FIXTURES: &[(&str, &str, usize, &str)] = &[
    (
        "glm-5.3-flash-v2",
        GLM53_V2,
        12_200,
        "147ef25b7e5310ff931107062b28b7411d941a526987382f6bd8dcac683b488b",
    ),
    (
        "minimax-m3",
        MINIMAX_M3,
        14_064,
        "b9c4d38e39be59fe6ebc2e6f425e50c2d204b0fd65796e36d2b2cb6c4e8e9d2c",
    ),
    (
        "minimax-m3.1-flash",
        MINIMAX_M31,
        12_334,
        "69a07498a1c4443d5c95f4c6aa37d2f71586a469f74d81bf834a379b6cf853a2",
    ),
    (
        "mimo-v2.6-flash-rl",
        MIMO_V26,
        4_369,
        "a4a4932f13cf40ea15efa668dc0f3e0d507f91b0cc90919b4e59a2b5eb977f5e",
    ),
];

fn prior_lowered_source(src: &str) -> String {
    let plain = plain_generation_blocks(src);
    let prior = match emit_split::split_emit_concats(&plain) {
        Some(s) => Some((super::super::lower::lower_template(&s).unwrap_or(s), true)),
        None => super::super::lower::lower_template(&plain).map(|s| (s, false)),
    };
    let env = build_environment_with_lowered(src.to_string(), prior).expect("compile prior");
    env.get_template("chat")
        .expect("prior chat")
        .source()
        .to_string()
}

fn loaded_source(src: &str) -> String {
    let env = build_environment(src.to_string()).expect("compile lowered template");
    env.get_template("chat")
        .expect("chat template")
        .source()
        .to_string()
}

fn compile_rewritten(rewritten: &str) -> minijinja::Environment<'static> {
    let env = build_environment_with_lowered(rewritten.to_string(), None)
        .expect("compile rewritten directly without fallback");
    assert_eq!(
        env.get_template("chat").expect("chat").source(),
        rewritten,
        "loaded source must match the rewritten text"
    );
    env
}

fn render_unlowered(src: &str, ctx: &Value) -> Result<String, (minijinja::ErrorKind, usize)> {
    let env = build_environment_with_lowered(src.to_string(), None).expect("compile raw");
    env.get_template("chat")
        .expect("raw chat")
        .render(ctx)
        .map_err(|e| (e.kind(), e.line().unwrap_or(0)))
}

fn render_lowered(src: &str, ctx: &Value) -> Result<String, (minijinja::ErrorKind, usize)> {
    let env = build_environment(src.to_string()).expect("compile lowered");
    env.get_template("chat")
        .expect("lowered chat")
        .render(ctx)
        .map_err(|e| (e.kind(), e.line().unwrap_or(0)))
}

#[derive(Debug)]
struct CountingBox {
    hits: Arc<AtomicUsize>,
}

impl Object for CountingBox {
    fn get_value(self: &Arc<Self>, key: &Value) -> Option<Value> {
        if key.as_str() == Some("item") {
            let n = self.hits.fetch_add(1, Ordering::SeqCst) + 1;
            Some(Value::from(format!("v{n}")))
        } else {
            None
        }
    }
}

#[test]
fn known_templates_inline_to_pinned_digests_and_render_identically() {
    assert_eq!(macro_inline::KNOWN.len(), KNOWN_FIXTURES.len());
    for entry in macro_inline::KNOWN {
        assert!(!entry.macros.is_empty(), "empty macro list in KNOWN");
    }

    let cases = [
        json!({
            "messages": [
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi there!", "reasoning_content": "plan"},
                {"role": "user", "content": [{"type": "text", "text": "Part A"}, {"type": "text", "text": "Part B"}]}
            ],
            "add_generation_prompt": true
        }),
        json!({
            "messages": [
                {"role": "user", "content": "Run weather"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "weather", "arguments": {"city": "Paris"}}
                    }]
                },
                {"role": "tool", "name": "weather", "tool_call_id": "c1", "content": "{\"c\":18}"}
            ],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "weather",
                    "description": "Get weather",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
                }
            }],
            "add_generation_prompt": true
        }),
    ];

    for &(name, raw, want_len, want_digest) in KNOWN_FIXTURES {
        assert!(
            emit_split::split_emit_concats(&plain_generation_blocks(raw)).is_some(),
            "{name} must arrive at macro_inline::apply with prior = Some"
        );
        assert!(
            macro_inline::lookup(raw).is_some(),
            "{name} must match KNOWN"
        );
        let rewritten = loaded_source(raw);
        assert_ne!(rewritten, raw, "{name} was not rewritten");
        assert_eq!(rewritten.len(), want_len, "{name} rewritten length drifted");
        let got_digest = blake3::hash(rewritten.as_bytes()).to_hex();
        assert_eq!(
            got_digest.as_str(),
            want_digest,
            "{name} rewritten-source digest drifted"
        );

        let proc = ChatTemplateProcessor::new(raw.to_string()).expect("compile processor");
        for case in &cases {
            let ctx = Value::from_serialize(case);
            let raw_out =
                render_unlowered(raw, &ctx).unwrap_or_else(|e| panic!("{name} raw: {e:?}"));
            let low_out = render_lowered(raw, &ctx).unwrap_or_else(|e| panic!("{name} low: {e:?}"));
            assert_eq!(low_out, raw_out, "{name} env render mismatch");

            let msgs: Vec<serde_json::Value> =
                serde_json::from_value(case["messages"].clone()).unwrap();
            let tools: Option<Vec<serde_json::Value>> = case
                .get("tools")
                .cloned()
                .map(|v| serde_json::from_value(v).unwrap());
            let proc_out = proc
                .apply_chat_template(
                    &msgs,
                    ChatTemplateParams {
                        add_generation_prompt: true,
                        tools: tools.as_deref(),
                        ..Default::default()
                    },
                )
                .unwrap_or_else(|e| panic!("{name} processor: {e}"));
            assert_eq!(proc_out, raw_out, "{name} processor render mismatch");
        }
    }
}

#[test]
fn chat_template_state_new_and_set_load_pinned_rewritten_sources() {
    for &(name, raw, want_len, want_digest) in KNOWN_FIXTURES {
        let from_new = ChatTemplateState::new(Some(raw.to_string())).expect("state new");
        let new_src = from_new
            .env
            .as_ref()
            .expect("new env")
            .get_template("chat")
            .expect("new chat")
            .source()
            .to_string();
        assert_eq!(new_src.len(), want_len, "{name} ChatTemplateState::new len");
        assert_eq!(
            blake3::hash(new_src.as_bytes()).to_hex().as_str(),
            want_digest,
            "{name} ChatTemplateState::new digest"
        );

        let mut from_set = ChatTemplateState::new(None).expect("empty state");
        from_set.set(raw.to_string()).expect("state set");
        let set_src = from_set
            .env
            .as_ref()
            .expect("set env")
            .get_template("chat")
            .expect("set chat")
            .source()
            .to_string();
        assert_eq!(set_src.len(), want_len, "{name} ChatTemplateState::set len");
        assert_eq!(
            blake3::hash(set_src.as_bytes()).to_hex().as_str(),
            want_digest,
            "{name} ChatTemplateState::set digest"
        );
    }
}

#[test]
fn unknown_and_single_byte_mutated_templates_load_untouched() {
    let other_fixtures = [
        GLM53_V1,
        include_str!("../../../tests/fixtures/ernie45_thinking/chat_template.jinja"),
        include_str!("../../../tests/fixtures/glm53/chat_template.jinja"),
        include_str!("../../../tests/fixtures/kimi_k25/chat_template.jinja"),
        include_str!("../../../tests/fixtures/minimax_m2/chat_template.jinja"),
    ];
    for raw in other_fixtures {
        assert!(macro_inline::lookup(raw).is_none());
        assert_eq!(loaded_source(raw), prior_lowered_source(raw));
    }
    for &(name, raw, _, _) in KNOWN_FIXTURES {
        let mut mutated = raw.to_string();
        mutated.push(' ');
        assert!(
            macro_inline::lookup(&mutated).is_none(),
            "{name} + space must not match KNOWN"
        );
        assert_eq!(loaded_source(&mutated), prior_lowered_source(&mutated));

        let same_len = raw.replacen("assistant", "assistxnt", 1);
        assert_eq!(same_len.len(), raw.len());
        assert_ne!(same_len, raw);
        assert!(
            macro_inline::lookup(&same_len).is_none(),
            "{name} same-length mutation must not match KNOWN"
        );
        assert_eq!(loaded_source(&same_len), prior_lowered_source(&same_len));
    }
}

#[test]
fn table_validation_fails_closed_on_missing_duplicate_non_root_or_bad_arity_macro() {
    let valid = "{% macro m(x) -%}[{{ x }}]{%- endmacro %}{{- m(v) }}";
    assert!(macro_inline::rewrite(valid, &[]).is_none());
    assert!(macro_inline::rewrite(valid, &["missing"]).is_none());
    assert!(macro_inline::rewrite(valid, &["m", "missing"]).is_none());

    let duplicate =
        "{% macro m(x) -%}{{ x }}{%- endmacro %}{% macro m(x) -%}{{ x }}{%- endmacro %}{{- m(v) }}";
    assert!(macro_inline::rewrite(duplicate, &["m"]).is_none());

    let non_root_if_true =
        "{% if true %}{% macro m(x) -%}{{ x }}{%- endmacro %}{% endif %}{{- m(v) }}";
    assert!(macro_inline::rewrite(non_root_if_true, &["m"]).is_none());

    let nested_dups = [
        "{% macro m(x) -%}[{{ x }}]{%- endmacro %}{% if true %}{% macro m(x) -%}<{{ x }}>{%- endmacro %}{% endif %}{{- m(v) }}",
        "{% macro m(x) -%}[{{ x }}]{%- endmacro %}{% if false %}{% else %}{% macro m(x) -%}<{{ x }}>{%- endmacro %}{% endif %}{{- m(v) }}",
        "{% macro m(x) -%}[{{ x }}]{%- endmacro %}{% for _ in [1] %}{% macro m(x) -%}<{{ x }}>{%- endmacro %}{% endfor %}{{- m(v) }}",
        "{% macro m(x) -%}{% macro m(y) -%}{{ y }}{%- endmacro %}{{ x }}{%- endmacro %}{{- m(v) }}",
        "{% macro m(x) -%}[{{ x }}]{%- endmacro %}{{- m(v) }}{% if true %}{% macro m(x) -%}<{{ x }}>{%- endmacro %}{% endif %}",
    ];
    for tpl in nested_dups {
        assert!(
            macro_inline::rewrite(tpl, &["m"]).is_none(),
            "must reject {tpl}"
        );
    }

    let default_param = "{% macro m(x='d') -%}{{ x }}{%- endmacro %}{{- m(v) }}";
    assert!(macro_inline::rewrite(default_param, &["m"]).is_none());

    let v_ctx = context!(v => "hi");
    for word in ["caller", "varargs", "kwargs"] {
        let tpl =
            format!("{{% macro m({word}) -%}}{{{{ {word} }}}}{{%- endmacro %}}{{{{- m(v) }}}}");
        assert!(
            minijinja::machinery::parse(
                &tpl,
                "chat",
                minijinja::syntax::SyntaxConfig,
                super::super::render_whitespace()
            )
            .is_ok(),
            "{word} must parse so the test reaches FORBID"
        );
        assert!(
            macro_inline::rewrite(&tpl, &["m"]).is_none(),
            "FORBID must reject parameter name {word}"
        );
        assert_eq!(render_lowered(&tpl, &v_ctx), Ok("hi".to_string()));
    }
}

#[test]
fn non_root_only_and_declined_forms_load_untouched_and_render_identically() {
    use minijinja::ErrorKind;
    let ctx = context!(v => "hi", a => "ok");
    let declined: &[(&str, Result<&str, ErrorKind>)] = &[
        // Non-root-only definitions (if-false, for-body, macro-body)
        ("{% if false %}{% else %}{% macro m(x) -%}[{{ x }}]{%- endmacro %}{% endif %}{{- m(v) }}", Ok("[hi]")),
        ("{% for _ in [1] %}{% macro m(x) -%}[{{ x }}]{%- endmacro %}{% endfor %}{{- m(v) }}", Err(ErrorKind::UnknownFunction)),
        ("{% macro outer() -%}{% macro m(x) -%}[{{ x }}]{%- endmacro %}{%- endmacro %}{{- m(v) }}", Err(ErrorKind::UnknownFunction)),
        // Declined statements: for-else, with, set-block, filter-block, do, continue, and macro rebinding via set/for
        ("{% macro m(x) -%}[{{ x }}]{%- endmacro %}{% for _ in [] %}{% else %}e{% endfor %}{{- m(v) }}", Ok("e[hi]")),
        ("{% macro m(x) -%}[{{ x }}]{%- endmacro %}{% with k = 1 %}{{ k }}{% endwith %}{{- m(v) }}", Ok("1[hi]")),
        ("{% macro m(x) -%}[{{ x }}]{%- endmacro %}{% set _ %}{% macro m(x) -%}<{{ x }}>{%- endmacro %}{% endset %}{{- m(v) }}", Ok("<hi>")),
        ("{% macro m(x) -%}[{{ x }}]{%- endmacro %}{% filter trim %}{% macro m(x) -%}<{{ x }}>{%- endmacro %}{% endfilter %}{{- m(v) }}", Ok("<hi>")),
        ("{% macro m(x) -%}[{{ x }}]{%- endmacro %}{% macro n(x) -%}<{{ x }}>{%- endmacro %}{% set m = n %}{{- m(v) }}", Ok("<hi>")),
        ("{% macro m(x) -%}[{{ x }}]{%- endmacro %}{% macro n(x) -%}<{{ x }}>{%- endmacro %}{% set m, a = n, 1 %}{{- m(v) }}", Ok("<hi>")),
        ("{% macro m(x) -%}[{{ x }}]{%- endmacro %}{% macro n(x) -%}<{{ x }}>{%- endmacro %}{% set (m, a), b = [[n, 1], 2] %}{{- m(v) }}", Ok("<hi>")),
        ("{% macro m(x) -%}[{{ x }}]{%- endmacro %}{% set ns = namespace(a=0) %}{% set ns.a, b = 2, 3 %}{{ ns.a }}{{ b }}{{- m(v) }}", Ok("23[hi]")),
        ("{% macro m(x) -%}[{{ x }}]{%- endmacro %}{% macro n(x) -%}<{{ x }}>{%- endmacro %}{% for m in [n] %}{{- m(v) }}{% endfor %}", Ok("<hi>")),
        ("{% macro m(x) -%}[{{ x }}]{%- endmacro %}{% macro n(x) -%}<{{ x }}>{%- endmacro %}{% for m, a in [[n, 1]] %}{{- m(v) }}{% endfor %}", Ok("<hi>")),
        ("{% macro m(x) -%}[{{ x }}]{%- endmacro %}{% macro n(x) -%}<{{ x }}>{%- endmacro %}{% for (m, a), b in [[[n, 1], 2]] %}{{- m(v) }}{% endfor %}", Ok("<hi>")),
        ("{% macro m(x) -%}[{{ x }}]{%- endmacro %}{% for _ in [1] %}{% continue %}{% endfor %}{{- m(v) }}", Ok("[hi]")),
        ("{% macro m(x) -%}[{{ x }}]{%- endmacro %}{% set items = [] %}{% do items.append(1) %}{{- m(v) }}", Err(ErrorKind::UnknownMethod)),
        // Declined carriage returns (including lone \r and \r\n before indented call)
        ("{% macro m(x) -%}[{{ x }}]{%- endmacro %}{% if true %}\r  {{ m(v) }}{% endif %}", Ok("  [hi]")),
        ("{% macro m(x) -%}[{{ x }}]{%- endmacro %}{% if true %}\r\n  {{ m(v) }}{% endif %}", Ok("  [hi]")),
        // Declined macro strip forms: unstripped and asymmetric
        ("{% macro m(x) %}[{{ x }}]{% endmacro %}{{- m(v) }}", Ok("[hi]")),
        ("{% macro m(x) -%} [{{ x }}] {% endmacro %}{{- m(v) }}", Ok("[hi] ")),
        ("{% macro m(x) %} [{{ x }}] {%- endmacro %}{{- m(v) }}", Ok(" [hi]")),
        // Declined call strip / position forms: {{ m(v) -}} and column-0 unstripped {{ m(v) }}
        ("{% macro m(x) -%}[{{ x }}]{%- endmacro %}A{{ m(v) -}}", Ok("A[hi]")),
        ("{% macro m(x) -%}[{{ x }}]{%- endmacro %}\n{{ m(v) }}", Ok("[hi]")),
        ("{% macro m(x) -%}[{{ x }}]{%- endmacro %}\n  {{ m(v) }}\n", Ok("  [hi]")),
        // Declined whitespace in macro body: CR, tab, trailing space before newline
        ("{% macro m(x) -%}\r\n{{- x -}}\r\n{%- endmacro %}{{- m(v) }}", Ok("hi")),
        ("{% macro m(x) -%}\n\t{{- x -}}\n{%- endmacro %}{{- m(v) }}", Ok("hi")),
        ("{% macro m(x) -%}a \n{{- x -}}{%- endmacro %}{{- m(v) }}", Ok("ahi")),
        // Declined token kinds: Float and Int128
        ("{% macro m(x) -%}{{ 1.5 }}{{ x }}{%- endmacro %}{{- m(v) }}", Ok("1.5hi")),
        ("{% macro m(x) -%}{{ 99999999999999999999 }}{{ x }}{%- endmacro %}{{- m(v) }}", Ok("99999999999999999999hi")),
        // Declined explicit + whitespace markers
        ("{%+ if true %}{% endif %}{% macro m(x) -%}[{{ x }}]{%- endmacro %}{{- m(v) }}", Ok("[hi]")),
        ("{% if true +%}{% endif %}{% macro m(x) -%}[{{ x }}]{%- endmacro %}{{- m(v) }}", Ok("[hi]")),
        ("{% macro m(x) -%}[{{ x }}]{%- endmacro %}{{+ m(v) }}", Ok("[hi]")),
        ("{% macro m(x) -%}[{{ x }}]{%- endmacro %}{{ m(v) +}}", Ok("[hi]")),
        // Declined multiline body without strip marker, raw/string newline drift, multiline call, pre-def call
        ("{% macro m(x) -%}a\nb{{ x }}{%- endmacro %}{{- m(v) }}", Ok("a\nbhi")),
        ("{% macro m(x) -%}{{\n  x\n}}{%- endmacro %}{{- m(v) }}", Ok("hi")),
        ("{% macro m(x) -%}{% raw %}-%}\nfoo{% endraw %}{{ x }}{%- endmacro %}{{- m(v) }}", Ok("-%}\nfoohi")),
        ("{% macro m(x) -%}{{- 'a\n{%- b' -}}{{ x }}{%- endmacro %}{{- m(v) }}", Ok("a\n{%- bhi")),
        ("{% macro m(x) -%}[{{ x }}]{%- endmacro %}{{-\n m(v) \n-}}", Ok("[hi]")),
        ("{% macro m(x) -%}[{{ x }}]{%- endmacro %}{{-\r m(v) \r-}}", Ok("[hi]")),
        ("{{- m(v) }}{% macro m(x) -%}[{{ x }}]{%- endmacro %}", Err(ErrorKind::UnknownFunction)),
    ];
    for &(tpl, want) in declined {
        assert!(
            macro_inline::rewrite(tpl, &["m"]).is_none(),
            "declined form must not rewrite: {tpl}"
        );
        let got = render_lowered(tpl, &ctx);
        match want {
            Ok(text) => assert_eq!(got.as_deref(), Ok(text), "declined render mismatch: {tpl}"),
            Err(kind) => assert_eq!(
                got.as_ref().map_err(|e| e.0),
                Err(kind),
                "declined error mismatch: {tpl}"
            ),
        }
    }

    // One-level list targets that do not bind `m` still inline and match the unlowered render.
    let safe_list = "{% macro m(x) -%}[{{ x }}]{%- endmacro %}{% set p, q = [1, 2] %}{% for r, s in [[3, 4]] %}{{- m(v) }}{% endfor %}";
    let rw_safe = macro_inline::rewrite(safe_list, &["m"]).expect("safe one-level list rewrites");
    let low_safe = compile_rewritten(&rw_safe)
        .get_template("chat")
        .unwrap()
        .render(&ctx)
        .expect("safe list render");
    assert_eq!(low_safe, render_unlowered(safe_list, &ctx).unwrap());
    assert_eq!(low_safe, "[hi]");

    for word in ["loop", "self", "caller", "varargs", "kwargs"] {
        let tpl = format!("{{% macro m(x) -%}}[{{{{ x }}}}]{{%- endmacro %}}{{{{- m({word}) }}}}");
        assert!(
            macro_inline::rewrite(&tpl, &["m"]).is_none(),
            "FORBID must reject call argument {word}"
        );
    }
}

#[test]
fn arity_cross_table_inlines_only_one_param_one_arg() {
    use minijinja::ErrorKind;
    let ctx = context!(a => "ok", b => "two", y => "leaked");
    let defs = [
        (0usize, "{% macro m() -%}zero{%- endmacro %}"),
        (1, "{% macro m(x) -%}[{{ x }}]{%- endmacro %}"),
        (2, "{% macro m(x, y) -%}{{ x }}-{{ y }}{%- endmacro %}"),
    ];
    let calls = [
        (0usize, "{{- m() }}"),
        (1, "{{- m(a) }}"),
        (2, "{{- m(a, b) }}"),
    ];
    for (p, def) in defs {
        for (c, call) in calls {
            let tpl = format!("{def}{call}");
            let rw = macro_inline::rewrite(&tpl, &["m"]);
            if p == 1 && c == 1 {
                let rewritten = rw.expect("(1, 1) must inline");
                let low_env = compile_rewritten(&rewritten);
                let low_out = low_env.get_template("chat").unwrap().render(&ctx).unwrap();
                assert_eq!(low_out, render_unlowered(&tpl, &ctx).unwrap());
                assert_eq!(low_out, "[ok]");
            } else {
                assert!(rw.is_none(), "arity ({p}, {c}) must not inline");
                let got = render_lowered(&tpl, &ctx);
                let expected: Result<&str, ErrorKind> = match (p, c) {
                    (0, 0) => Ok("zero"),
                    (1, 0) => Ok("[]"),
                    (2, 0) => Ok("-"),
                    (2, 1) => Ok("ok-"),
                    (2, 2) => Ok("ok-two"),
                    _ => Err(ErrorKind::TooManyArguments),
                };
                match expected {
                    Ok(text) => assert_eq!(got.as_deref(), Ok(text), "arity ({p}, {c})"),
                    Err(kind) => {
                        assert_eq!(got.as_ref().map_err(|e| e.0), Err(kind), "arity ({p}, {c})");
                    }
                }
            }
        }
    }
}

#[test]
fn with_binding_evaluates_call_argument_once_and_isolates_param_scope() {
    let tpl = "{% set x = 'outer' %}{% macro m(x) -%}{{ x }}|{{ x }}{%- endmacro %}P{{- m(box.item) }}:{{ x }}";
    let rewritten = macro_inline::rewrite(tpl, &["m"]).expect("rewrite");

    let raw_hits = Arc::new(AtomicUsize::new(0));
    let raw_ctx = context!(box => Value::from_object(CountingBox { hits: Arc::clone(&raw_hits) }));
    let raw_out = render_unlowered(tpl, &raw_ctx).expect("raw render");

    let low_hits = Arc::new(AtomicUsize::new(0));
    let low_ctx = context!(box => Value::from_object(CountingBox { hits: Arc::clone(&low_hits) }));
    let low_env = compile_rewritten(&rewritten);
    let low_out = low_env
        .get_template("chat")
        .unwrap()
        .render(&low_ctx)
        .expect("low render");

    assert_eq!(raw_out, "Pv1|v1:outer");
    assert_eq!(low_out, raw_out);
    assert_eq!(raw_hits.load(Ordering::SeqCst), 1);
    assert_eq!(low_hits.load(Ordering::SeqCst), 1);
}

#[test]
fn inlining_preserves_trailing_newline_whitespace_adjacent_and_eof_calls() {
    let tpl = concat!(
        "{% macro m(x) -%}\n",
        "  {%- if x -%}[{{ x }}]{%- endif -%}\n",
        "{%- endmacro %}\n",
        "A{{ m(v) }}\n",
        "B  {{- m(v) -}}\n",
        "C{{- m(v) }}{{- m(w) }}",
    );
    let rewritten = macro_inline::rewrite(tpl, &["m"]).expect("rewrite");
    assert!(
        rewritten.contains("endwith +%}"),
        "plain call must emit + whitespace marker so trim_blocks keeps following newline"
    );
    assert!(!rewritten.contains("{{ m(") && !rewritten.contains("{{- m("));

    let ctx = context!(v => "hi", w => "yo");
    let raw_out = render_unlowered(tpl, &ctx).expect("raw");
    let low_env = compile_rewritten(&rewritten);
    let low_out = low_env
        .get_template("chat")
        .unwrap()
        .render(&ctx)
        .expect("low");
    assert_eq!(low_out, raw_out);
    assert_eq!(low_out, "A[hi]\nB[hi]C[hi][yo]");

    let leading_nl_lit = "{% macro m(x) -%}\n  [{{ x }}]\n{%- endmacro %}{{- m(v) }}";
    let rw_lit = macro_inline::rewrite(leading_nl_lit, &["m"]).expect("leading newline literal");
    let lit_env = compile_rewritten(&rw_lit);
    assert_eq!(
        lit_env.get_template("chat").unwrap().render(&ctx).unwrap(),
        "[hi]"
    );
}

#[test]
fn inlining_preserves_macro_definitions_and_later_error_lines() {
    let tpl = concat!(
        "{% macro m(x) -%}[{{ x }}]{%- endmacro %}\n",
        "{% macro outer(y) -%}<{{ y }}>{%- endmacro %}\n",
        "{{- m(v) }}\n",
        "{{- outer(m(v)) }}\n",
        "{{ bad.missing }}\n",
    );
    let rewritten = macro_inline::rewrite(tpl, &["m"]).expect("rewrite");
    assert!(
        rewritten.contains("{% macro m(x) -%}"),
        "macro definition must stay intact for uninlined calls and line numbers"
    );

    let ok_ctx = context!(v => "ok", bad => context!(missing => "here"));
    let raw_ok = render_unlowered(tpl, &ok_ctx).expect("raw ok");
    let low_env = compile_rewritten(&rewritten);
    let low_ok = low_env
        .get_template("chat")
        .unwrap()
        .render(&ok_ctx)
        .expect("low ok");
    assert_eq!(low_ok, raw_ok);

    let err_ctx = context!(v => "ok");
    let raw_err = render_unlowered(tpl, &err_ctx).expect_err("raw error");
    let low_err = low_env
        .get_template("chat")
        .unwrap()
        .render(&err_ctx)
        .map_err(|e| (e.kind(), e.line().unwrap_or(0)))
        .expect_err("low error");
    assert_eq!(low_err, raw_err);
    assert_eq!(low_err.1, 5);
}

#[test]
fn calls_inside_other_macro_bodies_are_not_inlined_in_any_block_kind() {
    let ctx = context!(v => "hi");
    let cases = [
        "{% macro m(x) -%}[{{ x }}]{%- endmacro %}{% macro outer(y) -%}{% if true %}{{- m(y) }}{% endif %}{%- endmacro %}{{- m(v) }}{{- outer(v) }}",
        "{% macro m(x) -%}[{{ x }}]{%- endmacro %}{% macro outer(y) -%}{% if false %}{% else %}{{- m(y) }}{% endif %}{%- endmacro %}{{- m(v) }}{{- outer(v) }}",
        "{% macro m(x) -%}[{{ x }}]{%- endmacro %}{% macro outer(y) -%}{% for _ in [1] %}{{- m(y) }}{% endfor %}{%- endmacro %}{{- m(v) }}{{- outer(v) }}",
    ];
    for tpl in cases {
        let rewritten = macro_inline::rewrite(tpl, &["m"]).expect("root call inlines");
        assert!(
            rewritten.contains("{{- m(y) }}"),
            "in-macro call must stay uninlined: {tpl}"
        );
        let low_env = compile_rewritten(&rewritten);
        let low_out = low_env.get_template("chat").unwrap().render(&ctx).unwrap();
        assert_eq!(low_out, render_unlowered(tpl, &ctx).unwrap());
    }
}

#[test]
fn apply_preserves_prior_emit_split_registration_flag() {
    let prior_src = prior_lowered_source(MIMO_V26);
    let (rewritten, with_split) = macro_inline::apply(MIMO_V26, Some((prior_src.clone(), true)))
        .expect("known template rewrites");
    assert!(with_split);
    assert_ne!(rewritten, prior_src);

    let unknown = "{% macro m(x) -%}{{ x }}{%- endmacro %}{{- m(v) }}";
    assert_eq!(
        macro_inline::apply(unknown, Some(("prior".to_string(), true))),
        Some(("prior".to_string(), true))
    );
    assert_eq!(macro_inline::apply(unknown, None), None);
}
