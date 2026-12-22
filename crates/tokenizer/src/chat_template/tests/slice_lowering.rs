//! Soundness, look-alike, and differential tests for load-time slice materialization.

use minijinja::{
    machinery::{parse, WhitespaceConfig},
    syntax::SyntaxConfig,
};
use serde_json::json;

use super::{lower::materialize_indexed_slices, *};

fn assert_parses(name: &str, tmpl: &str) {
    assert!(
        parse(tmpl, "chat", SyntaxConfig, WhitespaceConfig::default()).is_ok(),
        "test template {name} failed to parse: {tmpl}"
    );
}

fn render_with(
    template: &str,
    messages: &[serde_json::Value],
    lower: bool,
) -> Result<String, (ErrorKind, String)> {
    let source = if lower {
        materialize_indexed_slices(template).into_owned()
    } else {
        template.to_owned()
    };
    let mut env = Environment::new();
    env.set_trim_blocks(true);
    env.set_lstrip_blocks(true);
    env.set_formatter(python_formatter);
    env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    env.add_template("chat", &source)
        .map_err(|e| (e.kind(), e.to_string()))?;
    let msgs: Vec<Value> = messages.iter().map(json_to_value).collect();
    env.get_template("chat")
        .map_err(|e| (e.kind(), e.to_string()))?
        .render(minijinja::context!(messages => msgs))
        .map_err(|e| (e.kind(), e.to_string()))
}

/// Checks 34 slice look-alike templates against un-lowered rendering (bytes and errors).
#[test]
fn slice_look_alikes_match_unlowered_bytes_and_errors() {
    let msgs = vec![
        json!({"role": "system", "content": "sys"}),
        json!({"role": "user", "content": "u1"}),
        json!({"role": "tool", "content": "t1"}),
        json!({"role": "assistant", "content": "a1"}),
        json!({"role": "user", "content": "u2"}),
    ];

    // (name, template, expected_rewritten)
    let cases: &[(&str, &str, bool)] = &[
        ("01_string_sliced", "{%- set s = 'abcdef' -%}{%- set v = s[1:] -%}{%- for i in range(v | length) -%}{{ v[i] }}{%- endfor -%}", false),
        ("02_mapping_items_sliced", "{%- set m = {'a': 1, 'b': 2, 'c': 3} -%}{%- set v = (m.items() | list)[1:] -%}{%- for i in range(v | length) -%}{{ v[i][0] }}{%- endfor -%}", false),
        ("03_mapping_items_direct_slice", "{%- set m = {'a': 1, 'b': 2} -%}{%- set v = m.items()[1:] -%}{%- for i in range(v | length) -%}{{ v[i] }}{%- endfor -%}", false),
        ("04_undefined_sliced", "{%- set v = missing_var[1:] -%}{%- for i in range(v | length) -%}{{ v[i] }}{%- endfor -%}", false),
        ("05_messages_rebound_str", "{%- set messages = 'abcdef' -%}{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i] }}{%- endfor -%}", false),
        ("06_messages_rebound_list", "{%- set messages = [1, 2, 3] -%}{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i] }}{%- endfor -%}", false),
        ("07_messages_for_shadow", "{%- for messages in ['abc'] -%}{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i] }}{%- endfor -%}{%- endfor -%}", false),
        ("08_messages_macro_param", "{%- macro f(messages) -%}{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i] }}{%- endfor -%}{%- endmacro -%}{{ f('xyz') }}", false),
        ("09_messages_rebound_in_macro", "{%- macro f() -%}{%- set messages = 'xyz' -%}{{ messages[1:] }}{%- endmacro -%}{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}|{{ f() }}", false),
        ("10_messages_with_shadow", "{%- with messages = 'abcd' -%}{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i] }}{%- endfor -%}{%- endwith -%}", false),
        ("11_messages_setblock_shadow", "{%- set messages -%}abcd{%- endset -%}{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i] }}{%- endfor -%}", false),
        ("12_target_is_sequence", "{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}|{{ v is sequence }}", false),
        ("13_target_is_iterable", "{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}|{{ v is iterable }}", false),
        ("14_target_is_string", "{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}|{{ v is string }}", false),
        ("15_target_printed", "{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}|{{ v }}", false),
        ("16_target_compared_list_lit", "{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}|{{ v == [] }}", false),
        ("17_target_compared_messages", "{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}|{{ v == messages }}", false),
        ("18_target_concat", "{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}|{{ (v + []) | length }}", false),
        ("19_target_filter_tojson", "{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}|{{ v | tojson }}", false),
        ("20_target_filter_first", "{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}|{{ v | first }}", false),
        ("21_target_passed_to_macro", "{%- macro m(x) -%}{{ x is sequence }}{%- endmacro -%}{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}|{{ m(v) }}", false),
        ("22_target_stored_in_ns", "{%- set ns = namespace(x=none) -%}{%- set v = messages[1:] -%}{%- set ns.x = v -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}|{{ ns.x is sequence }}", false),
        ("23_slice_of_slice", "{%- set v = messages[1:] -%}{%- set w = v[1:] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}|{{ w | length }}", false),
        ("24_step_slice", "{%- set v = messages[1::2] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}", false),
        ("25_zero_step_error", "{%- set v = messages[::0] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}", false),
        ("26_negative_start_bound", "{%- set v = messages[-2:] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}", false),
        ("27_negative_stop_bound", "{%- set v = messages[:-1] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}", false),
        ("28_undefined_bound", "{%- set v = messages[undef_b:] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}", false),
        ("29_single_pass_only", "{%- set v = messages[1:] -%}{%- for m in v -%}{{ m['role'] }}{%- endfor -%}", false),
        ("30_reassigned_in_macro", "{%- macro f() -%}{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}{%- endmacro -%}{{ f() }}", false),
        // --- Valid rewrites (31..=36) ---
        ("31_valid_tail_slice_len_before_after", "{%- set v = messages[1:] -%}{{ v | length }}|{%- for i in range(v | length) -%}{{ v[i]['role'] }},{%- endfor -%}|{{ v | length }}", true),
        ("32_valid_bounded_slice", "{%- set v = messages[1:4] -%}{%- for i in range(v | length) -%}{{ v[i]['content'] }}{%- endfor -%}", true),
        ("33_valid_spaced_slice", "{%- set v = messages [ 1 : ] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}", true),
        ("34_valid_conditional_alias", "{%- set v = messages -%}{%- if messages[0]['role'] == 'system' -%}{%- set v = messages[1:] -%}{%- endif -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}|{{ v[-1]['content'] }}|{%- for m in v -%}{{ m['role'] }}{%- endfor -%}", true),
    ];

    let (mut rewritten_ok, mut untouched_ok) = (0usize, 0usize);
    for &(name, tmpl, expect_rewritten) in cases {
        assert_parses(name, tmpl);
        let lowered = materialize_indexed_slices(tmpl);
        let did_rewrite = matches!(lowered, Cow::Owned(_));
        assert_eq!(
            did_rewrite, expect_rewritten,
            "rewrite expectation on {name}"
        );
        let got = render_with(tmpl, &msgs, true);
        let want = render_with(tmpl, &msgs, false);
        assert_eq!(got, want, "parity mismatch on {name}");
        if did_rewrite {
            rewritten_ok += 1;
        } else {
            untouched_ok += 1;
        }
    }
    assert_eq!((rewritten_ok, untouched_ok), (4, 30));
}

/// Differential over 10,000 generated slice-construct templates against un-lowered rendering.
#[test]
fn generated_slice_templates_10k_match_unlowered() {
    let msgs = vec![
        json!({"role": "system", "content": "s"}),
        json!({"role": "user", "content": "u1"}),
        json!({"role": "tool", "content": "t1"}),
        json!({"role": "assistant", "content": "a1"}),
    ];
    let mut st = 0x91A2_B3C4_D5E6_F708u64;
    let mut next = || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        st
    };

    let mut rewritten = 0usize;
    let mut buf = String::with_capacity(512);
    for i in 0..10_000usize {
        buf.clear();
        match next() % 6 {
            0 => {}
            1 => buf.push_str("{%- set messages = 'abcdef' -%}"),
            2 => buf.push_str("{%- set messages = [1, 2, 3, 4] -%}"),
            3 => buf.push_str("{%- set v = messages -%}"),
            4 => buf.push_str("{%- macro sh(messages) -%}{{ messages }}{%- endmacro -%}"),
            _ => buf.push_str("{%- with messages = 'ab' -%}{%- endwith -%}"),
        }
        let bound = match next() % 8 {
            0 => "1:",
            1 => "0:3",
            2 => "1:4",
            3 => ":2",
            4 => "-2:",
            5 => ":-1",
            6 => "1::2",
            _ => "undef_x:",
        };
        buf.push_str("{%- set v = messages[");
        buf.push_str(bound);
        buf.push_str("] -%}");
        match next() % 3 {
            0 => buf.push_str("{%- for i in range(v | length) -%}{{ v[i] }}{%- endfor -%}"),
            1 => buf.push_str("{%- for m in v -%}{{ m }}{%- endfor -%}"),
            _ => buf.push_str(
                "{%- for i in range(v | length) -%}{{ v[i] }}{%- endfor -%}|{%- for m in v -%}{{ m }}{%- endfor -%}",
            ),
        }
        match next() % 9 {
            0 => {}
            1 => buf.push_str("|{{ v is sequence }}"),
            2 => buf.push_str("|{{ v is iterable }}"),
            3 => buf.push_str("|{{ v is string }}"),
            4 => buf.push_str("|{{ v }}"),
            5 => buf.push_str("|{{ v == [] }}"),
            6 => buf.push_str("|{{ v | length }}"),
            7 => buf.push_str("|{{ v[-1] }}"),
            _ => buf.push_str("|{{ v | tojson }}"),
        }
        assert_parses("slice_gen", &buf);
        if matches!(materialize_indexed_slices(&buf), Cow::Owned(_)) {
            rewritten += 1;
        }
        assert_eq!(
            render_with(&buf, &msgs, true),
            render_with(&buf, &msgs, false),
            "slice_gen#{i}: {buf}"
        );
    }
    assert!(rewritten > 300, "expected slice rewrites, got {rewritten}");
}

/// Checks parse-error parity and `rendered_prefill_opens_think_block` verdicts.
#[test]
fn parse_errors_and_think_block_probes_match_unlowered() {
    for bad in [
        "{% set v = messages[1: %}",
        "{% for i in range(messages | length) %}",
        "{{ unclosed",
    ] {
        assert!(matches!(materialize_indexed_slices(bad), Cow::Borrowed(_)));
        let got = build_environment(bad.to_owned()).unwrap_err().to_string();
        let mut raw = Environment::new();
        raw.set_trim_blocks(true);
        raw.set_lstrip_blocks(true);
        let want = raw
            .add_template_owned("chat".to_owned(), bad.to_owned())
            .map_err(|e| ChatTemplateLoadError::new(format!("Failed to add template: {e}")))
            .unwrap_err()
            .to_string();
        assert_eq!(got, want);
    }

    let minimax_m2 = "{%- for m in messages -%}{{ m.content }}{%- endfor -%}\
        {%- if add_generation_prompt -%}{{ '<think>' ~ '\n' }}{%- endif -%}";
    let ernie = "{%- for m in messages -%}{{ m.content }}{%- endfor -%}<think>\n";
    let plain = "{%- for m in messages -%}{{ m.content }}{%- endfor -%}";
    for (name, tmpl) in [
        ("minimax_m2", minimax_m2),
        ("ernie", ernie),
        ("plain", plain),
    ] {
        assert_parses(name, tmpl);
    }
    assert!(
        ChatTemplateState::new(Some(minimax_m2.to_owned()))
            .unwrap()
            .prefill_opens_think_block
    );
    assert!(
        ChatTemplateState::new(Some(ernie.to_owned()))
            .unwrap()
            .prefill_opens_think_block
    );
    assert!(
        !ChatTemplateState::new(Some(plain.to_owned()))
            .unwrap()
            .prefill_opens_think_block
    );

    let both = "{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ '[' ~ v[i]['role'] ~ ']' }}{%- endfor -%}";
    assert_parses("emit_split_and_slice_lower", both);
    let state = ChatTemplateState::new(Some(both.to_owned())).unwrap();
    let msgs = vec![
        json!({"role": "system", "content": "s"}),
        json!({"role": "user", "content": "u"}),
        json!({"role": "assistant", "content": "a"}),
    ];
    let got = state.apply(&msgs, ChatTemplateParams::default()).unwrap();
    assert_eq!(got, "[user][assistant]");
}

/// Regression pins for all four proof holes and every AST Stmt/Expr kind.
#[test]
fn all_four_proof_holes_and_every_ast_kind_fail_closed() {
    let msgs = vec![
        json!({"role": "system", "content": "sys"}),
        json!({"role": "user", "content": "u1"}),
        json!({"role": "assistant", "content": "a1"}),
    ];

    let prefix = "{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}";
    let cases: &[(&str, String, bool)] = &[
        // --- Second-party proof holes 1..4 (all 7 reproducers) ---
        ("hole1_stmt_block", format!("{prefix}{{% block b %}}|{{{{ v is sequence }}}}|{{{{ v }}}}{{% endblock %}}"), false),
        ("hole2_callblock_defaults", format!("{{%- macro m() -%}}{{{{ caller() }}}}{{%- endmacro -%}}{prefix}{{%- call(x=v) m() -%}}|{{{{ x is sequence }}}}{{%- endcall -%}}"), false),
        ("hole3a_include_expr", format!("{prefix}{{% include ('t_' ~ (v is sequence)) %}}"), false),
        ("hole3b_extends_expr", format!("{prefix}{{% extends ('t_' ~ (v is sequence)) %}}"), false),
        ("hole3c_import_expr", format!("{prefix}{{% import ('t_' ~ (v is sequence)) as m %}}"), false),
        ("hole3d_from_import_expr", format!("{prefix}{{% from ('t_' ~ (v is sequence)) import f %}}"), false),
        ("hole4a_set_tuple_unpack", "{%- set a, messages = 1, 'abcdef' -%}{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i] }}{%- endfor -%}".to_owned(), false),
        ("hole4b_set_nested_tuple", "{%- set a, (b, messages) = 1, (2, 'abcdef') -%}{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i] }}{%- endfor -%}".to_owned(), false),
        // --- All remaining disqualifying Stmt kinds ---
        ("stmt_with_block", format!("{prefix}{{% with a = v %}}|{{{{ a is sequence }}}}{{% endwith %}}"), false),
        ("stmt_autoescape", format!("{prefix}{{% autoescape v is sequence %}}x{{% endautoescape %}}"), false),
        ("stmt_filter_block", format!("{prefix}{{% filter upper %}}|{{{{ v is sequence }}}}{{% endfilter %}}"), false),
        ("stmt_do", format!("{prefix}{{% do [v].count(v) %}}"), false),
        ("stmt_for_recursive", "{%- set v = messages[1:] -%}{%- for m in v recursive -%}{{ m['role'] }}{%- endfor -%}".to_owned(), false),
        // --- Handled Stmt kinds reading/rebinding target ---
        ("stmt_setblock_body", format!("{prefix}{{%- set cap -%}}{{{{ v is sequence }}}}{{%- endset -%}}|{{{{ cap }}}}"), false),
        ("stmt_setblock_filter", format!("{prefix}{{%- set cap | default(v) -%}}x{{%- endset -%}}"), false),
        ("stmt_for_filter_expr", format!("{prefix}{{%- for x in [1] if v is sequence -%}}{{{{ x }}}}{{%- endfor -%}}"), false),
        ("stmt_for_else_body", format!("{prefix}{{%- for x in [] -%}}{{%- else -%}}|{{{{ v is sequence }}}}{{%- endfor -%}}"), false),
        ("stmt_for_tuple_rebind", "{%- for a, messages in [[1, 'abcdef']] -%}{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i] }}{%- endfor -%}{%- endfor -%}".to_owned(), false),
        ("stmt_if_cond_reads_v", format!("{prefix}{{%- if v is sequence -%}}Y{{%- else -%}}N{{%- endif -%}}"), false),
        ("stmt_macro_default_reads_v", format!("{prefix}{{%- macro m(x=v) -%}}{{{{ x is sequence }}}}{{%- endmacro -%}}|{{{{ m() }}}}"), false),
        ("stmt_macro_named_messages", "{%- macro messages() -%}x{%- endmacro -%}{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i] }}{%- endfor -%}".to_owned(), false),
        ("stmt_continue_break_valid", "{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{%- if i == 0 -%}{%- continue -%}{%- endif -%}{{ v[i]['role'] }}{%- break -%}{%- endfor -%}".to_owned(), true),
        // --- Every Expr kind reading target ---
        ("expr_unary_not", format!("{prefix}|{{{{ not v }}}}"), false),
        ("expr_if_expr_cond", format!("{prefix}|{{{{ 1 if v is sequence else 0 }}}}"), false),
        ("expr_if_expr_indexed", format!("{prefix}|{{{{ (v if true else [])[0]['role'] }}}}"), false),
        ("expr_getattr_method", format!("{prefix}|{{{{ v.count(1) }}}}"), false),
        ("expr_getitem_as_subscript", format!("{prefix}|{{{{ {{}}[v] }}}}"), false),
        ("expr_filter_with_args", format!("{prefix}|{{{{ v | length(bad=1) }}}}"), false),
        ("expr_call_pos_splat", format!("{{%- macro f(a, b) -%}}{{{{ a['role'] }}}}{{%- endmacro -%}}{prefix}|{{{{ f(*v) }}}}"), false),
        ("expr_list_literal", format!("{prefix}|{{{{ [v][0] is sequence }}}}"), false),
        ("expr_map_literal", format!("{prefix}|{{{{ {{'k': v}}['k'] is sequence }}}}"), false),
    ];

    let (mut rewritten, mut untouched) = (0usize, 0usize);
    for (name, tmpl, expect_rewritten) in cases {
        assert_parses(name, tmpl);
        let lowered = materialize_indexed_slices(tmpl);
        let did_rewrite = matches!(lowered, Cow::Owned(_));
        assert_eq!(
            did_rewrite, *expect_rewritten,
            "rewrite expectation on {name}"
        );
        assert_eq!(
            render_with(tmpl, &msgs, true),
            render_with(tmpl, &msgs, false),
            "parity mismatch on {name}"
        );
        if did_rewrite {
            rewritten += 1;
        } else {
            untouched += 1;
        }
    }
    assert_eq!((rewritten, untouched), (1, 30));
}
