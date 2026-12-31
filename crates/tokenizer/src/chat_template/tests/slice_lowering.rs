//! Soundness, look-alike, and differential tests for load-time slice materialization.

use minijinja::{
    machinery::{parse, WhitespaceConfig},
    syntax::SyntaxConfig,
    ErrorKind,
};
use serde_json::json;

use super::{
    lower::{materialize_indexed_slices, with_slice_lowering_disabled},
    *,
};

fn assert_parses(name: &str, tmpl: &str) {
    assert!(
        parse(tmpl, "chat", SyntaxConfig, WhitespaceConfig::default()).is_ok(),
        "test template {name} failed to parse: {tmpl}"
    );
}

fn load_state(template: &str, lower: bool) -> ChatTemplateState {
    let build = || ChatTemplateState::new(Some(template.to_owned()));
    if lower {
        build()
    } else {
        with_slice_lowering_disabled(build)
    }
    .unwrap_or_else(|e| panic!("template failed to load (lower={lower}): {e}\n{template}"))
}

fn render_with_params(
    template: &str,
    messages: &[serde_json::Value],
    params: ChatTemplateParams<'_>,
    lower: bool,
) -> Result<String, String> {
    load_state(template, lower)
        .apply(messages, params)
        .map_err(|e| e.to_string())
}

fn render_with(
    template: &str,
    messages: &[serde_json::Value],
    lower: bool,
) -> Result<String, String> {
    render_with_params(template, messages, ChatTemplateParams::default(), lower)
}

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
        ("01_string_sliced", "{%- set spare = messages[:1] -%}{%- set s = 'abcdef' -%}{%- set v = s[1:] -%}{%- for i in range(v | length) -%}{{ v[i] }}{%- endfor -%}", false),
        ("02_mapping_items_sliced", "{%- set spare = messages[:1] -%}{%- set m = {'a': 1, 'b': 2, 'c': 3} -%}{%- set v = (m.items() | list)[1:] -%}{%- for i in range(v | length) -%}{{ v[i][0] }}{%- endfor -%}", false),
        ("03_mapping_items_direct_slice", "{%- set spare = messages[:1] -%}{%- set m = {'a': 1, 'b': 2} -%}{%- set v = m.items()[1:] -%}{%- for i in range(v | length) -%}{{ v[i] }}{%- endfor -%}", false),
        ("04_undefined_sliced", "{%- set spare = messages[:1] -%}{%- set v = missing_var[1:] -%}{%- for i in range(v | length) -%}{{ v[i] }}{%- endfor -%}", false),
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
        ("31_debug_direct_call", "{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}|{{ debug() }}", false),
        ("32_debug_aliased_call", "{%- set v = messages[1:] -%}{%- set f = debug -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}|{{ f() }}", false),
        ("33_debug_as_macro_arg", "{%- macro m(fn) -%}{{ fn() }}{%- endmacro -%}{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}|{{ m(debug) }}", false),
        ("34_debug_in_for_iter", "{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}{%- for x in debug -%}{{ x }}{%- endfor -%}", false),
        ("35_debug_rebound", "{%- set debug = 1 -%}{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}", false),
        // --- Valid rewrites ---
        ("36_valid_tail_slice_len_before_after", "{%- set v = messages[1:] -%}{{ v | length }}|{%- for i in range(v | length) -%}{{ v[i]['role'] }},{%- endfor -%}|{{ v | length }}", true),
        ("37_valid_bounded_slice", "{%- set v = messages[1:4] -%}{%- for i in range(v | length) -%}{{ v[i]['content'] }}{%- endfor -%}", true),
        ("38_valid_spaced_slice", "{%- set v = messages [ 1 : ] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}", true),
        ("39_valid_conditional_alias", "{%- set v = messages -%}{%- if messages[0]['role'] == 'system' -%}{%- set v = messages[1:] -%}{%- endif -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}|{{ v[-1]['content'] }}|{%- for m in v -%}{{ m['role'] }}{%- endfor -%}", true),
        ("40_unindexed_slice_overwritten_before_loop", "{%- set v = messages[1:] -%}{%- for m in v -%}{{ m['role'] }}{%- endfor -%}{%- set v = messages -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}", false),
        ("41_same_name_sibling_arms_both_slices_refused", "{%- if messages[0]['role'] == 'system' -%}{%- set v = messages[1:] -%}{%- else -%}{%- set v = messages[0:2] -%}{%- endif -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}", false),
        ("42_indexed_slice_then_reassigned_to_messages", "{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}{%- set v = messages -%}|{{ v | length }}", false),
        ("43_read_in_true_arm_reassign_in_false_arm", "{%- set v = messages[1:] -%}{%- if true -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}{%- else -%}{%- set v = messages -%}{%- endif -%}", false),
        ("44_reassign_in_true_arm_read_in_false_arm", "{%- set v = messages[1:] -%}{%- if false -%}{%- set v = messages -%}{%- else -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}{%- endif -%}", false),
        ("45_slice_in_true_arm_read_only_in_false_arm", "{%- set v = messages -%}{%- if add_generation_prompt -%}{%- set v = messages[1:] -%}{%- else -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}{%- endif -%}", true),
        ("46_slice_created_and_killed_in_true_arm_before_loop", "{%- set v = messages -%}{%- if true -%}{%- set v = messages[1:] -%}{%- set v = messages -%}{%- endif -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}", false),
        ("47_slice_created_and_killed_in_false_arm_before_loop", "{%- set v = messages -%}{%- if false -%}{%- else -%}{%- set v = messages[1:] -%}{%- set v = messages -%}{%- endif -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}", false),
        ("48_reassign_in_both_arms_before_loop", "{%- set v = messages[1:] -%}{%- if true -%}{%- set v = messages -%}{%- else -%}{%- set v = messages -%}{%- endif -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}", false),
        ("49_for_body_set_does_not_rebind_outer_and_refuses", "{%- set v = messages[1:] -%}{%- for _ in [0] -%}{%- set v = messages -%}{%- endfor -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}", false),
        ("50_macro_body_set_does_not_rebind_outer_and_refuses", "{%- set v = messages[1:] -%}{%- macro m() -%}{%- set v = messages -%}{%- endmacro -%}{{ m() }}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}", false),
        ("51_const_subscript_inside_loop_not_rewritten", "{%- set v = messages[1:] -%}{%- for m in v -%}{{ v[0]['role'] }}{%- endfor -%}", false),
        ("52_for_body_set_inside_reading_loop_refused", "{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- set v = messages -%}{%- endfor -%}", false),
        ("53_macro_body_set_after_reading_loop_refused", "{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}{%- macro m() -%}{%- set v = messages -%}{%- endmacro -%}{{ m() }}", false),
        ("54_valid_if_true_slice_else_messages", "{%- if messages[0]['role'] == 'system' -%}{%- set v = messages[1:] -%}{%- else -%}{%- set v = messages -%}{%- endif -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}", true),
        ("55_valid_if_elif_else_chain", "{%- if messages[0]['role'] == 'system' -%}{%- set v = messages[1:] -%}{%- elif messages[0]['role'] == 'tool' -%}{%- set w = messages[2:] -%}{%- else -%}{%- set v = messages -%}{%- endif -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}", true),
        ("56_nested_if_after_intermediate_slice_refuses_middle", "{%- if false -%}{%- set a = messages[1:] -%}{%- else -%}{%- set b = messages[2:] -%}{%- if true -%}{%- set c = messages[1:] -%}{%- else -%}{%- set b = messages -%}{%- endif -%}{%- endif -%}{%- for i in range(b | length) -%}{{ b[i]['role'] }}{%- endfor -%}", false),
        ("57_macro_defined_before_set_indexes_slice", "{%- macro t() -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}{%- endmacro -%}{%- set v = messages[1:] -%}{{ t() }}", true),
        ("58_overwrite_under_if_true_refused", "{%- set v = messages[1:] -%}{%- if true -%}{%- set v = messages -%}{%- endif -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}", false),
        ("59_default_slice_reset_in_else_refused", "{%- set v = messages[1:] -%}{%- if messages[0]['role'] == 'system' -%}{%- else -%}{%- set v = messages -%}{%- endif -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}", false),
        ("60_default_slice_reset_in_if_mirror_refused", "{%- set v = messages[1:] -%}{%- if messages[0]['role'] != 'system' -%}{%- set v = messages -%}{%- endif -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}", false),
        ("61_for_body_set_before_slice_refused", "{%- for _ in [0] -%}{%- set v = messages -%}{%- endfor -%}{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}", false),
        ("62_macro_body_set_before_slice_refused", "{%- macro m() -%}{%- set v = messages -%}{%- endmacro -%}{{ m() }}{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}", false),
        ("63_post_if_set_messages_after_true_arm_slice_refused", "{%- if messages[0]['role'] == 'system' -%}{%- set v = messages[1:] -%}{%- endif -%}{%- set v = messages -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}", false),
        ("64_post_if_else_empty_set_messages_after_slice_refused", "{%- if messages[0]['role'] == 'system' -%}{%- set v = messages[1:] -%}{%- else -%}{%- endif -%}{%- set v = messages -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}", false),
        ("65_valid_parenthesized_messages_receiver", "{%- set v = (messages)[1:] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}", true),
        ("66_parenthesized_non_slice_index_refused", "{%- set v = (messages) [0] -%}{{ {'k': 1} }}", false),
        ("67_indexed_read_before_slice_binding_refused", "{%- set v = messages -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}{%- set v = messages[1:] -%}{%- for m in v -%}{{ m['role'] }}{%- endfor -%}", false),
        ("68_valid_slice_binding_before_indexed_read_mirror", "{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}{%- for m in v -%}{{ m['role'] }}{%- endfor -%}", true),
        ("69_nested_if_after_intervening_slice_loses_outer_false_arm_refused", "{%- if messages[0]['role'] == 'system' -%}{%- set v = messages[1:] -%}{%- else -%}{%- set w = messages[:1] -%}{%- if true -%}{%- set x = messages[2:] -%}{%- else -%}{%- set v = messages -%}{%- endif -%}{%- endif -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}", false),
        ("70_paren_slice_in_true_arm_read_only_in_false_arm", "{%- set v = messages -%}{%- if add_generation_prompt -%}{%- set v = (messages)[1:] -%}{%- else -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}{%- endif -%}", true),
    ];

    let (mut rewritten_ok, mut untouched_ok) = (0usize, 0usize);
    for &(name, tmpl, expect_rewritten) in cases {
        assert_parses(name, tmpl);
        let did_rewrite = materialize_indexed_slices(tmpl).is_some();
        assert_eq!(
            did_rewrite, expect_rewritten,
            "rewrite expectation on {name}"
        );
        let got = render_with(tmpl, &msgs, true);
        let want = render_with(tmpl, &msgs, false);
        assert_eq!(got, want, "parity mismatch on {name}");
        if did_rewrite {
            assert!(
                got.is_ok(),
                "{name}: rewritten case must render Ok: {got:?}"
            );
            let state = load_state(tmpl, true);
            let compiled = state
                .env
                .as_ref()
                .unwrap()
                .get_template("chat")
                .unwrap()
                .source()
                .to_owned();
            assert!(
                compiled.contains("| list)"),
                "{name}: compiled template fell back to unlowered source: {compiled}"
            );
            rewritten_ok += 1;
        } else {
            untouched_ok += 1;
        }
    }
    assert_eq!((rewritten_ok, untouched_ok), (11, 59));

    // Exercise both arms of the sibling-arm-only slice cases (45 and 70) so the rewritten true arm
    // executes at runtime as well as the false arm's loop.
    for &(name, tmpl, _) in &[cases[44], cases[69]] {
        for (add_gen, expected) in [(true, ""), (false, "systemusertoolassistantuser")] {
            let make_params = || ChatTemplateParams {
                add_generation_prompt: add_gen,
                ..Default::default()
            };
            let got = render_with_params(tmpl, &msgs, make_params(), true)
                .unwrap_or_else(|e| panic!("{name} add_generation_prompt={add_gen} lowered: {e}"));
            let want = render_with_params(tmpl, &msgs, make_params(), false).unwrap_or_else(|e| {
                panic!("{name} add_generation_prompt={add_gen} unlowered: {e}")
            });
            assert_eq!(got, want, "{name} add_generation_prompt={add_gen} parity");
            assert_eq!(
                got, expected,
                "{name} add_generation_prompt={add_gen} output"
            );
        }
    }

    // Exercise both the leading-system and non-system arms of cases 59, 60, and 69.
    let no_sys = &msgs[1..];
    for &(name, tmpl, _) in &[cases[58], cases[59]] {
        for (label, input) in [("sys", msgs.as_slice()), ("no_sys", no_sys)] {
            let got = render_with(tmpl, input, true)
                .unwrap_or_else(|e| panic!("{name} {label} lowered: {e}"));
            let want = render_with(tmpl, input, false)
                .unwrap_or_else(|e| panic!("{name} {label} unlowered: {e}"));
            assert_eq!(got, want, "{name} {label} parity");
            assert_eq!(got, "usertoolassistantuser", "{name} {label} output");
        }
    }
    let (name69, tmpl69, _) = cases[68];
    let state69_on = load_state(tmpl69, true);
    let state69_off = load_state(tmpl69, false);
    assert_eq!(
        state69_on
            .apply(&msgs, ChatTemplateParams::default())
            .unwrap(),
        "usertoolassistantuser",
        "{name69} sys arm output"
    );
    let got69_err = state69_on
        .apply(no_sys, ChatTemplateParams::default())
        .expect_err("case 69 no_sys lowered must fail rendering undefined v | length")
        .to_string();
    let want69_err = state69_off
        .apply(no_sys, ChatTemplateParams::default())
        .expect_err("case 69 no_sys unlowered must fail rendering undefined v | length")
        .to_string();
    assert_eq!(got69_err, want69_err, "{name69} no_sys parity");
    assert!(
        got69_err.starts_with("Failed to render template: ")
            && got69_err.contains("invalid operation")
            && got69_err.contains("length")
            && got69_err.contains("undefined"),
        "{name69} no_sys must fail with undefined-length render diagnostic, got: {got69_err}"
    );
    let ctx_no_sys: Vec<Value> = no_sys.iter().map(json_to_value).collect();
    let raw69_err = state69_on
        .env
        .as_ref()
        .unwrap()
        .get_template("chat")
        .unwrap()
        .render(minijinja::context!(messages => ctx_no_sys))
        .expect_err("case 69 raw render must fail on undefined v | length");
    assert_eq!(
        raw69_err.kind(),
        ErrorKind::InvalidOperation,
        "{name69} expected InvalidOperation, got: {raw69_err}"
    );

    // Normalized `{% generation %}` blocks become `{% if true %}` before lowering and must stay
    // unrewritten when they overwrite an earlier slice so no dead list is built.
    let gen_overwrite = "{%- set v = messages[1:] -%}{%- generation -%}{%- set v = messages -%}{%- endgeneration -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}";
    let gen_state = load_state(gen_overwrite, true);
    assert!(
        gen_state.original_source.is_none(),
        "generation-block overwrite must leave template unrewritten"
    );
    let gen_got = gen_state
        .apply(&msgs, ChatTemplateParams::default())
        .unwrap();
    let gen_want = load_state(gen_overwrite, false)
        .apply(&msgs, ChatTemplateParams::default())
        .unwrap();
    assert_eq!(gen_got, gen_want);
    assert_eq!(gen_got, "systemusertoolassistantuser");

    // Confirm `macro` defined before `set` compiles with `(messages[1:] | list)` and renders roles.
    let pre_macro = cases[56].1;
    let pre_macro_state = ChatTemplateState::new(Some(pre_macro.to_owned())).unwrap();
    let pre_macro_compiled = pre_macro_state
        .env
        .as_ref()
        .unwrap()
        .get_template("chat")
        .unwrap()
        .source()
        .to_owned();
    assert!(
        pre_macro_compiled.contains("(messages[1:] | list)"),
        "pre-set macro must compile with rewrite: {pre_macro_compiled}"
    );
    assert_eq!(
        pre_macro_state
            .apply(&msgs, ChatTemplateParams::default())
            .unwrap(),
        "usertoolassistantuser"
    );

    // Confirm engine scoping on cases 49 & 50: inner `set` inside `for`/`macro` does not rebind
    // outer `v`, so rendered output keeps only `messages[1:]` (omitting `system`).
    assert_eq!(
        render_with(cases[48].1, &msgs, true).unwrap(),
        "usertoolassistantuser"
    );
    assert_eq!(
        render_with(cases[49].1, &msgs, true).unwrap(),
        "usertoolassistantuser"
    );
}

#[test]
fn all_2016_slice_template_combinations_match_unlowered() {
    let msgs = vec![
        json!({"role": "system", "content": "s"}),
        json!({"role": "user", "content": "u1"}),
        json!({"role": "tool", "content": "t1"}),
        json!({"role": "assistant", "content": "a1"}),
    ];
    let prefixes = [
        "",
        "{%- set messages = 'abcdef' -%}",
        "{%- set messages = [1, 2, 3, 4] -%}",
        "{%- set v = messages -%}",
        "{%- macro sh(messages) -%}{{ messages }}{%- endmacro -%}",
        "{%- with messages = 'ab' -%}{%- endwith -%}",
    ];
    let bounds = ["1:", "0:3", "1:4", ":2", "-2:", ":-1", "1::2", "undef_x:"];
    let loops = [
        "{%- for i in range(v | length) -%}{{ v[i] }}{%- endfor -%}",
        "{%- for m in v -%}{{ m }}{%- endfor -%}",
        "{%- for i in range(v | length) -%}{{ v[i] }}{%- endfor -%}|{%- for m in v -%}{{ m }}{%- endfor -%}",
    ];
    let tails = [
        "",
        "|{{ v is sequence }}",
        "|{{ v is iterable }}",
        "|{{ v is string }}",
        "|{{ v }}",
        "|{{ v == [] }}",
        "|{{ v | length }}",
        "|{{ v[-1] }}",
        "|{{ v | tojson }}",
        "|{{ debug() }}",
        "{%- set dbg = debug -%}|{{ dbg() }}",
        "|{{ '__smg_cat' is filter }}",
        "|{{ 'hi' | __smg_cat }}",
        "|{{ ['x'] | map('__smg_cat') | join }}",
    ];

    let (mut total, mut rewritten, mut rewritten_ok, mut expected_errs) =
        (0usize, 0usize, 0usize, 0usize);
    let mut buf = String::with_capacity(512);
    for prefix in prefixes {
        for bound in bounds {
            for loop_body in loops {
                for tail in tails {
                    buf.clear();
                    buf.push_str(prefix);
                    buf.push_str("{%- set v = messages[");
                    buf.push_str(bound);
                    buf.push_str("] -%}");
                    buf.push_str(loop_body);
                    buf.push_str(tail);
                    assert_parses(&format!("slice_grid#{total}"), &buf);
                    let did_rewrite = materialize_indexed_slices(&buf).is_some();
                    if did_rewrite {
                        rewritten += 1;
                    }
                    let got = render_with(&buf, &msgs, true);
                    let want = render_with(&buf, &msgs, false);
                    assert_eq!(got, want, "slice_grid#{total}: {buf}");
                    if bound == "undef_x:" {
                        let err = got.expect_err("undef_x slice bound must fail");
                        assert!(
                            err.starts_with("Failed to render template: ")
                                && err.contains("invalid operation"),
                            "slice_grid#{total}: expected invalid operation for undef_x, got: {err}"
                        );
                        expected_errs += 1;
                    } else if tail == "|{{ 'hi' | __smg_cat }}"
                        || tail == "|{{ ['x'] | map('__smg_cat') | join }}"
                    {
                        let err = got.expect_err("unregistered __smg_cat filter must fail");
                        assert!(
                            err.starts_with("Failed to render template: ")
                                && err.contains("unknown filter"),
                            "slice_grid#{total}: expected unknown filter for __smg_cat, got: {err}"
                        );
                        expected_errs += 1;
                    } else {
                        assert!(
                            got.is_ok(),
                            "slice_grid#{total} must render Ok: {got:?}\n{buf}"
                        );
                        if did_rewrite {
                            rewritten_ok += 1;
                        }
                    }
                    total += 1;
                }
            }
        }
    }
    assert_eq!(total, 2_016);
    // 2 valid prefixes * 4 valid bounds * 2 indexed loops * 6 allowed tails = 96
    // (64 render Ok; 32 fail with unknown filter on unregistered __smg_cat).
    assert_eq!(rewritten, 96);
    assert_eq!(rewritten_ok, 64);
    assert_eq!(expected_errs, 504);
}

#[test]
fn parse_errors_and_think_block_probes_match_unlowered() {
    for bad in [
        "{% set v = messages[1: %}",
        "{% for i in range(messages | length) %}",
        "{{ unclosed",
    ] {
        assert!(
            materialize_indexed_slices(bad).is_none(),
            "parse-error template must stay untouched: {bad}"
        );
        let got = build_environment(bad.to_owned()).unwrap_err().to_string();
        let want = with_slice_lowering_disabled(|| build_environment(bad.to_owned()))
            .unwrap_err()
            .to_string();
        assert_eq!(got, want, "parse-error message mismatch on: {bad}");
        assert!(
            got.contains("syntax error"),
            "parse-error template must fail with syntax error, got: {got}"
        );
    }

    let think_concat = "{%- for m in messages -%}{{ m.content }}{%- endfor -%}\
        {%- if add_generation_prompt -%}{{ '<think>' ~ '\n' }}{%- endif -%}";
    let think_literal = "{%- for m in messages -%}{{ m.content }}{%- endfor -%}<think>\n";
    let plain = "{%- for m in messages -%}{{ m.content }}{%- endfor -%}";
    for (name, tmpl) in [
        ("think_concat", think_concat),
        ("think_literal", think_literal),
        ("plain", plain),
    ] {
        assert_parses(name, tmpl);
    }
    assert!(
        ChatTemplateState::new(Some(think_concat.to_owned()))
            .unwrap()
            .prefill_opens_think_block
    );
    assert!(
        ChatTemplateState::new(Some(think_literal.to_owned()))
            .unwrap()
            .prefill_opens_think_block
    );
    assert!(
        !ChatTemplateState::new(Some(plain.to_owned()))
            .unwrap()
            .prefill_opens_think_block
    );

    let both = "{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ '<ctl>' ~ '[' ~ v[i]['role'] ~ ']' }}{%- endfor -%}";
    assert_parses("emit_split_and_slice_lower", both);
    let mut state = ChatTemplateState::new(Some(both.to_owned())).unwrap();
    let src_new = state
        .env
        .as_ref()
        .unwrap()
        .get_template("chat")
        .unwrap()
        .source()
        .to_owned();
    assert!(
        src_new.contains("__smg_cat") && src_new.contains("(messages[1:] | list)"),
        "ChatTemplateState::new must apply both emit_split and slice lowering: {src_new}"
    );

    let msgs = vec![
        json!({"role": "system", "content": "s"}),
        json!({"role": "user", "content": "u"}),
        json!({"role": "assistant", "content": "a"}),
    ];
    let got = state.apply(&msgs, ChatTemplateParams::default()).unwrap();
    assert_eq!(got, "<ctl>[user]<ctl>[assistant]");

    let specs = [crate::native::Added::plain("<ctl>".to_owned(), 1)];
    let controls = AddedTokens::build(&specs).unwrap().unwrap();
    state.mark_controls(&controls).unwrap();
    let src_marked = state
        .env
        .as_ref()
        .unwrap()
        .get_template("chat")
        .unwrap()
        .source()
        .to_owned();
    assert!(
        src_marked.contains("__smg_cat") && src_marked.contains("(messages[1:] | list)"),
        "mark_controls must keep both emit_split and slice lowering: {src_marked}"
    );
    let mut unlowered_state =
        with_slice_lowering_disabled(|| ChatTemplateState::new(Some(both.to_owned())).unwrap());
    with_slice_lowering_disabled(|| unlowered_state.mark_controls(&controls).unwrap());
    assert_eq!(
        state.apply(&msgs, ChatTemplateParams::default()).unwrap(),
        unlowered_state
            .apply(&msgs, ChatTemplateParams::default())
            .unwrap()
    );

    state.set(both.to_owned()).unwrap();
    let src_set = state
        .env
        .as_ref()
        .unwrap()
        .get_template("chat")
        .unwrap()
        .source()
        .to_owned();
    assert!(
        src_set.contains("__smg_cat") && src_set.contains("(messages[1:] | list)"),
        "ChatTemplateState::set must apply both emit_split and slice lowering: {src_set}"
    );

    let proc_env = build_environment(both.to_owned()).unwrap();
    let src_proc = proc_env.get_template("chat").unwrap().source().to_owned();
    assert!(
        src_proc.contains("__smg_cat") && src_proc.contains("(messages[1:] | list)"),
        "build_environment must apply both emit_split and slice lowering: {src_proc}"
    );

    // emit_split changes byte offsets (-8 B) before messages[1:]; slice lowering must re-parse emit_src.
    let emit_before_slice = "{{ '<<' ~ 'a' ~ 'b' ~ messages[0]['role'] ~ '>>' }}{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}";
    assert_parses("emit_before_slice", emit_before_slice);
    let ebs_state = ChatTemplateState::new(Some(emit_before_slice.to_owned())).unwrap();
    let ebs_src = ebs_state
        .env
        .as_ref()
        .unwrap()
        .get_template("chat")
        .unwrap()
        .source()
        .to_owned();
    assert!(
        ebs_src.contains("__smg_cat") && ebs_src.contains("(messages[1:] | list)"),
        "emit_before_slice must keep both emit_split and slice lowering: {ebs_src}"
    );
    let ebs_got = ebs_state
        .apply(&msgs, ChatTemplateParams::default())
        .unwrap();
    let ebs_want = with_slice_lowering_disabled(|| {
        ChatTemplateState::new(Some(emit_before_slice.to_owned())).unwrap()
    })
    .apply(&msgs, ChatTemplateParams::default())
    .unwrap();
    assert_eq!(ebs_got, "<<absystem>>userassistant");
    assert_eq!(ebs_got, ebs_want);
}

#[test]
fn slice_lowering_only_never_registers_emit_split_filter() {
    let msgs = vec![
        json!({"role": "system", "content": "sys"}),
        json!({"role": "user", "content": "u1"}),
        json!({"role": "assistant", "content": "a1"}),
    ];
    let prefix = "{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}";
    let cases = [
        (
            "is_filter",
            format!("{prefix}|{{{{ '__smg_cat' is filter }}}}"),
            Some("userassistant|False"),
        ),
        (
            "direct_filter",
            format!("{prefix}|{{{{ 'hi' | __smg_cat }}}}"),
            None,
        ),
        (
            "map_filter",
            format!("{prefix}|{{{{ ['x'] | map('__smg_cat') | join }}}}"),
            None,
        ),
    ];

    for (label, tmpl, expect_ok) in cases {
        assert_parses(label, &tmpl);
        let unlowered =
            with_slice_lowering_disabled(|| ChatTemplateState::new(Some(tmpl.clone())).unwrap())
                .apply(&msgs, ChatTemplateParams::default())
                .map_err(|e| e.to_string());

        let state_new = ChatTemplateState::new(Some(tmpl.clone())).unwrap();
        let src_new = state_new
            .env
            .as_ref()
            .unwrap()
            .get_template("chat")
            .unwrap()
            .source()
            .to_owned();
        assert!(
            src_new.contains("(messages[1:] | list)"),
            "{label}: slice lowering must fire on ChatTemplateState::new: {src_new}"
        );
        let got_new = state_new
            .apply(&msgs, ChatTemplateParams::default())
            .map_err(|e| e.to_string());
        assert_eq!(
            got_new, unlowered,
            "{label}: ChatTemplateState::new mismatch"
        );
        if let Some(expected) = expect_ok {
            assert_eq!(
                got_new.as_deref(),
                Ok(expected),
                "{label}: literal mismatch"
            );
        } else {
            let err = got_new.expect_err("unregistered __smg_cat must error as unlowered");
            assert!(
                err.starts_with("Failed to render template: ") && err.contains("unknown filter"),
                "{label}: expected unknown filter render diagnostic, got: {err}"
            );
            if label == "direct_filter" {
                assert!(
                    err.contains("__smg_cat"),
                    "{label}: expected filter name __smg_cat in diagnostic, got: {err}"
                );
            }
        }

        let mut state_set = ChatTemplateState::new(None).unwrap();
        state_set.set(tmpl.clone()).unwrap();
        let got_set = state_set
            .apply(&msgs, ChatTemplateParams::default())
            .map_err(|e| e.to_string());
        assert_eq!(
            got_set, unlowered,
            "{label}: ChatTemplateState::set mismatch"
        );

        let env = build_environment(tmpl.clone()).unwrap();
        assert!(
            env.get_template("chat")
                .unwrap()
                .source()
                .contains("(messages[1:] | list)"),
            "{label}: slice lowering must fire on build_environment"
        );
        let ctx_msgs: Vec<Value> = msgs.iter().map(json_to_value).collect();
        let got_env = env
            .get_template("chat")
            .unwrap()
            .render(minijinja::context!(messages => ctx_msgs));
        if let Some(expected) = expect_ok {
            assert_eq!(
                got_env.as_deref().unwrap(),
                expected,
                "{label}: build_environment text"
            );
        } else {
            let env_err = got_env.expect_err("build_environment must reject __smg_cat");
            assert_eq!(
                env_err.kind(),
                ErrorKind::UnknownFilter,
                "{label}: build_environment expected UnknownFilter, got: {env_err}"
            );
            if label == "direct_filter" {
                assert!(
                    env_err.to_string().contains("__smg_cat"),
                    "{label}: build_environment error must name __smg_cat, got: {env_err}"
                );
            }
        }
    }
}

#[test]
fn vendored_minimax_m2_and_three_loop_template_rewrite_and_match_unlowered() {
    let minimax_tmpl = include_str!("../../../tests/fixtures/minimax_m2/chat_template.jinja");
    assert_parses("minimax_m2_fixture", minimax_tmpl);

    let state = ChatTemplateState::new(Some(minimax_tmpl.to_owned())).unwrap();
    let compiled = state
        .env
        .as_ref()
        .unwrap()
        .get_template("chat")
        .unwrap()
        .source()
        .to_owned();
    assert!(
        compiled.contains("__smg_cat") && compiled.contains("(messages[1:] | list)"),
        "minimax_m2 fixture must apply both emit_split and slice lowering"
    );

    let tool_conv = vec![
        json!({"role": "system", "content": "You are helpful."}),
        json!({"role": "user", "content": "Look up two items."}),
        json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "get_a", "arguments": {"x": 1}}},
                {"id": "c2", "type": "function", "function": {"name": "get_b", "arguments": {"y": 2}}}
            ]
        }),
        json!({"role": "tool", "content": "res_a"}),
        json!({"role": "tool", "content": [{"type": "text", "text": "res_b"}]}),
        json!({"role": "assistant", "content": "Done."}),
        json!({"role": "user", "content": "Thanks"}),
    ];
    let unlowered = with_slice_lowering_disabled(|| {
        ChatTemplateState::new(Some(minimax_tmpl.to_owned())).unwrap()
    });
    for add_gen in [false, true] {
        let mk = || ChatTemplateParams {
            add_generation_prompt: add_gen,
            ..Default::default()
        };
        let got = state.apply(&tool_conv, mk()).unwrap();
        let want = unlowered.apply(&tool_conv, mk()).unwrap();
        assert_eq!(got, want, "minimax_m2 parity mismatch add_gen={add_gen}");
        assert!(
            got.contains("<response>res_a") && got.contains("res_b"),
            "minimax_m2 tool branch must execute: {got}"
        );
    }

    // Multi-loop pattern (pre-scan + tool-scan + continuation-scan over one messages[1:] slice).
    let three_loop = "\
        {%- if messages[0]['role'] == 'system' -%}\
            {%- set loop_messages = messages[1:] -%}\
        {%- else -%}\
            {%- set loop_messages = messages -%}\
        {%- endif -%}\
        {%- set ns = namespace(last_user=-1) -%}\
        {%- for i in range(loop_messages | length) -%}\
            {%- if loop_messages[i]['role'] == 'user' -%}{%- set ns.last_user = i -%}{%- endif -%}\
        {%- endfor -%}\
        {%- for k in range(loop_messages | length) -%}\
            {%- if loop_messages[k]['role'] == 'tool' -%}T{{ k }}:{{ loop_messages[k - 1]['role'] }};{%- endif -%}\
        {%- endfor -%}\
        {%- for j in range(loop_messages | length) -%}\
            [{{ j }}:{{ loop_messages[j]['role'] }}:{{ j == ns.last_user }}]\
        {%- endfor -%}";
    assert_parses("three_loop_gemma_shape", three_loop);
    let st3 = ChatTemplateState::new(Some(three_loop.to_owned())).unwrap();
    let src3 = st3
        .env
        .as_ref()
        .unwrap()
        .get_template("chat")
        .unwrap()
        .source()
        .to_owned();
    assert!(
        src3.contains("(messages[1:] | list)"),
        "three-loop template must materialize messages[1:]: {src3}"
    );
    let st3_off = with_slice_lowering_disabled(|| {
        ChatTemplateState::new(Some(three_loop.to_owned())).unwrap()
    });
    let expected_three_loop =
        "T2:assistant;T3:tool;[0:user:False][1:assistant:False][2:tool:False][3:tool:False][4:assistant:False][5:user:True]";
    for (label, input) in [("sys", tool_conv.as_slice()), ("no_sys", &tool_conv[1..])] {
        let got = st3.apply(input, ChatTemplateParams::default()).unwrap();
        let want = st3_off.apply(input, ChatTemplateParams::default()).unwrap();
        assert_eq!(got, want, "three_loop {label} parity");
        assert_eq!(got, expected_three_loop, "three_loop {label} output");
    }
}

#[test]
fn ast_kinds_and_binding_targets_fail_closed() {
    let msgs = vec![
        json!({"role": "system", "content": "sys"}),
        json!({"role": "user", "content": "u1"}),
        json!({"role": "assistant", "content": "a1"}),
    ];

    let prefix = "{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}";
    let cases: &[(&str, String, bool)] = &[
        // --- Unsupported Stmt kinds and tuple rebindings ---
        ("stmt_block", format!("{prefix}{{% block b %}}|{{{{ v is sequence }}}}|{{{{ v }}}}{{% endblock %}}"), false),
        ("stmt_callblock_defaults", format!("{{%- macro m() -%}}{{{{ caller() }}}}{{%- endmacro -%}}{prefix}{{%- call(x=v) m() -%}}|{{{{ x is sequence }}}}{{%- endcall -%}}"), false),
        ("stmt_include_expr", format!("{prefix}{{% include ('t_' ~ (v is sequence)) %}}"), false),
        ("stmt_extends_expr", format!("{prefix}{{% extends ('t_' ~ (v is sequence)) %}}"), false),
        ("stmt_import_expr", format!("{prefix}{{% import ('t_' ~ (v is sequence)) as m %}}"), false),
        ("stmt_from_import_expr", format!("{prefix}{{% from ('t_' ~ (v is sequence)) import f %}}"), false),
        ("stmt_set_tuple_unpack", "{%- set a, messages = 1, 'abcdef' -%}{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i] }}{%- endfor -%}".to_owned(), false),
        ("stmt_set_nested_tuple", "{%- set a, (b, messages) = 1, (2, 'abcdef') -%}{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i] }}{%- endfor -%}".to_owned(), false),
        ("stmt_with_block", format!("{prefix}{{% with a = v %}}|{{{{ a is sequence }}}}{{% endwith %}}"), false),
        ("stmt_autoescape", format!("{prefix}{{% autoescape v is sequence %}}x{{% endautoescape %}}"), false),
        ("stmt_filter_block", format!("{prefix}{{% filter upper %}}|{{{{ v is sequence }}}}{{% endfilter %}}"), false),
        ("stmt_do", format!("{prefix}{{% do [v].count(v) %}}"), false),
        ("stmt_for_recursive", format!("{prefix}{{%- for m in [1] recursive -%}}{{{{ m }}}}{{%- endfor -%}}"), false),
        // --- Handled Stmt kinds reading/rebinding target ---
        ("stmt_setblock_body", format!("{prefix}{{%- set cap -%}}{{{{ v is sequence }}}}{{%- endset -%}}|{{{{ cap }}}}"), false),
        ("stmt_setblock_filter", format!("{prefix}{{%- set cap | default(v) -%}}x{{%- endset -%}}"), false),
        ("stmt_for_iter_wrapped", format!("{prefix}{{%- for x in [v] -%}}{{{{ x is sequence }}}}{{%- endfor -%}}"), false),
        ("stmt_for_filter_expr", format!("{prefix}{{%- for x in [1] if v is sequence -%}}{{{{ x }}}}{{%- endfor -%}}"), false),
        ("stmt_for_else_body", format!("{prefix}{{%- for x in [] -%}}{{%- else -%}}|{{{{ v is sequence }}}}{{%- endfor -%}}"), false),
        ("stmt_for_tuple_rebind", "{%- for a, messages in [[1, 'abcdef']] -%}{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i] }}{%- endfor -%}{%- endfor -%}".to_owned(), false),
        ("stmt_if_cond_reads_v", format!("{prefix}{{%- if v is sequence -%}}Y{{%- else -%}}N{{%- endif -%}}"), false),
        ("stmt_macro_default_reads_v", format!("{prefix}{{%- macro m(x=v) -%}}{{{{ x is sequence }}}}{{%- endmacro -%}}|{{{{ m() }}}}"), false),
        ("stmt_macro_named_messages", "{%- macro messages() -%}x{%- endmacro -%}{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i] }}{%- endfor -%}".to_owned(), false),
        ("stmt_macro_param_messages_shadows_toplevel_slice", "{%- macro f(messages) -%}{%- set s = messages[1:] -%}{%- for i in range(s | length) -%}{{ s[i] }}{%- endfor -%}{%- endmacro -%}{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}|{{ f('xyz') }}".to_owned(), false),
        ("stmt_slice_bound_in_loop_body", "{%- for _ in [0] -%}{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}{%- endfor -%}".to_owned(), false),
        ("bind_target_getattr", format!("{prefix}{{%- set v.x = 1 -%}}"), false),
        ("stmt_continue_break_valid", "{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{%- if i == 0 -%}{%- continue -%}{%- endif -%}{{ v[i]['role'] }}{%- break -%}{%- endfor -%}".to_owned(), true),
        // --- Every Expr and CallArg kind reading target ---
        ("expr_unary_not", format!("{prefix}|{{{{ not v }}}}"), false),
        ("expr_chained_compare", format!("{prefix}|{{{{ [] <= v <= [] }}}}"), false),
        ("expr_if_expr_cond", format!("{prefix}|{{{{ 1 if v is sequence else 0 }}}}"), false),
        ("expr_if_expr_indexed", format!("{prefix}|{{{{ (v if true else [])[0]['role'] }}}}"), false),
        ("expr_if_expr_false_branch", format!("{prefix}|{{{{ ([] if false else v) is sequence }}}}"), false),
        ("expr_getattr_method", format!("{prefix}|{{{{ v.count(1) }}}}"), false),
        ("expr_getitem_as_subscript", format!("{prefix}|{{{{ {{}}[v] }}}}"), false),
        ("expr_filter_with_args", format!("{prefix}|{{{{ v | length(bad=1) }}}}"), false),
        ("expr_call_pos", format!("{{%- macro f(a) -%}}{{{{ a is sequence }}}}{{%- endmacro -%}}{prefix}|{{{{ f(v) }}}}"), false),
        ("expr_call_kwarg", format!("{{%- macro f(a=0) -%}}{{{{ a is sequence }}}}{{%- endmacro -%}}{prefix}|{{{{ f(a=v) }}}}"), false),
        ("expr_call_kwarg_valid_twin", format!("{{%- macro f(a=0) -%}}{{{{ a }}}}{{%- endmacro -%}}{prefix}|{{{{ f(a=1) }}}}"), true),
        ("expr_call_pos_splat", format!("{{%- macro f(a, b) -%}}{{{{ a['role'] }}}}{{%- endmacro -%}}{prefix}|{{{{ f(*v) }}}}"), false),
        ("expr_call_kwarg_splat", format!("{{%- macro f(a=0) -%}}{{{{ a is sequence }}}}{{%- endmacro -%}}{prefix}|{{{{ f(**{{'a': v}}) }}}}"), false),
        ("expr_test_arg", format!("{prefix}|{{{{ [messages[1], messages[2]] is eq(v) }}}}"), false),
        ("expr_test_arg_valid_twin", format!("{prefix}|{{{{ 1 is eq(1) }}}}"), true),
        ("expr_list_literal", format!("{prefix}|{{{{ [v][0] is sequence }}}}"), false),
        ("expr_map_literal", format!("{prefix}|{{{{ {{'k': v}}['k'] is sequence }}}}"), false),
        ("expr_map_key", format!("{prefix}|{{{{ {{v: 1}} }}}}"), false),
    ];

    let (mut rewritten, mut untouched) = (0usize, 0usize);
    for (name, tmpl, expect_rewritten) in cases {
        assert_parses(name, tmpl);
        let did_rewrite = materialize_indexed_slices(tmpl).is_some();
        assert_eq!(
            did_rewrite, *expect_rewritten,
            "rewrite expectation on {name}"
        );
        let got = render_with(tmpl, &msgs, true);
        let want = render_with(tmpl, &msgs, false);
        assert_eq!(got, want, "parity mismatch on {name}");
        if did_rewrite {
            assert!(
                got.is_ok(),
                "{name}: rewritten case must render Ok: {got:?}"
            );
            let state = load_state(tmpl, true);
            let compiled = state
                .env
                .as_ref()
                .unwrap()
                .get_template("chat")
                .unwrap()
                .source()
                .to_owned();
            assert!(
                compiled.contains("| list)"),
                "{name}: compiled template fell back to unlowered source: {compiled}"
            );
            rewritten += 1;
        } else {
            untouched += 1;
        }
    }
    assert_eq!((rewritten, untouched), (3, 41));
}
