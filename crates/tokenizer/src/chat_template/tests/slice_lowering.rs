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

fn compiled_source(state: &ChatTemplateState) -> String {
    state
        .env
        .as_ref()
        .expect("loaded state must hold an environment")
        .get_template("chat")
        .expect("loaded state must hold 'chat' template")
        .source()
        .to_owned()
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

/// Loads `template` with slice lowering enabled and disabled, verifies independently of the
/// rewriter that the compiled source wraps exactly `expected_slices` with `(<slice> | list)` (or
/// adds no `| list)` wraps when `expected_slices` is empty) AND equals the proposed rewrite, and
/// returns those exact states so renders cannot silently hit a fallback.
fn load_verified_state(
    name: &str,
    template: &str,
    expected_slices: &[&str],
) -> (ChatTemplateState, ChatTemplateState) {
    let state_on = load_state(template, true);
    let state_off = load_state(template, false);
    let compiled_on = compiled_source(&state_on);
    let compiled_off = compiled_source(&state_off);
    let expect_rewritten = !expected_slices.is_empty();

    assert_eq!(
        compiled_on.matches("| list)").count(),
        compiled_off.matches("| list)").count() + expected_slices.len(),
        "{name}: compiled template must add exactly {} `| list)` materialization wrap(s)\ncompiled: {compiled_on}",
        expected_slices.len()
    );
    for &slice in expected_slices {
        let expected_added = expected_slices.iter().filter(|&&s| s == slice).count();
        let wrapped = format!("({slice} | list)");
        assert_eq!(
            compiled_on.matches(&wrapped).count(),
            compiled_off.matches(&wrapped).count() + expected_added,
            "{name}: compiled template must materialize `{slice}` as `{wrapped}`\ncompiled: {compiled_on}"
        );
    }

    let proposal = materialize_indexed_slices(&compiled_off);
    assert_eq!(
        proposal.is_some(),
        expect_rewritten,
        "rewrite expectation on {name}"
    );
    if let Some(ref rewritten) = proposal {
        assert_eq!(
            compiled_on, *rewritten,
            "{name}: compiled template fell back instead of using proposed slice rewrite"
        );
        assert_ne!(
            compiled_on, compiled_off,
            "{name}: lowered compiled source must differ from unlowered source"
        );
    } else {
        assert_eq!(
            compiled_on, compiled_off,
            "{name}: untouched template must compile identically to unlowered source"
        );
    }
    (state_on, state_off)
}

/// Renders `state_on` and `state_off` with `render_captured` and asserts that the bound variable
/// `var_name` is a materialized sequence (`ValueKind::Seq`) when lowered versus a lazy slice
/// (`ValueKind::Iterable`) when unlowered.
fn assert_bound_var_materialized(
    name: &str,
    state_on: &ChatTemplateState,
    state_off: &ChatTemplateState,
    var_name: &str,
    messages: &[serde_json::Value],
) {
    let ctx_msgs: Vec<Value> = messages.iter().map(json_to_value).collect();
    let cap_on = state_on
        .env
        .as_ref()
        .unwrap()
        .get_template("chat")
        .unwrap()
        .render_captured(minijinja::context!(messages => ctx_msgs.clone()))
        .unwrap_or_else(|e| panic!("{name}: lowered render_captured failed: {e}"));
    let cap_off = state_off
        .env
        .as_ref()
        .unwrap()
        .get_template("chat")
        .unwrap()
        .render_captured(minijinja::context!(messages => ctx_msgs))
        .unwrap_or_else(|e| panic!("{name}: unlowered render_captured failed: {e}"));
    assert_eq!(
        cap_on.output(),
        cap_off.output(),
        "{name}: render_captured parity"
    );
    let val_on = cap_on
        .state()
        .lookup(var_name)
        .unwrap_or_else(|| panic!("{name}: lowered state missing binding `{var_name}`"));
    let val_off = cap_off
        .state()
        .lookup(var_name)
        .unwrap_or_else(|| panic!("{name}: unlowered state missing binding `{var_name}`"));
    assert_eq!(
        val_off.kind(),
        ValueKind::Iterable,
        "{name}: unlowered `{var_name}` should be a lazy Iterable, got {:?}",
        val_off.kind()
    );
    assert_eq!(
        val_on.kind(),
        ValueKind::Seq,
        "{name}: lowered `{var_name}` must be a materialized Seq, got {:?}",
        val_on.kind()
    );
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

    // (name, template, expected_materialized_slices)
    let cases: &[(&str, &str, &[&str])] = &[
        ("01_string_sliced", "{%- set spare = messages[:1] -%}{%- set s = 'abcdef' -%}{%- set v = s[1:] -%}{%- for i in range(v | length) -%}{{ v[i] }}{%- endfor -%}", &[]),
        ("02_mapping_items_sliced", "{%- set spare = messages[:1] -%}{%- set m = {'a': 1, 'b': 2, 'c': 3} -%}{%- set v = (m.items() | list)[1:] -%}{%- for i in range(v | length) -%}{{ v[i][0] }}{%- endfor -%}", &[]),
        ("03_mapping_items_direct_slice", "{%- set spare = messages[:1] -%}{%- set m = {'a': 1, 'b': 2} -%}{%- set v = m.items()[1:] -%}{%- for i in range(v | length) -%}{{ v[i] }}{%- endfor -%}", &[]),
        ("04_undefined_sliced", "{%- set spare = messages[:1] -%}{%- set v = missing_var[1:] -%}{%- for i in range(v | length) -%}{{ v[i] }}{%- endfor -%}", &[]),
        ("05_messages_rebound_str", "{%- set messages = 'abcdef' -%}{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i] }}{%- endfor -%}", &[]),
        ("06_messages_rebound_list", "{%- set messages = [1, 2, 3] -%}{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i] }}{%- endfor -%}", &[]),
        ("07_messages_for_shadow", "{%- for messages in ['abc'] -%}{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i] }}{%- endfor -%}{%- endfor -%}", &[]),
        ("08_messages_macro_param", "{%- macro f(messages) -%}{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i] }}{%- endfor -%}{%- endmacro -%}{{ f('xyz') }}", &[]),
        ("09_messages_rebound_in_macro", "{%- macro f() -%}{%- set messages = 'xyz' -%}{{ messages[1:] }}{%- endmacro -%}{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}|{{ f() }}", &[]),
        ("10_messages_with_shadow", "{%- with messages = 'abcd' -%}{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i] }}{%- endfor -%}{%- endwith -%}", &[]),
        ("11_messages_setblock_shadow", "{%- set messages -%}abcd{%- endset -%}{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i] }}{%- endfor -%}", &[]),
        ("12_target_is_sequence", "{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}|{{ v is sequence }}", &[]),
        ("13_target_is_iterable", "{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}|{{ v is iterable }}", &[]),
        ("14_target_is_string", "{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}|{{ v is string }}", &[]),
        ("15_target_printed", "{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}|{{ v }}", &[]),
        ("16_target_compared_list_lit", "{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}|{{ v == [] }}", &[]),
        ("17_target_compared_messages", "{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}|{{ v == messages }}", &[]),
        ("18_target_concat", "{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}|{{ (v + []) | length }}", &[]),
        ("19_target_filter_tojson", "{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}|{{ v | tojson }}", &[]),
        ("20_target_filter_first", "{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}|{{ v | first }}", &[]),
        ("21_target_passed_to_macro", "{%- macro m(x) -%}{{ x is sequence }}{%- endmacro -%}{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}|{{ m(v) }}", &[]),
        ("22_target_stored_in_ns", "{%- set ns = namespace(x=none) -%}{%- set v = messages[1:] -%}{%- set ns.x = v -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}|{{ ns.x is sequence }}", &[]),
        ("23_slice_of_slice", "{%- set v = messages[1:] -%}{%- set w = v[1:] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}|{{ w | length }}", &[]),
        ("24_step_slice", "{%- set v = messages[1::2] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}", &[]),
        ("25_zero_step_error", "{%- set v = messages[::0] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}", &[]),
        ("26_negative_start_bound", "{%- set v = messages[-2:] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}", &[]),
        ("27_negative_stop_bound", "{%- set v = messages[:-1] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}", &[]),
        ("28_undefined_bound", "{%- set v = messages[undef_b:] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}", &[]),
        ("29_single_pass_only", "{%- set v = messages[1:] -%}{%- for m in v -%}{{ m['role'] }}{%- endfor -%}", &[]),
        ("30_reassigned_in_macro", "{%- macro f() -%}{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}{%- endmacro -%}{{ f() }}", &[]),
        ("31_debug_direct_call", "{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}|{{ debug() }}", &[]),
        ("32_debug_aliased_call", "{%- set v = messages[1:] -%}{%- set f = debug -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}|{{ f() }}", &[]),
        ("33_debug_as_macro_arg", "{%- macro m(fn) -%}{{ fn() }}{%- endmacro -%}{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}|{{ m(debug) }}", &[]),
        ("34_debug_in_for_iter", "{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}{%- for x in debug -%}{{ x }}{%- endfor -%}", &[]),
        ("35_debug_rebound", "{%- set debug = 1 -%}{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}", &[]),
        // --- Valid rewrites ---
        ("36_valid_tail_slice_len_before_after", "{%- set v = messages[1:] -%}{{ v | length }}|{%- for i in range(v | length) -%}{{ v[i]['role'] }},{%- endfor -%}|{{ v | length }}", &["messages[1:]"]),
        ("37_valid_bounded_slice", "{%- set v = messages[1:4] -%}{%- for i in range(v | length) -%}{{ v[i]['content'] }}{%- endfor -%}", &["messages[1:4]"]),
        ("38_valid_spaced_slice", "{%- set v = messages [ 1 : ] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}", &["messages [ 1 : ]"]),
        ("39_valid_conditional_alias", "{%- set v = messages -%}{%- if messages[0]['role'] == 'system' -%}{%- set v = messages[1:] -%}{%- endif -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}|{{ v[-1]['content'] }}|{%- for m in v -%}{{ m['role'] }}{%- endfor -%}", &["messages[1:]"]),
        ("40_unindexed_slice_overwritten_before_loop", "{%- set v = messages[1:] -%}{%- for m in v -%}{{ m['role'] }}{%- endfor -%}{%- set v = messages -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}", &[]),
        ("41_same_name_sibling_arms_both_slices_refused", "{%- if messages[0]['role'] == 'system' -%}{%- set v = messages[1:] -%}{%- else -%}{%- set v = messages[0:2] -%}{%- endif -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}", &[]),
        ("42_indexed_slice_then_reassigned_to_messages", "{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}{%- set v = messages -%}|{{ v | length }}", &[]),
        ("43_read_in_true_arm_reassign_in_false_arm", "{%- set v = messages[1:] -%}{%- if true -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}{%- else -%}{%- set v = messages -%}{%- endif -%}", &[]),
        ("44_reassign_in_true_arm_read_in_false_arm", "{%- set v = messages[1:] -%}{%- if false -%}{%- set v = messages -%}{%- else -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}{%- endif -%}", &[]),
        ("45_slice_in_true_arm_read_only_in_false_arm", "{%- set v = messages -%}{%- if add_generation_prompt -%}{%- set v = messages[1:] -%}{%- else -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}{%- endif -%}", &["messages[1:]"]),
        ("46_slice_created_and_killed_in_true_arm_before_loop", "{%- set v = messages -%}{%- if true -%}{%- set v = messages[1:] -%}{%- set v = messages -%}{%- endif -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}", &[]),
        ("47_slice_created_and_killed_in_false_arm_before_loop", "{%- set v = messages -%}{%- if false -%}{%- else -%}{%- set v = messages[1:] -%}{%- set v = messages -%}{%- endif -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}", &[]),
        ("48_reassign_in_both_arms_before_loop", "{%- set v = messages[1:] -%}{%- if true -%}{%- set v = messages -%}{%- else -%}{%- set v = messages -%}{%- endif -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}", &[]),
        ("49_for_body_set_does_not_rebind_outer_and_refuses", "{%- set v = messages[1:] -%}{%- for _ in [0] -%}{%- set v = messages -%}{%- endfor -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}", &[]),
        ("50_macro_body_set_does_not_rebind_outer_and_refuses", "{%- set v = messages[1:] -%}{%- macro m() -%}{%- set v = messages -%}{%- endmacro -%}{{ m() }}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}", &[]),
        ("51_const_subscript_inside_loop_not_rewritten", "{%- set v = messages[1:] -%}{%- for m in v -%}{{ v[0]['role'] }}{%- endfor -%}", &[]),
        ("52_for_body_set_inside_reading_loop_refused", "{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- set v = messages -%}{%- endfor -%}", &[]),
        ("53_macro_body_set_after_reading_loop_refused", "{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}{%- macro m() -%}{%- set v = messages -%}{%- endmacro -%}{{ m() }}", &[]),
        ("54_valid_if_true_slice_else_messages", "{%- if messages[0]['role'] == 'system' -%}{%- set v = messages[1:] -%}{%- else -%}{%- set v = messages -%}{%- endif -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}", &["messages[1:]"]),
        ("55_valid_if_elif_else_chain", "{%- if messages[0]['role'] == 'system' -%}{%- set v = messages[1:] -%}{%- elif messages[0]['role'] == 'tool' -%}{%- set w = messages[2:] -%}{%- else -%}{%- set v = messages -%}{%- endif -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}", &["messages[1:]"]),
        ("56_nested_if_after_intermediate_slice_refuses_middle", "{%- if false -%}{%- set a = messages[1:] -%}{%- else -%}{%- set b = messages[2:] -%}{%- if true -%}{%- set c = messages[1:] -%}{%- else -%}{%- set b = messages -%}{%- endif -%}{%- endif -%}{%- for i in range(b | length) -%}{{ b[i]['role'] }}{%- endfor -%}", &[]),
        ("57_macro_defined_before_set_indexes_slice", "{%- macro t() -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}{%- endmacro -%}{%- set v = messages[1:] -%}{{ t() }}", &["messages[1:]"]),
        ("58_overwrite_under_if_true_refused", "{%- set v = messages[1:] -%}{%- if true -%}{%- set v = messages -%}{%- endif -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}", &[]),
        ("59_default_slice_reset_in_else_refused", "{%- set v = messages[1:] -%}{%- if messages[0]['role'] == 'system' -%}{%- else -%}{%- set v = messages -%}{%- endif -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}", &[]),
        ("60_default_slice_reset_in_if_mirror_refused", "{%- set v = messages[1:] -%}{%- if messages[0]['role'] != 'system' -%}{%- set v = messages -%}{%- endif -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}", &[]),
        ("61_for_body_set_before_slice_refused", "{%- for _ in [0] -%}{%- set v = messages -%}{%- endfor -%}{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}", &[]),
        ("62_macro_body_set_before_slice_refused", "{%- macro m() -%}{%- set v = messages -%}{%- endmacro -%}{{ m() }}{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}", &[]),
        ("63_post_if_set_messages_after_true_arm_slice_refused", "{%- if messages[0]['role'] == 'system' -%}{%- set v = messages[1:] -%}{%- endif -%}{%- set v = messages -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}", &[]),
        ("64_post_if_else_empty_set_messages_after_slice_refused", "{%- if messages[0]['role'] == 'system' -%}{%- set v = messages[1:] -%}{%- else -%}{%- endif -%}{%- set v = messages -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}", &[]),
        ("65_valid_parenthesized_messages_receiver", "{%- set v = (messages)[1:] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}", &["(messages)[1:]"]),
        ("66_parenthesized_non_slice_index_refused", "{%- set v = (messages) [0] -%}{{ {'k': 1} }}", &[]),
        ("67_indexed_read_before_slice_binding_refused", "{%- set v = messages -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}{%- set v = messages[1:] -%}{%- for m in v -%}{{ m['role'] }}{%- endfor -%}", &[]),
        ("68_valid_slice_binding_before_indexed_read_mirror", "{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}{%- for m in v -%}{{ m['role'] }}{%- endfor -%}", &["messages[1:]"]),
        ("69_nested_if_after_intervening_slice_loses_outer_false_arm_refused", "{%- if messages[0]['role'] == 'system' -%}{%- set v = messages[1:] -%}{%- else -%}{%- set w = messages[:1] -%}{%- if true -%}{%- set x = messages[2:] -%}{%- else -%}{%- set v = messages -%}{%- endif -%}{%- endif -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}", &[]),
        ("70_paren_slice_in_true_arm_read_only_in_false_arm", "{%- set v = messages -%}{%- if add_generation_prompt -%}{%- set v = (messages)[1:] -%}{%- else -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}{%- endif -%}", &["(messages)[1:]"]),
    ];

    let (mut rewritten_ok, mut untouched_ok) = (0usize, 0usize);
    for &(name, tmpl, expected_slices) in cases {
        assert_parses(name, tmpl);
        let (state_on, state_off) = load_verified_state(name, tmpl, expected_slices);
        let got = state_on
            .apply(&msgs, ChatTemplateParams::default())
            .map_err(|e| e.to_string());
        let want = state_off
            .apply(&msgs, ChatTemplateParams::default())
            .map_err(|e| e.to_string());
        assert_eq!(got, want, "parity mismatch on {name}");
        if expected_slices.is_empty() {
            untouched_ok += 1;
        } else {
            assert!(
                got.is_ok(),
                "{name}: rewritten case must render Ok: {got:?}"
            );
            if matches!(
                name,
                "36_valid_tail_slice_len_before_after" | "37_valid_bounded_slice"
            ) {
                assert_bound_var_materialized(name, &state_on, &state_off, "v", &msgs);
            }
            rewritten_ok += 1;
        }
    }
    assert_eq!((rewritten_ok, untouched_ok), (11, 59));

    // Exercise both arms of the sibling-arm-only slice cases (45 and 70) so the rewritten true arm
    // executes at runtime as well as the false arm's loop.
    for &(name, tmpl, expect_rewritten) in &[cases[44], cases[69]] {
        let (state_on, state_off) = load_verified_state(name, tmpl, expect_rewritten);
        for (add_gen, expected) in [(true, ""), (false, "systemusertoolassistantuser")] {
            let make_params = || ChatTemplateParams {
                add_generation_prompt: add_gen,
                ..Default::default()
            };
            let got = state_on
                .apply(&msgs, make_params())
                .unwrap_or_else(|e| panic!("{name} add_generation_prompt={add_gen} lowered: {e}"));
            let want = state_off.apply(&msgs, make_params()).unwrap_or_else(|e| {
                panic!("{name} add_generation_prompt={add_gen} unlowered: {e}")
            });
            assert_eq!(got, want, "{name} add_generation_prompt={add_gen} parity");
            assert_eq!(
                got, expected,
                "{name} add_generation_prompt={add_gen} output"
            );
        }
    }

    // Exercise every branch arm of cases 39, 54, and 55 (if / elif / else).
    let no_sys = &msgs[1..];
    let tool_first = &msgs[2..];
    let assistant_first = &msgs[3..];
    for &(case_idx, arm_cases) in &[
        (
            38usize,
            [
                (
                    "sys",
                    msgs.as_slice(),
                    "usertoolassistantuser|u2|usertoolassistantuser",
                ),
                (
                    "no_sys",
                    no_sys,
                    "usertoolassistantuser|u2|usertoolassistantuser",
                ),
                (
                    "tool_first",
                    tool_first,
                    "toolassistantuser|u2|toolassistantuser",
                ),
            ]
            .as_slice(),
        ),
        (
            53usize,
            [
                ("sys", msgs.as_slice(), "usertoolassistantuser"),
                ("no_sys", no_sys, "usertoolassistantuser"),
                ("tool_first", tool_first, "toolassistantuser"),
            ]
            .as_slice(),
        ),
    ] {
        let (name, tmpl, expect_rewritten) = cases[case_idx];
        let (state_on, state_off) = load_verified_state(name, tmpl, expect_rewritten);
        for &(label, input, expected) in arm_cases {
            let got = state_on
                .apply(input, ChatTemplateParams::default())
                .unwrap_or_else(|e| panic!("{name} {label} lowered: {e}"));
            let want = state_off
                .apply(input, ChatTemplateParams::default())
                .unwrap_or_else(|e| panic!("{name} {label} unlowered: {e}"));
            assert_eq!(got, want, "{name} {label} parity");
            assert_eq!(got, expected, "{name} {label} output");
        }
    }
    let (name55, tmpl55, expect55) = cases[54];
    let (state55_on, state55_off) = load_verified_state(name55, tmpl55, expect55);
    for (label, input, expected) in [
        ("sys_if", msgs.as_slice(), "usertoolassistantuser"),
        ("user_else", no_sys, "usertoolassistantuser"),
        ("assistant_else", assistant_first, "assistantuser"),
    ] {
        let got = state55_on
            .apply(input, ChatTemplateParams::default())
            .unwrap_or_else(|e| panic!("{name55} {label} lowered: {e}"));
        let want = state55_off
            .apply(input, ChatTemplateParams::default())
            .unwrap_or_else(|e| panic!("{name55} {label} unlowered: {e}"));
        assert_eq!(got, want, "{name55} {label} parity");
        assert_eq!(got, expected, "{name55} {label} output");
    }
    let got55_elif_err = state55_on
        .apply(tool_first, ChatTemplateParams::default())
        .expect_err("case 55 elif arm leaves v undefined and must fail")
        .to_string();
    let want55_elif_err = state55_off
        .apply(tool_first, ChatTemplateParams::default())
        .expect_err("case 55 elif arm unlowered must fail")
        .to_string();
    assert_eq!(got55_elif_err, want55_elif_err, "{name55} elif parity");
    assert!(
        got55_elif_err.starts_with("Failed to render template: ")
            && got55_elif_err.contains("invalid operation")
            && got55_elif_err.contains("length")
            && got55_elif_err.contains("undefined"),
        "{name55} elif must fail with undefined-length render diagnostic, got: {got55_elif_err}"
    );
    let ctx_tool_first: Vec<Value> = tool_first.iter().map(json_to_value).collect();
    let raw55_elif_err = state55_on
        .env
        .as_ref()
        .unwrap()
        .get_template("chat")
        .unwrap()
        .render(minijinja::context!(messages => ctx_tool_first))
        .expect_err("case 55 elif raw render must fail on undefined v | length");
    assert_eq!(
        raw55_elif_err.kind(),
        ErrorKind::InvalidOperation,
        "{name55} elif expected InvalidOperation, got: {raw55_elif_err}"
    );

    // Exercise both the leading-system and non-system arms of cases 59, 60, and 69.
    for &(name, tmpl, expect_rewritten) in &[cases[58], cases[59]] {
        let (state_on, state_off) = load_verified_state(name, tmpl, expect_rewritten);
        for (label, input) in [("sys", msgs.as_slice()), ("no_sys", no_sys)] {
            let got = state_on
                .apply(input, ChatTemplateParams::default())
                .unwrap_or_else(|e| panic!("{name} {label} lowered: {e}"));
            let want = state_off
                .apply(input, ChatTemplateParams::default())
                .unwrap_or_else(|e| panic!("{name} {label} unlowered: {e}"));
            assert_eq!(got, want, "{name} {label} parity");
            assert_eq!(got, "usertoolassistantuser", "{name} {label} output");
        }
    }
    let (name69, tmpl69, expect69) = cases[68];
    let (state69_on, state69_off) = load_verified_state(name69, tmpl69, expect69);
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
    let (gen_state, gen_off) = load_verified_state("gen_overwrite", gen_overwrite, &[]);
    assert!(
        gen_state.original_source.is_none(),
        "generation-block overwrite must leave template unrewritten"
    );
    let gen_got = gen_state
        .apply(&msgs, ChatTemplateParams::default())
        .unwrap();
    let gen_want = gen_off.apply(&msgs, ChatTemplateParams::default()).unwrap();
    assert_eq!(gen_got, gen_want);
    assert_eq!(gen_got, "systemusertoolassistantuser");

    // Confirm `macro` defined before `set` compiles with `(messages[1:] | list)` and renders roles.
    let (pre_macro_name, pre_macro, pre_macro_slices) = cases[56];
    let (pre_macro_state, _) = load_verified_state(pre_macro_name, pre_macro, pre_macro_slices);
    assert_eq!(
        pre_macro_state
            .apply(&msgs, ChatTemplateParams::default())
            .unwrap(),
        "usertoolassistantuser"
    );

    // Confirm engine scoping on cases 49 & 50: inner `set` inside `for`/`macro` does not rebind
    // outer `v`, so rendered output keeps only `messages[1:]` (omitting `system`).
    for &(name, tmpl, expect_rewritten) in &[cases[48], cases[49]] {
        let (st_on, _) = load_verified_state(name, tmpl, expect_rewritten);
        assert_eq!(
            st_on.apply(&msgs, ChatTemplateParams::default()).unwrap(),
            "usertoolassistantuser",
            "{name} scoping output"
        );
    }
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

    let expected_grid_rewrite = |prefix: &str, bound: &str, loop_body: &str, tail: &str| -> bool {
        let prefix_ok = !prefix.contains("set messages")
            && !prefix.contains("(messages)")
            && !prefix.contains("with ");
        let bound_ok = bound
            .split_once(':')
            .filter(|(_, rest)| !rest.contains(':'))
            .is_some_and(|(start, stop)| {
                (start.is_empty() || start.parse::<u64>().is_ok())
                    && (stop.is_empty() || stop.parse::<u64>().is_ok())
            });
        let loop_ok = loop_body.contains("v[i]");
        let tail_ok = !tail.contains("debug")
            && (!tail.contains(" v") || tail == "|{{ v | length }}" || tail == "|{{ v[-1] }}");
        prefix_ok && bound_ok && loop_ok && tail_ok
    };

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
                    let label = format!("slice_grid#{total}");
                    assert_parses(&label, &buf);
                    let expect_rewritten = expected_grid_rewrite(prefix, bound, loop_body, tail);
                    let slice_expr = format!("messages[{bound}]");
                    let slice_ref = slice_expr.as_str();
                    let expected_slices: &[&str] = if expect_rewritten {
                        std::slice::from_ref(&slice_ref)
                    } else {
                        &[]
                    };
                    let (state_on, state_off) = load_verified_state(&label, &buf, expected_slices);
                    if expect_rewritten {
                        rewritten += 1;
                    }
                    let got = state_on
                        .apply(&msgs, ChatTemplateParams::default())
                        .map_err(|e| e.to_string());
                    let want = state_off
                        .apply(&msgs, ChatTemplateParams::default())
                        .map_err(|e| e.to_string());
                    assert_eq!(got, want, "{label}: {buf}");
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
                        if expect_rewritten {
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

    let msgs = vec![
        json!({"role": "system", "content": "s"}),
        json!({"role": "user", "content": "u"}),
        json!({"role": "assistant", "content": "a"}),
    ];

    let slice_body =
        "{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i]['content'] }}{%- endfor -%}";
    let think_concat = format!(
        "{slice_body}{{%- if add_generation_prompt -%}}{{{{ '<think>' ~ '\\n' }}}}{{%- endif -%}}"
    );
    let think_literal = format!("{slice_body}<think>\n");
    let plain = slice_body.to_owned();
    for (name, tmpl, expect_think, expected_no_gen, expected_gen) in [
        ("think_concat", &think_concat, true, "ua", "ua<think>\n"),
        (
            "think_literal",
            &think_literal,
            true,
            "ua<think>",
            "ua<think>",
        ),
        ("plain", &plain, false, "ua", "ua"),
    ] {
        assert_parses(name, tmpl);
        let (state_on, state_off) = load_verified_state(name, tmpl, &["messages[1:]"]);
        assert_eq!(
            state_on.prefill_opens_think_block, expect_think,
            "{name}: prefill_opens_think_block expectation"
        );
        assert_eq!(
            state_on.prefill_opens_think_block, state_off.prefill_opens_think_block,
            "{name}: prefill_opens_think_block must match unlowered"
        );
        for (add_gen, expected) in [(false, expected_no_gen), (true, expected_gen)] {
            let mk = || ChatTemplateParams {
                add_generation_prompt: add_gen,
                ..Default::default()
            };
            let got = state_on.apply(&msgs, mk()).unwrap();
            let want = state_off.apply(&msgs, mk()).unwrap();
            assert_eq!(got, want, "{name} add_gen={add_gen} parity");
            assert_eq!(got, expected, "{name} add_gen={add_gen} output");
        }
    }

    let both = "{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ '<ctl>' ~ '[' ~ v[i]['role'] ~ ']' }}{%- endfor -%}";
    assert_parses("emit_split_and_slice_lower", both);
    let (mut state, mut unlowered_state) =
        load_verified_state("emit_split_and_slice_lower", both, &["messages[1:]"]);
    let both_expected_src = compiled_source(&state);
    assert!(
        both_expected_src.contains("__smg_cat")
            && both_expected_src.contains("(messages[1:] | list)"),
        "ChatTemplateState::new must apply both emit_split and slice lowering: {both_expected_src}"
    );

    let got = state.apply(&msgs, ChatTemplateParams::default()).unwrap();
    let want = unlowered_state
        .apply(&msgs, ChatTemplateParams::default())
        .unwrap();
    assert_eq!(got, want);
    assert_eq!(got, "<ctl>[user]<ctl>[assistant]");

    let specs = [crate::native::Added::plain("<ctl>".to_owned(), 1)];
    let controls = AddedTokens::build(&specs).unwrap().unwrap();
    state.mark_controls(&controls).unwrap();
    with_slice_lowering_disabled(|| unlowered_state.mark_controls(&controls).unwrap());
    let marked_src = compiled_source(&state);
    let unlowered_marked_src = compiled_source(&unlowered_state);
    let marked_proposal = materialize_indexed_slices(&unlowered_marked_src)
        .expect("mark_controls unlowered source must propose slice rewrite");
    assert_eq!(
        marked_src, marked_proposal,
        "mark_controls must compile exact emit_split + slice rewrite"
    );
    assert_ne!(
        marked_src, unlowered_marked_src,
        "mark_controls lowered source must differ from unlowered source"
    );
    assert!(
        marked_src.contains("__smg_cat") && marked_src.contains("(messages[1:] | list)"),
        "mark_controls must keep both emit_split and slice lowering: {marked_src}"
    );
    let marked_got = state.apply(&msgs, ChatTemplateParams::default()).unwrap();
    let marked_want = unlowered_state
        .apply(&msgs, ChatTemplateParams::default())
        .unwrap();
    assert_eq!(marked_got, marked_want);
    assert_eq!(
        marked_got,
        "\u{fdd0}<ctl>\u{fdd1}[user]\u{fdd0}<ctl>\u{fdd1}[assistant]"
    );

    state.set(both.to_owned()).unwrap();
    with_slice_lowering_disabled(|| unlowered_state.set(both.to_owned()).unwrap());
    assert_eq!(
        compiled_source(&state),
        both_expected_src,
        "ChatTemplateState::set must keep exact emit_split + slice rewrite"
    );
    assert_ne!(
        compiled_source(&state),
        compiled_source(&unlowered_state),
        "ChatTemplateState::set lowered source must differ from unlowered source"
    );
    let set_got = state.apply(&msgs, ChatTemplateParams::default()).unwrap();
    let set_want = unlowered_state
        .apply(&msgs, ChatTemplateParams::default())
        .unwrap();
    assert_eq!(set_got, set_want);
    assert_eq!(set_got, "<ctl>[user]<ctl>[assistant]");

    let proc_env = build_environment(both.to_owned()).unwrap();
    let proc_env_off = with_slice_lowering_disabled(|| build_environment(both.to_owned()).unwrap());
    let src_proc = proc_env.get_template("chat").unwrap().source().to_owned();
    let src_proc_off = proc_env_off
        .get_template("chat")
        .unwrap()
        .source()
        .to_owned();
    assert_eq!(
        src_proc, both_expected_src,
        "build_environment must keep exact emit_split + slice rewrite"
    );
    assert_ne!(
        src_proc, src_proc_off,
        "build_environment lowered source must differ from unlowered source"
    );
    let ctx_msgs: Vec<Value> = msgs.iter().map(json_to_value).collect();
    let proc_got = proc_env
        .get_template("chat")
        .unwrap()
        .render(minijinja::context!(messages => ctx_msgs.clone()))
        .unwrap();
    let proc_want = proc_env_off
        .get_template("chat")
        .unwrap()
        .render(minijinja::context!(messages => ctx_msgs))
        .unwrap();
    assert_eq!(proc_got, proc_want);
    assert_eq!(proc_got, "<ctl>[user]<ctl>[assistant]");

    // emit_split changes byte offsets (-8 B) before messages[1:]; slice lowering must re-parse emit_src.
    let emit_before_slice = "{{ '<<' ~ 'a' ~ 'b' ~ messages[0]['role'] ~ '>>' }}{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}";
    assert_parses("emit_before_slice", emit_before_slice);
    let (ebs_state, ebs_off) =
        load_verified_state("emit_before_slice", emit_before_slice, &["messages[1:]"]);
    assert!(
        compiled_source(&ebs_state).contains("__smg_cat")
            && compiled_source(&ebs_state).contains("(messages[1:] | list)"),
        "emit_before_slice must keep both emit_split and slice lowering: {}",
        compiled_source(&ebs_state)
    );
    let ebs_got = ebs_state
        .apply(&msgs, ChatTemplateParams::default())
        .unwrap();
    let ebs_want = ebs_off.apply(&msgs, ChatTemplateParams::default()).unwrap();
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
        let (state_new, state_off) = load_verified_state(label, &tmpl, &["messages[1:]"]);
        let expected_src = compiled_source(&state_new);
        let unlowered = state_off
            .apply(&msgs, ChatTemplateParams::default())
            .map_err(|e| e.to_string());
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
        assert_eq!(
            compiled_source(&state_set),
            expected_src,
            "{label}: ChatTemplateState::set must compile proposed slice rewrite"
        );
        let got_set = state_set
            .apply(&msgs, ChatTemplateParams::default())
            .map_err(|e| e.to_string());
        assert_eq!(
            got_set, unlowered,
            "{label}: ChatTemplateState::set mismatch"
        );

        let env = build_environment(tmpl.clone()).unwrap();
        assert_eq!(
            env.get_template("chat").unwrap().source(),
            expected_src,
            "{label}: build_environment must compile proposed slice rewrite"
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

    let (state, unlowered) =
        load_verified_state("minimax_m2_fixture", minimax_tmpl, &["messages[1:]"]);
    let compiled = compiled_source(&state);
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
    let (st3, st3_off) =
        load_verified_state("three_loop_gemma_shape", three_loop, &["messages[1:]"]);
    assert_bound_var_materialized(
        "three_loop_gemma_shape",
        &st3,
        &st3_off,
        "loop_messages",
        &tool_conv,
    );
    assert!(
        compiled_source(&st3).contains("(messages[1:] | list)"),
        "three-loop template must materialize messages[1:]: {}",
        compiled_source(&st3)
    );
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
        let expected_slices: &[&str] = if *expect_rewritten {
            &["messages[1:]"]
        } else {
            &[]
        };
        let (state_on, state_off) = load_verified_state(name, tmpl, expected_slices);
        let got = state_on
            .apply(&msgs, ChatTemplateParams::default())
            .map_err(|e| e.to_string());
        let want = state_off
            .apply(&msgs, ChatTemplateParams::default())
            .map_err(|e| e.to_string());
        assert_eq!(got, want, "parity mismatch on {name}");
        if *expect_rewritten {
            assert!(
                got.is_ok(),
                "{name}: rewritten case must render Ok: {got:?}"
            );
            rewritten += 1;
        } else {
            untouched += 1;
        }
    }
    assert_eq!((rewritten, untouched), (3, 41));
}

#[test]
fn compile_failure_fallback_uses_original_and_omits_emit_split_filter() {
    let msgs = [
        json!({"role": "system", "content": "sys"}),
        json!({"role": "user", "content": "u1"}),
        json!({"role": "assistant", "content": "a1"}),
    ];
    let ctx_msgs: Vec<Value> = msgs.iter().map(json_to_value).collect();
    let bad_rewrite = "{%- set v = (messages[1:] | list -%}";

    let valid_is_filter = "{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}|{{ '__smg_cat' is filter }}";
    assert_parses("fallback_valid_is_filter", valid_is_filter);

    // Positive control: when a lowered source with emit_split=true compiles, that lowered source
    // is what gets compiled and __smg_cat IS registered.
    let lowered_is_filter = valid_is_filter.replace("messages[1:]", "(messages[1:] | list)");
    assert_ne!(lowered_is_filter, valid_is_filter);
    let compiled_env = build_environment_with_lowered(
        valid_is_filter.to_owned(),
        Some((lowered_is_filter.clone(), true)),
    )
    .expect("valid lowered template with emit_split=true must compile");
    let compiled_tmpl = compiled_env.get_template("chat").unwrap();
    assert_eq!(
        compiled_tmpl.source(),
        lowered_is_filter,
        "positive control must compile the lowered source, not fall back to original"
    );
    assert_eq!(
        compiled_tmpl
            .render(minijinja::context!(messages => ctx_msgs.clone()))
            .unwrap(),
        "userassistant|True"
    );

    // Fallback path: malformed rewrite with emit_split=true must fall back to the original
    // template, render it cleanly, and NOT register the lowered-only __smg_cat filter.
    let fallback_env = build_environment_with_lowered(
        valid_is_filter.to_owned(),
        Some((bad_rewrite.to_owned(), true)),
    )
    .expect("compile failure in lowered source must fall back to valid original");
    let fallback_tmpl = fallback_env.get_template("chat").unwrap();
    assert_eq!(
        fallback_tmpl.source(),
        valid_is_filter,
        "fallback must compile the original template source"
    );
    assert_eq!(
        fallback_tmpl
            .render(minijinja::context!(messages => ctx_msgs.clone()))
            .unwrap(),
        "userassistant|False",
        "fallback must render original template without registering __smg_cat"
    );

    // Also verify invoking __smg_cat directly fails with UnknownFilter on the fallback environment.
    let valid_direct = "{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}|{{ 'hi' | __smg_cat }}";
    assert_parses("fallback_valid_direct", valid_direct);
    let direct_fallback = build_environment_with_lowered(
        valid_direct.to_owned(),
        Some((bad_rewrite.to_owned(), true)),
    )
    .expect("compile failure in lowered source must still load valid original");
    let direct_tmpl = direct_fallback.get_template("chat").unwrap();
    assert_eq!(direct_tmpl.source(), valid_direct);
    let err = direct_tmpl
        .render(minijinja::context!(messages => ctx_msgs))
        .expect_err("fallback must not register __smg_cat filter");
    assert_eq!(
        err.kind(),
        ErrorKind::UnknownFilter,
        "expected UnknownFilter on fallback render, got: {err}"
    );
    assert!(
        err.to_string().contains("__smg_cat"),
        "expected __smg_cat in error diagnostic, got: {err}"
    );
}
