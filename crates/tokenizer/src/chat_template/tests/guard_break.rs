//! Soundness, look-alike, fixture, and differential tests for load-time pure
//! stop-flag guard-loop `{% break %}` insertion.

use std::collections::HashMap;

use minijinja::{
    machinery::{parse, WhitespaceConfig},
    syntax::SyntaxConfig,
};
use serde_json::json;

use super::{
    lower::{lower_template, take_ast_walks, with_slice_lowering_disabled},
    *,
};
use crate::chat_template::{
    emit_split::with_emit_split_disabled,
    guard_break::test_hooks::{
        take_guard_break_splices, with_guard_break_disabled, with_lowering_disabled,
    },
};

#[derive(Clone, Copy)]
enum LowerMode {
    All,
    NoGuardBreak,
    NoAstLowering,
}

fn assert_parses(name: &str, tmpl: &str) {
    assert!(
        parse(tmpl, "chat", SyntaxConfig, WhitespaceConfig::default()).is_ok(),
        "test template {name} failed to parse: {tmpl}"
    );
}

fn compiled_source(st: &ChatTemplateState) -> String {
    st.env
        .as_ref()
        .expect("compiled env")
        .get_template("chat")
        .expect("chat template")
        .source()
        .to_owned()
}

fn render_state(
    template: &str,
    messages: &[serde_json::Value],
    mode: LowerMode,
) -> Result<String, String> {
    let build = || ChatTemplateState::new(Some(template.to_owned()));
    let state = match mode {
        LowerMode::All => build(),
        LowerMode::NoGuardBreak => with_guard_break_disabled(build),
        LowerMode::NoAstLowering => with_lowering_disabled(build),
    }
    .map_err(|e| e.to_string())?;
    state
        .apply(messages, ChatTemplateParams::default())
        .map_err(|e| e.to_string())
}

fn case_by_name<'a>(cases: &'a [(&str, String, usize)], target: &str) -> &'a str {
    cases
        .iter()
        .find(|(name, _, _)| *name == target)
        .map(|(_, tmpl, _)| tmpl.as_str())
        .unwrap_or_else(|| panic!("missing test case {target}"))
}

#[test]
fn guard_loop_look_alikes_match_unlowered_bytes_and_errors() {
    let msgs = vec![
        json!({"role": "system", "content": "sys"}),
        json!({"role": "user", "content": "u1"}),
        json!({"role": "tool", "content": "t1"}),
        json!({"role": "assistant", "content": "a1"}),
        json!({"role": "user", "content": "u2"}),
    ];

    let valid_guard = "{%- set ns = namespace(found=false, role='') -%}{%- for j in range(messages | length) -%}{%- if not ns.found -%}{%- if messages[j]['role'] == 'tool' -%}{%- set ns.role = messages[j]['role'] -%}{%- set ns.found = true -%}{%- endif -%}{%- endif -%}{%- endfor -%}{{ ns.role }}";

    // (name, template, expected_break_count)
    let cases: &[(&str, String, usize)] = &[
        // --- Output, whitespace, side effects, and loop-control observers ---
        ("01_output_after_guard", "{%- set ns = namespace(found=false) -%}{%- for j in range(messages | length) -%}{%- if not ns.found -%}{%- if messages[j]['role'] == 'tool' -%}{%- set ns.found = true -%}{%- endif -%}{%- endif -%}.{%- endfor -%}".into(), 0),
        ("02_raw_space_in_loop", "{%- set ns = namespace(found=false) -%}{% for j in range(messages | length) %} {% if not ns.found %}{%- if messages[j]['role'] == 'tool' -%}{%- set ns.found = true -%}{%- endif -%}{%- endif -%}{% endfor %}".into(), 0),
        ("03_second_ns_write_outside", "{%- set ns = namespace(found=false, n=0) -%}{%- for j in range(messages | length) -%}{%- set ns.n = ns.n + 1 -%}{%- if not ns.found -%}{%- if messages[j]['role'] == 'tool' -%}{%- set ns.found = true -%}{%- endif -%}{%- endif -%}{%- endfor -%}{{ ns.n }}".into(), 0),
        ("04_flag_flipped_back", "{%- set ns = namespace(found=false, hits=0) -%}{%- for j in range(messages | length) -%}{%- if not ns.found -%}{%- set ns.found = true -%}{%- set ns.hits = ns.hits + 1 -%}{%- set ns.found = false -%}{%- endif -%}{%- endfor -%}{{ ns.hits }}".into(), 0),
        ("05_emit_after_flip", "{%- set ns = namespace(found=false) -%}{%- for j in range(messages | length) -%}{%- if not ns.found -%}{%- set ns.found = true -%}{{ j }}{%- endif -%}{%- endfor -%}".into(), 0),
        ("06_for_else_empty", "{%- set ns = namespace(found=false) -%}{%- for j in range(0) -%}{%- if not ns.found -%}{%- set ns.found = true -%}{%- endif -%}{%- else -%}empty{%- endfor -%}".into(), 0),
        ("07_for_if_filter_raises_late", "{%- set ns = namespace(found=false) -%}{%- for j in range(5) if (1 / (j - 3)) != 0 -%}{%- if not ns.found -%}{%- set ns.found = true -%}{%- endif -%}{%- endfor -%}".into(), 0),
        ("08_loop_last_in_body", "{%- set ns = namespace(found=false, last=false) -%}{%- for j in range(messages | length) -%}{%- if not ns.found -%}{%- if messages[j]['role'] == 'tool' -%}{%- set ns.last = loop.last -%}{%- set ns.found = true -%}{%- endif -%}{%- endif -%}{%- endfor -%}{{ ns.last }}".into(), 0),
        ("09_loop_length_in_body", "{%- set ns = namespace(found=false, len=0) -%}{%- for j in range(messages | length) -%}{%- if not ns.found -%}{%- if messages[j]['role'] == 'tool' -%}{%- set ns.len = loop.length -%}{%- set ns.found = true -%}{%- endif -%}{%- endif -%}{%- endfor -%}{{ ns.len }}".into(), 0),
        ("10_loop_revindex_in_body", "{%- set ns = namespace(found=false, r=0) -%}{%- for j in range(messages | length) -%}{%- if not ns.found -%}{%- set ns.r = loop.revindex -%}{%- set ns.found = true -%}{%- endif -%}{%- endfor -%}{{ ns.r }}".into(), 0),
        ("11_loop_revindex0_in_body", "{%- set ns = namespace(found=false, r=0) -%}{%- if true -%}{%- for j in range(messages | length) -%}{%- if not ns.found -%}{%- set ns.r = loop.revindex0 -%}{%- set ns.found = true -%}{%- endif -%}{%- endfor -%}{%- endif -%}{{ ns.r }}".into(), 0),
        ("12_late_error_leading_set", "{%- set ns = namespace(found=false) -%}{%- for j in range(5) -%}{%- set bad = 1 / (j - 3) -%}{%- if not ns.found -%}{%- set ns.found = true -%}{%- endif -%}{%- endfor -%}".into(), 0),
        ("13_late_error_reversed_and", "{%- set ns = namespace(go=true) -%}{%- for j in range(5) -%}{%- if (1 / (j - 3)) != 0 and ns.go -%}{%- set ns.go = false -%}{%- endif -%}{%- endfor -%}".into(), 0),
        ("14_non_total_iterable", "{%- set items = [1, 2, 3] -%}{%- set ns = namespace(found=false) -%}{%- for x in items -%}{%- if not ns.found -%}{%- set ns.found = true -%}{%- endif -%}{%- endfor -%}{{ ns.found }}".into(), 0),
        ("15_late_raise_sibling", "{%- set ns = namespace(found=false) -%}{%- for j in range(5) -%}{%- if not ns.found -%}{%- set ns.found = true -%}{%- endif -%}{%- if j == 3 -%}{{ raise_exception('late') }}{%- endif -%}{%- endfor -%}".into(), 0),
        ("16_ns_rebound_non_namespace", "{%- set ns = {'found': false} -%}{%- for j in range(3) -%}{%- if not ns.found -%}{%- set ns.found = true -%}{%- endif -%}{%- endfor -%}".into(), 0),
        ("17_namespace_shadowed", "{%- macro namespace() -%}{%- endmacro -%}{%- set ns = namespace() -%}{%- for j in range(3) -%}{%- if not ns.found -%}{%- set ns.found = true -%}{%- endif -%}{%- endfor -%}".into(), 0),
        ("18_range_shadowed", "{%- set range = [1, 2] -%}{%- set ns = namespace(found=false) -%}{%- for j in range -%}{%- if not ns.found -%}{%- set ns.found = true -%}{%- endif -%}{%- endfor -%}".into(), 0),
        ("19_filter_block_fail_closed", format!("{{%- filter upper -%}}{valid_guard}{{%- endfilter -%}}"), 0),
        ("20_plain_tags_raw_newlines", "{% set ns = namespace(role='', found=false) %}\n{% for j in range(messages | length) %}\n{% if not ns.found %}\n{% if messages[j]['role'] == 'tool' %}\n{% set ns.role = messages[j]['role'] %}\n{% set ns.found = true %}\n{% endif %}\n{% endif %}\n{% endfor %}\n{{ ns.role }}".into(), 0),
        ("21_macro_called_twice_total_range", "{%- macro scan(n) -%}{%- set ns = namespace(hit=-1, found=false) -%}{%- for j in range(n) -%}{%- if not ns.found -%}{%- if j >= 2 -%}{%- set ns.hit = j -%}{%- set ns.found = true -%}{%- endif -%}{%- endif -%}{%- endfor -%}{{ ns.hit }}{%- endmacro -%}{{ scan(1) }}|{{ scan(5) }}".into(), 1),
        ("22_macro_param_iterable_not_total", "{%- macro scan(xs) -%}{%- set ns = namespace(hit=-1, found=false) -%}{%- for j in xs -%}{%- if not ns.found -%}{%- set ns.hit = j -%}{%- set ns.found = true -%}{%- endif -%}{%- endfor -%}{{ ns.hit }}{%- endmacro -%}{{ scan([7, 8]) }}|{{ scan([9]) }}".into(), 0),
        ("23_all_three_valid_guard_patterns", "{%- set a = namespace(r='', f=false) -%}{%- for j in range(messages | length) -%}{%- if not a.f -%}{%- if messages[j]['role'] == 'assistant' -%}{%- set a.r = messages[j]['content'] -%}{%- set a.f = true -%}{%- endif -%}{%- endif -%}{%- endfor -%}{%- set b = namespace(go=true, idx=-1) -%}{%- for m in messages[::-1] -%}{%- set idx = (messages | length - 1) - loop.index0 -%}{%- if b.go and m.role == 'user' -%}{%- set b.go = false -%}{%- set b.idx = idx -%}{%- endif -%}{%- endfor -%}{%- set c = namespace(stop=false) -%}{%- for k in range(messages | length) -%}{%- if c.stop -%}{%- elif messages[k]['role'] == 'assistant' -%}{%- set c.stop = true -%}{%- else -%}{{ messages[k]['role'] }},{%- endif -%}{%- endfor -%}|{{ a.r }}|{{ b.idx }}".into(), 3),
        ("24_valid_trimmed_twin_of_plain", valid_guard.to_owned(), 1),
        // --- `debug()`, output, arithmetic, flags, scope, and nested-loop observers ---
        ("25_debug_direct_aborts_guard_break", format!("{valid_guard}|{{{{ debug() }}}}"), 0),
        ("26_debug_alias_aborts_guard_break", format!("{{%- set f = debug -%}}{valid_guard}|{{{{ f() }}}}"), 0),
        ("27_debug_arg_aborts_guard_break", format!("{{%- macro m(fn) -%}}{{{{ fn() }}}}{{%- endmacro -%}}{valid_guard}|{{{{ m(debug) }}}}"), 0),
        ("28_debug_rebound_aborts_guard_break", format!("{{%- set debug = 1 -%}}{valid_guard}"), 0),
        ("28b_debug_getattr_aborts_guard_break", format!("{valid_guard}|{{{{ debug.x }}}}"), 0),
        ("29_valid_twin_no_debug", valid_guard.to_owned(), 1),
        ("30_output_before_guard", "{%- set ns = namespace(found=false) -%}{%- for j in range(messages | length) -%}.{%- if not ns.found -%}{%- set ns.found = true -%}{%- endif -%}{%- endfor -%}".into(), 0),
        ("31_elif_guard_nonempty_true_body", "{%- set ns = namespace(stop=false) -%}{%- for k in range(messages | length) -%}{%- if ns.stop -%}.{%- elif messages[k]['role'] == 'tool' -%}{%- set ns.stop = true -%}{%- endif -%}{%- endfor -%}".into(), 0),
        ("32_elif_guard_valid_twin", "{%- set ns = namespace(stop=false) -%}{%- for k in range(messages | length) -%}{%- if ns.stop -%}{%- elif messages[k]['role'] == 'tool' -%}{%- set ns.stop = true -%}{%- endif -%}{%- endfor -%}{{ ns.stop }}".into(), 1),
        ("33_raise_in_leading_set", "{%- set ns = namespace(found=false) -%}{%- for j in range(5) -%}{%- set x = raise_exception('boom') if j == 2 else j -%}{%- if not ns.found -%}{%- set ns.found = true -%}{%- endif -%}{%- endfor -%}".into(), 0),
        ("34_getitem_in_leading_set", "{%- set ns = namespace(found=false) -%}{%- for j in range(5) -%}{%- set x = messages[j]['role'] -%}{%- if not ns.found -%}{%- set ns.found = true -%}{%- endif -%}{%- endfor -%}".into(), 0),
        ("35_mod_in_leading_set", "{%- set ns = namespace(found=false) -%}{%- for j in range(5) -%}{%- set x = 10 % (j - 2) -%}{%- if not ns.found -%}{%- set ns.found = true -%}{%- endif -%}{%- endfor -%}".into(), 0),
        ("36_leading_bounded_index_valid_twin", "{%- set ns = namespace(found=false, out=-1) -%}{%- for j in range(messages | length) -%}{%- set rev = (messages | length - 1) - loop.index0 -%}{%- if not ns.found -%}{%- if j == 1 -%}{%- set ns.found = true -%}{%- set ns.out = rev -%}{%- endif -%}{%- endif -%}{%- endfor -%}{{ ns.out }}".into(), 1),
        ("37_other_ns_write_before_guard", "{%- set ns = namespace(found=false) -%}{%- set o = namespace(n=0) -%}{%- for j in range(messages | length) -%}{%- set o.n = o.n + 1 -%}{%- if not ns.found -%}{%- set ns.found = true -%}{%- endif -%}{%- endfor -%}{{ o.n }}".into(), 0),
        ("38_second_flag_write_site", "{%- set ns = namespace(found=false, hits=0) -%}{%- for j in range(messages | length) -%}{%- if not ns.found -%}{%- if j == 0 -%}{%- set ns.found = true -%}{%- endif -%}{%- if j == 0 -%}{%- set ns.found = false -%}{%- endif -%}{%- set ns.hits = ns.hits + 1 -%}{%- endif -%}{%- endfor -%}{{ ns.hits }}".into(), 0),
        ("39_second_flag_write_earlier_if", "{%- set ns = namespace(found=false) -%}{%- for j in range(messages | length) -%}{%- if not ns.found -%}{%- if j == 0 -%}{%- set ns.found = false -%}{%- endif -%}{%- if j == 1 -%}{%- set ns.found = true -%}{%- endif -%}{%- endif -%}{%- endfor -%}{{ ns.found }}".into(), 0),
        ("40_trailing_attr_set_calls_macro", "{%- set ns = namespace(found=false, v=0) -%}{%- macro sneaky() -%}{%- set ns.found = false -%}1{%- endmacro -%}{%- for j in range(5) -%}{%- if not ns.found -%}{%- set ns.found = true -%}{%- set ns.v = sneaky() -%}{%- endif -%}{%- endfor -%}{{ ns.found }}".into(), 0),
        ("41_trailing_attr_set_simple_twin", "{%- set ns = namespace(found=false, v=-1) -%}{%- for j in range(5) -%}{%- if not ns.found -%}{%- set ns.found = true -%}{%- set ns.v = j -%}{%- endif -%}{%- endfor -%}{{ ns.v }}".into(), 1),
        ("42_macro_in_loop_closure_leak_renders_0_vs_3_if_broken", "{%- set ns = namespace(found=false) -%}{%- set out = namespace(cb=none) -%}{%- for j in range(4) -%}{%- set idx = loop.index0 -%}{%- if not ns.found -%}{%- macro get_idx() -%}{{ idx }}{%- endmacro -%}{%- set out.cb = get_idx -%}{%- set ns.found = true -%}{%- endif -%}{%- endfor -%}{{ out.cb() }}".into(), 0),
        ("42b_macro_outside_loop_twin", "{%- macro fmt_idx(x) -%}{{ x }}{%- endmacro -%}{%- set ns = namespace(found=false, out=-1) -%}{%- for j in range(4) -%}{%- set idx = loop.index0 -%}{%- if not ns.found -%}{%- set ns.out = idx -%}{%- set ns.found = true -%}{%- endif -%}{%- endfor -%}{{ fmt_idx(ns.out) }}".into(), 1),
        ("43_ns_rebound_inside_loop", "{%- set ns = namespace(found=false) -%}{%- set cnt = namespace(n=0) -%}{%- for j in range(4) -%}{%- if not ns.found -%}{%- set cnt.n = cnt.n + 1 -%}{%- set ns = namespace(found=true) -%}{%- set ns.found = true -%}{%- endif -%}{%- endfor -%}{{ ns.found }}:{{ cnt.n }}".into(), 0),
        ("44_ns_aliased_to_other_var", "{%- set ns = namespace(found=false) -%}{%- set alias = ns -%}{%- for j in range(4) -%}{%- if not ns.found -%}{%- set ns.found = true -%}{%- set alias.found = false -%}{%- endif -%}{%- endfor -%}{{ ns.found }}".into(), 0),
        ("45_ns_passed_to_macro", "{%- macro flip(x) -%}{%- set x.found = false -%}{%- endmacro -%}{%- set ns = namespace(found=false) -%}{%- for j in range(4) -%}{%- if not ns.found -%}{{ flip(ns) }}{%- set ns.found = true -%}{%- endif -%}{%- endfor -%}{{ ns.found }}".into(), 0),
        ("46_ns_method_call_disqualifies", "{%- set ns = namespace(found=false) -%}{%- for j in range(4) -%}{%- if not ns.found -%}{%- set ns.found = true -%}{%- endif -%}{%- endfor -%}{{ ns.get('found') }}".into(), 0),
        ("47_for_else_nonempty_iter", "{%- set ns = namespace(found=false) -%}{%- for j in range(3) -%}{%- if not ns.found -%}{%- set ns.found = true -%}{%- endif -%}{%- else -%}none{%- endfor -%}{{ ns.found }}".into(), 0),
        ("48_loop_nextitem_in_body", "{%- set ns = namespace(found=false, nxt='') -%}{%- for j in range(messages | length) -%}{%- if not ns.found -%}{%- set ns.nxt = loop.nextitem -%}{%- set ns.found = true -%}{%- endif -%}{%- endfor -%}{{ ns.nxt }}".into(), 0),
        ("49_loop_previtem_in_body", "{%- set ns = namespace(found=false, prv='') -%}{%- for j in range(messages | length) -%}{%- if not ns.found -%}{%- set ns.prv = loop.previtem -%}{%- set ns.found = true -%}{%- endif -%}{%- endfor -%}{{ ns.prv }}".into(), 0),
        ("50_loop_cycle_call_in_body", "{%- set ns = namespace(found=false, c='') -%}{%- for j in range(messages | length) -%}{%- if not ns.found -%}{%- set ns.c = loop.cycle('a', 'b') -%}{%- set ns.found = true -%}{%- endif -%}{%- endfor -%}{{ ns.c }}".into(), 0),
        ("51_loop_changed_call_in_body", "{%- set ns = namespace(found=false, c=false) -%}{%- for j in range(messages | length) -%}{%- if not ns.found -%}{%- set ns.c = loop.changed(j) -%}{%- set ns.found = true -%}{%- endif -%}{%- endfor -%}{{ ns.c }}".into(), 0),
        ("52_loop_bare_var_in_body", "{%- set ns = namespace(found=false) -%}{%- for j in range(messages | length) -%}{%- if not ns.found -%}{{ loop }}{%- set ns.found = true -%}{%- endif -%}{%- endfor -%}".into(), 0),
        ("53_loop_index0_valid_twin", "{%- set ns = namespace(found=false, out=-1) -%}{%- for j in range(messages | length) -%}{%- if not ns.found -%}{%- if loop.index0 > 0 -%}{%- set ns.out = loop.index0 -%}{%- set ns.found = true -%}{%- endif -%}{%- endif -%}{%- endfor -%}{{ ns.out }}".into(), 1),
        ("54_nested_loop_last_does_not_taint_outer", "{%- set ns = namespace(found=false, out='') -%}{%- for j in range(messages | length) -%}{%- if not ns.found -%}{%- for c in [1, 2] -%}{%- if loop.last -%}{%- set ns.out = c -%}{%- endif -%}{%- endfor -%}{%- set ns.found = true -%}{%- endif -%}{%- endfor -%}{{ ns.out }}".into(), 1),
        ("55_nested_loop_else_outer_loop_last_taints", "{%- set ns = namespace(found=false, out=false) -%}{%- for j in range(messages | length) -%}{%- if not ns.found -%}{%- for c in [] -%}{%- else -%}{%- set ns.out = loop.last -%}{%- endfor -%}{%- set ns.found = true -%}{%- endif -%}{%- endfor -%}{{ ns.out }}".into(), 0),
        ("56_nested_loop_iter_outer_loop_last_taints", "{%- set ns = namespace(found=false) -%}{%- for j in range(messages | length) -%}{%- if not ns.found -%}{%- for c in [loop.last] -%}{{ c }}{%- endfor -%}{%- set ns.found = true -%}{%- endif -%}{%- endfor -%}".into(), 0),
        ("57_or_guard_short_circuit_wrong", "{%- set ns = namespace(go=true) -%}{%- for j in range(5) -%}{%- if ns.go or (1 / (j - 3)) != 0 -%}{%- set ns.go = false -%}{%- endif -%}{%- endfor -%}".into(), 0),
        ("58_multi_and_leftmost_flag_valid", "{%- set ns = namespace(go=true, idx=-1) -%}{%- for m in messages[::-1] -%}{%- set idx = (messages | length - 1) - loop.index0 -%}{%- if ns.go and m.role == 'user' and m.content is string and m.content != '' -%}{%- set ns.go = false -%}{%- set ns.idx = idx -%}{%- endif -%}{%- endfor -%}{{ ns.idx }}".into(), 1),
        ("59_multi_and_flag_not_leftmost", "{%- set ns = namespace(go=true) -%}{%- for j in range(5) -%}{%- if (1 / (j - 3)) != 0 and ns.go and j >= 0 -%}{%- set ns.go = false -%}{%- endif -%}{%- endfor -%}".into(), 0),
        ("60_non_terminal_flip_tail_after_if", "{%- set ns = namespace(found=false) -%}{%- for j in range(messages | length) -%}{%- if not ns.found -%}{%- if j == 1 -%}{%- set ns.found = true -%}{%- endif -%}{{ j }}{%- endif -%}{%- endfor -%}".into(), 0),
        ("61_for_tuple_target_slice", "{%- set ns = namespace(found=false) -%}{%- for a, b in messages[::-1] -%}{%- if not ns.found -%}{%- set ns.found = true -%}{%- endif -%}{%- endfor -%}".into(), 0),
        ("62_zero_step_messages_slice", "{%- set ns = namespace(found=false) -%}{%- for m in messages[::0] -%}{%- if not ns.found -%}{%- set ns.found = true -%}{%- endif -%}{%- endfor -%}".into(), 0),
        ("63_messages_rebound_disqualifies_iter", "{%- set messages = [1, 2, 3] -%}{%- set ns = namespace(found=false) -%}{%- for m in messages[::-1] -%}{%- if not ns.found -%}{%- set ns.found = true -%}{%- endif -%}{%- endfor -%}{{ ns.found }}".into(), 0),
        ("64_with_block_fail_closed", format!("{{%- with a = 1 -%}}{valid_guard}{{%- endwith -%}}"), 0),
        ("65_recursive_loop_fail_closed", format!("{valid_guard}{{%- for x in [1] recursive -%}}{{{{ x }}}}{{%- endfor -%}}"), 0),
        ("66_nested_if_nonempty_else_not_rewritten", "{%- set ns = namespace(found=false) -%}{%- for j in range(messages | length) -%}{%- if not ns.found -%}{%- if j == 1 -%}{%- set ns.found = true -%}{%- else -%}x{%- endif -%}{%- endif -%}{%- endfor -%}".into(), 0),
        // --- Loop-leak, integer-overflow, negated-and polarity, and rejected out-of-scope shapes ---
        ("67_nested_for_if_filter_leaks_outer_loop", "{%- set ns = namespace(found=false, lp=none) -%}{%- macro save(x) -%}{%- set _ = ns.found -%}{%- set ns.lp = x -%}true{%- endmacro -%}{%- for j in range(5) -%}{%- if not ns.found -%}{%- for c in [1] if save(loop) -%}{%- endfor -%}{%- set ns.found = true -%}{%- endif -%}{%- endfor -%}{{ ns.lp.index0 }}".into(), 0),
        ("68_nested_for_if_filter_reads_outer_loop_last", "{%- set ns = namespace(found=false) -%}{%- for j in range(5) -%}{%- if not ns.found -%}{%- for c in [1] if loop.last -%}{{ c }}{%- endfor -%}{%- set ns.found = true -%}{%- endif -%}{%- endfor -%}".into(), 0),
        ("69_leading_set_i128_max_overflow", "{%- set ns = namespace(found=false) -%}{%- for j in range(3) -%}{%- set idx = 170141183460469231731687303715884105727 + loop.index0 -%}{%- if not ns.found -%}{%- set ns.found = true -%}{%- endif -%}{%- endfor -%}".into(), 0),
        ("70_leading_set_i128_min_unary_neg_overflow", "{%- set ns = namespace(found=false) -%}{%- for j in range(3) -%}{%- set a = -170141183460469231731687303715884105727 - loop.index0 -%}{%- set b = -a -%}{%- if not ns.found -%}{%- set ns.found = true -%}{%- endif -%}{%- endfor -%}".into(), 0),
        ("71_leading_set_chained_doubling_rejected", "{%- set ns = namespace(found=false) -%}{%- for j in range(3) -%}{%- set a = 1000000000 -%}{%- set b = a + a -%}{%- if not ns.found -%}{%- set ns.found = true -%}{%- endif -%}{%- endfor -%}".into(), 0),
        ("72_leading_set_i64_const_rejected", "{%- set ns = namespace(found=false) -%}{%- for j in range(3) -%}{%- set idx = 5000000000 + loop.index0 -%}{%- if not ns.found -%}{%- set ns.found = true -%}{%- endif -%}{%- endfor -%}".into(), 0),
        ("73_leading_set_unary_neg_rejected", "{%- set ns = namespace(found=false) -%}{%- for j in range(3) -%}{%- set idx = -loop.index0 -%}{%- if not ns.found -%}{%- set ns.found = true -%}{%- endif -%}{%- endfor -%}".into(), 0),
        ("74_leading_set_depth3_expr_rejected", "{%- set ns = namespace(found=false) -%}{%- for j in range(3) -%}{%- set idx = ((messages | length - 1) - loop.index0) + 1 -%}{%- if not ns.found -%}{%- set ns.found = true -%}{%- endif -%}{%- endfor -%}".into(), 0),
        ("75_leading_set_two_sets_rejected", "{%- set ns = namespace(found=false) -%}{%- for j in range(3) -%}{%- set a = loop.index0 -%}{%- set b = messages | length -%}{%- if not ns.found -%}{%- set ns.found = true -%}{%- endif -%}{%- endfor -%}".into(), 0),
        ("76_leading_set_slice_alias_len_rejected", "{%- set sub = messages[1:] -%}{%- set ns = namespace(found=false) -%}{%- for j in range(3) -%}{%- set idx = sub | length - loop.index0 -%}{%- if not ns.found -%}{%- set ns.found = true -%}{%- endif -%}{%- endfor -%}".into(), 0),
        ("77_iter_bare_messages_rejected", "{%- set ns = namespace(found=false) -%}{%- for m in messages -%}{%- if not ns.found -%}{%- set ns.found = true -%}{%- endif -%}{%- endfor -%}{{ ns.found }}".into(), 0),
        ("78_iter_slice_alias_rejected", "{%- set sub = messages[1:] -%}{%- set ns = namespace(found=false) -%}{%- for m in sub -%}{%- if not ns.found -%}{%- set ns.found = true -%}{%- endif -%}{%- endfor -%}{{ ns.found }}".into(), 0),
        ("79_loop_index_rejected", "{%- set ns = namespace(found=false, out=0) -%}{%- for j in range(messages | length) -%}{%- if not ns.found -%}{%- set ns.out = loop.index -%}{%- set ns.found = true -%}{%- endif -%}{%- endfor -%}{{ ns.out }}".into(), 0),
        ("80_loop_first_rejected", "{%- set ns = namespace(found=false, out=false) -%}{%- for j in range(messages | length) -%}{%- if not ns.found -%}{%- set ns.out = loop.first -%}{%- set ns.found = true -%}{%- endif -%}{%- endfor -%}{{ ns.out }}".into(), 0),
        ("81_trailing_attr_set_binop_rejected", "{%- set ns = namespace(found=false, v=-1) -%}{%- for j in range(5) -%}{%- if not ns.found -%}{%- set ns.found = true -%}{%- set ns.v = j + 1 -%}{%- endif -%}{%- endfor -%}{{ ns.v }}".into(), 0),
        ("82_trailing_attr_set_const_valid", "{%- set ns = namespace(found=false, v=0) -%}{%- for j in range(5) -%}{%- if not ns.found -%}{%- set ns.found = true -%}{%- set ns.v = 42 -%}{%- endif -%}{%- endfor -%}{{ ns.v }}".into(), 1),
        ("83_plus_closer_skipped", "{%- set ns = namespace(found=false) -%}{%- for j in range(messages | length) -%}{%- if not ns.found -%}{%- set ns.found = true +%}{%- endif -%}{%- endfor -%}{{ ns.found }}".into(), 0),
        ("84_reversed_and_not_late_error", "{%- set ns = namespace(found=false) -%}{%- for j in range(5) -%}{%- if (1 / (j - 3)) != 0 and not ns.found -%}{%- set ns.found = true -%}{%- endif -%}{%- endfor -%}".into(), 0),
        ("85_not_flag_and_late_error_rejected", "{%- set ns = namespace(found=false) -%}{%- for j in range(5) -%}{%- if not ns.found and (1 / (j - 3)) != 0 -%}{%- set ns.found = true -%}{%- endif -%}{%- endfor -%}".into(), 0),
        ("86_raw_double_newline_without_dash", "{%- set ns = namespace(found=false) -%}{% for m in messages[::-1] %}\n\n{% if not ns.found %}{%- set ns.found = true -%}{% endif %}{% endfor %}".into(), 0),
        ("87_comment_tag_with_raw_space", "{%- set ns = namespace(found=false) -%}{% for j in range(3) %} {# c #} {% if not ns.found %}{%- set ns.found = true -%}{% endif %}{% endfor %}".into(), 0),
        ("88_nested_loop_bare_loop_in_body_taints_outer", "{%- set ns = namespace(found=false, lp=none) -%}{%- macro save(x) -%}{%- set _ = ns.found -%}{%- set ns.lp = x -%}1{%- endmacro -%}{%- for j in range(4) -%}{%- if not ns.found -%}{%- for c in [1] -%}{{ save(loop) }}{%- endfor -%}{%- set ns.found = true -%}{%- endif -%}{%- endfor -%}".into(), 0),
        ("89_loop_depth_in_body", "{%- set ns = namespace(found=false, d=0) -%}{%- for j in range(3) -%}{%- if not ns.found -%}{%- set ns.d = loop.depth -%}{%- set ns.found = true -%}{%- endif -%}{%- endfor -%}{{ ns.d }}".into(), 0),
        ("90_loop_depth0_in_body", "{%- set ns = namespace(found=false, d=0) -%}{%- for j in range(3) -%}{%- if not ns.found -%}{%- set ns.d = loop.depth0 -%}{%- set ns.found = true -%}{%- endif -%}{%- endfor -%}{{ ns.d }}".into(), 0),
        ("91_loop_subscript_in_body", "{%- set ns = namespace(found=false, x=0) -%}{%- for j in range(3) -%}{%- if not ns.found -%}{%- set ns.x = loop['last'] -%}{%- set ns.found = true -%}{%- endif -%}{%- endfor -%}{{ ns.x }}".into(), 0),
        ("92_leading_set_const_only_valid", "{%- set ns = namespace(found=false, x=-1) -%}{%- for j in range(3) -%}{%- set k = 7 -%}{%- if not ns.found -%}{%- set ns.found = true -%}{%- set ns.x = k -%}{%- endif -%}{%- endfor -%}{{ ns.x }}".into(), 1),
        ("93_leading_set_messages_len_plus_small_valid", "{%- set ns = namespace(found=false, x=-1) -%}{%- for j in range(3) -%}{%- set k = messages | length + 1 -%}{%- if not ns.found -%}{%- set ns.found = true -%}{%- set ns.x = k -%}{%- endif -%}{%- endfor -%}{{ ns.x }}".into(), 1),
        ("94_leading_set_undef_var_rejected", "{%- set ns = namespace(found=false) -%}{%- for j in range(3) -%}{%- set k = undef_v + 1 -%}{%- if not ns.found -%}{%- set ns.found = true -%}{%- endif -%}{%- endfor -%}".into(), 0),
        ("95_leading_set_mul_rejected", "{%- set ns = namespace(found=false) -%}{%- for j in range(3) -%}{%- set k = loop.index0 * 2 -%}{%- if not ns.found -%}{%- set ns.found = true -%}{%- endif -%}{%- endfor -%}".into(), 0),
        ("96_leading_set_floordiv_rejected", "{%- set ns = namespace(found=false) -%}{%- for j in range(3) -%}{%- set k = 10 // (loop.index0 - 2) -%}{%- if not ns.found -%}{%- set ns.found = true -%}{%- endif -%}{%- endfor -%}".into(), 0),
        ("97_leading_set_attr_target_rejected", "{%- set ns = namespace(found=false, k=0) -%}{%- for j in range(3) -%}{%- set ns.k = loop.index0 -%}{%- if not ns.found -%}{%- set ns.found = true -%}{%- endif -%}{%- endfor -%}{{ ns.k }}".into(), 0),
        ("98_trailing_set_local_rejected", "{%- set ns = namespace(found=false) -%}{%- for j in range(3) -%}{%- if not ns.found -%}{%- set ns.found = true -%}{%- set x = 1 -%}{%- endif -%}{%- endfor -%}".into(), 0),
        ("99_trailing_set_other_ns_rejected", "{%- set ns = namespace(found=false) -%}{%- set o = namespace(v=0) -%}{%- for j in range(3) -%}{%- if not ns.found -%}{%- set ns.found = true -%}{%- set o.v = j -%}{%- endif -%}{%- endfor -%}{{ o.v }}".into(), 0),
        ("100_flag_set_to_int_rejected", "{%- set ns = namespace(found=0) -%}{%- for j in range(3) -%}{%- if not ns.found -%}{%- set ns.found = 1 -%}{%- endif -%}{%- endfor -%}{{ ns.found }}".into(), 0),
        ("101_flag_set_to_wrong_polarity_rejected", "{%- set ns = namespace(found=false) -%}{%- for j in range(3) -%}{%- if not ns.found -%}{%- set ns.found = false -%}{%- endif -%}{%- endfor -%}{{ ns.found }}".into(), 0),
        ("102_sc_and_wrong_polarity_rejected", "{%- set ns = namespace(go=true) -%}{%- for j in range(3) -%}{%- if ns.go and j >= 0 -%}{%- set ns.go = true -%}{%- endif -%}{%- endfor -%}{{ ns.go }}".into(), 0),
        ("103_elif_guard_wrong_polarity_rejected", "{%- set ns = namespace(stop=false) -%}{%- for j in range(3) -%}{%- if ns.stop -%}{%- elif j >= 0 -%}{%- set ns.stop = false -%}{%- endif -%}{%- endfor -%}{{ ns.stop }}".into(), 0),
        ("104_conditional_ns_init_unexecuted_raises_same", "{%- if false -%}{%- set ns = namespace(found=false) -%}{%- endif -%}{%- for j in range(3) -%}{%- if not ns.found -%}{%- set ns.found = true -%}{%- endif -%}{%- endfor -%}".into(), 1),
        ("105_nested_guard_loop_breaks_inner_only", "{%- set ns = namespace(found=false) -%}{%- for a in range(3) -%}{%- for b in range(4) -%}{%- if not ns.found -%}{%- set ns.found = true -%}{%- endif -%}{%- endfor -%}{%- endfor -%}{{ ns.found }}".into(), 1),
        ("106_flip_inside_inner_loop_outer_untouched", "{%- set ns = namespace(found=false) -%}{%- for m in messages[::-1] -%}{%- if not ns.found -%}{%- for c in [1, 2] -%}{%- if c == 1 -%}{%- set ns.found = true -%}{%- endif -%}{%- endfor -%}{%- endif -%}{%- endfor -%}{{ ns.found }}".into(), 0),
        ("107_non_reverse_messages_slice_rejected", "{%- set ns = namespace(found=false) -%}{%- for m in messages[1:4:2] -%}{%- if not ns.found -%}{%- set ns.found = true -%}{%- endif -%}{%- endfor -%}{{ ns.found }}".into(), 0),
        ("108_flat_long_sc_and_chain_valid", format!("{{%- set ns = namespace(go=true) -%}}{{%- for j in range(4) -%}}{{%- if ns.go{} -%}}{{%- set ns.go = false -%}}{{%- endif -%}}{{%- endfor -%}}{{{{ ns.go }}}}", " and true".repeat(300)), 1),
        ("109_guard_loop_inside_macro_body_valid", format!("{{%- macro find_tool() -%}}{valid_guard}{{%- endmacro -%}}{{{{ find_tool() }}}}"), 1),
    ];

    let (mut total_breaks, mut untouched) = (0usize, 0usize);
    for (name, tmpl, expect_breaks) in cases {
        assert_parses(name, tmpl);
        let _ = take_guard_break_splices();
        let lowered = lower_template(tmpl);
        let splice_count = take_guard_break_splices();
        assert_eq!(
            splice_count, *expect_breaks,
            "GUARD_BREAK_SPLICES counter mismatch on {name}"
        );
        let lowered_str = lowered.as_deref().unwrap_or(tmpl);
        let got_breaks = lowered_str.matches("{% break %}").count();
        assert_eq!(
            got_breaks, *expect_breaks,
            "break count mismatch on {name}: {lowered_str}"
        );
        // Verify loaded compiled source matches expectation: refused templates must load the
        // original text verbatim, and rewritten templates must compile the exact lowered source.
        let state = ChatTemplateState::new(Some(tmpl.to_owned())).unwrap();
        let loaded = compiled_source(&state);
        if *expect_breaks == 0 {
            assert!(
                lowered.is_none(),
                "refused case {name} must return None from lower_template: {lowered:?}"
            );
            assert_eq!(
                loaded, *tmpl,
                "refused case {name} must load original template verbatim"
            );
        } else {
            assert_eq!(
                loaded, lowered_str,
                "rewritten case {name} must compile exact lowered source"
            );
            assert_eq!(
                loaded.matches("{% break %}").count(),
                *expect_breaks,
                "loaded compiled source break count mismatch on {name}: {loaded}"
            );
        }
        let got = state
            .apply(&msgs, ChatTemplateParams::default())
            .map_err(|e| e.to_string());
        let want_no_b = render_state(tmpl, &msgs, LowerMode::NoGuardBreak);
        let want_none = render_state(tmpl, &msgs, LowerMode::NoAstLowering);
        assert_eq!(got, want_no_b, "parity vs guard-break-off failed on {name}");
        assert_eq!(
            got, want_none,
            "parity vs ast-lowering-off failed on {name}"
        );
        if got_breaks > 0 {
            total_breaks += got_breaks;
        } else {
            untouched += 1;
        }
    }
    assert_eq!((total_breaks, untouched), (20, 93));

    // Pin that `61_for_tuple_target_slice` actually raises on a 3-key late message.
    let unpack_msgs = vec![
        json!({"role": "user", "content": "ok"}),
        json!({"role": "user", "content": "boom", "extra": 1}),
        json!({"role": "user", "content": "first_in_reverse"}),
    ];
    let tuple_tmpl = case_by_name(cases, "61_for_tuple_target_slice");
    let tuple_got = render_state(tuple_tmpl, &unpack_msgs, LowerMode::All);
    assert!(
        tuple_got.is_err(),
        "tuple-unpack case must actually raise on 3-key message: {tuple_got:?}"
    );
    assert_eq!(
        tuple_got,
        render_state(tuple_tmpl, &unpack_msgs, LowerMode::NoGuardBreak)
    );

    // Pin concrete outputs for macro closure leak, nested filter loop leak, and i128 overflow.
    assert_eq!(
        render_state(
            case_by_name(
                cases,
                "42_macro_in_loop_closure_leak_renders_0_vs_3_if_broken"
            ),
            &msgs,
            LowerMode::All,
        ),
        Ok("3".to_owned())
    );
    assert_eq!(
        render_state(
            case_by_name(cases, "67_nested_for_if_filter_leaks_outer_loop"),
            &msgs,
            LowerMode::All,
        ),
        Ok("5".to_owned())
    );
    assert!(
        render_state(
            case_by_name(cases, "69_leading_set_i128_max_overflow"),
            &msgs,
            LowerMode::All,
        )
        .is_err(),
        "i128::MAX + loop.index0 must preserve overflow error"
    );

    // Pin minijinja's `for ... else` break-on-iter-0 quirk so `else_body` stays disqualified.
    let raw_for_else = "{%- for j in range(3) -%}{%- break -%}{%- else -%}ELSE_RAN{%- endfor -%}";
    assert_eq!(
        render_state(raw_for_else, &msgs, LowerMode::NoAstLowering),
        Ok("ELSE_RAN".to_owned())
    );
    assert_eq!(
        render_state(
            case_by_name(cases, "47_for_else_nonempty_iter"),
            &msgs,
            LowerMode::All,
        ),
        Ok("True".to_owned())
    );

    // Pin request-time `template_kwargs` shadowing for `ns`, `namespace`, `range`, and `messages`.
    let cond_ns_tmpl = case_by_name(cases, "104_conditional_ns_init_unexecuted_raises_same");
    let rev_guard = case_by_name(cases, "58_multi_and_leftmost_flag_valid");
    for (kw_label, kw_entry) in [
        ("kw_ns", ("ns", json!({"found": false}))),
        ("kw_namespace", ("namespace", json!({"found": false}))),
        ("kw_range", ("range", json!([1, 2, 3]))),
        ("kw_messages", ("messages", json!("not_a_seq"))),
    ] {
        let mut kw = HashMap::new();
        kw.insert(kw_entry.0.to_owned(), kw_entry.1);
        for (t_label, tmpl) in [
            ("cond_ns", cond_ns_tmpl),
            ("valid_range", valid_guard),
            ("rev_slice", rev_guard),
        ] {
            let st_on = ChatTemplateState::new(Some(tmpl.to_owned())).unwrap();
            let st_off = with_guard_break_disabled(|| {
                ChatTemplateState::new(Some(tmpl.to_owned())).unwrap()
            });
            let mk = || ChatTemplateParams {
                template_kwargs: Some(&kw),
                ..Default::default()
            };
            let got = st_on.apply(&msgs, mk()).map_err(|e| e.to_string());
            let want = st_off.apply(&msgs, mk()).map_err(|e| e.to_string());
            assert_eq!(got, want, "template_kwargs {kw_label} on {t_label}");
        }
    }

    // Pin that `lower.rs` parses with `WhitespaceConfig::default()` (`trim_blocks = false`):
    // a single newline after a plain tag is hidden if parsed with `trim_blocks = true`, but
    // stays visible as non-empty `EmitRaw` under `WhitespaceConfig::default()`.
    let plain_nl = "{%- set ns = namespace(found=false) -%}{%- for j in range(3) -%}{%- if not ns.found -%}{% set ns.found = true %}\n{% endif %}{%- endfor -%}";
    let ast_default = parse(plain_nl, "chat", SyntaxConfig, WhitespaceConfig::default()).unwrap();
    let ast_trimmed = parse(
        plain_nl,
        "chat",
        SyntaxConfig,
        WhitespaceConfig {
            keep_trailing_newline: false,
            lstrip_blocks: true,
            trim_blocks: true,
        },
    )
    .unwrap();
    assert!(
        lower::lower_from_ast(plain_nl, &ast_default).is_none(),
        "WhitespaceConfig::default() must see trailing newline and skip break"
    );
    assert!(
        lower::lower_from_ast(plain_nl, &ast_trimmed).is_some(),
        "trim_blocks=true strips the newline that default config preserves"
    );
    assert!(
        lower_template(plain_nl).is_none(),
        "lower_template must parse with WhitespaceConfig::default()"
    );
    let st_plain_nl = ChatTemplateState::new(Some(plain_nl.to_owned())).unwrap();
    assert_eq!(
        compiled_source(&st_plain_nl),
        plain_nl,
        "plain_nl refusal must load original template verbatim"
    );

    // Pin that inserting `{% break %}` preserves error kind, message, and reported line number.
    let err_line_tmpl = "{%- set ns = namespace(found=false, role='') -%}\n\
        {%- for j in range(messages | length) -%}{%- if not ns.found -%}{%- if messages[j]['role'] == 'tool' -%}{%- set ns.role = messages[j]['role'] -%}{%- set ns.found = true -%}{%- endif -%}{%- endif -%}{%- endfor -%}\n\
        {{ ns.role }}\n\
        {{ raise_exception('boom') }}";
    let st_on = ChatTemplateState::new(Some(err_line_tmpl.to_owned())).unwrap();
    let st_off = with_guard_break_disabled(|| {
        ChatTemplateState::new(Some(err_line_tmpl.to_owned())).unwrap()
    });
    assert_eq!(compiled_source(&st_on).matches("{% break %}").count(), 1);
    let ctx = minijinja::context!(messages => &msgs);
    let err_on = st_on
        .env
        .as_ref()
        .unwrap()
        .get_template("chat")
        .unwrap()
        .render(&ctx)
        .unwrap_err();
    let err_off = st_off
        .env
        .as_ref()
        .unwrap()
        .get_template("chat")
        .unwrap()
        .render(&ctx)
        .unwrap_err();
    assert_eq!(err_on.kind(), err_off.kind());
    assert_eq!(err_on.to_string(), err_off.to_string());
    assert_eq!(err_on.line(), Some(4));
    assert_eq!(err_on.line(), err_off.line());
}

#[test]
fn generated_guard_loop_templates_20k_match_unlowered() {
    let msgs = vec![
        json!({"role": "system", "content": "s"}),
        json!({"role": "user", "content": "u1"}),
        json!({"role": "tool", "content": "t1"}),
        json!({"role": "assistant", "content": "a1"}),
        json!({"role": "user", "content": "u2"}),
    ];
    let mut st = 0xB14C_0DED_1234_9876u64;
    let mut next = || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        st
    };

    let (mut rewritten, mut sc_and_live, mut plus_closer_only) = (0usize, 0usize, 0usize);
    let mut buf = String::with_capacity(512);
    for i in 0..20_000usize {
        buf.clear();
        let with_slice = (next() % 5) == 0;
        if with_slice {
            buf.push_str("{%- set sub = messages[1:] -%}");
        }
        let use_debug = (next() % 37) == 0;
        let use_debug_alias = !use_debug && (next() % 41) == 0;
        let nested_filter_loop = (next() % 43) == 0;
        let plus_closer = (next() % 3) == 0;
        let flip_back = (next() % 29) == 0;
        let nested_loop = (next() % 13) == 0;
        let output_before = (next() % 31) == 0;
        let for_else = (next() % 23) == 0;
        let for_filter = (next() % 27) == 0;
        let loop_prop = next() % 12;
        let guard_kind = match next() % 10 {
            0..=4 => 1,
            5..=6 => 0,
            7 => 2,
            8 => 3,
            _ => 5,
        };
        let init_flag = if matches!(guard_kind, 1 | 3) {
            "true"
        } else {
            "false"
        };

        if nested_filter_loop {
            buf.push_str("{%- set ns = namespace(f=");
            buf.push_str(init_flag);
            buf.push_str(", hit=-1, lp=none) -%}{%- macro cap(x) -%}{%- set _ = ns.f -%}{%- set ns.lp = x -%}true{%- endmacro -%}");
        } else {
            buf.push_str("{%- set ns = namespace(f=");
            buf.push_str(init_flag);
            buf.push_str(", hit=-1) -%}");
        }
        let iter_pick = next() % 8;
        let iter = match iter_pick {
            0..=3 => "range(messages | length)",
            4..=6 => "messages[::-1]",
            _ if with_slice => "sub",
            _ => "[0, 1, 2, 3]",
        };
        buf.push_str("{%- for x in ");
        buf.push_str(iter);
        if for_filter {
            buf.push_str(" if loop.index0 >= 0");
        }
        buf.push_str(" -%}");

        let lead_pick = next() % 10;
        match lead_pick {
            0..=4 => {}
            5..=6 => buf.push_str("{%- set idx = (messages | length - 1) - loop.index0 -%}"),
            7..=8 => buf.push_str("{%- set idx = loop.index0 -%}"),
            _ => buf.push_str(
                "{%- set idx = 170141183460469231731687303715884105727 + loop.index0 -%}",
            ),
        }
        if output_before {
            buf.push('.');
        }

        let flip_rhs = match guard_kind {
            1 | 3 => "false",
            _ => "true",
        };
        let guard_open = match guard_kind {
            0 => "{%- if not ns.f -%}",
            1 => "{%- if ns.f and loop.index0 >= 0 -%}",
            2 => "{%- if ns.f -%}{%- elif loop.index0 >= 1 -%}",
            3 => "{%- if (1 / (loop.index0 - 3)) != 0 and ns.f -%}",
            _ => "{%- if not ns.f or loop.index0 == 2 -%}",
        };
        buf.push_str(guard_open);
        if loop_prop == 1 {
            buf.push_str("{%- set ns.hit = loop.last -%}");
        } else if loop_prop == 2 {
            buf.push_str("{%- set ns.hit = loop.length -%}");
        } else if loop_prop == 3 {
            buf.push_str("{%- set ns.hit = loop.revindex -%}");
        } else if loop_prop == 4 {
            buf.push_str("{%- set ns.hit = loop.index0 -%}");
        }
        if nested_filter_loop {
            buf.push_str("{%- for c in [1] if cap(loop) -%}{%- endfor -%}");
        } else if nested_loop {
            buf.push_str("{%- for k in [1, 2] -%}{{ k }}{%- endfor -%}");
        }
        buf.push_str("{%- set ns.f = ");
        buf.push_str(flip_rhs);
        buf.push_str(" -%}");
        if flip_back {
            buf.push_str("{%- set ns.f = not ns.f -%}");
        }
        // Apply `+%}` to the final `set` so `tag_close_offset` actually encounters it.
        buf.push_str(if plus_closer {
            "{%- set ns.hit = 1 +%}"
        } else {
            "{%- set ns.hit = 1 -%}"
        });
        buf.push_str("{%- endif -%}");
        if for_else {
            buf.push_str("{%- else -%}E");
        }
        buf.push_str("{%- endfor -%}");
        if with_slice {
            buf.push_str("{%- for i in range(sub | length) -%}{{ sub[i]['role'] }}{%- endfor -%}");
        }
        if use_debug {
            buf.push_str("|{{ debug() }}");
        } else if use_debug_alias {
            buf.push_str("{%- set dbg = debug -%}|{{ dbg() }}");
        }
        buf.push_str("|{{ ns.hit }}");
        if nested_filter_loop {
            buf.push_str("|{{ ns.lp.index0 if ns.lp is not none else -1 }}");
        }

        assert_parses(&format!("guard_gen#{i}"), &buf);
        let eligible_without_plus = !use_debug
            && !use_debug_alias
            && !nested_filter_loop
            && !flip_back
            && !output_before
            && !for_else
            && !for_filter
            && !matches!(loop_prop, 1..=3)
            && iter_pick <= 6
            && lead_pick <= 8
            && matches!(guard_kind, 0..=2);
        let expect_break = eligible_without_plus && !plus_closer;

        let st_all = ChatTemplateState::new(Some(buf.clone())).unwrap();
        let st_no_b =
            with_guard_break_disabled(|| ChatTemplateState::new(Some(buf.clone())).unwrap());
        let st_none = with_lowering_disabled(|| ChatTemplateState::new(Some(buf.clone())).unwrap());

        let src_all = compiled_source(&st_all);
        let src_no_b = compiled_source(&st_no_b);
        if expect_break {
            let expected_src = src_no_b.replacen(
                "{%- set ns.hit = 1 -%}",
                "{%- set ns.hit = 1 -%}{% break %}",
                1,
            );
            assert_eq!(
                src_all, expected_src,
                "guard_gen#{i}: compiled source must contain break at expected splice offset: {buf}"
            );
            rewritten += 1;
            if guard_kind == 1 {
                sc_and_live += 1;
            }
        } else {
            assert_eq!(
                src_all, src_no_b,
                "guard_gen#{i}: refused loop must not alter compiled source: {buf}"
            );
            if !with_slice || use_debug || use_debug_alias {
                assert_eq!(
                    src_all, buf,
                    "guard_gen#{i}: unrewritten template must load original source verbatim"
                );
            }
            if plus_closer && eligible_without_plus {
                plus_closer_only += 1;
            }
        }

        let got = st_all
            .apply(&msgs, ChatTemplateParams::default())
            .map_err(|e| e.to_string());
        let want_no_b = st_no_b
            .apply(&msgs, ChatTemplateParams::default())
            .map_err(|e| e.to_string());
        let want_none = st_none
            .apply(&msgs, ChatTemplateParams::default())
            .map_err(|e| e.to_string());
        assert_eq!(got, want_no_b, "guard_gen#{i} vs no_guard_break: {buf}");
        assert_eq!(got, want_none, "guard_gen#{i} vs no_ast_lowering: {buf}");
    }
    assert!(
        rewritten > 4_000,
        "expected > 4000 guard-break rewrites, got {rewritten}"
    );
    assert!(
        sc_and_live >= 2_000,
        "expected >= 2000 live ScAnd rewrites, got {sc_and_live}"
    );
    assert!(
        plus_closer_only >= 2_000,
        "expected >= 2000 templates refused only by +%}}, got {plus_closer_only}"
    );
}

#[test]
fn vendored_ernie45_fixtures_toggles_and_three_rewrite_composition() {
    let ernie = include_str!("../../../tests/fixtures/ernie45_thinking/chat_template.jinja");
    assert_parses("ernie45_thinking", ernie);

    let st_ernie = ChatTemplateState::new(Some(ernie.to_owned())).unwrap();
    assert_eq!(
        compiled_source(&st_ernie).matches("{% break %}").count(),
        1,
        "ernie45_thinking must insert exactly 1 break"
    );
    let st_ernie_off =
        with_lowering_disabled(|| ChatTemplateState::new(Some(ernie.to_owned())).unwrap());

    let ernie_convs = [
        (
            "flip_first",
            vec![
                json!({"role": "system", "content": "sys"}),
                json!({"role": "user", "content": "q1"}),
                json!({"role": "assistant", "content": "a1"}),
                json!({"role": "user", "content": "q2"}),
            ],
        ),
        (
            "flip_middle",
            vec![
                json!({"role": "system", "content": "sys"}),
                json!({"role": "user", "content": "q1"}),
                json!({"role": "user", "content": "<tool_output>r1</tool_output>"}),
                json!({"role": "assistant", "content": "a1"}),
            ],
        ),
        (
            "flip_last",
            vec![
                json!({"role": "user", "content": "q0"}),
                json!({"role": "user", "content": "<tool_output>r1</tool_output>"}),
                json!({"role": "user", "content": "<tool_output>r2</tool_output>"}),
            ],
        ),
        (
            "flip_never",
            vec![
                json!({"role": "system", "content": "sys"}),
                json!({"role": "user", "content": "<tool_output>r1</tool_output>"}),
            ],
        ),
    ];
    for (label, conv) in &ernie_convs {
        for add_gen in [false, true] {
            let mk = || ChatTemplateParams {
                add_generation_prompt: add_gen,
                ..Default::default()
            };
            let got = st_ernie
                .apply(conv, mk())
                .unwrap_or_else(|e| panic!("ernie45_thinking {label} add_gen={add_gen}: {e}"));
            let want = st_ernie_off
                .apply(conv, mk())
                .unwrap_or_else(|e| panic!("ernie45_thinking off {label} add_gen={add_gen}: {e}"));
            assert_eq!(got, want, "ernie45_thinking {label} add_gen={add_gen}");
        }
    }

    // All 6 other checked-in fixtures parse and receive zero guard-loop breaks.
    for (name, tmpl) in [
        (
            "glm53",
            include_str!("../../../tests/fixtures/glm53/chat_template.jinja"),
        ),
        (
            "glm53_flash",
            include_str!("../../../tests/fixtures/glm53/chat_template_flash.jinja"),
        ),
        (
            "kimi_k25",
            include_str!("../../../tests/fixtures/kimi_k25/chat_template.jinja"),
        ),
        (
            "minimax_m2",
            include_str!("../../../tests/fixtures/minimax_m2/chat_template.jinja"),
        ),
        (
            "minimax_m3",
            include_str!("../../../tests/fixtures/minimax_m3/chat_template.jinja"),
        ),
        (
            "minimax_m31",
            include_str!("../../../tests/fixtures/minimax_m31/chat_template.jinja"),
        ),
    ] {
        assert_parses(name, tmpl);
        let on = lower_template(tmpl);
        let no_guard = with_guard_break_disabled(|| lower_template(tmpl));
        assert_eq!(
            on, no_guard,
            "unexpected guard-break rewrite on fixture {name}"
        );
        let st_on = ChatTemplateState::new(Some(tmpl.to_owned())).unwrap();
        let st_no_gb =
            with_guard_break_disabled(|| ChatTemplateState::new(Some(tmpl.to_owned())).unwrap());
        let src_on = compiled_source(&st_on);
        let src_no_gb = compiled_source(&st_no_gb);
        assert_eq!(
            src_on, src_no_gb,
            "loaded compiled source must match guard-break-disabled on fixture {name}"
        );
        if st_no_gb.original_source.is_none() {
            assert_eq!(
                src_on, tmpl,
                "unrewritten fixture {name} must load original source verbatim"
            );
        }
    }

    // Checked-in 2-break + 1-slice Gemma-shaped template (both `elif` and `not` guard loops).
    let two_break_tmpl = "\
        {%- if messages[0]['role'] == 'system' -%}{%- set loop_messages = messages[1:] -%}\
        {%- else -%}{%- set loop_messages = messages -%}{%- endif -%}\
        {%- for message in loop_messages -%}\
            {%- if message['role'] == 'assistant' -%}\
                {%- set ns_tool_scan = namespace(stopped=false) -%}\
                {%- for k in range(loop.index0 + 1, loop_messages | length) -%}\
                    {%- if ns_tool_scan.stopped -%}\
                    {%- elif loop_messages[k]['role'] != 'tool' -%}\
                        {%- set ns_tool_scan.stopped = true -%}\
                    {%- else -%}\
                        [T:{{ loop_messages[k]['content'] }}]\
                    {%- endif -%}\
                {%- endfor -%}\
            {%- endif -%}\
            {%- set next_nt = namespace(role=none, found=false) -%}\
            {%- for j in range(loop.index0 + 1, loop_messages | length) -%}\
                {%- if not next_nt.found -%}\
                    {%- if loop_messages[j]['role'] != 'tool' -%}\
                        {%- set next_nt.role = loop_messages[j]['role'] -%}\
                        {%- set next_nt.found = true -%}\
                    {%- endif -%}\
                {%- endif -%}\
            {%- endfor -%}\
            <{{ message['role'] }}:{{ next_nt.role }}>\
        {%- endfor -%}";
    assert_parses("two_break_gemma_shape", two_break_tmpl);
    let st_two = ChatTemplateState::new(Some(two_break_tmpl.to_owned())).unwrap();
    let src_two = compiled_source(&st_two);
    assert!(
        src_two.contains("(messages[1:] | list)"),
        "2-break template must materialize messages[1:]: {src_two}"
    );
    assert_eq!(
        src_two.matches("{% break %}").count(),
        2,
        "2-break template must insert exactly 2 breaks: {src_two}"
    );
    let st_two_off =
        with_lowering_disabled(|| ChatTemplateState::new(Some(two_break_tmpl.to_owned())).unwrap());
    let two_convs = [
        (
            "flip_first",
            vec![
                json!({"role": "system", "content": "s"}),
                json!({"role": "assistant", "content": "a1"}),
                json!({"role": "user", "content": "u1"}),
            ],
        ),
        (
            "flip_middle",
            vec![
                json!({"role": "system", "content": "s"}),
                json!({"role": "assistant", "content": "a1"}),
                json!({"role": "tool", "content": "t1"}),
                json!({"role": "user", "content": "u1"}),
                json!({"role": "assistant", "content": "a2"}),
            ],
        ),
        (
            "flip_last",
            vec![
                json!({"role": "system", "content": "s"}),
                json!({"role": "assistant", "content": "a1"}),
                json!({"role": "tool", "content": "t1"}),
                json!({"role": "tool", "content": "t2"}),
                json!({"role": "user", "content": "u1"}),
            ],
        ),
        (
            "flip_never",
            vec![
                json!({"role": "system", "content": "s"}),
                json!({"role": "assistant", "content": "a1"}),
                json!({"role": "tool", "content": "t1"}),
                json!({"role": "tool", "content": "t2"}),
            ],
        ),
    ];
    for (label, conv) in &two_convs {
        let got = st_two
            .apply(conv, ChatTemplateParams::default())
            .unwrap_or_else(|e| panic!("two_break {label}: {e}"));
        let want = st_two_off
            .apply(conv, ChatTemplateParams::default())
            .unwrap_or_else(|e| panic!("two_break off {label}: {e}"));
        assert_eq!(got, want, "two_break parity {label}");
    }

    // Three-rewrite composition (emit_split + slice + guard_break) and independent toggles.
    let all_three = "\
        {%- set sub = messages[1:] -%}\
        {%- set ns = namespace(found=false, hit=-1) -%}\
        {%- for j in range(sub | length) -%}\
            {%- if not ns.found -%}\
                {%- if sub[j]['role'] == 'tool' -%}\
                    {%- set ns.hit = j -%}\
                    {%- set ns.found = true -%}\
                {%- endif -%}\
            {%- endif -%}\
        {%- endfor -%}\
        {%- for i in range(sub | length) -%}\
            {{ '<ctl>' ~ sub[i]['role'] ~ ':' ~ ns.hit }}\
        {%- endfor -%}";
    assert_parses("all_three_rewrites", all_three);

    // Pin that lowering runs exactly once on `new`, `mark_controls`, and `set`.
    let _ = take_ast_walks();
    let mut st_all = ChatTemplateState::new(Some(all_three.to_owned())).unwrap();
    assert_eq!(
        take_ast_walks(),
        1,
        "ChatTemplateState::new must lower once"
    );
    let src_all = compiled_source(&st_all);
    assert!(
        src_all.contains("__smg_cat")
            && src_all.contains("(messages[1:] | list)")
            && src_all.matches("{% break %}").count() == 1,
        "all three rewrites must compose in ChatTemplateState::new: {src_all}"
    );

    let st_only_guard = with_slice_lowering_disabled(|| {
        ChatTemplateState::new(Some(all_three.to_owned())).unwrap()
    });
    let src_only_guard = compiled_source(&st_only_guard);
    assert!(
        !src_only_guard.contains("| list)") && src_only_guard.matches("{% break %}").count() == 1,
        "with_slice_lowering_disabled must disable only slice lowering: {src_only_guard}"
    );

    let st_only_slice =
        with_guard_break_disabled(|| ChatTemplateState::new(Some(all_three.to_owned())).unwrap());
    let src_only_slice = compiled_source(&st_only_slice);
    assert!(
        src_only_slice.contains("(messages[1:] | list)") && !src_only_slice.contains("{% break %}"),
        "with_guard_break_disabled must disable only guard_break: {src_only_slice}"
    );

    let st_neither =
        with_lowering_disabled(|| ChatTemplateState::new(Some(all_three.to_owned())).unwrap());
    let src_neither = compiled_source(&st_neither);
    assert!(
        !src_neither.contains("| list)") && !src_neither.contains("{% break %}"),
        "with_lowering_disabled must disable both AST lowering passes: {src_neither}"
    );

    // Composition holds through mark_controls and set; baseline disables emit_split too.
    let specs = [crate::native::Added::plain("<ctl>".to_owned(), 1)];
    let controls = AddedTokens::build(&specs).unwrap().unwrap();
    let _ = take_ast_walks();
    st_all.mark_controls(&controls).unwrap();
    assert_eq!(take_ast_walks(), 1, "mark_controls must lower once");
    let src_marked = compiled_source(&st_all);
    assert!(
        src_marked.contains("__smg_cat")
            && src_marked.contains("(messages[1:] | list)")
            && src_marked.matches("{% break %}").count() == 1,
        "mark_controls must keep all three rewrites: {src_marked}"
    );
    let conv = vec![
        json!({"role": "system", "content": "s"}),
        json!({"role": "user", "content": "u"}),
        json!({"role": "tool", "content": "t"}),
        json!({"role": "assistant", "content": "a"}),
    ];
    let mut st_off = with_emit_split_disabled(|| {
        with_lowering_disabled(|| ChatTemplateState::new(Some(all_three.to_owned())).unwrap())
    });
    with_emit_split_disabled(|| {
        with_lowering_disabled(|| st_off.mark_controls(&controls).unwrap());
    });
    assert_eq!(
        st_all.apply(&conv, ChatTemplateParams::default()).unwrap(),
        st_off.apply(&conv, ChatTemplateParams::default()).unwrap()
    );

    let _ = take_ast_walks();
    st_all.set(all_three.to_owned()).unwrap();
    assert_eq!(
        take_ast_walks(),
        1,
        "ChatTemplateState::set must lower once"
    );
    let src_set = compiled_source(&st_all);
    assert!(
        src_set.contains("__smg_cat")
            && src_set.contains("(messages[1:] | list)")
            && src_set.matches("{% break %}").count() == 1,
        "ChatTemplateState::set must keep all three rewrites: {src_set}"
    );
    with_emit_split_disabled(|| {
        with_lowering_disabled(|| st_off.set(all_three.to_owned()).unwrap());
    });
    let set_got = st_all.apply(&conv, ChatTemplateParams::default()).unwrap();
    let set_want = st_off.apply(&conv, ChatTemplateParams::default()).unwrap();
    assert_eq!(set_got, set_want, "ChatTemplateState::set render parity");
    assert_eq!(
        set_got, "<ctl>user:1<ctl>tool:1<ctl>assistant:1",
        "ChatTemplateState::set rendered output"
    );

    // When only guard_break rewrites (no emit_split), `__smg_cat` must remain unregistered.
    let guard_only_cat = "{%- set ns = namespace(found=false) -%}{%- for j in range(messages | length) -%}{%- if not ns.found -%}{%- set ns.found = true -%}{%- endif -%}{%- endfor -%}{{ messages | __smg_cat }}";
    assert_parses("guard_only_smg_cat_unregistered", guard_only_cat);
    let st_cat = ChatTemplateState::new(Some(guard_only_cat.to_owned())).unwrap();
    assert_eq!(
        compiled_source(&st_cat).matches("{% break %}").count(),
        1,
        "guard_only_cat must rewrite via guard_break"
    );
    let cat_err = st_cat
        .apply(&conv, ChatTemplateParams::default())
        .unwrap_err()
        .to_string();
    assert!(
        cat_err.contains("unknown filter") && cat_err.contains("__smg_cat"),
        "guard_break alone must not register __smg_cat: {cat_err}"
    );
}

#[test]
fn slice_and_guard_break_compose_in_both_orders_including_overwritten_slice() {
    let msgs = vec![
        json!({"role": "system", "content": "s"}),
        json!({"role": "user", "content": "u"}),
        json!({"role": "tool", "content": "t"}),
        json!({"role": "assistant", "content": "a"}),
    ];
    let slice_ok =
        "{%- set v = messages[1:] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}";
    let slice_overwritten =
        "{%- set v = messages[1:] -%}{%- set v = messages[2:] -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}";
    let slice_post_if_reset = "{%- if messages[0]['role'] == 'system' -%}{%- set v = messages[1:] -%}{%- endif -%}{%- set v = messages -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}";
    let slice_sibling_same_name = "{%- if messages[0]['role'] == 'system' -%}{%- set v = messages[1:] -%}{%- else -%}{%- set v = messages[2:] -%}{%- endif -%}{%- for i in range(v | length) -%}{{ v[i]['role'] }}{%- endfor -%}";
    let guard_ok = "{%- set ns = namespace(found=false, role='') -%}{%- for j in range(messages | length) -%}{%- if not ns.found -%}{%- if messages[j]['role'] == 'tool' -%}{%- set ns.role = messages[j]['role'] -%}{%- set ns.found = true -%}{%- endif -%}{%- endif -%}{%- endfor -%}{{ ns.role }}";

    let expected_slice_ok = slice_ok.replacen("messages[1:]", "(messages[1:] | list)", 1);
    let expected_guard_ok = guard_ok.replacen(
        "{%- set ns.found = true -%}",
        "{%- set ns.found = true -%}{% break %}",
        1,
    );
    for (refused_label, refused_tmpl) in [
        ("slice_overwritten", slice_overwritten),
        ("slice_post_if_reset", slice_post_if_reset),
        ("slice_sibling_same_name", slice_sibling_same_name),
    ] {
        let st_ref = ChatTemplateState::new(Some(refused_tmpl.to_owned())).unwrap();
        assert_eq!(
            compiled_source(&st_ref),
            refused_tmpl,
            "{refused_label}: refused template must load original source verbatim"
        );
    }

    for (label, combined, expected_src) in [
        (
            "valid_slice_then_guard",
            format!("{slice_ok}|{guard_ok}"),
            format!("{expected_slice_ok}|{expected_guard_ok}"),
        ),
        (
            "guard_then_valid_slice",
            format!("{guard_ok}|{slice_ok}"),
            format!("{expected_guard_ok}|{expected_slice_ok}"),
        ),
        (
            "overwritten_slice_then_guard",
            format!("{slice_overwritten}|{guard_ok}"),
            format!("{slice_overwritten}|{expected_guard_ok}"),
        ),
        (
            "guard_then_overwritten_slice",
            format!("{guard_ok}|{slice_overwritten}"),
            format!("{expected_guard_ok}|{slice_overwritten}"),
        ),
        (
            "post_if_reset_slice_then_guard",
            format!("{slice_post_if_reset}|{guard_ok}"),
            format!("{slice_post_if_reset}|{expected_guard_ok}"),
        ),
        (
            "guard_then_post_if_reset_slice",
            format!("{guard_ok}|{slice_post_if_reset}"),
            format!("{expected_guard_ok}|{slice_post_if_reset}"),
        ),
        (
            "sibling_same_name_slice_then_guard",
            format!("{slice_sibling_same_name}|{guard_ok}"),
            format!("{slice_sibling_same_name}|{expected_guard_ok}"),
        ),
        (
            "guard_then_sibling_same_name_slice",
            format!("{guard_ok}|{slice_sibling_same_name}"),
            format!("{expected_guard_ok}|{slice_sibling_same_name}"),
        ),
    ] {
        assert_parses(label, &combined);
        let st_combined = ChatTemplateState::new(Some(combined.clone())).unwrap();
        let st_no_gb =
            with_guard_break_disabled(|| ChatTemplateState::new(Some(combined.clone())).unwrap());
        let st_no_ast =
            with_lowering_disabled(|| ChatTemplateState::new(Some(combined.clone())).unwrap());
        assert_eq!(
            compiled_source(&st_combined),
            expected_src,
            "{label}: loaded compiled source drifted"
        );
        let got = st_combined
            .apply(&msgs, ChatTemplateParams::default())
            .map_err(|e| e.to_string());
        assert_eq!(
            got,
            st_no_gb
                .apply(&msgs, ChatTemplateParams::default())
                .map_err(|e| e.to_string()),
            "{label}: render parity vs no_guard_break"
        );
        assert_eq!(
            got,
            st_no_ast
                .apply(&msgs, ChatTemplateParams::default())
                .map_err(|e| e.to_string()),
            "{label}: render parity vs no_ast_lowering"
        );
    }
}

#[test]
fn multi_newline_after_trimmed_flip_splices_break_and_matches_unlowered() {
    let tmpl = "{%-set ns=namespace(f=false)-%}{%-for j in range(3)-%}{%-if not ns.f-%}{%-set ns.f=true-%}\n\n{%endif%}{%-endfor-%}";
    let expected_loaded = "{%-set ns=namespace(f=false)-%}{%-for j in range(3)-%}{%-if not ns.f-%}{%-set ns.f=true-%}{% break %}\n\n{%endif%}{%-endfor-%}";
    assert_parses("multi_newline_after_trimmed_flip", tmpl);
    let _ = take_guard_break_splices();
    let st_on = ChatTemplateState::new(Some(tmpl.to_owned())).unwrap();
    assert_eq!(
        take_guard_break_splices(),
        1,
        "multi-newline trimmed flip must record one guard-break splice"
    );
    assert_eq!(
        compiled_source(&st_on),
        expected_loaded,
        "break tag must splice immediately after the trimmed flip tag"
    );
    let st_off = with_lowering_disabled(|| ChatTemplateState::new(Some(tmpl.to_owned())).unwrap());
    let msgs = vec![json!({"role": "user", "content": "hi"})];
    let got = st_on.apply(&msgs, ChatTemplateParams::default()).unwrap();
    let want = st_off.apply(&msgs, ChatTemplateParams::default()).unwrap();
    assert_eq!(
        got, want,
        "multi-newline trimmed flip render must match unlowered output"
    );
    assert_eq!(
        got, "",
        "trimmed flip with trailing newlines must render empty"
    );
}

#[test]
fn plus_closer_after_flip_skips_rewrite_and_loads_original() {
    let plus_tmpl = "{%-set ns=namespace(f=false)-%}{%-for j in range(3)-%}{%-if not ns.f-%}{%-set ns.f=true+%}{%-endif-%}{%-endfor-%}";
    let plain_twin = "{%-set ns=namespace(f=false)-%}{%-for j in range(3)-%}{%-if not ns.f-%}{%-set ns.f=true%}{%-endif-%}{%-endfor-%}";
    let expected_twin_loaded = "{%-set ns=namespace(f=false)-%}{%-for j in range(3)-%}{%-if not ns.f-%}{%-set ns.f=true%}{% break %}{%-endif-%}{%-endfor-%}";
    assert_parses("plus_closer_after_flip", plus_tmpl);
    assert_parses("plain_closer_twin", plain_twin);

    let msgs = [json!({"role": "user", "content": "hi"})];

    // The `+%}` closer reaches `tag_close_offset` directly and skips the rewrite.
    let _ = take_guard_break_splices();
    let st_plus = ChatTemplateState::new(Some(plus_tmpl.to_owned())).unwrap();
    assert_eq!(
        take_guard_break_splices(),
        0,
        "+%}} closer must record zero guard-break splices"
    );
    assert_eq!(
        compiled_source(&st_plus),
        plus_tmpl,
        "+%}} closer must skip rewrite and load original source verbatim"
    );
    assert_eq!(
        st_plus.apply(&msgs, ChatTemplateParams::default()).unwrap(),
        "",
        "+%}} closer render must match expected empty output"
    );

    // The twin differing only by `%}` instead of `+%}` is rewritten at the flip tag.
    let _ = take_guard_break_splices();
    let st_twin = ChatTemplateState::new(Some(plain_twin.to_owned())).unwrap();
    assert_eq!(
        take_guard_break_splices(),
        1,
        "plain %}} closer twin must record one guard-break splice"
    );
    assert_eq!(
        compiled_source(&st_twin),
        expected_twin_loaded,
        "plain %}} closer twin must splice break immediately after flip tag"
    );
    let st_twin_off =
        with_lowering_disabled(|| ChatTemplateState::new(Some(plain_twin.to_owned())).unwrap());
    let twin_got = st_twin.apply(&msgs, ChatTemplateParams::default()).unwrap();
    let twin_want = st_twin_off
        .apply(&msgs, ChatTemplateParams::default())
        .unwrap();
    assert_eq!(twin_got, twin_want, "plain %}} closer twin render parity");
    assert_eq!(twin_got, "", "plain %}} closer twin render output");
}
