//! Pins per-thread allocations of `str.strip(chars)` on its 16-char stack buffer.

mod common;

use common::counting_alloc::{calls, Counting};
use llm_tokenizer::chat_template::{ChatTemplateParams, ChatTemplateState};

#[global_allocator]
static GLOBAL: Counting = Counting;

#[test]
fn strip_with_up_to_sixteen_multibyte_chars_does_not_heap_allocate() {
    let mb16 = "αβγδεζηθικλμνξοπ";
    let mb17 = "αβγδεζηθικλμνξοπρ";
    let mk_state = |chars: &str, reps: usize| {
        let tmpl = format!(
            "{{% set s = messages[0].content %}}\
             {{% for _ in range({reps}) %}}\
             {{% set s = s.strip('{chars}') %}}\
             {{% if loop.last %}}{{{{ s }}}}{{% endif %}}\
             {{% endfor %}}"
        );
        ChatTemplateState::new(Some(tmpl)).unwrap()
    };
    let st_empty_1 = mk_state("", 1);
    let st_empty_65 = mk_state("", 65);
    let st16_1 = mk_state(mb16, 1);
    let st16_65 = mk_state(mb16, 65);
    let st17_1 = mk_state(mb17, 1);
    let st17_65 = mk_state(mb17, 65);
    let msg = [serde_json::json!({
        "role": "user",
        "content": "unchanged_shared_arc_string_payload_12345"
    })];
    let trimmed_16 = [serde_json::json!({
        "role": "user",
        "content": "απunchanged_shared_arc_string_payload_12345πα"
    })];
    let trimmed_17 = [serde_json::json!({
        "role": "user",
        "content": "αρunchanged_shared_arc_string_payload_12345ρα"
    })];

    let measure = |st: &ChatTemplateState| {
        let _ = st.apply(&msg, ChatTemplateParams::default()).unwrap();
        let before = calls();
        let out = st.apply(&msg, ChatTemplateParams::default()).unwrap();
        let delta = calls() - before;
        assert_eq!(out, "unchanged_shared_arc_string_payload_12345");
        delta
    };

    assert_eq!(
        st16_65
            .apply(&trimmed_16, ChatTemplateParams::default())
            .unwrap(),
        "unchanged_shared_arc_string_payload_12345"
    );
    assert_eq!(
        st17_65
            .apply(&trimmed_17, ChatTemplateParams::default())
            .unwrap(),
        "unchanged_shared_arc_string_payload_12345"
    );

    // Baseline captures MiniJinja's own per-call UnknownMethod error boxing without any char set.
    let extra_empty = measure(&st_empty_65).saturating_sub(measure(&st_empty_1));
    let extra_16 = measure(&st16_65).saturating_sub(measure(&st16_1));
    assert_eq!(
        extra_16, extra_empty,
        "64 extra strip(16 multibyte chars) calls should add 0 allocations over strip('')"
    );

    let extra_17 = measure(&st17_65).saturating_sub(measure(&st17_1));
    assert!(
        extra_17 >= extra_16 + 64,
        "64 extra strip(17 multibyte chars) calls should spill to Vec<char> (16={extra_16}, 17={extra_17})"
    );
}
