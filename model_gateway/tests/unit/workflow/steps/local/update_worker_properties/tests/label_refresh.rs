use std::collections::HashMap;

use super::refreshed_labels;
use crate::workflow::steps::local::test_support::labels_of;

#[test]
fn engine_sourced_labels_follow_the_engine() {
    let discovered = labels_of(&[("max_num_seqs", "256"), ("page_size", "128")]);
    let current = labels_of(&[
        ("max_num_seqs", "256"),
        ("page_size", "128"),
        ("tier", "gold"),
    ]);
    let fresh = labels_of(&[
        ("max_num_seqs", "8"),
        ("page_size", "1152"),
        ("supports_vision", "true"),
    ]);
    assert_eq!(
        refreshed_labels(&current, &discovered, &fresh),
        labels_of(&[
            ("max_num_seqs", "8"),
            ("page_size", "1152"),
            ("supports_vision", "true"),
            ("tier", "gold"),
        ]),
        "engine keys follow the engine, a new engine key is added, the operator's label stays"
    );
}

#[test]
fn an_operator_override_keeps_its_value() {
    let discovered = labels_of(&[("served_model_name", "/models/x"), ("max_num_seqs", "256")]);
    let current = labels_of(&[("served_model_name", "m1"), ("max_num_seqs", "256")]);
    let fresh = labels_of(&[("served_model_name", "/models/y"), ("max_num_seqs", "8")]);
    assert_eq!(
        refreshed_labels(&current, &discovered, &fresh),
        labels_of(&[("served_model_name", "m1"), ("max_num_seqs", "8")]),
        "a value the operator set over discovery's is kept; the untouched one follows"
    );
}

#[test]
fn a_label_the_engine_no_longer_reports_is_dropped_unless_the_operator_set_it() {
    let discovered = labels_of(&[("mm_processor", "inprocess"), ("supports_vision", "true")]);
    let current = labels_of(&[
        ("mm_processor", "inprocess"),
        ("supports_vision", "true"),
        ("extra", "1"),
    ]);
    let fresh = labels_of(&[("supports_vision", "false")]);
    assert_eq!(
        refreshed_labels(&current, &discovered, &fresh),
        labels_of(&[("supports_vision", "false"), ("extra", "1")]),
        "a vanished engine key goes, a flipped one follows, an operator key stays"
    );
}

#[test]
fn a_new_engine_key_does_not_override_an_operator_label() {
    let discovered = HashMap::new();
    let current = labels_of(&[("weight_version", "pinned")]);
    let fresh = labels_of(&[("weight_version", "v7"), ("vocab_size", "32000")]);
    assert_eq!(
        refreshed_labels(&current, &discovered, &fresh),
        labels_of(&[("weight_version", "pinned"), ("vocab_size", "32000")]),
    );
}

#[test]
fn a_window_the_operator_set_stays_the_only_window_when_the_engine_names_the_other() {
    let discovered = HashMap::new();
    let current = labels_of(&[("max_running_requests", "64")]);
    let fresh = labels_of(&[("max_num_seqs", "256"), ("page_size", "128")]);
    assert_eq!(
        refreshed_labels(&current, &discovered, &fresh),
        labels_of(&[("max_running_requests", "64"), ("page_size", "128")]),
        "the engine's window under the other name is not added beside the operator's"
    );
    let discovered = labels_of(&[("max_num_seqs", "256")]);
    let current = labels_of(&[("max_num_seqs", "64")]);
    let fresh = labels_of(&[("max_num_seqs", "512"), ("max_running_requests", "512")]);
    assert_eq!(
        refreshed_labels(&current, &discovered, &fresh),
        labels_of(&[("max_num_seqs", "64")]),
        "a hand-set window drops the engine's figure under either name"
    );
    let discovered = labels_of(&[("max_num_seqs", "256")]);
    let current = labels_of(&[("max_num_seqs", "256")]);
    let fresh = labels_of(&[("max_num_seqs", "8")]);
    assert_eq!(
        refreshed_labels(&current, &discovered, &fresh),
        labels_of(&[("max_num_seqs", "8")]),
    );
}

#[test]
fn a_context_window_the_operator_set_stays_the_only_window_when_the_engine_names_the_other() {
    let discovered = labels_of(&[("constrained_decoding_start", "first_token")]);
    let current = labels_of(&[
        ("constrained_decoding_start", "first_token"),
        ("max_model_len", "2048"),
    ]);
    let fresh = labels_of(&[
        ("constrained_decoding_start", "first_token"),
        ("max_context_length", "4096"),
    ]);
    assert_eq!(
        refreshed_labels(&current, &discovered, &fresh),
        current,
        "the engine's window under the preferred name is not added beside the operator's limit"
    );
}

#[test]
fn a_mamba_state_cap_the_operator_set_stays_the_only_cap_when_the_engine_names_the_other() {
    let discovered = labels_of(&[("uses_mamba_radix_cache", "true")]);
    let current = labels_of(&[
        ("uses_mamba_radix_cache", "true"),
        ("mamba_max_states_per_path", "-1"),
    ]);
    let fresh = labels_of(&[
        ("uses_mamba_radix_cache", "true"),
        ("mamba_path_state_cap", "1"),
    ]);
    assert_eq!(
        refreshed_labels(&current, &discovered, &fresh),
        current,
        "the engine's cap under the canonical name must not reappear beside the operator's alias"
    );
}
