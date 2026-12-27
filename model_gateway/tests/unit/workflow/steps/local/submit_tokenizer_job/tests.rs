use openai_protocol::UNKNOWN_MODEL_ID;

use super::tokenizer_source;
use crate::workflow::steps::local::test_support::labels_of;

/// A worker that names its model by id only, with neither a path label
/// nor a router flag: the id is the source (a local load that fails on
/// it falls back to the worker's bundle); an empty id is no source.
#[test]
fn tokenizer_source_is_the_model_id_when_nothing_else_names_a_path() {
    let id_only = labels_of(&[("model_id", "/engines/served")]);
    assert_eq!(
        tokenizer_source(&id_only, None, None, None),
        Some("/engines/served")
    );
    assert_eq!(
        tokenizer_source(&id_only, Some(""), Some(""), None),
        Some("/engines/served")
    );
    assert_eq!(
        tokenizer_source(&labels_of(&[("model_id", "")]), None, None, None),
        None
    );
    assert_eq!(tokenizer_source(&labels_of(&[]), None, None, None), None);
}

/// The operator's flags and the worker's path labels keep their
/// precedence over the id: `--tokenizer-path`, then `--model-path`, win
/// over an id-only worker, and a `tokenizer_path` or `model_path` label
/// wins over the flags as before.
#[test]
fn tokenizer_source_reads_the_model_id_only_after_the_flags_and_path_labels() {
    let id_only = labels_of(&[("model_id", "/engines/served")]);
    assert_eq!(
        tokenizer_source(&id_only, Some("/opt/tok"), None, None),
        Some("/opt/tok")
    );
    assert_eq!(
        tokenizer_source(&id_only, None, Some("/opt/model"), None),
        Some("/opt/model")
    );
    assert_eq!(
        tokenizer_source(&id_only, Some("/opt/tok"), Some("/opt/model"), None),
        Some("/opt/tok")
    );

    let with_paths = labels_of(&[
        ("model_id", "/engines/served"),
        ("model_path", "/engines/weights"),
        ("tokenizer_path", "/engines/tok"),
    ]);
    assert_eq!(
        tokenizer_source(&with_paths, Some("/opt/tok"), None, None),
        Some("/engines/tok")
    );
    let with_model_path = labels_of(&[
        ("model_id", "/engines/served"),
        ("model_path", "/engines/weights"),
    ]);
    assert_eq!(
        tokenizer_source(&with_model_path, Some("/opt/tok"), None, None),
        Some("/engines/weights")
    );
}

#[test]
fn tokenizer_source_uses_fallback_model_id_last_and_skips_blank_or_unknown() {
    let empty = labels_of(&[]);
    assert_eq!(
        tokenizer_source(&empty, None, None, Some("Qwen/Qwen3-4B-Instruct-2507")),
        Some("Qwen/Qwen3-4B-Instruct-2507")
    );
    assert_eq!(
        tokenizer_source(
            &labels_of(&[("tokenizer_path", ""), ("model_path", ""), ("model_id", "")]),
            Some(""),
            Some(""),
            Some("Qwen/Qwen3-4B-Instruct-2507"),
        ),
        Some("Qwen/Qwen3-4B-Instruct-2507")
    );
    assert_eq!(tokenizer_source(&empty, None, None, Some("")), None);
    assert_eq!(tokenizer_source(&empty, None, None, Some("   ")), None);
    assert_eq!(
        tokenizer_source(&empty, None, None, Some(UNKNOWN_MODEL_ID)),
        None
    );

    assert_eq!(
        tokenizer_source(
            &labels_of(&[("model_id", "label/repo")]),
            None,
            None,
            Some("fallback/repo"),
        ),
        Some("label/repo")
    );
    assert_eq!(
        tokenizer_source(&empty, None, Some("/opt/model"), Some("fallback/repo")),
        Some("/opt/model")
    );
    assert_eq!(
        tokenizer_source(
            &empty,
            Some("/opt/tok"),
            Some("/opt/model"),
            Some("fallback/repo")
        ),
        Some("/opt/tok")
    );
    assert_eq!(
        tokenizer_source(
            &labels_of(&[("model_path", "/engines/weights")]),
            Some("/opt/tok"),
            None,
            Some("fallback/repo"),
        ),
        Some("/engines/weights")
    );
    assert_eq!(
        tokenizer_source(
            &labels_of(&[("tokenizer_path", "/engines/tok")]),
            Some("/opt/tok"),
            None,
            Some("fallback/repo"),
        ),
        Some("/engines/tok")
    );
}
