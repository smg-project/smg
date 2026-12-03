//! What a load reads of the files beside a tokenizer when no template path is
//! given: a discovered template file that cannot be loaded, a split pattern
//! key of a tiktoken configuration, and a template file beside a
//! `tokenizer.json` named by its own path.
#![expect(clippy::expect_used, reason = "tests that stop on a broken setup")]

use llm_tokenizer::{chat_template::ChatTemplateParams, factory, TiktokenTokenizer};

const TIKTOKEN_MODEL: &str = "YQ== 0\nYg== 1\n";

const TOKENIZER_JSON: &str = r#"{"version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
    "normalizer": null, "pre_tokenizer": {"type": "Whitespace"}, "post_processor": null,
    "decoder": null, "model": {"type": "WordLevel", "vocab": {"hello": 0, "<unk>": 1},
    "unk_token": "<unk>"}}"#;

fn tiktoken_dir(tokenizer_config: &str) -> tempfile::TempDir {
    let dir = tempfile::tempdir().expect("a temporary folder");
    std::fs::write(dir.path().join("tiktoken.model"), TIKTOKEN_MODEL).expect("the model file");
    std::fs::write(dir.path().join("tokenizer_config.json"), tokenizer_config)
        .expect("the configuration");
    dir
}

/// A `tokenizer.json` beside a configuration whose template is `config`,
/// and beside a template file holding `beside`.
fn tokenizer_json_dir(beside: &str) -> tempfile::TempDir {
    let dir = tempfile::tempdir().expect("a temporary folder");
    std::fs::write(dir.path().join("tokenizer.json"), TOKENIZER_JSON).expect("the tokenizer file");
    std::fs::write(
        dir.path().join("tokenizer_config.json"),
        r#"{"chat_template": "config"}"#,
    )
    .expect("the configuration");
    std::fs::write(dir.path().join("chat_template.jinja"), beside).expect("the template file");
    dir
}

/// A template file found in the directory of a tiktoken checkpoint that
/// cannot be loaded leaves the checkpoint without a template: the tokenizer
/// still loads. Only a template path the caller names fails the load.
#[test]
fn a_discovered_template_that_cannot_be_loaded_leaves_the_tiktoken_load_standing() {
    let dir = tiktoken_dir("{}");
    std::fs::write(dir.path().join("chat_template.json"), "{ not json").unwrap();

    let loaded = TiktokenTokenizer::from_dir(dir.path());

    assert!(loaded.is_ok(), "{:?}", loaded.err());
}

/// A tiktoken checkpoint outside the Kimi K2 family splits by the cl100k
/// pattern; a `pretokenize_regex` key of its configuration is not read, so
/// a pattern the regex engine refuses fails no load.
#[test]
fn a_split_pattern_key_of_a_tiktoken_configuration_is_not_read() {
    let dir = tiktoken_dir(r#"{"pretokenize_regex": "("}"#);

    let loaded = TiktokenTokenizer::from_dir(dir.path());

    assert!(loaded.is_ok(), "{:?}", loaded.err());
}

/// A `tokenizer.json` named by its path with no template path renders the
/// template of its configuration: a template file beside it is not read.
#[test]
fn a_tokenizer_json_named_by_its_path_renders_the_template_of_its_configuration() {
    let dir = tokenizer_json_dir("beside");
    let path = dir.path().join("tokenizer.json");

    let tokenizer =
        factory::create_tokenizer_with_chat_template(path.to_str().unwrap(), None).unwrap();

    let messages = [serde_json::json!({"role": "user", "content": "hello"})];
    assert_eq!(
        tokenizer
            .apply_chat_template(&messages, ChatTemplateParams::default())
            .unwrap(),
        "config"
    );
}

/// The same with a template file beside it that does not compile: the load
/// does not read it, so it does not fail.
#[test]
fn a_tokenizer_json_named_by_its_path_loads_beside_a_template_file_that_does_not_compile() {
    let dir = tokenizer_json_dir("{% if %}");
    let path = dir.path().join("tokenizer.json");

    let loaded = factory::create_tokenizer_with_chat_template(path.to_str().unwrap(), None);

    assert!(loaded.is_ok(), "{:?}", loaded.err());
}
