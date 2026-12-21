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

#[tokio::test]
async fn a_discovered_template_that_cannot_be_loaded_leaves_a_released_tiktoken_load_standing() {
    let dir = tiktoken_dir("{}");
    std::fs::write(dir.path().join("chat_template.json"), "{ not json").expect("the template file");
    let path = dir.path().to_str().expect("a UTF-8 path");

    let released = factory::create_tokenizer_async_with_chat_template(path, None).await;
    let current = factory::create_registered_tokenizer(path, None, false).await;

    assert!(released.is_ok(), "{:?}", released.err());
    assert!(current.is_err());
    assert!(TiktokenTokenizer::from_dir(dir.path()).is_err());
}

#[tokio::test]
async fn a_split_pattern_key_of_a_tiktoken_configuration_is_not_read_by_a_released_load() {
    let dir = tiktoken_dir(r#"{"pretokenize_regex": "("}"#);
    let path = dir.path().to_str().expect("a UTF-8 path");

    let released = factory::create_tokenizer_async_with_chat_template(path, None).await;
    let current = factory::create_registered_tokenizer(path, None, false).await;

    assert!(released.is_ok(), "{:?}", released.err());
    assert!(current.is_err());
    assert!(TiktokenTokenizer::from_dir(dir.path()).is_err());
}

#[tokio::test]
async fn a_tokenizer_json_named_by_its_path_renders_the_template_of_its_configuration() {
    let dir = tokenizer_json_dir("beside");
    let path = dir.path().join("tokenizer.json");
    let path = path.to_str().expect("a UTF-8 path");
    let messages = [serde_json::json!({"role": "user", "content": "hello"})];
    let rendered = |tokenizer: std::sync::Arc<dyn llm_tokenizer::traits::Tokenizer>| {
        tokenizer
            .apply_chat_template(&messages, ChatTemplateParams::default())
            .expect("a rendered prompt")
    };

    let released = factory::create_tokenizer_async_with_chat_template(path, None).await;
    let current = factory::create_registered_tokenizer(path, None, false).await;

    assert_eq!(rendered(released.expect("a released load")), "config");
    assert_eq!(
        rendered(current.expect("a load with remote code")),
        "beside"
    );
}

#[tokio::test]
async fn a_tokenizer_json_named_by_its_path_loads_beside_a_template_file_that_does_not_compile() {
    let dir = tokenizer_json_dir("{% if %}");
    let path = dir.path().join("tokenizer.json");
    let path = path.to_str().expect("a UTF-8 path");

    let released = factory::create_tokenizer_async_with_chat_template(path, None).await;
    let current = factory::create_registered_tokenizer(path, None, false).await;

    assert!(released.is_ok(), "{:?}", released.err());
    assert!(current.is_err());
}

#[tokio::test]
async fn a_tiktoken_model_beside_a_template_that_does_not_load_loads_by_create_tokenizer_async() {
    let dir = tiktoken_dir("{}");
    std::fs::write(dir.path().join("chat_template.json"), "{ not json").expect("the template file");

    let loaded = factory::create_tokenizer_async(dir.path().to_str().expect("a UTF-8 path")).await;

    assert!(loaded.is_ok(), "{:?}", loaded.err());
}

#[test]
fn the_blocking_entry_does_not_read_the_split_pattern_key_of_a_local_tiktoken_folder() {
    let dir = tiktoken_dir(r#"{"pretokenize_regex": "("}"#);

    let loaded = factory::create_tokenizer_with_chat_template_blocking(
        dir.path().to_str().expect("a UTF-8 path"),
        None,
    );

    assert!(loaded.is_ok(), "{:?}", loaded.err());
}

#[test]
fn a_tokenizer_json_loads_by_its_file_entries_beside_a_template_file_that_does_not_compile() {
    let dir = tokenizer_json_dir("{% if %}");
    let path = dir.path().join("tokenizer.json");
    let path = path.to_str().expect("a UTF-8 path");

    let by_factory = factory::create_tokenizer_from_file(path);
    let by_tokenizer = llm_tokenizer::Tokenizer::from_file_with_chat_template(path, None);

    assert!(by_factory.is_ok(), "{:?}", by_factory.err());
    assert!(by_tokenizer.is_ok(), "{:?}", by_tokenizer.err());
}

#[tokio::test]
async fn a_tiktoken_file_named_by_its_path_loads_as_released_without_remote_code() {
    let dir = tiktoken_dir(r#"{"pretokenize_regex": "("}"#);
    std::fs::write(dir.path().join("chat_template.json"), "{ not json").expect("the template file");
    let path = dir.path().join("tiktoken.model");
    let path = path.to_str().expect("a UTF-8 path");

    let by_file = factory::create_tokenizer_from_file(path);
    let released = factory::create_tokenizer_async_with_chat_template(path, None).await;
    let current = factory::create_registered_tokenizer(path, None, false).await;

    assert!(by_file.is_ok(), "{:?}", by_file.err());
    assert!(released.is_ok(), "{:?}", released.err());
    assert!(current.is_err());
}
