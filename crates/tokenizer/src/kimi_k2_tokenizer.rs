use std::{
    collections::{HashMap, HashSet},
    path::Path,
};

use serde_json::Value;

use crate::traits::TokenIdType;

const NUM_RESERVED_SPECIAL_TOKENS: usize = 256;

/// Byte-identical to the `pat_str` in upstream `tokenization_kimi.py`.
pub(crate) const KIMI_K2_PATTERN: &str = r"[\p{Han}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

pub(crate) fn matches(tokenizer_config: Option<&Value>, dir: &Path) -> bool {
    if tokenizer_config.is_some_and(value_mentions_kimi_tokenizer) {
        return true;
    }
    read_json(&dir.join("config.json")).is_some_and(|config| model_config_is_kimi(&config))
}

/// Fill the 256-slot reserved range from `base_vocab_size` (`len(mergeable_ranks)`, as upstream)
/// with `<|reserved_token_{id}|>`, keeping explicit entries already there.
pub(crate) fn apply_reserved_special_tokens(
    added_tokens: &mut HashMap<String, TokenIdType>,
    base_vocab_size: usize,
) {
    fill_reserved_special_tokens(added_tokens, base_vocab_size, NUM_RESERVED_SPECIAL_TOKENS);
}

/// Name the `count` slots from `base_vocab_size` that hold no token `<|reserved_token_{id}|>`.
pub(crate) fn fill_reserved_special_tokens(
    added_tokens: &mut HashMap<String, TokenIdType>,
    base_vocab_size: usize,
    count: usize,
) {
    let Ok(start) = TokenIdType::try_from(base_vocab_size) else {
        return;
    };

    let occupied_ids: HashSet<TokenIdType> = added_tokens.values().copied().collect();
    for offset in 0..count {
        let id = start + offset as TokenIdType;
        if occupied_ids.contains(&id) {
            continue;
        }

        added_tokens
            .entry(format!("<|reserved_token_{id}|>"))
            .or_insert(id);
    }
}

fn read_json(path: &Path) -> Option<Value> {
    let content = std::fs::read_to_string(path).ok()?;
    serde_json::from_str(&content).ok()
}

fn model_config_is_kimi(config: &Value) -> bool {
    let model_type = config.get("model_type").and_then(Value::as_str);
    matches!(
        model_type,
        Some("kimi_k2") | Some("kimi_k25") | Some("kimi_k3") | Some("kimi_k31")
    )
}

fn value_mentions_kimi_tokenizer(value: &Value) -> bool {
    match value {
        Value::String(s) => mentions_kimi_tokenizer_module(s),
        Value::Array(values) => values.iter().any(value_mentions_kimi_tokenizer),
        Value::Object(map) => map.values().any(value_mentions_kimi_tokenizer),
        _ => false,
    }
}

/// Matches `tokenization_kimi` as a whole dotted-path segment, not a substring.
fn mentions_kimi_tokenizer_module(s: &str) -> bool {
    s.split('.').any(|seg| seg == "tokenization_kimi")
}

#[cfg(test)]
mod tests {
    use base64::{engine::general_purpose::STANDARD, Engine as _};

    use super::*;
    use crate::{
        tiktoken::TiktokenTokenizer,
        traits::{Decoder, Encoder, Tokenizer},
    };

    const MINIMAL_TIKTOKEN_MODEL: &str = "YQ== 0\nYg== 1\n";
    const CONTRACTION_TIKTOKEN_MODEL: &str = "aGVsbG8ncw== 0\naGVsbG8= 1\nJ3M= 2\n";

    /// tiktoken's BPE needs a rank for every input byte.
    fn full_byte_bpe(extra: &[&[u8]]) -> String {
        let mut out = String::new();
        for b in 0u32..256 {
            out.push_str(&format!("{} {}\n", STANDARD.encode([b as u8]), b));
        }
        for (offset, bytes) in extra.iter().enumerate() {
            out.push_str(&format!("{} {}\n", STANDARD.encode(bytes), 256 + offset));
        }
        out
    }

    fn write_kimi_dir(model: &str, tokenizer_config: &str) -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("tiktoken.model"), model).unwrap();
        std::fs::write(dir.path().join("tokenizer_config.json"), tokenizer_config).unwrap();
        dir
    }

    const KIMI_AUTO_MAP_CONFIG: &str = r#"{
        "tokenizer_class": "TikTokenTokenizer",
        "auto_map": {
            "AutoTokenizer": ["tokenization_kimi.TikTokenTokenizer", null]
        }
    }"#;

    fn tokenizer_config(dir: &Path) -> Option<Value> {
        read_json(&dir.join("tokenizer_config.json"))
    }

    #[test]
    fn reserved_special_tokens_are_synthesized() {
        let dir = write_kimi_dir(
            MINIMAL_TIKTOKEN_MODEL,
            r#"{
                "tokenizer_class": "TikTokenTokenizer",
                "auto_map": {
                    "AutoTokenizer": ["tokenization_kimi.TikTokenTokenizer", null]
                },
                "added_tokens_decoder": {
                    "2": { "content": "[BOS]", "special": true },
                    "5": { "content": "<|im_assistant|>", "special": true }
                }
            }"#,
        );
        let tokenizer = TiktokenTokenizer::from_dir(dir.path()).unwrap();

        assert_eq!(tokenizer.vocab_size(), 258);
        assert_eq!(
            tokenizer.decode(&[4], false).unwrap(),
            "<|reserved_token_4|>"
        );
        assert_eq!(tokenizer.decode(&[5], false).unwrap(), "<|im_assistant|>");
        assert_eq!(tokenizer.token_to_id("<|reserved_token_4|>"), Some(4));
        assert_eq!(
            tokenizer.id_to_token(4).as_deref(),
            Some("<|reserved_token_4|>")
        );
    }

    #[test]
    fn qwen4_reserved_special_tokens_are_synthesized() {
        let dir = write_kimi_dir(
            MINIMAL_TIKTOKEN_MODEL,
            r#"{
                "tokenizer_class": "Qwen4Tokenizer",
                "added_tokens_decoder": {
                    "2": { "content": "<|endoftext|>", "special": true }
                }
            }"#,
        );
        let tokenizer = TiktokenTokenizer::from_dir(dir.path()).unwrap();

        assert_eq!(tokenizer.vocab_size(), 278);
        assert_eq!(tokenizer.id_to_token(2).as_deref(), Some("<|endoftext|>"));
        assert_eq!(
            tokenizer.id_to_token(277).as_deref(),
            Some("<|reserved_token_277|>")
        );
        assert_eq!(tokenizer.id_to_token(278), None);
        assert_eq!(
            tokenizer.decode(&[277], false).unwrap(),
            "<|reserved_token_277|>"
        );
    }

    #[test]
    fn matches_via_model_type_kimi_k2() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("tiktoken.model"), MINIMAL_TIKTOKEN_MODEL).unwrap();
        std::fs::write(
            dir.path().join("tokenizer_config.json"),
            r#"{ "added_tokens_decoder": {} }"#,
        )
        .unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            r#"{ "model_type": "kimi_k2" }"#,
        )
        .unwrap();

        assert!(matches(tokenizer_config(dir.path()).as_ref(), dir.path()));
        let tokenizer = TiktokenTokenizer::from_dir(dir.path()).unwrap();
        assert_eq!(
            tokenizer.decode(&[42], false).unwrap(),
            "<|reserved_token_42|>"
        );
    }

    #[test]
    fn matches_via_model_type_kimi_k25() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("tiktoken.model"), MINIMAL_TIKTOKEN_MODEL).unwrap();
        std::fs::write(
            dir.path().join("tokenizer_config.json"),
            r#"{ "added_tokens_decoder": {} }"#,
        )
        .unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            r#"{ "model_type": "kimi_k25" }"#,
        )
        .unwrap();

        assert!(matches(tokenizer_config(dir.path()).as_ref(), dir.path()));
    }

    #[test]
    fn matches_via_model_type_kimi_k3() {
        for model_type in ["kimi_k3", "kimi_k31"] {
            let dir = tempfile::tempdir().unwrap();
            std::fs::write(dir.path().join("tiktoken.model"), MINIMAL_TIKTOKEN_MODEL).unwrap();
            std::fs::write(
                dir.path().join("tokenizer_config.json"),
                r#"{ "added_tokens_decoder": {} }"#,
            )
            .unwrap();
            std::fs::write(
                dir.path().join("config.json"),
                format!(r#"{{ "model_type": "{model_type}" }}"#),
            )
            .unwrap();

            assert!(
                matches(tokenizer_config(dir.path()).as_ref(), dir.path()),
                "{model_type}"
            );
        }
    }

    #[test]
    fn substring_does_not_falsely_match_kimi() {
        assert!(!mentions_kimi_tokenizer_module("tokenization_kimi_v2"));
        assert!(!mentions_kimi_tokenizer_module(
            "my_tokenization_kimi_helper"
        ));
        assert!(mentions_kimi_tokenizer_module("tokenization_kimi"));
        assert!(mentions_kimi_tokenizer_module(
            "tokenization_kimi.TikTokenTokenizer"
        ));
        assert!(mentions_kimi_tokenizer_module(
            "pkg.tokenization_kimi.TikTokenTokenizer"
        ));
    }

    #[test]
    fn uses_kimi_pattern_for_contractions() {
        let dir = write_kimi_dir(CONTRACTION_TIKTOKEN_MODEL, KIMI_AUTO_MAP_CONFIG);
        let tokenizer = TiktokenTokenizer::from_dir(dir.path()).unwrap();
        // The Kimi regex keeps "hello's" as one match (third alternation), so BPE returns rank 0.
        assert_eq!(
            tokenizer.encode("hello's", false).unwrap().token_ids(),
            &[0]
        );
    }

    #[test]
    fn han_input_round_trips_through_kimi_pattern() {
        let model = full_byte_bpe(&[]);
        let dir = write_kimi_dir(&model, KIMI_AUTO_MAP_CONFIG);
        let tokenizer = TiktokenTokenizer::from_dir(dir.path()).unwrap();

        let text = "你好世界 hello!";
        let encoding = tokenizer.encode(text, false).unwrap();
        let decoded = tokenizer.decode(encoding.token_ids(), false).unwrap();
        assert_eq!(decoded, text);
    }
}
