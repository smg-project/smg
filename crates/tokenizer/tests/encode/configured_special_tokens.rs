#![expect(clippy::expect_used, reason = "a test that stops on a broken setup")]

use llm_tokenizer::{traits::Encoder, HuggingFaceTokenizer};
use serde_json::{json, Map, Value};
use tokenizers::Tokenizer;

use crate::{common, common::FEW_MERGES};

const BOS: &str = "<|startoftext|>";
const EOS: &str = "<|endoftext|>";

type ConfigFlags = Option<(Option<bool>, Option<bool>)>;

const TEXTS: &[&str] = &[
    "hello world",
    "the theory, then: hello<|endoftext|>the end\n",
    "  leading spaces, tabs\t and Ünïcödé, 1234 numbers",
    "",
];

fn byte_level_bpe() -> Tokenizer {
    common::byte_level_bpe(&FEW_MERGES, &[BOS, EOS])
}

fn checkpoint(flags: ConfigFlags) -> (tempfile::TempDir, String) {
    let dir = tempfile::tempdir().expect("a directory");
    let path = dir.path().join("tokenizer.json");
    byte_level_bpe().save(&path, false).expect("the file");
    if let Some((add_bos, add_eos)) = flags {
        let mut config = Map::new();
        config.insert("bos_token".into(), json!(BOS));
        config.insert("eos_token".into(), json!(EOS));
        if let Some(add_bos) = add_bos {
            config.insert("add_bos_token".into(), json!(add_bos));
        }
        if let Some(add_eos) = add_eos {
            config.insert("add_eos_token".into(), json!(add_eos));
        }
        std::fs::write(
            dir.path().join("tokenizer_config.json"),
            Value::Object(config).to_string(),
        )
        .expect("the configuration");
    }
    let path = path.to_str().expect("a UTF-8 path").to_owned();
    (dir, path)
}

fn ids(tokenizer: &Tokenizer, text: &str, add_special_tokens: bool) -> Vec<u32> {
    tokenizer
        .encode(text, add_special_tokens)
        .expect("the reference encode")
        .get_ids()
        .to_vec()
}

#[test]
fn the_file_alone_adds_no_token_on_request() {
    let (_dir, path) = checkpoint(None);
    let bare = Tokenizer::from_file(&path).expect("the file loads");
    for text in TEXTS {
        assert_eq!(ids(&bare, text, true), ids(&bare, text, false), "{text:?}");
    }
}

#[test]
fn the_configured_bos_and_eos_are_added_on_request_where_the_file_adds_none() {
    let shapes: &[(ConfigFlags, bool, bool)] = &[
        (Some((Some(true), None)), true, false),
        (Some((Some(true), Some(false))), true, false),
        (Some((Some(true), Some(true))), true, true),
        (Some((None, Some(true))), false, true),
        (Some((Some(false), Some(false))), false, false),
        (Some((None, None)), false, false),
        (None, false, false),
    ];
    for &(flags, bos, eos) in shapes {
        let (_dir, path) = checkpoint(flags);
        let bare = Tokenizer::from_file(&path).expect("the file loads");
        let ours = HuggingFaceTokenizer::from_file(&path).expect("the crate loads it");
        let bos_id = bare.token_to_id(BOS).expect("the BOS id");
        let eos_id = bare.token_to_id(EOS).expect("the EOS id");
        for text in TEXTS {
            let file_ids = ids(&bare, text, false);
            let mut expected = Vec::with_capacity(file_ids.len() + 2);
            if bos {
                expected.push(bos_id);
            }
            expected.extend_from_slice(&file_ids);
            if eos {
                expected.push(eos_id);
            }
            assert_eq!(
                ours.encode(text, true).expect("an encode").token_ids(),
                expected.as_slice(),
                "{flags:?} {text:?}: the ids with special tokens requested"
            );
            assert_eq!(
                ours.encode(text, false).expect("an encode").token_ids(),
                file_ids.as_slice(),
                "{flags:?} {text:?}: without the flag the ids are the file's"
            );
        }
    }
}

#[test]
fn a_cross_check_compares_with_the_same_pipeline_or_with_the_flag_off() {
    let (_dir, path) = checkpoint(Some((Some(true), None)));
    let bare = Tokenizer::from_file(&path).expect("the file loads");
    let ours = HuggingFaceTokenizer::from_file(&path).expect("the crate loads it");
    let pipeline = ours.tokenizers_pipeline();
    let bos_id = bare.token_to_id(BOS).expect("the BOS id");
    for text in TEXTS {
        for add_special_tokens in [false, true] {
            let got = ours
                .encode(text, add_special_tokens)
                .expect("an encode")
                .token_ids()
                .to_vec();
            assert_eq!(
                got,
                ids(pipeline, text, add_special_tokens),
                "{text:?} ({add_special_tokens}): the crate's own pipeline agrees"
            );
            let file = ids(&bare, text, add_special_tokens);
            if add_special_tokens {
                assert_eq!(
                    got.first(),
                    Some(&bos_id),
                    "{text:?}: the configured BOS leads"
                );
                assert_eq!(
                    got[1..],
                    file[..],
                    "{text:?}: one leading id, the rest the file's"
                );
            } else {
                assert_eq!(
                    got, file,
                    "{text:?}: the file read alone agrees with the flag off"
                );
            }
        }
    }
}
