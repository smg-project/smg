//! A WordPiece load copies the vocabulary's pieces of up to 15 bytes into a
//! packed table the encoder asks before the model's map. It takes them from
//! the load's own listing of the vocabulary's text, not from the copy of the
//! whole map that the model hands out: that copy was a string and a map
//! entry per piece, all freed at once at the end of the load, and the pages
//! they took stayed resident under the tables placed after them.

#![expect(clippy::expect_used, reason = "a test that stops on a broken setup")]

mod common;

use common::counting_alloc::{calls, Counting};
use llm_tokenizer::{
    traits::{Encoder, Encoding},
    HuggingFaceTokenizer,
};
use serde_json::{json, Map, Value};

#[global_allocator]
static GLOBAL: Counting = Counting;

const SPECIAL: &[&str] = &["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"];

/// A tokenizer file of the shape the direct encoder takes: the special
/// tokens, the letters a to z alone and behind the continuation prefix, then
/// `pieces`.
fn definition(pieces: &[String]) -> Value {
    let mut vocabulary = Map::new();
    let letters = ('a'..='z').flat_map(|c| [c.to_string(), format!("##{c}")]);
    let all = SPECIAL
        .iter()
        .map(|piece| (*piece).to_owned())
        .chain(letters)
        .chain(pieces.iter().cloned());
    for piece in all {
        let id = vocabulary.len();
        vocabulary.insert(piece, json!(id));
    }
    let added: Vec<Value> = SPECIAL
        .iter()
        .enumerate()
        .map(|(id, content)| {
            json!({"id": id, "content": content, "single_word": false, "lstrip": false,
                "rstrip": false, "normalized": false, "special": true})
        })
        .collect();
    json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added,
        "normalizer": {"type": "BertNormalizer", "clean_text": true,
            "handle_chinese_chars": true, "strip_accents": null, "lowercase": true},
        "pre_tokenizer": {"type": "BertPreTokenizer"},
        "post_processor": null,
        "decoder": {"type": "WordPiece", "prefix": "##", "cleanup": true},
        "model": {"type": "WordPiece", "unk_token": "[UNK]", "continuing_subword_prefix": "##",
            "max_input_chars_per_word": 100, "vocab": vocabulary},
    })
}

/// Distinct words of five to eight letters, and as many of them again
/// behind the continuation prefix.
fn words(count: usize) -> Vec<String> {
    (0..count)
        .map(|i| {
            let mut word: String = format!("{i:05}")
                .bytes()
                .map(|digit| char::from(b'a' + digit - b'0'))
                .collect();
            word.push_str(&"q".repeat(i % 4));
            if i % 2 == 1 {
                word.insert_str(0, "##");
            }
            word
        })
        .collect()
}

/// The file of `pieces`, written into `folder`, and its path.
fn file(folder: &tempfile::TempDir, pieces: &[String]) -> String {
    let path = folder.path().join(format!("{}.json", pieces.len()));
    std::fs::write(&path, definition(pieces).to_string()).expect("the file");
    path.to_str().expect("a path of text").to_owned()
}

/// A piece more costs a WordPiece load from a file fewer than six allocator
/// calls (5.5 when this was written). The copy of the model's whole map the
/// packed table was taken from cost one call a piece more.
#[test]
fn a_piece_more_costs_a_wordpiece_load_no_copy_of_the_models_map() {
    let folder = tempfile::tempdir().expect("a folder");
    let (few, many) = (words(100), words(2_100));
    let load = |pieces: &[String]| {
        let path = file(&folder, pieces);
        let before = calls();
        let tokenizer = HuggingFaceTokenizer::from_file(&path).expect("the tokenizer");
        let made = calls() - before;
        drop(tokenizer);
        made
    };
    let added = load(&many) - load(&few);
    let pieces = many.len() - few.len();
    assert!(
        added < pieces * 6,
        "{pieces} pieces added {added} allocator calls to a WordPiece load"
    );
}

/// A tokenizer loaded from its file, whose table is taken from the read's
/// listing, encodes as the library does: short pieces, whole and behind the
/// continuation prefix, and words longer than any piece the table keys.
#[test]
fn a_wordpiece_file_encodes_as_the_library_does() {
    let folder = tempfile::tempdir().expect("a folder");
    let mut pieces = words(2_000);
    pieces.push("abcdefghijklmnopqrst".to_owned());
    pieces.push("##uvwxyzabcdefghijkl".to_owned());
    let path = file(&folder, &pieces);
    let ours = HuggingFaceTokenizer::from_file(&path).expect("the tokenizer");
    let library = tokenizers::Tokenizer::from_file(&path).expect("the library's tokenizer");
    let text = "Aaaaa aaaabqq aaaacq aaaadqqqaaaae! abcdefghijklmnopqrstuvwxyzabcdefghijkl \
        abcdefghijklmnopqrstu zzz [MASK] baaaa, ababa.";
    let expected = library
        .encode(text, false)
        .expect("the library encodes")
        .get_ids()
        .to_vec();
    match ours.encode(text, false).expect("the crate encodes") {
        Encoding::Plain(ids) => assert_eq!(ids, expected),
        other => panic!("the text left the direct encoder: {other:?}"),
    }
}
