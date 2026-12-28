#![expect(clippy::expect_used, reason = "a test that stops on a broken setup")]

mod common;

use std::sync::{atomic::Ordering, Mutex, PoisonError};

use common::counting_alloc::{Counting, LIVE};
use llm_tokenizer::{traits::Encoder, HuggingFaceTokenizer};
use tokenizers::Tokenizer;

#[global_allocator]
static GLOBAL: Counting = Counting;

fn letters_bpe() -> Tokenizer {
    let vocab: Vec<String> = ('a'..='z')
        .enumerate()
        .map(|(id, letter)| format!("\"{letter}\":{id}"))
        .collect();
    let json = format!(
        concat!(
            "{{\"version\":\"1.0\",\"truncation\":null,\"padding\":null,\"added_tokens\":[],",
            "\"normalizer\":null,\"pre_tokenizer\":{{\"type\":\"Whitespace\"}},",
            "\"post_processor\":null,\"decoder\":null,",
            "\"model\":{{\"type\":\"BPE\",\"dropout\":null,\"unk_token\":null,",
            "\"continuing_subword_prefix\":null,\"end_of_word_suffix\":null,\"fuse_unk\":false,",
            "\"byte_fallback\":false,\"ignore_merges\":false,\"vocab\":{{{}}},\"merges\":[]}}}}"
        ),
        vocab.join(",")
    );
    Tokenizer::from_bytes(json.as_bytes()).expect("a letters-only BPE tokenizer")
}

fn word(mut i: usize) -> String {
    let mut word = String::with_capacity(12);
    for _ in 0..12 {
        word.push((b'a' + (i % 26) as u8) as char);
        i /= 26;
    }
    word
}

static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

fn keeps_a_bounded_cache(tokenizer: &HuggingFaceTokenizer) {
    let _one_at_a_time = ONE_AT_A_TIME.lock().unwrap_or_else(PoisonError::into_inner);
    tokenizer
        .encode(&word(usize::MAX / 7), false)
        .expect("the warm-up encode");
    let before = LIVE.load(Ordering::Relaxed);
    for i in 0..20_000 {
        let text = word(i);
        let encoding = tokenizer.encode(&text, false).expect("an encode");
        assert_eq!(encoding.token_ids().len(), 12, "one id per letter");
    }
    let kept = LIVE.load(Ordering::Relaxed).saturating_sub(before);
    assert!(
        kept < 1 << 20,
        "the thread's BPE word cache kept {kept} bytes after 20,000 distinct words"
    );
}

#[test]
fn a_thread_that_encodes_many_distinct_words_keeps_a_bounded_cache() {
    keeps_a_bounded_cache(&HuggingFaceTokenizer::from_tokenizer(letters_bpe()));
}

#[test]
fn the_file_loader_bounds_the_cache_of_the_model_it_reads() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let path = dir.path().join("tokenizer.json");
    std::fs::write(
        &path,
        letters_bpe()
            .to_string(false)
            .expect("the tokenizer serializes"),
    )
    .expect("the tokenizer file");
    let tokenizer = HuggingFaceTokenizer::from_file(path.to_str().expect("a utf-8 path"))
        .expect("the tokenizer loads");
    keeps_a_bounded_cache(&tokenizer);
}
