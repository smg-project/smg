#![expect(clippy::expect_used, reason = "a test that stops on a broken setup")]
#![expect(
    clippy::print_stdout,
    reason = "the bytes each encode allocated are the test's finding"
)]

mod common;

use std::sync::atomic::Ordering;

use common::counting_alloc::{Counting, ALLOCATED};
use llm_tokenizer::{traits::Encoder, HuggingFaceTokenizer};
use tokenizers::Tokenizer;

#[global_allocator]
static GLOBAL: Counting = Counting;

/// Pieces of 90 bytes, well above the 64 the encoder caches by count.
const CLAUSES: usize = 6;
const CHARACTERS: usize = 30;

fn byte_level_bpe() -> Tokenizer {
    common::byte_level_bpe(&[], &["<|endoftext|>"])
}

fn prompt() -> String {
    let mut seed = 0x1234_5678_9abc_def1u64;
    let mut prompt = String::new();
    for clause in 0..CLAUSES {
        for _ in 0..CHARACTERS {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            prompt.push(char::from_u32(0x4E00 + (seed % 0x51A5) as u32).expect("a character"));
        }
        prompt.push(if clause % 2 == 0 { '，' } else { '。' });
    }
    prompt
}

#[test]
fn a_prompt_of_long_pieces_is_encoded_again_without_the_model() {
    let prompt = prompt();
    let reference = byte_level_bpe()
        .encode(prompt.as_str(), false)
        .expect("the reference encode");
    let tokenizer = HuggingFaceTokenizer::from_tokenizer(byte_level_bpe());

    let before = ALLOCATED.load(Ordering::Relaxed);
    let first = tokenizer.encode(&prompt, false).expect("the first encode");
    let first_bytes = ALLOCATED.load(Ordering::Relaxed) - before;
    let before = ALLOCATED.load(Ordering::Relaxed);
    let second = tokenizer.encode(&prompt, false).expect("the second encode");
    let second_bytes = ALLOCATED.load(Ordering::Relaxed) - before;
    println!("bytes allocated by the first encode {first_bytes}, by the second {second_bytes}");

    assert_eq!(first.token_ids(), reference.get_ids());
    assert_eq!(second.token_ids(), reference.get_ids());
    assert_eq!(first.token_ids().len(), prompt.len(), "one id per byte");
    assert!(
        second_bytes * 2 < first_bytes,
        "the second encode allocated {second_bytes} bytes against {first_bytes} for the first"
    );
}
