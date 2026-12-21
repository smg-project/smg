#![expect(clippy::expect_used, reason = "tests that stop on a broken setup")]

mod common;

use std::sync::Arc;

use llm_tokenizer::{
    traits::{Encoder, Tokenizer},
    CacheConfig, CachedTokenizer, HuggingFaceTokenizer,
};

const TURN_END: &str = "<|im_end|>";

/// Size the long conversations must pass: the plain encoder takes the pool for a text from 64 KiB;
/// a miss follows its rule (private to the crate; the cases beside the cache hold its edge).
const POOL_MIN_BYTES: usize = 64 << 10;

const LONG_TURN_WORDS: u64 = 4_500;

struct Draw(u64);

impl Draw {
    fn below(&mut self, bound: u64) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) % bound
    }
}

fn turn(draw: &mut Draw, words: u64) -> String {
    let mut text = String::new();
    for _ in 0..words {
        text.push_str("talk");
        text.push_str(&draw.below(400).to_string());
        text.push_str(" the hello ");
    }
    text.push_str(TURN_END);
    text
}

fn ids(tokenizer: &dyn Tokenizer, text: &str) -> Vec<u32> {
    tokenizer
        .encode(text, false)
        .expect("encode")
        .token_ids()
        .to_vec()
}

fn small_vocabulary() -> Arc<dyn Tokenizer> {
    Arc::new(HuggingFaceTokenizer::from_tokenizer(
        common::byte_level_bpe(&common::FEW_MERGES, &[TURN_END]),
    ))
}

fn prefix_cached(inner: &Arc<dyn Tokenizer>) -> CachedTokenizer {
    CachedTokenizer::new(
        Arc::clone(inner),
        CacheConfig {
            enable_l0: false,
            enable_l1: true,
            l1_max_memory: 1 << 30,
            ..CacheConfig::default()
        },
    )
}

/// Runs `case` in a pool of two threads, whatever the host: the global pool
/// of a host with one core has one thread, and there no miss takes the pool.
fn on_a_pool_of_two(case: impl FnOnce() + Send) {
    rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .expect("a pool of two threads")
        .install(case);
}

#[test]
fn a_miss_and_the_turns_behind_it_return_the_uncached_ids() {
    on_a_pool_of_two(|| {
        let inner = small_vocabulary();
        let mut draw = Draw(0x9E37_79B9_7F4A_7C15);
        let mut largest_miss = 0;
        for conversation in 0..12_u64 {
            let turns = 2 + draw.below(if conversation % 2 == 0 { 6 } else { 48 });
            let cached = prefix_cached(&inner);
            let mut text = String::new();
            for at in 0..turns {
                let words = 10 + draw.below(500);
                text.push_str(&turn(&mut draw, words));
                if at % 3 != 2 && at + 1 != turns {
                    continue;
                }
                let request = format!("{text}the next question");
                let uncached = ids(inner.as_ref(), &request);
                for round in 0..2 {
                    assert_eq!(
                        ids(&cached, &request),
                        uncached,
                        "conversation {conversation}, turn {at}, round {round}, {} bytes",
                        request.len()
                    );
                }
            }
            assert_eq!(
                ids(&prefix_cached(&inner), &text),
                ids(inner.as_ref(), &text),
                "conversation {conversation}, a miss of {} bytes",
                text.len()
            );
            largest_miss = largest_miss.max(text.len());
        }
        assert!(
            largest_miss >= POOL_MIN_BYTES,
            "no conversation reached the size of the pool: {largest_miss} bytes"
        );
    });
}

#[test]
fn a_miss_with_a_segment_of_the_pool_size_returns_the_uncached_ids() {
    on_a_pool_of_two(|| {
        let inner = small_vocabulary();
        let mut draw = Draw(0x2545_F491_4F6C_DD1D);
        let long_first = format!(
            "{}{}the next question",
            turn(&mut draw, LONG_TURN_WORDS),
            turn(&mut draw, 40)
        );
        let long_last = format!(
            "{}{}",
            turn(&mut draw, 40),
            turn(&mut draw, LONG_TURN_WORDS)
        );
        let texts = [long_first.as_str(), long_last.as_str()];
        for text in texts {
            let long = text
                .split_inclusive(TURN_END)
                .filter(|segment| segment.len() >= POOL_MIN_BYTES)
                .count();
            assert_eq!(
                (text.matches(TURN_END).count(), long),
                (2, 1),
                "two segments, one of the size of the pool"
            );
            assert_eq!(
                ids(&prefix_cached(&inner), text),
                ids(inner.as_ref(), text),
                "a miss of {} bytes",
                text.len()
            );
        }
        let batch = prefix_cached(&inner)
            .encode_batch(&texts, false)
            .expect("encode");
        assert_eq!(batch.len(), texts.len());
        for (encoding, text) in batch.iter().zip(texts) {
            assert_eq!(
                encoding.token_ids(),
                ids(inner.as_ref(), text),
                "a miss of {} bytes in a batch",
                text.len()
            );
        }
    });
}
