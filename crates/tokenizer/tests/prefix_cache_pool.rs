//! A miss of the prefix cache encodes the segments of a long text on the
//! pool and joins their ids in order. The ids it returns, and the ids its
//! entries splice into the later turns of the conversation, are the ids of
//! the uncached encode, for texts below and above the size the pool takes
//! over at.

#![expect(clippy::expect_used, reason = "tests that stop on a broken setup")]

mod common;

use std::sync::Arc;

use llm_tokenizer::{traits::Tokenizer, CacheConfig, CachedTokenizer, HuggingFaceTokenizer};

const TURN_END: &str = "<|im_end|>";

/// A size the long conversations must pass: the plain encoder takes the pool
/// for a text from 64 KiB, and a miss follows its rule (the rule itself is
/// private to the crate; the cases beside the cache hold its edge).
const POOL_MIN_BYTES: usize = 64 << 10;

/// A small generator, so that the conversations are the same in every run.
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

/// One turn of `words` words out of a few hundred, ended by the turn token.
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

#[test]
fn a_miss_and_the_turns_behind_it_return_the_uncached_ids() {
    let inner: Arc<dyn Tokenizer> = Arc::new(HuggingFaceTokenizer::from_tokenizer(
        common::byte_level_bpe(&common::FEW_MERGES, &[TURN_END]),
    ));
    let prefix_cached = || {
        CachedTokenizer::new(
            Arc::clone(&inner),
            CacheConfig {
                enable_l0: false,
                enable_l1: true,
                l1_max_memory: 1 << 30,
                ..CacheConfig::default()
            },
        )
    };
    let mut draw = Draw(0x9E37_79B9_7F4A_7C15);
    let mut largest_miss = 0;
    for conversation in 0..12_u64 {
        // Short conversations stay under the size of the pool, long ones
        // pass it with many segments.
        let turns = 2 + draw.below(if conversation % 2 == 0 { 6 } else { 48 });
        let cached = prefix_cached();
        let mut text = String::new();
        for at in 0..turns {
            let words = 10 + draw.below(500);
            text.push_str(&turn(&mut draw, words));
            if at % 3 != 2 && at + 1 != turns {
                continue;
            }
            // A request of the conversation so far: a miss the first time,
            // a hit with a rest behind it later, then the same text again.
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
        // The whole conversation as the first request of a cache: a miss
        // over every segment.
        assert_eq!(
            ids(&prefix_cached(), &text),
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
}
