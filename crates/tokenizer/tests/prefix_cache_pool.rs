//! A miss of the prefix cache encodes the segments of a long text on the
//! pool and joins their ids in order. The ids it returns, and the ids its
//! entries splice into the later turns of the conversation, are the ids of
//! the uncached encode, for texts below and above the size the pool takes
//! over at, and for a segment so long that the encoder takes the pool again
//! inside the miss. Each case runs in a pool of two threads of its own: a
//! miss takes the pool only where the pool has more than one thread.

#![expect(clippy::expect_used, reason = "tests that stop on a broken setup")]

mod common;

use std::sync::Arc;

use llm_tokenizer::{
    traits::{Encoder, Tokenizer},
    CacheConfig, CachedTokenizer, HuggingFaceTokenizer,
};

const TURN_END: &str = "<|im_end|>";

/// A size the long conversations must pass: a miss hands the segments of a
/// text to the pool from 64 KiB (the rule itself is private to the crate;
/// the cases beside the cache hold its edge).
const POOL_MIN_BYTES: usize = 64 << 10;

/// The size from which the plain encoder itself takes the pool for one text
/// whether or not another call is inside it: 192 KiB, the bytes of two of
/// its takers. A text whose call is alone in the encoder has the pool from
/// 64 KiB (that rule is private to the crate too; the cases beside the
/// encoder hold its edges).
const ENCODER_POOL_MIN_BYTES: usize = 192 << 10;

/// The words of a turn that alone passes [`ENCODER_POOL_MIN_BYTES`]: a word
/// of [`turn`] is 16 bytes or more.
const LONG_TURN_WORDS: u64 = 12_300;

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

/// A small vocabulary of the test's own, with the turn token.
fn small_vocabulary() -> Arc<dyn Tokenizer> {
    Arc::new(HuggingFaceTokenizer::from_tokenizer(
        common::byte_level_bpe(&common::FEW_MERGES, &[TURN_END]),
    ))
}

/// An empty cache of prefixes alone over `inner`.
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
            // Short conversations stay under the size of the pool, long ones
            // pass it with many segments.
            let turns = 2 + draw.below(if conversation % 2 == 0 { 6 } else { 48 });
            let cached = prefix_cached(&inner);
            let mut text = String::new();
            for at in 0..turns {
                let words = 10 + draw.below(500);
                text.push_str(&turn(&mut draw, words));
                if at % 3 != 2 && at + 1 != turns {
                    continue;
                }
                // A request of the conversation so far: a miss the first
                // time, a hit with a rest behind it later, then the same
                // text again.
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

/// A first request of two segments, one of which alone passes the size the
/// encoder takes the pool at. With the long segment first the miss hands
/// its segments to the pool, and inside that task the encoder takes the
/// pool again for the long segment. With it last it is the rest behind the
/// last boundary, which the miss encodes on the calling thread: the encoder
/// takes the pool for it with no task of the miss around it. Through one
/// request, and through a batch, which hands each of its texts to the pool
/// before the miss does, so there both long segments are encoded inside a
/// task of the pool.
#[test]
fn a_miss_with_a_segment_of_the_pool_size_returns_the_uncached_ids() {
    on_a_pool_of_two(|| {
        let inner = small_vocabulary();
        let mut draw = Draw(0x2545_F491_4F6C_DD1D);
        // The long segment first, as the start of the text, and last, behind
        // a turn token.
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
                .filter(|segment| segment.len() >= ENCODER_POOL_MIN_BYTES)
                .count();
            assert_eq!(
                (text.matches(TURN_END).count(), long),
                (2, 1),
                "two segments, one of the size the encoder takes the pool at"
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
