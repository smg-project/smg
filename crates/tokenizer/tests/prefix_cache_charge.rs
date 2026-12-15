//! What the prefix cache charges its budget against what it keeps. An entry
//! keeps the ids of its prefix and a few fixed-size records; the text the
//! prefix covers is hashed and never stored, so it is no part of the charge.
//! A separate executable with one case, so the allocator's count of live
//! bytes is the cache's own.

mod common;

use std::sync::{atomic::Ordering, Arc};

use common::counting_alloc::{Counting, LIVE};
use llm_tokenizer::{
    traits::{Encoder, Tokenizer},
    CacheConfig, CachedTokenizer, HuggingFaceTokenizer,
};

#[global_allocator]
static GLOBAL: Counting = Counting;

const TURN_END: &str = "<|im_end|>";

/// One conversation of about 8 KiB whose only boundary ends its long turn:
/// a miss seeds one prefix entry of several thousand ids for it.
fn conversation(k: usize) -> String {
    let turn: String = (0..330)
        .map(|word| format!("talk{k}about{word} the hello "))
        .collect();
    format!("{turn}{TURN_END}the end")
}

#[test]
fn the_prefix_cache_charges_its_budget_what_its_entries_keep() {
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
    let texts: Vec<String> = (0..16).map(conversation).collect();
    // Every word through the library's own word cache and every buffer the
    // cached path sets up once on this thread, on a cache that is dropped:
    // what stays live below is what the measured cache keeps.
    let warm = prefix_cached();
    for text in &texts {
        warm.encode(text, false).expect("the warm-up encode");
    }
    drop(warm);

    let cached = prefix_cached();
    let before = LIVE.load(Ordering::Relaxed);
    for text in &texts {
        cached.encode(text, false).expect("the miss encodes");
    }
    let kept = LIVE.load(Ordering::Relaxed).saturating_sub(before);
    let stats = cached.l1_cache_stats().expect("the prefix cache is on");
    assert_eq!(
        stats.entries,
        texts.len(),
        "one prefix entry a conversation"
    );
    let charged = stats.memory_bytes;
    assert!(
        charged * 10 <= kept * 11 && kept * 10 <= charged * 11,
        "{} entries charge the budget {charged} bytes and keep {kept}: more than a tenth apart",
        stats.entries
    );
}
