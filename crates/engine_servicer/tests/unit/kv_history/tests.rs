use kv_index::salt::content_hash_with_seed;
use smg_grpc_client::common_proto::{
    kv_cache_event, EngineDisaggregation, EngineLoad, KvBlock, KvBlocksRemoved, KvBlocksStored,
    KvCacheCleared, KvCacheEvent, KvCacheTier, NamedValue,
};

use super::*;

fn batch(seq: u64, events: usize) -> KvEventBatch {
    KvEventBatch {
        sequence_number: seq,
        timestamp: 1.0,
        events: (0..events)
            .map(|id| KvCacheEvent {
                event_id: id as u64,
                data: Some(kv_cache_event::Data::Cleared(KvCacheCleared::default())),
            })
            .collect(),
        dp_rank: None,
        snapshot: None,
        load: None,
    }
}

fn seqs(batches: &[HistoryBatch]) -> Vec<u64> {
    batches
        .iter()
        .map(|b| b.decode().expect("decodes").sequence_number)
        .collect()
}

#[test]
fn serves_cursors_inside_the_window_and_names_why_not_otherwise() {
    let mut history = History::new(10, usize::MAX);
    assert_eq!(history.after(0), Err(Window::Empty));
    assert!(!history.complete_from_start());
    for seq in 3..=7 {
        history.push(seq, EncodedBatch::new(&batch(seq, 1)));
    }
    assert_eq!((history.oldest(), history.newest()), (Some(3), Some(7)));
    assert_eq!(seqs(&history.after(2).unwrap()), vec![3, 4, 5, 6, 7]);
    assert_eq!(seqs(&history.after(5).unwrap()), vec![6, 7]);
    assert_eq!(
        history.after(6).unwrap()[0].decode(),
        Some(batch(7, 1)),
        "a replayed batch is the one pushed"
    );
    assert!(
        history.after(7).unwrap().is_empty(),
        "nothing after the newest"
    );
    assert_eq!(history.after(1), Err(Window::Behind { oldest: 3 }));
    assert_eq!(history.after(8), Err(Window::Ahead { newest: 7 }));
    assert!(
        !history.complete_from_start(),
        "the publisher's first batches were never seen"
    );
}

#[test]
fn evicts_by_count_and_by_bytes_keeping_the_window_contiguous() {
    let mut history = History::new(3, usize::MAX);
    for seq in 0..=5 {
        history.push(seq, EncodedBatch::new(&batch(seq, 1)));
    }
    assert_eq!(
        (history.oldest(), history.newest(), history.len()),
        (Some(3), Some(5), 3)
    );
    assert_eq!(seqs(&history.after(2).unwrap()), vec![3, 4, 5]);
    assert_eq!(history.after(1), Err(Window::Behind { oldest: 3 }));

    // Sequences 1..=5 encode to the same size (sequence 0 is elided).
    let per_batch = batch(1, 4).encoded_len() + ENTRY_OVERHEAD;
    let mut bounded = History::new(1_000, per_batch * 2 + 1);
    for seq in 1..=5 {
        bounded.push(seq, EncodedBatch::new(&batch(seq, 4)));
    }
    assert_eq!(bounded.len(), 2, "two batches fit the byte budget");
    assert_eq!(bounded.oldest(), Some(4));
    assert!(bounded.bytes() <= per_batch * 2 + 1);
}

#[test]
fn holes_keep_their_slot_and_are_skipped_on_resume() {
    let mut history = History::new(10, usize::MAX);
    history.push(0, EncodedBatch::new(&batch(0, 1)));
    history.push_lost(1);
    history.push_lost(2);
    history.push(3, EncodedBatch::new(&batch(3, 1)));
    assert_eq!(history.holes(), 2);
    assert_eq!(history.newest(), Some(3));
    assert_eq!(seqs(&history.after(0).unwrap()), vec![3]);
    assert_eq!(seqs(&history.after(1).unwrap()), vec![3]);
    assert!(
        !history.complete_from_start(),
        "a hole means a batch is missing"
    );
    let mut small = History::new(2, usize::MAX);
    small.push(0, EncodedBatch::new(&batch(0, 1)));
    small.push_lost(1);
    small.push(2, EncodedBatch::new(&batch(2, 1)));
    assert_eq!(small.oldest(), Some(1));
    assert_eq!(small.holes(), 1);
    small.push(3, EncodedBatch::new(&batch(3, 1)));
    assert_eq!((small.oldest(), small.holes()), (Some(2), 0));
}

#[test]
fn a_complete_window_from_zero_is_the_publishers_whole_state() {
    let mut history = History::new(10, usize::MAX);
    history.push(0, EncodedBatch::new(&batch(0, 1)));
    history.push(1, EncodedBatch::new(&batch(1, 1)));
    assert!(history.complete_from_start());
    assert_eq!(seqs(&history.all()), vec![0, 1]);
    history.clear();
    assert!(history.is_empty());
    assert_eq!(history.after(0), Err(Window::Empty));
    history.push(0, EncodedBatch::new(&batch(0, 1)));
    assert!(
        history.complete_from_start(),
        "a new incarnation starts over"
    );
}

#[test]
fn a_run_of_lost_sequences_keeps_only_what_the_window_would() {
    let mut history = History::new(4, usize::MAX);
    history.push_lost_range(0, 9);
    assert_eq!((history.oldest(), history.newest()), (Some(6), Some(9)));
    assert_eq!((history.len(), history.holes()), (4, 4));
    history.push(10, EncodedBatch::new(&batch(10, 1)));
    assert_eq!(history.after(5), Err(Window::Behind { oldest: 7 }));
    assert_eq!(seqs(&history.after(6).unwrap()), vec![10]);
    assert!(!history.complete_from_start());
    let mut short = History::new(10, usize::MAX);
    short.push(0, EncodedBatch::new(&batch(0, 1)));
    short.push_lost_range(1, 3);
    short.push(4, EncodedBatch::new(&batch(4, 1)));
    assert_eq!((history.len() + short.len(), short.holes()), (9, 3));
    assert_eq!(seqs(&short.after(0).unwrap()), vec![4]);
    short.push_lost_range(5, 4);
    assert_eq!(short.newest(), Some(4), "an empty run is nothing");
}

#[test]
fn a_non_contiguous_append_is_ignored() {
    let mut history = History::new(10, usize::MAX);
    history.push(0, EncodedBatch::new(&batch(0, 1)));
    history.push(5, EncodedBatch::new(&batch(5, 1)));
    assert_eq!(history.newest(), Some(0));
}

#[test]
fn unbroken_after_rejects_suffixes_with_holes_but_allows_earlier_holes() {
    let mut history = History::new(10, usize::MAX);
    assert_eq!(history.unbroken_after(0), None);
    history.push_lost(0);
    history.push_lost(1);
    history.push(2, EncodedBatch::new(&batch(2, 1)));
    history.push(3, EncodedBatch::new(&batch(3, 1)));
    assert_eq!(history.unbroken_after(0), None);
    assert_eq!(seqs(&history.unbroken_after(1).unwrap()), vec![2, 3]);
    assert_eq!(seqs(&history.unbroken_after(2).unwrap()), vec![3]);
    assert!(history.unbroken_after(3).unwrap().is_empty());
    assert_eq!(history.unbroken_after(4), None);

    history.push_lost(4);
    history.push_lost(5);
    history.push(6, EncodedBatch::new(&batch(6, 1)));
    assert_eq!(history.unbroken_after(2), None);
    assert_eq!(history.unbroken_after(3), None);
    assert_eq!(history.unbroken_after(4), None);
    assert_eq!(seqs(&history.unbroken_after(5).unwrap()), vec![6]);

    let mut small = History::new(2, usize::MAX);
    for seq in 0..=3 {
        small.push(seq, EncodedBatch::new(&batch(seq, 1)));
    }
    assert_eq!(small.unbroken_after(0), None);
    assert_eq!(seqs(&small.unbroken_after(1).unwrap()), vec![2, 3]);
}

#[test]
fn shared_flat_history_replays_without_encoding_and_guards_legacy_resume() {
    let legacy_batch = KvEventBatch {
        sequence_number: 0,
        timestamp: 1.0,
        events: vec![KvCacheEvent {
            event_id: 1,
            data: Some(kv_cache_event::Data::Stored(KvBlocksStored {
                blocks: vec![KvBlock {
                    block_hash: 10,
                    token_ids: vec![1, 2, 3, 4],
                    block_size: 4,
                    cache_level: Some(1),
                    ..Default::default()
                }],
                tier: Some(99),
                lora_name: Some("adapter".to_string()),
                cache_salt: Some("salt".to_string()),
                ..Default::default()
            })),
        }],
        ..Default::default()
    };
    let seed = namespace_seed(Some("adapter"), Some("salt"));
    let expected_hash = content_hash_with_seed(&[1, 2, 3, 4], seed).0;
    let flat_batch = KvEventBatch {
        sequence_number: 1,
        timestamp: 2.0,
        events: vec![KvCacheEvent {
            event_id: 2,
            data: Some(kv_cache_event::Data::Stored(KvBlocksStored {
                block_hashes: vec![11],
                content_hashes: vec![content_hash_with_seed(&[5, 6, 7, 8], seed).0],
                block_size: 4,
                tier: Some(KvCacheTier::Device as i32),
                lora_name: Some("adapter".to_string()),
                cache_salt: Some("salt".to_string()),
                ..Default::default()
            })),
        }],
        ..Default::default()
    };

    let push_flat = |h: &mut History, seq: u64, b: KvEventBatch| -> Arc<KvEventBatch> {
        let mut p = FlatBatch::prepare(&b);
        h.push_flat(seq, &mut p, b).0
    };

    let mut history = History::new(2, usize::MAX);
    history.push(0, EncodedBatch::new(&legacy_batch));
    let pushed_flat = push_flat(&mut history, 1, flat_batch.clone());
    assert_eq!(*pushed_flat, flat_batch);

    assert!(history.complete_from_start_for(true));
    assert!(!history.complete_from_start_for(false));
    assert_eq!(history.after_for(0, false), Err(Window::Tokenless));
    assert_eq!(seqs(&history.after_for(0, true).unwrap()), vec![1]);

    let replayed_fast: Vec<KvEventBatch> = history
        .all()
        .into_iter()
        .map(|entry| {
            let mut b = entry.decode().expect("decodes");
            project_batch_prehashed(&mut b);
            b
        })
        .collect();
    let Some(kv_cache_event::Data::Stored(projected)) = &replayed_fast[0].events[0].data else {
        panic!("expected projected stored event");
    };
    assert!(projected.blocks.is_empty());
    assert_eq!(projected.block_hashes, vec![10]);
    assert_eq!(projected.content_hashes, vec![expected_hash]);
    assert_eq!(projected.block_hashes.capacity(), 1);
    assert_eq!(projected.content_hashes.capacity(), 1);
    assert_eq!(projected.block_size, 4);
    assert_eq!(projected.tier, Some(KvCacheTier::Host as i32));
    assert_eq!(replayed_fast[1], flat_batch);

    let mut prepared = FlatBatch::prepare(&legacy_batch);
    assert!(!prepared.2);
    let mut prepared_history = History::new(2, usize::MAX);
    let (prepared_flat, retired) =
        prepared_history.push_flat(0, &mut prepared, legacy_batch.clone());
    assert!(retired.is_empty());
    assert_eq!(*prepared_flat, replayed_fast[0]);
    let Some(kv_cache_event::Data::Stored(shared_stored)) = &prepared_flat.events[0].data else {
        panic!("expected stored");
    };
    assert_eq!(shared_stored.content_hashes.capacity(), 1);
    assert_eq!(shared_stored.block_hashes.capacity(), 1);
    assert!(!prepared_history.complete_from_start_for(false));

    history.push(2, EncodedBatch::new(&batch(2, 1)));
    assert_eq!(history.oldest(), Some(1));
    assert_eq!(history.flat_only, 1);
    assert_eq!(seqs(&history.after_for(1, false).unwrap()), vec![2]);
    history.push(3, EncodedBatch::new(&batch(3, 1)));
    assert_eq!(history.flat_only, 0);
    assert_eq!(seqs(&history.after_for(1, false).unwrap()), vec![2, 3]);

    let content_only = KvEventBatch {
        sequence_number: 4,
        events: vec![KvCacheEvent {
            event_id: 5,
            data: Some(kv_cache_event::Data::Stored(KvBlocksStored {
                content_hashes: vec![expected_hash],
                ..Default::default()
            })),
        }],
        ..Default::default()
    };
    push_flat(&mut history, 4, content_only);
    assert_eq!(history.after_for(3, false), Err(Window::Tokenless));
    assert_eq!(history.unbroken_after_for(3, false), None);
    assert_eq!(seqs(&history.unbroken_after_for(3, true).unwrap()), vec![4]);
}

#[test]
fn flat_stored_preserves_exact_capacity_tiers_and_byte_accounting() {
    for (tier, cache_level, block_size, expected_tier, expected_bs) in [
        (None, Some(0), 16, Some(KvCacheTier::Device as i32), 16),
        (
            Some(KvCacheTier::Unspecified as i32),
            Some(1),
            8,
            Some(KvCacheTier::Host as i32),
            8,
        ),
        (None, Some(2), 4, Some(KvCacheTier::Disk as i32), 4),
        (None, Some(3), 4, Some(KvCacheTier::External as i32), 4),
        (None, Some(9), 4, Some(KvCacheTier::External as i32), 4),
        (None, Some(-1), -4, Some(KvCacheTier::External as i32), 0),
        (
            Some(KvCacheTier::Host as i32),
            Some(0),
            4,
            Some(KvCacheTier::Host as i32),
            4,
        ),
        (None, None, 4, None, 4),
    ] {
        let mut b = KvEventBatch {
            events: vec![KvCacheEvent {
                event_id: 1,
                data: Some(kv_cache_event::Data::Stored(KvBlocksStored {
                    blocks: (0..3)
                        .map(|i| KvBlock {
                            block_hash: i + 1,
                            token_ids: vec![10 + i as u32],
                            block_size,
                            cache_level,
                            ..Default::default()
                        })
                        .collect(),
                    tier,
                    ..Default::default()
                })),
            }],
            ..Default::default()
        };
        project_batch_prehashed(&mut b);
        let Some(kv_cache_event::Data::Stored(s)) = &b.events[0].data else {
            panic!("stored");
        };
        assert_eq!(s.tier, expected_tier);
        assert_eq!(s.block_size, expected_bs);
        assert_eq!(s.block_hashes.capacity(), 3);
        assert_eq!(s.content_hashes.capacity(), 3);
    }

    let empty_base = KvEventBatch::default();
    let empty_bytes = FlatBatch::prepare(&empty_base).1;
    assert_eq!(empty_bytes, size_of::<KvEventBatch>());

    let with_events = KvEventBatch {
        events: vec![
            KvCacheEvent {
                event_id: 1,
                data: Some(kv_cache_event::Data::Stored(KvBlocksStored {
                    blocks: vec![KvBlock {
                        block_hash: 1,
                        token_ids: vec![1, 2],
                        block_size: 2,
                        ..Default::default()
                    }],
                    medium: Some("GPU".to_string()),
                    kv_cache_spec_kind: Some("full_attention".to_string()),
                    ownership: Some("eng".to_string()),
                    session_id: Some("sess".to_string()),
                    lora_name: Some("lora".to_string()),
                    cache_salt: Some("salt".to_string()),
                    ..Default::default()
                })),
            },
            KvCacheEvent {
                event_id: 2,
                data: Some(kv_cache_event::Data::Removed(KvBlocksRemoved {
                    block_hashes: vec![1, 2, 3],
                    medium: Some("CPU".to_string()),
                    ownership: Some("own".to_string()),
                    ..Default::default()
                })),
            },
            KvCacheEvent {
                event_id: 3,
                data: Some(kv_cache_event::Data::Cleared(KvCacheCleared {
                    ownership: Some("clr".to_string()),
                })),
            },
            KvCacheEvent {
                event_id: 4,
                data: None,
            },
        ],
        load: Some(EngineLoad {
            values: vec![NamedValue {
                name: "kv_usage".to_string(),
                unit: "ratio".to_string(),
                value: 0.5,
                ..Default::default()
            }],
            disaggregation: Some(EngineDisaggregation {
                mode: "prefill".to_string(),
                ..Default::default()
            }),
            ..Default::default()
        }),
        ..Default::default()
    };
    let expected_bytes = size_of::<KvEventBatch>()
        + with_events.events.capacity() * size_of::<KvCacheEvent>()
        + size_of::<NamedValue>()
        + "kv_usage".len()
        + "ratio".len()
        + "prefill".len()
        + 2 * size_of::<u64>()
        + "GPU".len()
        + "full_attention".len()
        + "eng".len()
        + "sess".len()
        + "lora".len()
        + "salt".len()
        + 3 * size_of::<u64>()
        + "CPU".len()
        + "own".len()
        + "clr".len();
    let prep = FlatBatch::prepare(&with_events);
    assert_eq!(prep.1, expected_bytes);
    assert!(!prep.2);
}

#[test]
fn prepared_flat_byte_estimate_evicts_large_flat_batches() {
    let n_blocks = 512usize;
    let make_large_batch = |seq: u64| KvEventBatch {
        sequence_number: seq,
        events: vec![KvCacheEvent {
            event_id: seq + 1,
            data: Some(kv_cache_event::Data::Stored(KvBlocksStored {
                blocks: (0..n_blocks)
                    .map(|i| KvBlock {
                        block_hash: (seq * 1_000 + i as u64) as i64 + 1,
                        token_ids: vec![1, 2, 3, 4],
                        block_size: 4,
                        ..Default::default()
                    })
                    .collect(),
                session_id: Some("s".repeat(1_024)),
                ..Default::default()
            })),
        }],
        ..Default::default()
    };

    let b0 = make_large_batch(0);
    let mut prep0 = FlatBatch::prepare(&b0);
    let min_expected = n_blocks * (size_of::<i64>() + size_of::<u64>()) + 1_024;
    let est = prep0.1;
    assert!(est >= min_expected + size_of::<KvEventBatch>() + size_of::<KvCacheEvent>());

    let mut history = History::new(16, est + ENTRY_OVERHEAD + 64);
    let (_, retired) = history.push_flat(0, &mut prep0, b0);
    assert!(retired.is_empty());
    assert_eq!(history.len(), 1);
    assert!(history.bytes() >= min_expected);

    let b1 = make_large_batch(1);
    let mut prep1 = FlatBatch::prepare(&b1);
    let (_, retired) = history.push_flat(1, &mut prep1, b1);
    assert_eq!(retired.len(), 1);
    assert_eq!(history.len(), 1);
    assert_eq!(history.oldest(), Some(1));
    assert_eq!(history.newest(), Some(1));
}

#[test]
fn evicting_and_clearing_shared_flat_batches_return_retired_arcs() {
    let push = |history: &mut History, seq: u64| {
        let b = batch(seq, 1);
        let mut prep = FlatBatch::prepare(&b);
        history.push_flat(seq, &mut prep, b)
    };
    let mut history = History::new(2, usize::MAX);
    let (arc0, retired) = push(&mut history, 0);
    assert!(retired.is_empty());
    let (arc1, retired) = push(&mut history, 1);
    assert!(retired.is_empty());

    let (arc2, retired) = push(&mut history, 2);
    assert_eq!(retired.len(), 1);
    assert!(Arc::ptr_eq(&retired[0], &arc0));
    drop(retired);

    let retired = history.push_encoded(3, EncodedBatch::new(&batch(3, 1)));
    assert_eq!(retired.len(), 1);
    assert!(Arc::ptr_eq(&retired[0], &arc1));
    drop(retired);

    let retired = history.push_lost_range(4, 5);
    assert_eq!(retired.len(), 1);
    assert!(Arc::ptr_eq(&retired[0], &arc2));
    drop(retired);

    assert!(history.push_lost_range(7, 6).is_empty());
    assert!(history.push_lost_range(6, 6).is_empty());
    assert_eq!(history.newest(), Some(6));

    let (arc7, retired) = push(&mut history, 7);
    assert!(retired.is_empty());
    let cleared = history.clear();
    assert_eq!(cleared.len(), 1);
    assert!(Arc::ptr_eq(&cleared[0], &arc7));

    let mut non_contig = History::new(2, usize::MAX);
    non_contig.push(0, EncodedBatch::new(&batch(0, 1)));
    assert!(non_contig.push_lost_range(5, 6).is_empty());
    assert_eq!(non_contig.newest(), Some(0));
    assert!(non_contig.push_lost_range(5, 7).is_empty());
    assert_eq!(
        (non_contig.oldest(), non_contig.newest()),
        (Some(6), Some(7))
    );

    let mut contig = History::new(4, usize::MAX);
    contig.push(10, EncodedBatch::new(&batch(10, 1)));
    assert!(contig.push_lost_range(11, 12).is_empty());
    assert_eq!((contig.oldest(), contig.newest()), (Some(10), Some(12)));
}
