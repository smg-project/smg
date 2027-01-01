use std::{
    sync::{Arc, Barrier},
    thread,
    time::Duration,
};

use super::*;

fn flatten(bs: &[Bytes]) -> Vec<u8> {
    bs.iter().flat_map(|b| b.iter().copied()).collect()
}

#[test]
fn test_single_chunk_round_trip() {
    let asm = ChunkAssembler::new();
    let out = asm
        .receive_chunk("peer", "k", 1, 0, 1, Bytes::from_static(b"hello"))
        .unwrap();
    assert_eq!(flatten(&out), b"hello");
    assert_eq!(asm.in_flight(), 0, "completed assembly should be removed");
}

#[test]
fn test_multi_chunk_in_order() {
    let asm = ChunkAssembler::new();
    assert!(asm
        .receive_chunk("peer", "k", 1, 0, 3, Bytes::from_static(b"aaa"))
        .is_none());
    assert!(asm
        .receive_chunk("peer", "k", 1, 1, 3, Bytes::from_static(b"bbb"))
        .is_none());
    let out = asm
        .receive_chunk("peer", "k", 1, 2, 3, Bytes::from_static(b"ccc"))
        .unwrap();
    assert_eq!(flatten(&out), b"aaabbbccc");
    assert_eq!(asm.in_flight(), 0);
}

#[test]
fn test_multi_chunk_out_of_order() {
    let asm = ChunkAssembler::new();
    assert!(asm
        .receive_chunk("peer", "k", 1, 2, 3, Bytes::from_static(b"ccc"))
        .is_none());
    assert!(asm
        .receive_chunk("peer", "k", 1, 0, 3, Bytes::from_static(b"aaa"))
        .is_none());
    let out = asm
        .receive_chunk("peer", "k", 1, 1, 3, Bytes::from_static(b"bbb"))
        .unwrap();
    assert_eq!(
        flatten(&out),
        b"aaabbbccc",
        "chunks must assemble in index order"
    );
}

#[test]
fn test_generation_reset_discards_older_partials() {
    let asm = ChunkAssembler::new();
    assert!(asm
        .receive_chunk("peer", "k", 5, 0, 3, Bytes::from_static(b"old-0"))
        .is_none());
    assert!(asm
        .receive_chunk("peer", "k", 5, 1, 3, Bytes::from_static(b"old-1"))
        .is_none());

    assert!(asm
        .receive_chunk("peer", "k", 6, 0, 2, Bytes::from_static(b"new-0"))
        .is_none());
    let out = asm
        .receive_chunk("peer", "k", 6, 1, 2, Bytes::from_static(b"new-1"))
        .unwrap();
    assert_eq!(flatten(&out), b"new-0new-1");
}

#[test]
fn test_delayed_older_generation_chunk_is_dropped() {
    let asm = ChunkAssembler::new();
    assert!(asm
        .receive_chunk("peer", "k", 6, 0, 2, Bytes::from_static(b"new-0"))
        .is_none());

    assert!(asm
        .receive_chunk("peer", "k", 5, 0, 3, Bytes::from_static(b"stale-0"))
        .is_none());

    let out = asm
        .receive_chunk("peer", "k", 6, 1, 2, Bytes::from_static(b"new-1"))
        .unwrap();
    assert_eq!(
        flatten(&out),
        b"new-0new-1",
        "stale older chunk must not overwrite newer state"
    );
}

#[test]
fn test_gc_removes_stale_partials() {
    let asm = ChunkAssembler::new();
    assert!(asm
        .receive_chunk("peer", "k", 1, 0, 3, Bytes::from_static(b"aaa"))
        .is_none());
    assert_eq!(asm.in_flight(), 1);

    thread::sleep(Duration::from_millis(50));
    asm.gc(Duration::from_millis(30));
    assert_eq!(asm.in_flight(), 0, "stale partial should be GC'd");
}

#[test]
fn test_gc_keeps_recent_partials() {
    let asm = ChunkAssembler::new();
    assert!(asm
        .receive_chunk("peer", "k", 1, 0, 3, Bytes::from_static(b"aaa"))
        .is_none());
    asm.gc(Duration::from_secs(10));
    assert_eq!(asm.in_flight(), 1, "recent partial should survive gc");
}

#[test]
fn test_gc_skips_complete_assemblies() {
    // `receive_chunk` removes complete assemblies under its shard lock, so none sit in the map;
    // this test pins the defensive `!is_complete()` guard in `gc` even past the timeout.
    let asm = ChunkAssembler::new();
    let old = Instant::now() - Duration::from_secs(60);
    let k: AssemblyKey = ("peer".into(), "complete".into());
    asm.assemblies.insert(
        k.clone(),
        AssemblyState {
            generation: 1,
            received_count: 2,
            payload_bytes: 20,
            chunks: vec![
                Some(Bytes::from(vec![0u8; 10])),
                Some(Bytes::from(vec![0u8; 10])),
            ],
            created_at: old,
        },
    );
    asm.gc(Duration::from_secs(1));
    assert!(
        asm.assemblies.contains_key(&k),
        "gc must not remove a complete assembly"
    );
}

#[test]
fn test_gc_rechecks_timeout_at_remove() {
    // Exercise the real collect→remove race window by driving the two phases manually. Overwrite
    // the entry between phases; the remove_if timeout re-check must spare the fresh state.
    let asm = ChunkAssembler::new();
    let timeout = Duration::from_secs(1);
    let k: AssemblyKey = ("peer".into(), "k".into());

    asm.assemblies.insert(
        k.clone(),
        AssemblyState {
            generation: 1,
            received_count: 0,
            payload_bytes: 0,
            chunks: vec![None, None],
            created_at: Instant::now() - Duration::from_secs(60),
        },
    );

    let expired = asm.collect_expired(timeout);
    assert_eq!(expired, vec![k.clone()]);

    asm.assemblies.insert(
        k.clone(),
        AssemblyState {
            generation: 2,
            received_count: 0,
            payload_bytes: 0,
            chunks: vec![None, None],
            created_at: Instant::now(),
        },
    );

    asm.remove_stale(&expired, timeout);

    let survived = asm.assemblies.get(&k).expect("fresh entry must survive");
    assert_eq!(
        survived.generation, 2,
        "gc evicted the fresh replacement instead of sparing it"
    );
}

#[test]
fn test_malformed_chunk_is_dropped() {
    let asm = ChunkAssembler::new();
    assert!(asm
        .receive_chunk("peer", "k", 1, 0, 0, Bytes::from_static(b"x"))
        .is_none());
    assert!(asm
        .receive_chunk("peer", "k", 1, 5, 3, Bytes::from_static(b"x"))
        .is_none());
    assert_eq!(asm.in_flight(), 0);
}

#[test]
fn test_oversized_total_chunks_is_rejected() {
    let asm = ChunkAssembler::new();
    assert!(asm
        .receive_chunk("peer", "k", 1, 0, u32::MAX, Bytes::from_static(b"x"))
        .is_none());
    assert!(asm
        .receive_chunk(
            "peer",
            "k",
            1,
            0,
            MAX_TOTAL_CHUNKS + 1,
            Bytes::from_static(b"x")
        )
        .is_none());
    assert_eq!(
        asm.in_flight(),
        0,
        "oversized total must not allocate an AssemblyState"
    );
}

#[test]
fn test_bounds_evict_oldest_when_too_many_concurrent() {
    let asm = ChunkAssembler::with_limits(3, usize::MAX);
    for i in 0..4 {
        assert!(asm
            .receive_chunk(
                "peer",
                &format!("k{i}"),
                1,
                0,
                2,
                Bytes::from(vec![0u8; 10])
            )
            .is_none());
        thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(asm.in_flight(), 3, "concurrent cap enforced");
    assert!(
        !asm.assemblies.contains_key(&("peer".into(), "k0".into())),
        "oldest partial (k0) should be evicted"
    );
}

#[test]
fn test_bounds_evict_largest_when_over_byte_cap() {
    let cap = 10_000;
    let asm = ChunkAssembler::with_limits(usize::MAX, cap);
    assert!(asm
        .receive_chunk("peer", "k_small", 1, 0, 2, Bytes::from(vec![0u8; 2_000]))
        .is_none());
    assert!(asm
        .receive_chunk("peer", "k_med", 1, 0, 2, Bytes::from(vec![0u8; 3_000]))
        .is_none());
    assert!(asm
        .receive_chunk("peer", "k_big", 1, 0, 2, Bytes::from(vec![0u8; 6_000]))
        .is_none());

    assert!(
        asm.total_bytes() <= cap,
        "byte cap enforced, total = {}",
        asm.total_bytes()
    );
    assert!(
        !asm.assemblies
            .contains_key(&("peer".into(), "k_big".into())),
        "largest partial (k_big) should be evicted"
    );
}

#[test]
fn test_enforce_bounds_skips_complete_assemblies() {
    let asm = ChunkAssembler::with_limits(1, usize::MAX);
    let k_complete: AssemblyKey = ("peer".into(), "complete".into());
    let k_partial_a: AssemblyKey = ("peer".into(), "partial_a".into());
    let k_partial_b: AssemblyKey = ("peer".into(), "partial_b".into());
    asm.assemblies.insert(
        k_complete.clone(),
        AssemblyState {
            generation: 1,
            received_count: 2,
            payload_bytes: 20,
            chunks: vec![
                Some(Bytes::from(vec![0u8; 10])),
                Some(Bytes::from(vec![0u8; 10])),
            ],
            created_at: Instant::now() - Duration::from_secs(60),
        },
    );
    asm.assemblies.insert(
        k_partial_a.clone(),
        AssemblyState {
            generation: 1,
            received_count: 0,
            payload_bytes: 0,
            chunks: vec![None, None],
            created_at: Instant::now() - Duration::from_secs(30),
        },
    );
    asm.assemblies.insert(
        k_partial_b.clone(),
        AssemblyState {
            generation: 1,
            received_count: 0,
            payload_bytes: 0,
            chunks: vec![None, None],
            created_at: Instant::now(),
        },
    );

    asm.enforce_bounds();

    assert!(
        asm.assemblies.contains_key(&k_complete),
        "complete (even oldest) must not be evicted"
    );
    assert!(
        !asm.assemblies.contains_key(&k_partial_a),
        "oldest incomplete should be evicted"
    );
    assert!(
        asm.assemblies.contains_key(&k_partial_b),
        "newer incomplete survives"
    );
}

#[test]
fn test_enforce_bounds_cap_counts_only_incomplete() {
    let asm = ChunkAssembler::with_limits(1, usize::MAX);
    let k_complete: AssemblyKey = ("peer".into(), "complete".into());
    let k_partial: AssemblyKey = ("peer".into(), "partial".into());
    asm.assemblies.insert(
        k_complete.clone(),
        AssemblyState {
            generation: 1,
            received_count: 2,
            payload_bytes: 20,
            chunks: vec![
                Some(Bytes::from(vec![0u8; 10])),
                Some(Bytes::from(vec![0u8; 10])),
            ],
            created_at: Instant::now(),
        },
    );
    asm.assemblies.insert(
        k_partial.clone(),
        AssemblyState {
            generation: 1,
            received_count: 1,
            payload_bytes: 10,
            chunks: vec![Some(Bytes::from(vec![0u8; 10])), None],
            created_at: Instant::now(),
        },
    );

    let incomplete_count = asm
        .assemblies
        .iter()
        .filter(|e| !e.value().is_complete())
        .count();
    assert_eq!(incomplete_count, 1, "only 'partial' is incomplete");

    asm.enforce_bounds();

    assert!(
        asm.assemblies.contains_key(&k_complete),
        "complete assembly still present"
    );
    assert!(
        asm.assemblies.contains_key(&k_partial),
        "partial must not be evicted — real incomplete count was under cap"
    );
}

#[test]
fn test_enforce_bounds_spares_newer_generation_replacement() {
    // Emulate the race in-process: enforce_bounds selects key "k" at generation 5, then another
    // thread resets it to generation 6; the generation-gated remove_if must spare the replacement.
    let asm = ChunkAssembler::with_limits(1, usize::MAX);
    let k: AssemblyKey = ("peer".into(), "k".into());

    asm.assemblies.insert(
        k.clone(),
        AssemblyState {
            generation: 5,
            received_count: 0,
            payload_bytes: 0,
            chunks: vec![None, None],
            created_at: Instant::now() - Duration::from_secs(60),
        },
    );

    let (picked_key, gen) = asm.oldest_incomplete().expect("have an incomplete");
    assert_eq!(picked_key, k);
    assert_eq!(gen, 5);

    asm.assemblies.insert(
        k.clone(),
        AssemblyState {
            generation: 6,
            received_count: 0,
            payload_bytes: 0,
            chunks: vec![None, None],
            created_at: Instant::now(),
        },
    );

    asm.assemblies.remove_if(&picked_key, |_, state| {
        state.generation == gen && !state.is_complete()
    });

    let survived = asm
        .assemblies
        .get(&k)
        .expect("newer-generation replacement must survive");
    assert_eq!(
        survived.generation, 6,
        "evicted stale gen 5 instead of sparing gen 6"
    );
}

#[test]
fn test_bounds_not_enforced_on_completion() {
    let asm = ChunkAssembler::with_limits(usize::MAX, 10);
    let out = asm
        .receive_chunk("peer", "k", 1, 0, 1, Bytes::from(vec![0u8; 500]))
        .expect("single-chunk completion returns bytes");
    assert_eq!(out.len(), 1, "single-chunk result is one Bytes fragment");
    assert_eq!(out[0].len(), 500);
    assert_eq!(asm.in_flight(), 0);
}

#[test]
fn test_multiple_keys_independent() {
    let asm = ChunkAssembler::new();
    assert!(asm
        .receive_chunk("peer", "a", 1, 0, 2, Bytes::from_static(b"a0"))
        .is_none());
    assert!(asm
        .receive_chunk("peer", "b", 1, 0, 2, Bytes::from_static(b"b0"))
        .is_none());
    assert_eq!(asm.in_flight(), 2);

    let a = asm
        .receive_chunk("peer", "a", 1, 1, 2, Bytes::from_static(b"a1"))
        .unwrap();
    assert_eq!(flatten(&a), b"a0a1");
    assert_eq!(asm.in_flight(), 1, "completing a should not touch b");

    let b = asm
        .receive_chunk("peer", "b", 1, 1, 2, Bytes::from_static(b"b1"))
        .unwrap();
    assert_eq!(flatten(&b), b"b0b1");
    assert_eq!(asm.in_flight(), 0);
}

#[test]
fn test_drop_pending_removes_only_matching_entry() {
    let asm = ChunkAssembler::new();
    assert!(asm
        .receive_chunk("peer", "k", 1, 0, 2, Bytes::from_static(b"aa"))
        .is_none());
    assert!(asm
        .receive_chunk("peer", "other", 1, 0, 2, Bytes::from_static(b"bb"))
        .is_none());
    assert!(asm
        .receive_chunk("other_peer", "k", 1, 0, 2, Bytes::from_static(b"cc"))
        .is_none());
    assert_eq!(asm.in_flight(), 3);

    asm.drop_pending("peer", "k");
    assert_eq!(
        asm.in_flight(),
        2,
        "only (peer, k) should be gone; other entries spared"
    );

    let out = asm
        .receive_chunk("peer", "other", 1, 1, 2, Bytes::from_static(b"22"))
        .unwrap();
    assert_eq!(flatten(&out), b"bb22");
}

#[test]
fn test_drop_pending_on_missing_key_is_noop() {
    let asm = ChunkAssembler::new();
    asm.drop_pending("peer", "nonexistent");
    assert_eq!(asm.in_flight(), 0);
}

#[test]
fn the_bytes_an_assembly_holds_follow_every_fill() {
    let asm = ChunkAssembler::new();
    let key: AssemblyKey = ("peer".to_string(), "k".to_string());
    let payload_held = || {
        let state = asm.assemblies.get(&key).unwrap();
        let walked: usize = state.chunks.iter().flatten().map(Bytes::len).sum();
        let overhead = state.chunks.len() * size_of::<Option<Bytes>>();
        assert_eq!(state.bytes_held(), walked + overhead);
        walked
    };

    assert!(asm
        .receive_chunk("peer", "k", 1, 0, 4, Bytes::from_static(b"abc"))
        .is_none());
    assert!(asm
        .receive_chunk("peer", "k", 1, 2, 4, Bytes::from_static(b"defgh"))
        .is_none());
    assert_eq!(payload_held(), 8);

    assert!(asm
        .receive_chunk("peer", "k", 1, 0, 4, Bytes::from_static(b"a"))
        .is_none());
    assert_eq!(payload_held(), 6, "a repeat replaces what its slot held");

    assert!(asm
        .receive_chunk("peer", "k", 2, 1, 3, Bytes::from_static(b"xy"))
        .is_none());
    assert_eq!(payload_held(), 2, "a newer generation starts from nothing");
}

#[test]
fn a_piece_reads_one_slot_whatever_the_partial_assemblies_hold() {
    let reads = [16, MAX_TOTAL_CHUNKS].map(|total| {
        let asm = ChunkAssembler::new();
        let piece = || Bytes::from_static(&[0u8; 64]);
        for assembly in 0..DEFAULT_MAX_CONCURRENT_ASSEMBLIES {
            let key = format!("k{assembly}");
            for index in 0..total - 1 {
                assert!(asm
                    .receive_chunk("peer", &key, 1, index, total, piece())
                    .is_none());
            }
        }
        assert_eq!(asm.in_flight(), DEFAULT_MAX_CONCURRENT_ASSEMBLIES);

        let before = SLOT_READS.get();
        assert!(asm
            .receive_chunk("peer", "k0", 1, 0, total, piece())
            .is_none());
        SLOT_READS.get() - before
    });
    assert_eq!(
        reads,
        [1, 1],
        "slot reads of one piece, at 16 slots an assembly and at the most"
    );
}

#[test]
fn single_chunk_fast_path_handles_vacant_generation_order_and_mismatch() {
    let asm = ChunkAssembler::new();

    let slot_before = SLOT_READS.get();
    let scan_before = BOUND_SCANS.get();
    let out = asm
        .receive_chunk("peer", "k", 5, 0, 1, Bytes::from_static(b"solo"))
        .expect("vacant single-chunk returns immediately");
    assert_eq!(flatten(&out), b"solo");
    assert_eq!(asm.in_flight(), 0);
    assert_eq!(SLOT_READS.get() - slot_before, 0);
    assert_eq!(BOUND_SCANS.get() - scan_before, 0);

    // Seed an incomplete multi-chunk assembly at generation 5.
    assert!(asm
        .receive_chunk("peer", "k", 5, 0, 3, Bytes::from_static(b"a"))
        .is_none());
    assert!(asm
        .receive_chunk("peer", "k", 5, 1, 3, Bytes::from_static(b"b"))
        .is_none());

    // Older single-chunk is dropped without disturbing gen 5.
    let scan_before = BOUND_SCANS.get();
    assert!(asm
        .receive_chunk("peer", "k", 4, 0, 1, Bytes::from_static(b"old"))
        .is_none());
    assert_eq!(BOUND_SCANS.get() - scan_before, 0);
    assert_eq!(asm.in_flight(), 1);

    // Equal-generation mismatched total (1 != 3) is dropped without disturbing gen 5.
    let scan_before = BOUND_SCANS.get();
    assert!(asm
        .receive_chunk("peer", "k", 5, 0, 1, Bytes::from_static(b"bad-total"))
        .is_none());
    assert_eq!(BOUND_SCANS.get() - scan_before, 0);
    assert_eq!(asm.in_flight(), 1);

    // Newer single-chunk atomically supersedes and drops gen 5 without allocating an AssemblyState.
    let slot_before = SLOT_READS.get();
    let scan_before = BOUND_SCANS.get();
    let out = asm
        .receive_chunk("peer", "k", 6, 0, 1, Bytes::from_static(b"fresh"))
        .expect("newer single-chunk supersedes older partial");
    assert_eq!(flatten(&out), b"fresh");
    assert_eq!(asm.in_flight(), 0);
    assert_eq!(SLOT_READS.get() - slot_before, 0);
    assert_eq!(BOUND_SCANS.get() - scan_before, 0);

    // Pre-existing incomplete 1-slot entry at equal generation still completes and removes cleanly.
    let k: AssemblyKey = ("peer".into(), "k".into());
    asm.assemblies.insert(
        k.clone(),
        AssemblyState {
            generation: 7,
            received_count: 0,
            payload_bytes: 0,
            chunks: vec![None],
            created_at: Instant::now(),
        },
    );
    let out = asm
        .receive_chunk("peer", "k", 7, 0, 1, Bytes::from_static(b"eq1"))
        .expect("equal-gen 1-slot entry completes");
    assert_eq!(flatten(&out), b"eq1");
    assert_eq!(asm.in_flight(), 0);
}

#[test]
fn enforce_bounds_scans_once_in_bounds_and_respects_exact_caps() {
    let asm = ChunkAssembler::with_limits(10, 1024 * 1024);
    for i in 0..5 {
        assert!(asm
            .receive_chunk(
                "peer",
                &format!("bg-{i}"),
                1,
                0,
                4,
                Bytes::from_static(b"data")
            )
            .is_none());
    }

    let before = BOUND_SCANS.get();
    assert!(asm
        .receive_chunk("peer", "bg-0", 1, 1, 4, Bytes::from_static(b"more"))
        .is_none());
    assert_eq!(
        BOUND_SCANS.get() - before,
        1,
        "in-bounds receive_chunk must perform a single shard scan"
    );

    // Mismatched total on equal generation skips enforce_bounds and keeps existing partial intact.
    let before = BOUND_SCANS.get();
    assert!(asm
        .receive_chunk("peer", "bg-0", 1, 2, 5, Bytes::from_static(b"wrong"))
        .is_none());
    assert_eq!(BOUND_SCANS.get() - before, 0);

    // Non-power-of-two reassembly allocates exact output Vec capacity and preserves duplicate override.
    for (idx, body) in [
        (3u32, &b"3"[..]),
        (0, b"old0"),
        (1, b"1"),
        (4, b"4"),
        (0, b"0"),
    ] {
        assert!(asm
            .receive_chunk("peer", "exact5", 1, idx, 5, Bytes::copy_from_slice(body))
            .is_none());
    }
    let out = asm
        .receive_chunk("peer", "exact5", 1, 2, 5, Bytes::from_static(b"2"))
        .expect("5-chunk assembly completes");
    assert_eq!(flatten(&out), b"01234");
    assert_eq!(out.capacity(), 5, "assemble pre-sizes output Vec to total");

    // Exact byte cap boundary: bytes == max_bytes must NOT evict; +1 byte must evict.
    let exact_bytes = 2 * size_of::<Option<Bytes>>() + 100;
    let byte_asm = ChunkAssembler::with_limits(usize::MAX, exact_bytes);
    assert!(byte_asm
        .receive_chunk("peer", "fit", 1, 0, 2, Bytes::from(vec![1u8; 100]))
        .is_none());
    assert_eq!(byte_asm.in_flight(), 1, "exact byte cap must not evict");
    assert_eq!(byte_asm.total_bytes(), exact_bytes);

    assert!(byte_asm
        .receive_chunk("peer", "over", 1, 0, 2, Bytes::from(vec![2u8; 101]))
        .is_none());
    assert_eq!(byte_asm.in_flight(), 1, "largest entry over cap evicted");
    assert!(byte_asm
        .assemblies
        .contains_key(&("peer".into(), "fit".into())));
    assert!(!byte_asm
        .assemblies
        .contains_key(&("peer".into(), "over".into())));

    // Both caps exceeded at once: oldest evicted for count, then largest evicted for bytes.
    let tiny_cap = 2 * size_of::<Option<Bytes>>() + 10;
    let both_asm = ChunkAssembler::with_limits(1, tiny_cap);
    both_asm.assemblies.insert(
        ("peer".into(), "old".into()),
        AssemblyState {
            generation: 1,
            received_count: 1,
            payload_bytes: 5,
            chunks: vec![Some(Bytes::from(vec![0u8; 5])), None],
            created_at: Instant::now() - Duration::from_secs(10),
        },
    );
    assert!(both_asm
        .receive_chunk("peer", "big", 1, 0, 2, Bytes::from(vec![0u8; 50]))
        .is_none());
    assert_eq!(
        both_asm.in_flight(),
        0,
        "count eviction drops old, byte eviction then drops oversized big"
    );

    // Count eviction alone clears the byte cap, so the refreshed total must spare the survivor.
    let refresh_asm = ChunkAssembler::with_limits(1, 2 * size_of::<Option<Bytes>>() + 10);
    refresh_asm.assemblies.insert(
        ("peer".into(), "old".into()),
        AssemblyState {
            generation: 1,
            received_count: 1,
            payload_bytes: 100,
            chunks: vec![Some(Bytes::from(vec![0u8; 100])), None],
            created_at: Instant::now() - Duration::from_secs(10),
        },
    );
    assert!(refresh_asm
        .receive_chunk("peer", "new", 1, 0, 2, Bytes::from(vec![0u8; 10]))
        .is_none());
    assert_eq!(refresh_asm.in_flight(), 1);
    assert!(refresh_asm
        .assemblies
        .contains_key(&("peer".into(), "new".into())));
}

#[test]
fn concurrent_chunks_complete_exactly_once_and_generation_reset_is_race_free() {
    let asm = Arc::new(ChunkAssembler::new());
    const THREADS: usize = 4;
    const CHUNKS_PER_THREAD: u32 = 8;
    const TOTAL: u32 = THREADS as u32 * CHUNKS_PER_THREAD;

    for gen in 1..=40u64 {
        let barrier = Arc::new(Barrier::new(THREADS));
        let mut handles = Vec::with_capacity(THREADS);
        for tid in 0..THREADS {
            let asm = Arc::clone(&asm);
            let barrier = Arc::clone(&barrier);
            handles.push(thread::spawn(move || {
                barrier.wait();
                let mut completed = None;
                let start = tid as u32 * CHUNKS_PER_THREAD;
                for idx in start..start + CHUNKS_PER_THREAD {
                    let body = Bytes::from(vec![(idx as u8).wrapping_add(gen as u8); 4]);
                    if let Some(out) = asm.receive_chunk("peer", "race", gen, idx, TOTAL, body) {
                        assert!(completed.is_none(), "thread completed twice");
                        completed = Some(out);
                    }
                }
                completed
            }));
        }

        let results: Vec<Vec<Bytes>> = handles
            .into_iter()
            .filter_map(|h| h.join().expect("worker panicked"))
            .collect();
        assert_eq!(
            results.len(),
            1,
            "gen {gen}: exactly one thread must take the completed assembly"
        );
        assert_eq!(results[0].len(), TOTAL as usize);
        for (idx, chunk) in results[0].iter().enumerate() {
            assert_eq!(
                chunk.as_ref(),
                &[(idx as u8).wrapping_add(gen as u8); 4],
                "gen {gen} chunk {idx}"
            );
        }
        assert_eq!(asm.in_flight(), 0);
    }

    // Race completion of generation g against superseding generation g + 1 (single- and multi-chunk).
    for step in 0..80u64 {
        let g = 1_000 + step * 2;
        assert!(asm
            .receive_chunk("peer", "gen-race", g, 0, 2, Bytes::from_static(b"g0-"))
            .is_none());
        let barrier = Arc::new(Barrier::new(3));
        let next_total = if step % 2 == 0 { 1 } else { 2 };

        let h_finish = {
            let asm = Arc::clone(&asm);
            let barrier = Arc::clone(&barrier);
            thread::spawn(move || {
                barrier.wait();
                asm.receive_chunk("peer", "gen-race", g, 1, 2, Bytes::from_static(b"g1"))
            })
        };
        let h_next = {
            let asm = Arc::clone(&asm);
            let barrier = Arc::clone(&barrier);
            thread::spawn(move || {
                barrier.wait();
                asm.receive_chunk(
                    "peer",
                    "gen-race",
                    g + 1,
                    0,
                    next_total,
                    Bytes::from_static(b"n0"),
                )
            })
        };
        let h_gc = {
            let asm = Arc::clone(&asm);
            let barrier = Arc::clone(&barrier);
            thread::spawn(move || {
                barrier.wait();
                asm.gc(Duration::from_secs(60));
            })
        };

        let r_finish = h_finish.join().expect("finish thread panicked");
        let r_next = h_next.join().expect("next thread panicked");
        h_gc.join().expect("gc thread panicked");

        if let Some(out) = r_finish {
            assert_eq!(flatten(&out), b"g0-g1");
            if next_total == 1 {
                assert_eq!(asm.in_flight(), 0);
            }
        } else if next_total == 1 {
            // If gen g + 1 completed and cleared the slot first, delayed chunk g starts a partial.
            assert_eq!(asm.in_flight(), 1);
            asm.drop_pending("peer", "gen-race");
        }
        if next_total == 1 {
            let out = r_next.expect("newer single-chunk always completes");
            assert_eq!(flatten(&out), b"n0");
            assert_eq!(asm.in_flight(), 0);
        } else {
            assert!(r_next.is_none());
            let out = asm
                .receive_chunk("peer", "gen-race", g + 1, 1, 2, Bytes::from_static(b"-n1"))
                .expect("newer multi-chunk generation must remain intact and completable");
            assert_eq!(flatten(&out), b"n0-n1");
            assert_eq!(asm.in_flight(), 0);
        }
    }
}
