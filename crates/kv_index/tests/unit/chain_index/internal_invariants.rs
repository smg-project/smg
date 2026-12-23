use super::*;

#[test]
fn a_lookup_reports_more_than_eighty_partial_holders_on_one_run() {
    let index = ChainIndex::with_max_workers(128);
    let chain = [content(501, 0), content(501, 1)];
    let blocks = blocks_of(&chain);
    let w0 = index.intern_worker("w0").expect("id");
    let mut map0 = ChainBlockMap::default();
    index
        .apply_stored(w0, &blocks, None, &mut map0)
        .expect("store full chain");
    let run_id = map0.get(blocks[0].seq_hash).expect("mapped").run;
    index
        .slab
        .next
        .store((RUN_DIR * RUN_CHUNK) as u32, Ordering::Relaxed);
    for worker in 1..=85usize {
        let id = index.intern_worker(&format!("w{worker}")).expect("id");
        let mut map = ChainBlockMap::default();
        index
            .apply_stored(id, &blocks[..1], None, &mut map)
            .expect("store partial prefix");
    }
    let run = index.slab.run(run_id);
    assert_eq!(run.len(), 2);
    assert_eq!(
        index.arena.table_live(run.partials.load(Ordering::Relaxed)),
        85
    );
    let found = index.find_matches(&chain, false);
    assert_eq!(found.scores.len(), 86);
    assert_eq!(found.scores.get(&w0), Some(&2));
    for worker in 1..=85u32 {
        assert_eq!(found.scores.get(&worker), Some(&1), "worker {worker}");
    }
    assert_eq!(index.find_matches(&chain, true).scores.len(), 86);
}

#[test]
fn single_block_chains_differing_in_first_mix_bits_do_not_collide() {
    let index = ChainIndex::with_max_workers(8);
    let w = index.intern_worker("w").expect("id");
    let mut map = ChainBlockMap::default();
    let hashes = [
        ContentHash(0),
        ContentHash(1),
        ContentHash(1 << 33),
        ContentHash((1 << 33) | 1),
    ];
    for hash in hashes {
        index
            .apply_stored(w, &blocks_of(&[hash]), None, &mut map)
            .expect("store single-block chain");
    }
    for hash in hashes {
        assert_eq!(scores(&index, &[hash]), vec![(w, 1)], "hash {hash:?}");
    }
}

#[test]
fn single_block_chains_differing_in_second_mix_bits_do_not_collide() {
    // Multiplicative inverse of MurmurHash3's first constant (0xFF51_AFD7_ED55_8CCD) mod 2^64.
    const M1_INV: u64 = 0x4f74_430c_22a5_4005;
    let index = ChainIndex::with_max_workers(8);
    let w = index.intern_worker("w").expect("id");
    let mut map = ChainBlockMap::default();
    let salt = 0x9E37_79B9_7F4A_7C15u64.rotate_left(23);
    let pair = [1u64 << 33, (1u64 << 33) | 1].map(|after_mul| {
        let before_mul = after_mul.wrapping_mul(M1_INV);
        let unmixed = before_mul ^ (before_mul >> 33);
        ContentHash(unmixed ^ index.child_key_xor ^ salt)
    });
    assert_ne!(
        index.child_key(0, pair[0].0),
        index.child_key(0, pair[1].0),
        "distinct content hashes must map to distinct child keys"
    );
    for hash in pair {
        index
            .apply_stored(w, &blocks_of(&[hash]), None, &mut map)
            .expect("store single-block chain");
    }
    for hash in pair {
        assert_eq!(scores(&index, &[hash]), vec![(w, 1)], "hash {hash:?}");
    }
}

#[test]
fn resolving_an_offset_past_a_runs_length_returns_none() {
    let index = ChainIndex::with_max_workers(8);
    let w = index.intern_worker("w").expect("id");
    let mut map = ChainBlockMap::default();
    let chain: Vec<ContentHash> = (0..4).map(|p| content(502, p)).collect();
    let blocks = blocks_of(&chain);
    index
        .apply_stored(w, &blocks, None, &mut map)
        .expect("store");
    let run_id = map.get(blocks[0].seq_hash).expect("mapped").run;
    assert_eq!(
        index.resolve(BlockRef {
            run: run_id,
            offset: 3,
        }),
        Some((
            BlockRef {
                run: run_id,
                offset: 3,
            },
            0
        ))
    );
    assert_eq!(
        index.resolve(BlockRef {
            run: run_id,
            offset: 4,
        }),
        None
    );
}

#[test]
fn forwards_to_waits_for_a_two_step_split_to_publish_its_forward() {
    let index = ChainIndex::with_max_workers(8);
    let w = index.intern_worker("w").expect("id");
    let mut map = ChainBlockMap::default();
    let first: Vec<ContentHash> = (0..4).map(|p| content(503, p)).collect();
    let first_blocks = blocks_of(&first);
    index
        .apply_stored(w, &first_blocks, None, &mut map)
        .expect("store first");
    let second: Vec<ContentHash> = (0..2).map(|p| content(504, p)).collect();
    let second_blocks = blocks_of(&second);
    index
        .apply_stored(w, &second_blocks, None, &mut map)
        .expect("store suffix");
    let run_id = map.get(first_blocks[0].seq_hash).expect("first").run;
    let suffix_id = map.get(second_blocks[0].seq_hash).expect("suffix").run;
    let (run, writer) = index.slab.run_and_writer(run_id);
    let suffix_gen = index.slab.run(suffix_id).generation();
    let gate = std::sync::Barrier::new(2);
    let forwarded = std::thread::scope(|scope| {
        let meta = writer.meta.lock();
        let grown = index.forwards_room(writer).expect("forwards room");
        run.begin_update();
        run.len.store(2, Ordering::Relaxed);
        run.end_update();
        let reader = scope.spawn(|| {
            gate.wait();
            index.forwards_to(
                BlockRef {
                    run: run_id,
                    offset: 2,
                },
                BlockRef {
                    run: suffix_id,
                    offset: 0,
                },
            )
        });
        gate.wait();
        for _ in 0..8 {
            std::thread::yield_now();
        }
        index.add_forward(run, writer, grown, 2, suffix_id, suffix_gen);
        drop(meta);
        reader.join().expect("reader thread")
    });
    assert!(forwarded);
    assert_eq!(
        index.resolve(BlockRef {
            run: run_id,
            offset: 2,
        }),
        Some((
            BlockRef {
                run: suffix_id,
                offset: 0,
            },
            suffix_gen
        ))
    );
}

#[test]
fn a_capped_four_slot_child_table_compacts_its_tombstone_on_refusal() {
    let mut index = ChainIndex::with_max_workers(8);
    // 10 words caps child tables at 4 slots (fan-out cap 3) so a single tombstone exceeds 1/8.
    index.lower_arena_cap(10);
    assert_eq!(index.arena.largest_table_slots(), 4);
    let w = index.intern_worker("w").expect("id");
    let mut map = ChainBlockMap::default();
    let parent = content(505, 0);
    let chains: Vec<[ContentHash; 2]> = (0..6).map(|i| [parent, content(506, i)]).collect();
    for chain in &chains[..4] {
        index
            .apply_stored(w, &blocks_of(chain), None, &mut map)
            .expect("store within 4-slot cap");
    }
    assert_eq!(index.stats().child_entries, 3);
    index.apply_removed(w, &[blocks_of(&chains[1])[1].seq_hash], &mut map);
    assert_eq!(index.stats().child_tombstones, 1);
    index
        .apply_stored(w, &blocks_of(&chains[4]), None, &mut map)
        .expect("refill third live child leaving one tombstone");
    assert_eq!(
        (index.stats().child_entries, index.stats().child_tombstones),
        (3, 1)
    );
    assert!(matches!(
        index.apply_stored(w, &blocks_of(&chains[5]), None, &mut map),
        Err(ApplyError::ArenaCapReached { placed: 1 })
    ));
    let stats = index.stats();
    assert_eq!(
        (
            stats.child_entries,
            stats.child_tombstones,
            stats.cap_refusals
        ),
        (3, 0, 1)
    );
    for idx in [0, 2, 3, 4] {
        assert_eq!(scores(&index, &chains[idx]), vec![(w, 2)]);
    }
}

#[test]
fn a_child_table_compacts_past_half_dead_after_arena_space_returns() {
    let index = ChainIndex::with_max_workers(8);
    let w = index.intern_worker("w").expect("id");
    let mut map = ChainBlockMap::default();
    let parent_a = content(507, 0);
    let chains_a: Vec<[ContentHash; 2]> = (0..11).map(|i| [parent_a, content(508, i)]).collect();
    for chain in &chains_a {
        index
            .apply_stored(w, &blocks_of(chain), None, &mut map)
            .expect("store parent A child");
    }
    let parent_b = content(509, 0);
    let chains_b: Vec<[ContentHash; 2]> = (0..4).map(|i| [parent_b, content(510, i)]).collect();
    for chain in &chains_b {
        index
            .apply_stored(w, &blocks_of(chain), None, &mut map)
            .expect("store parent B child");
    }
    let run_a = index.head_entry(parent_a.0).expect("parent A").0;
    let run_b = index.head_entry(parent_b.0).expect("parent B").0;
    assert_eq!(
        index
            .arena
            .table_slots(index.slab.run(run_a).children.load(Ordering::Acquire)),
        16
    );
    assert_eq!(
        index
            .arena
            .table_slots(index.slab.run(run_b).children.load(Ordering::Acquire)),
        4
    );
    end_the_arena_keeping_free_arrays(&index);
    for chain in &chains_a[1..=8] {
        index.apply_removed(w, &[blocks_of(chain)[1].seq_hash], &mut map);
    }
    assert_eq!(index.stats().child_tombstones, 8);
    for chain in &chains_b[1..=3] {
        index.apply_removed(w, &[blocks_of(chain)[1].seq_hash], &mut map);
    }
    assert_eq!(index.stats().child_tombstones, 8);
    index.apply_removed(w, &[blocks_of(&chains_a[9])[1].seq_hash], &mut map);
    assert_eq!(index.stats().child_tombstones, 0);
    assert_eq!(index.stats().child_entries, 1);
    assert_eq!(scores(&index, &chains_a[10]), vec![(w, 2)]);
}

#[test]
fn unnested_partial_table_publication_advances_run_version_by_two() {
    let index = ChainIndex::with_max_workers(8);
    let w0 = index.intern_worker("w0").expect("id");
    let w1 = index.intern_worker("w1").expect("id");
    let (mut map0, mut map1) = (ChainBlockMap::default(), ChainBlockMap::default());
    let chain: Vec<ContentHash> = (0..4).map(|p| content(511, p)).collect();
    let blocks = blocks_of(&chain);
    index
        .apply_stored(w0, &blocks, None, &mut map0)
        .expect("store full run");
    let run_id = map0.get(blocks[0].seq_hash).expect("mapped").run;
    let run = index.slab.run(run_id);
    assert_eq!(run.version.load(Ordering::Relaxed), 0);
    index
        .apply_stored(w1, &blocks[..2], None, &mut map1)
        .expect("store prefix");
    assert_eq!(run.version.load(Ordering::Relaxed), 2);
    assert_eq!(scores(&index, &chain), vec![(w0, 4), (w1, 2)]);
}

#[test]
fn nested_partial_table_growth_keeps_one_seqlock_version_step() {
    let index = ChainIndex::with_max_workers(8);
    let w0 = index.intern_worker("w0").expect("id");
    let w1 = index.intern_worker("w1").expect("id");
    let w2 = index.intern_worker("w2").expect("id");
    let w3 = index.intern_worker("w3").expect("id");
    let mut maps = [
        ChainBlockMap::default(),
        ChainBlockMap::default(),
        ChainBlockMap::default(),
        ChainBlockMap::default(),
    ];
    let chain: Vec<ContentHash> = (0..4).map(|p| content(512, p)).collect();
    let blocks = blocks_of(&chain);
    index
        .apply_stored(w0, &blocks, None, &mut maps[0])
        .expect("w0 full");
    index
        .apply_stored(w1, &blocks, None, &mut maps[1])
        .expect("w1 full");
    let run_id = maps[0].get(blocks[0].seq_hash).expect("mapped").run;
    let run = index.slab.run(run_id);
    index
        .apply_stored(w2, &blocks[..2], None, &mut maps[2])
        .expect("w2 fills slot 1");
    index
        .apply_stored(w3, &blocks[..2], None, &mut maps[3])
        .expect("w3 fills slot 2");
    let before = run.version.load(Ordering::Relaxed);
    assert_eq!(before, 2);
    let tail = [blocks[2].seq_hash, blocks[3].seq_hash];
    index.apply_removed(w1, &tail, &mut maps[1]);
    assert_eq!(
        run.version.load(Ordering::Relaxed),
        before + 2,
        "full-to-partial downgrade with partial-table growth must use one version step"
    );
    assert_eq!(
        scores(&index, &chain),
        vec![(w0, 4), (w1, 2), (w2, 2), (w3, 2)]
    );
}
