use std::collections::BTreeMap;

use super::*;

struct Pair {
    index: ChainIndex,
    reference: ReferenceIndexer,
    maps: Vec<ChainBlockMap>,
}

impl Pair {
    fn new(max_workers: usize, intern: u32) -> Self {
        let index = ChainIndex::with_max_workers(max_workers);
        for w in 0..intern {
            assert_eq!(index.intern_worker(&format!("w{w}")), Ok(w));
        }
        Self {
            index,
            reference: ReferenceIndexer::new(),
            maps: (0..intern).map(|_| ChainBlockMap::default()).collect(),
        }
    }

    fn store(&mut self, worker: u32, blocks: &[StoredBlock], parent: Option<SequenceHash>) {
        let map = &mut self.maps[worker as usize];
        self.index
            .apply_stored(worker, blocks, parent, map)
            .expect("index store");
        self.reference
            .apply_stored(worker, blocks, parent)
            .expect("ref store");
    }

    fn assert_parity(&self, prompt: &[ContentHash]) {
        let full_want = self.reference.find_matches(prompt);
        for early_exit in [false, true] {
            let want: BTreeMap<u32, u32> = if early_exit {
                full_want.keys().map(|&w| (w, 1)).collect()
            } else {
                full_want.clone()
            };
            let got_fm: BTreeMap<u32, u32> = self
                .index
                .find_matches(prompt, early_exit)
                .scores
                .into_iter()
                .collect();
            assert_eq!(got_fm, want, "find_matches early_exit={early_exit}");

            let mut got_si = BTreeMap::new();
            let walked = self.index.score_into(
                prompt,
                |c| c.0,
                early_exit,
                |w, s| {
                    assert!(
                        got_si.insert(w, s).is_none(),
                        "duplicate worker {w} in score_into (early_exit={early_exit})"
                    );
                },
            );
            assert_eq!(got_si, want, "score_into early_exit={early_exit}");
            if !want.is_empty() {
                assert!(walked >= 1, "non-empty match must walk at least 1 run");
            }
        }

        // Also check deepest_into with all workers allowed and full cap.
        let within = [u64::MAX; MAX_WORDS];
        let mut kept = Vec::new();
        self.index
            .deepest_into(prompt, |c| c.0, &within, MAX_WORDS * 64, |_| 0, &mut kept);
        let got_dp: BTreeMap<u32, u32> = kept.into_iter().collect();
        assert_eq!(got_dp, full_want, "deepest_into");
    }
}

fn blocks_for(stream: u64, start: usize, len: usize) -> Vec<StoredBlock> {
    (start..start + len)
        .map(|i| StoredBlock {
            seq_hash: SequenceHash(stream * 100_000 + i as u64 + 1),
            content_hash: ContentHash(stream * 100_000 + i as u64 + 1),
        })
        .collect()
}

fn hashes_of(blocks: &[StoredBlock]) -> Vec<ContentHash> {
    blocks.iter().map(|b| b.content_hash).collect()
}

#[test]
fn walk_from_handles_zero_coverage_words_on_empty_index() {
    let index = ChainIndex::with_max_workers(128);
    assert_eq!(index.coverage_words(), 0);
    let prompt: Vec<ContentHash> = (1..=8).map(ContentHash).collect();
    assert!(index.find_matches(&prompt, false).scores.is_empty());
    assert!(index.find_matches(&prompt, true).scores.is_empty());
    let mut hits = 0usize;
    assert_eq!(
        index.score_into(&prompt, |c| c.0, false, |_, _| hits += 1),
        0
    );
    assert_eq!(hits, 0);
    let mut kept = Vec::new();
    assert_eq!(
        index.deepest_into(&prompt, |c| c.0, &[u64::MAX; 2], 4, |_| 0, &mut kept),
        0
    );
    assert!(kept.is_empty());
}

#[test]
fn walk_from_parity_across_word_widths_and_partial_shapes() {
    // Exercise words == 1 (16 workers), words == 2 (128 workers), and words > 2 (200 workers -> 4 words).
    for (max_w, intern, w_whole, w_p1, w_p2, w_p3) in [
        (64usize, 16u32, 0u32, 1u32, 2u32, 3u32),
        (128, 128, 0, 63, 64, 127),
        (256, 200, 0, 65, 130, 199),
    ] {
        // 1. partials == NONE (whole-run holder only)
        let mut p = Pair::new(max_w, intern);
        let run = blocks_for(1, 0, 8);
        p.store(w_whole, &run, None);
        p.assert_parity(&hashes_of(&run));
        p.assert_parity(&hashes_of(&run[..4]));

        // 2. Inline partial (1 partial worker, both with and without a whole-run holder)
        let mut p = Pair::new(max_w, intern);
        let run = blocks_for(2, 0, 8);
        p.store(w_whole, &run, None);
        p.store(w_p1, &run[..4], None);
        // matched == 8 (> cutoff 4), matched == 4 (== cutoff 4), matched == 2 (< cutoff 4)
        p.assert_parity(&hashes_of(&run));
        p.assert_parity(&hashes_of(&run[..4]));
        p.assert_parity(&hashes_of(&run[..2]));

        // 3. Partial table (>= 2 partial workers at distinct cutoffs)
        let mut p = Pair::new(max_w, intern);
        let run = blocks_for(3, 0, 10);
        p.store(w_whole, &run, None);
        p.store(w_p1, &run[..3], None);
        p.store(w_p2, &run[..6], None);
        p.store(w_p3, &run[..8], None);
        for match_len in [1, 3, 5, 6, 8, 10] {
            p.assert_parity(&hashes_of(&run[..match_len]));
        }

        // 4. Partial-only run (whole-run holder removed, leaving only partials for early_exit & normal)
        let mut p = Pair::new(max_w, intern);
        let run = blocks_for(4, 0, 8);
        p.store(w_whole, &run, None);
        p.store(w_p1, &run[..3], None);
        p.store(w_p2, &run[..5], None);
        let seqs: Vec<SequenceHash> = run.iter().map(|b| b.seq_hash).collect();
        p.index
            .apply_removed(w_whole, &seqs, &mut p.maps[w_whole as usize]);
        p.reference.apply_removed(w_whole, &seqs);
        p.assert_parity(&hashes_of(&run));
        p.assert_parity(&hashes_of(&run[..4]));
    }
}

#[test]
fn walk_from_multi_hop_hoisted_held_has_no_stale_words_across_hops() {
    // Test both W=2 (words == 2) and W=MAX_WORDS (words == 4) multi-hop walks where active words
    // shrink on hop 2 and other workers reappear on hop 3 (whole and partial).
    for (max_w, intern, w0, w1, w2, w3) in [
        (128usize, 128u32, 1u32, 70u32, 95u32, 127u32),
        (256, 200, 1, 70, 135, 199),
    ] {
        let mut p = Pair::new(max_w, intern);
        let hop1 = blocks_for(10, 0, 4);
        let hop2 = blocks_for(10, 4, 4);
        let hop3 = blocks_for(10, 8, 4);
        let full: Vec<StoredBlock> = hop1.iter().chain(&hop2).chain(&hop3).copied().collect();
        let alt_branch_from_hop1 = blocks_for(11, 4, 4);
        let alt_branch_from_hop2 = blocks_for(12, 8, 4);

        // Store each shared prefix before extending it so hop1, hop2, and hop3 are distinct runs.
        p.store(w0, &hop1, None);
        p.store(w1, &hop1, None);
        p.store(w1, &alt_branch_from_hop1, Some(hop1[3].seq_hash));
        p.store(w0, &hop2, Some(hop1[3].seq_hash));

        // w2 holds hop1 + hop2, branches at hop2, and holds a partial into hop3 (cutoff 2).
        p.store(w2, &hop1, None);
        p.store(w2, &hop2, Some(hop1[3].seq_hash));
        p.store(w2, &alt_branch_from_hop2, Some(hop2[3].seq_hash));
        p.store(w0, &hop3, Some(hop2[3].seq_hash));
        p.store(w2, &hop3[..2], Some(hop2[3].seq_hash));

        // w3 holds hop1 + partial cutoff 3 on hop2.
        p.store(w3, &hop1, None);
        p.store(w3, &hop2[..3], Some(hop1[3].seq_hash));

        let prompt = hashes_of(&full);
        let walked = p.index.score_into(&prompt, |c| c.0, false, |_, _| {});
        assert!(walked >= 3, "expected >= 3 runs walked, got {walked}");
        p.assert_parity(&prompt);
        p.assert_parity(&prompt[..7]);
        p.assert_parity(&prompt[..10]);
        p.assert_parity(&prompt[..4]);

        // Hop 2 partial table with multiple alive/dropped workers across a 3-run chain.
        let mut p2 = Pair::new(max_w, intern);
        p2.store(w0, &hop1, None);
        p2.store(w1, &hop1, None);
        p2.store(w1, &alt_branch_from_hop1, Some(hop1[3].seq_hash));
        p2.store(w0, &hop2, Some(hop1[3].seq_hash));
        p2.store(w1, &hop2, Some(hop1[3].seq_hash));
        p2.store(w1, &alt_branch_from_hop2, Some(hop2[3].seq_hash));
        p2.store(w0, &hop3, Some(hop2[3].seq_hash));
        p2.store(w2, &hop1, None);
        p2.store(w2, &hop2[..2], Some(hop1[3].seq_hash));
        p2.store(w3, &hop1, None);
        p2.store(w3, &hop2[..3], Some(hop1[3].seq_hash));
        let walked2 = p2.index.score_into(&prompt, |c| c.0, false, |_, _| {});
        assert!(walked2 >= 3, "expected >= 3 runs walked, got {walked2}");
        p2.assert_parity(&prompt);
        p2.assert_parity(&prompt[..6]);
        p2.assert_parity(&prompt[..8]);
    }
}

#[test]
fn walk_from_allows_reentrant_lookups_inside_report_callback() {
    // Re-entering `score_into` / `find_matches` from inside `report` must never hit BorrowMutError,
    // even when BOTH the outer and inner lookups traverse runs with partial tables (>= 2 partials)
    // as well as inline partials, early_exit, and partials == NONE.
    for (max_w, intern) in [(128usize, 128u32), (256, 200)] {
        let mut p = Pair::new(max_w, intern);
        let run_a = blocks_for(20, 0, 10);
        let run_b = blocks_for(21, 0, 10);
        let run_c = blocks_for(22, 0, 8);
        let run_d = blocks_for(23, 0, 8);

        // run_a: partial table (3 partial workers + 1 whole)
        p.store(0, &run_a, None);
        p.store(1, &run_a[..2], None);
        p.store(2, &run_a[..5], None);
        p.store(3, &run_a[..8], None);

        // run_b: another partial table (3 different partial workers + 1 whole)
        let w_hi = intern - 1;
        p.store(w_hi, &run_b, None);
        p.store(w_hi - 1, &run_b[..3], None);
        p.store(w_hi - 2, &run_b[..6], None);
        p.store(w_hi - 3, &run_b[..9], None);

        // run_c: inline partial (1 partial worker + 1 whole)
        p.store(0, &run_c, None);
        p.store(4, &run_c[..4], None);

        // run_d: partials == NONE
        p.store(0, &run_d, None);

        let pa = hashes_of(&run_a);
        let pb = hashes_of(&run_b);
        let pc = hashes_of(&run_c);
        let pd = hashes_of(&run_d);
        let want_b = p.reference.find_matches(&pb);

        for (label, outer_prompt, early_exit) in [
            ("table->table", &pa, false),
            ("table(early_exit)->table", &pa, true),
            ("inline->table", &pc, false),
            ("none->table", &pd, false),
        ] {
            let want_outer: BTreeMap<u32, u32> = if early_exit {
                p.reference
                    .find_matches(outer_prompt)
                    .keys()
                    .map(|&w| (w, 1))
                    .collect()
            } else {
                p.reference.find_matches(outer_prompt)
            };
            let mut got_outer = BTreeMap::new();
            let mut inner_calls = 0usize;
            p.index.score_into(
                outer_prompt,
                |c| c.0,
                early_exit,
                |w, s| {
                    got_outer.insert(w, s);
                    let mut got_inner = BTreeMap::new();
                    p.index.score_into(
                        &pb,
                        |c| c.0,
                        false,
                        |iw, is| {
                            got_inner.insert(iw, is);
                        },
                    );
                    assert_eq!(got_inner, want_b, "{label}: inner score_into mismatch");
                    let got_fm: BTreeMap<u32, u32> = p
                        .index
                        .find_matches(&pb, false)
                        .scores
                        .into_iter()
                        .collect();
                    assert_eq!(got_fm, want_b, "{label}: inner find_matches mismatch");
                    inner_calls += 1;
                },
            );
            assert_eq!(got_outer, want_outer, "{label}: outer mismatch");
            assert_eq!(inner_calls, want_outer.len(), "{label}: every report ran");
        }
    }
}

#[test]
fn walk_from_allows_reentrant_lookups_inside_hash_of_callback() {
    // Re-entering `find_matches` / `score_into` from `hash_of` while hashing the next block after
    // a partial-table run must neither panic nor overwrite the outer walk's partial entries.
    for (max_w, intern) in [(128usize, 128u32), (256, 200)] {
        let mut p = Pair::new(max_w, intern);
        let run_a = blocks_for(25, 0, 10);
        let run_b = blocks_for(26, 0, 10);

        p.store(0, &run_a, None);
        p.store(1, &run_a[..2], None);
        p.store(2, &run_a[..5], None);
        p.store(3, &run_a[..8], None);
        let mut ext_a = run_a.clone();
        ext_a.push(blocks_for(27, 10, 1)[0]);
        p.store(4, &ext_a, None);

        let w_hi = intern - 1;
        p.store(w_hi, &run_b, None);
        p.store(w_hi - 1, &run_b[..3], None);
        p.store(w_hi - 2, &run_b[..6], None);
        p.store(w_hi - 3, &run_b[..9], None);

        let trailing = ContentHash(999_999_999);
        let mut pa = hashes_of(&run_a);
        pa.push(trailing);
        let pb = hashes_of(&run_b);
        let want_a = p.reference.find_matches(&pa);
        let want_b = p.reference.find_matches(&pb);

        for early_exit in [false, true] {
            let want_outer: BTreeMap<u32, u32> = if early_exit {
                want_a.keys().map(|&w| (w, 1)).collect()
            } else {
                want_a.clone()
            };
            let reentries = std::cell::Cell::new(0usize);
            let mut got_outer = BTreeMap::new();
            p.index.score_into(
                &pa,
                |c| {
                    if *c == trailing {
                        let got_fm: BTreeMap<u32, u32> = p
                            .index
                            .find_matches(&pb, false)
                            .scores
                            .into_iter()
                            .collect();
                        assert_eq!(got_fm, want_b, "inner find_matches mismatch");
                        let mut got_si = BTreeMap::new();
                        p.index.score_into(
                            &pb,
                            |x| x.0,
                            false,
                            |w, s| {
                                got_si.insert(w, s);
                            },
                        );
                        assert_eq!(got_si, want_b, "inner score_into mismatch");
                        reentries.set(reentries.get() + 1);
                    }
                    c.0
                },
                early_exit,
                |w, s| {
                    assert!(
                        got_outer.insert(w, s).is_none(),
                        "duplicate worker {w} (early_exit={early_exit})"
                    );
                },
            );
            assert!(
                reentries.get() >= 1,
                "hash_of must re-enter on trailing block"
            );
            assert_eq!(
                got_outer, want_outer,
                "outer score_into corrupted by re-entrant hash_of (early_exit={early_exit})"
            );
        }

        let reentries = std::cell::Cell::new(0usize);
        let within = [u64::MAX; MAX_WORDS];
        let mut kept = Vec::new();
        p.index.deepest_into(
            &pa,
            |c| {
                if *c == trailing {
                    let got_fm: BTreeMap<u32, u32> = p
                        .index
                        .find_matches(&pb, false)
                        .scores
                        .into_iter()
                        .collect();
                    assert_eq!(got_fm, want_b);
                    reentries.set(reentries.get() + 1);
                }
                c.0
            },
            &within,
            MAX_WORDS * 64,
            |_| 0,
            &mut kept,
        );
        assert!(reentries.get() >= 1);
        let got_dp: BTreeMap<u32, u32> = kept.into_iter().collect();
        assert_eq!(
            got_dp, want_a,
            "deepest_into corrupted by re-entrant hash_of"
        );
    }
}

#[cfg(not(miri))]
#[test]
fn walk_from_concurrent_reader_and_partial_writer_stays_consistent() {
    use std::sync::{
        atomic::{AtomicBool, Ordering},
        mpsc, Arc,
    };

    struct StopOnDrop(Arc<AtomicBool>);
    impl Drop for StopOnDrop {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }

    let index = Arc::new(ChainIndex::with_max_workers(128));
    for w in 0..80 {
        assert_eq!(index.intern_worker(&format!("w{w}")), Ok(w));
    }
    let run = blocks_for(30, 0, 12);
    let prompt = hashes_of(&run);
    let mut base_map = ChainBlockMap::default();
    index
        .apply_stored(0, &run, None, &mut base_map)
        .expect("seed base worker");

    // Synchronized populated-table round on the main thread before spawning the writer: proves a
    // partial table with all three holders is read, with no barrier that a writer panic could hang.
    let workers = [1u32, 65, 79];
    let mut seed_maps = [
        ChainBlockMap::default(),
        ChainBlockMap::default(),
        ChainBlockMap::default(),
    ];
    for (i, w) in workers.into_iter().enumerate() {
        index
            .apply_stored(w, &run[..2 + i], None, &mut seed_maps[i])
            .expect("seeded partial store");
    }
    let seeded = index.find_matches(&prompt, false).scores;
    assert_eq!(seeded.get(&0).copied(), Some(12));
    assert_eq!(seeded.get(&1).copied(), Some(2));
    assert_eq!(seeded.get(&65).copied(), Some(3));
    assert_eq!(seeded.get(&79).copied(), Some(4));
    let seeded_early = index.find_matches(&prompt, true).scores;
    for w in [0u32, 1, 65, 79] {
        assert_eq!(seeded_early.get(&w).copied(), Some(1));
    }
    for (i, w) in workers.into_iter().enumerate() {
        let seqs: Vec<SequenceHash> = run[..2 + i].iter().map(|b| b.seq_hash).collect();
        index.apply_removed(w, &seqs, &mut seed_maps[i]);
    }

    let stop = Arc::new(AtomicBool::new(false));
    let (ready_tx, ready_rx) = mpsc::channel();
    let idx_w = Arc::clone(&index);
    let stop_w = Arc::clone(&stop);
    let run_w = run.clone();
    let writer = std::thread::spawn(move || {
        let _signal = StopOnDrop(stop_w);
        let mut maps = seed_maps;
        let _ = ready_tx.send(());
        for round in 0..200 {
            let base_cut = 2 + (round % 6);
            // Store all three prefixes before removing any so 2-3 partials coexist in a table.
            for (i, w) in workers.into_iter().enumerate() {
                idx_w
                    .apply_stored(w, &run_w[..base_cut + i], None, &mut maps[i])
                    .expect("partial store");
            }
            for (i, w) in workers.into_iter().enumerate() {
                let seqs: Vec<SequenceHash> =
                    run_w[..base_cut + i].iter().map(|b| b.seq_hash).collect();
                idx_w.apply_removed(w, &seqs, &mut maps[i]);
            }
        }
    });

    // Disconnect-aware handshake: if the writer panics before sending, recv returns Err and falls
    // through to `writer.join()` instead of hanging.
    let _ = ready_rx.recv();
    let mut reads = 0usize;
    while !stop.load(Ordering::Acquire) || reads < 32 {
        let scores = index.find_matches(&prompt, false).scores;
        assert_eq!(
            scores.get(&0).copied(),
            Some(12),
            "steady worker 0 stays 12"
        );
        for (&w, &s) in &scores {
            assert!(
                matches!((w, s), (0, 12) | (1, 2..=7) | (65, 3..=8) | (79, 4..=9)),
                "unexpected score ({w}, {s})"
            );
        }
        let early = index.find_matches(&prompt, true).scores;
        assert_eq!(
            early.get(&0).copied(),
            Some(1),
            "early_exit worker 0 stays 1"
        );
        for (&w, &s) in &early {
            assert!(
                matches!(w, 0 | 1 | 65 | 79) && s == 1,
                "unexpected early score ({w}, {s})"
            );
        }
        reads += 1;
    }
    writer.join().expect("writer thread");
}

#[test]
fn walk_from_reserves_exact_count_when_no_partials_exist() {
    // 3 whole holders and no partials: `reserve` receives `count = 0` and reserves 3 (capacity 3);
    // passing a spurious `count = 1` reserves 4 (hashbrown capacity 7).
    let mut p = Pair::new(64, 4);
    let run = blocks_for(40, 0, 8);
    for w in 0..3 {
        p.store(w, &run, None);
    }
    let out = p.index.find_matches(&hashes_of(&run), false);
    assert_eq!(out.scores.len(), 3);
    assert_eq!(out.scores.capacity(), 3);
}

#[test]
fn walk_from_hop2_table_partials_when_all_64_workers_alive_and_none_whole() {
    // All 64 workers hold hop 1 (`alive[0] == u64::MAX`), and on hop 2 no worker holds the whole
    // run (`whole[0] == 0`, so `!whole[0] == u64::MAX` and `alive[0] ^ !whole[0] == 0`) while two
    // workers hold partials in a partial table.
    let mut p = Pair::new(64, 64);
    let hop1 = blocks_for(50, 0, 4);
    let hop2 = blocks_for(50, 4, 4);
    let alt = blocks_for(51, 4, 4);
    let full: Vec<StoredBlock> = hop1.iter().chain(&hop2).copied().collect();

    p.store(0, &hop1, None);
    p.store(1, &hop1, None);
    p.store(1, &alt, Some(hop1[3].seq_hash));
    p.store(0, &hop2, Some(hop1[3].seq_hash));
    for w in 2..64 {
        p.store(w, &hop1, None);
    }
    p.store(1, &hop2[..2], Some(hop1[3].seq_hash));
    p.store(2, &hop2[..3], Some(hop1[3].seq_hash));

    let hop2_seqs: Vec<SequenceHash> = hop2.iter().map(|b| b.seq_hash).collect();
    p.index.apply_removed(0, &hop2_seqs, &mut p.maps[0]);
    p.reference.apply_removed(0, &hop2_seqs);

    let prompt = hashes_of(&full);
    let walked = p.index.score_into(&prompt, |c| c.0, false, |_, _| {});
    assert!(walked >= 2, "expected >= 2 runs walked, got {walked}");
    p.assert_parity(&prompt);
}

#[test]
fn read_partial_table_into_skips_empty_and_tombstones_and_returns_none_on_overflow() {
    let arena = WordArena::new();
    let table = arena
        .partials_from(&[(1, 3), (2, 5), (3, 7)])
        .expect("alloc table");
    assert_eq!(arena.partial_remove(table, 1), 2);

    let mut roomy = [0u64; 8];
    assert_eq!(arena.read_partial_table_into(table, &mut roomy), Some(2));
    let mut got: Vec<(u32, u32)> = roomy[..2]
        .iter()
        .map(|&e| (e as u32, (e >> 32) as u32))
        .collect();
    got.sort_unstable();
    assert_eq!(got, vec![(1, 3), (3, 7)]);

    let mut exact = [0u64; 2];
    assert_eq!(arena.read_partial_table_into(table, &mut exact), Some(2));

    let mut too_small = [0u64; 1];
    assert_eq!(arena.read_partial_table_into(table, &mut too_small), None);
}

#[cfg(not(miri))]
#[test]
fn walk_from_first_hop_retry_redispatches_when_coverage_grows_past_two_words() {
    use std::cell::{Cell, RefCell};

    // 1. Growth past W=2 (128 -> 129 workers, words 2 -> 3) during hop-0 hash_of forces a version
    // retry via inline partial (128, 2) and must redispatch to MAX_WORDS and report (128, 2).
    for early_exit in [false, true] {
        let index = ChainIndex::with_max_workers(256);
        for w in 0..128 {
            assert_eq!(index.intern_worker(&format!("w{w}")), Ok(w));
        }
        let run = blocks_for(70, 0, 4);
        let prompt = hashes_of(&run);
        let mut map0 = ChainBlockMap::default();
        index
            .apply_stored(0, &run, None, &mut map0)
            .expect("seed worker 0");
        assert_eq!(index.coverage_words(), 2);

        let triggered = Cell::new(false);
        let map0_cell = RefCell::new(map0);
        let mut got = Vec::new();
        let walked = index.score_into(
            &prompt,
            |h| {
                if *h == prompt[1] && !triggered.replace(true) {
                    assert_eq!(index.intern_worker("w128"), Ok(128));
                    let mut map128 = ChainBlockMap::default();
                    index
                        .apply_stored(128, &run[..2], None, &mut map128)
                        .expect("store worker 128 prefix");
                    index.apply_cleared(0, &mut map0_cell.borrow_mut());
                }
                h.0
            },
            early_exit,
            |w, s| got.push((w, s)),
        );
        assert_eq!(walked, 1);
        let expected_score = if early_exit { 1 } else { 2 };
        assert_eq!(
            got,
            vec![(128, expected_score)],
            "early_exit={early_exit}: worker 128 must not be dropped after hop-0 retry"
        );
    }

    // 2. Growth within W=2 (64 -> 65 workers, words 1 -> 2) raises `words` in place on hop-0 retry.
    let index = ChainIndex::with_max_workers(128);
    for w in 0..64 {
        assert_eq!(index.intern_worker(&format!("w{w}")), Ok(w));
    }
    let run = blocks_for(71, 0, 4);
    let prompt = hashes_of(&run);
    let mut map0 = ChainBlockMap::default();
    index
        .apply_stored(0, &run, None, &mut map0)
        .expect("seed worker 0");
    assert_eq!(index.coverage_words(), 1);
    let triggered = Cell::new(false);
    let map0_cell = RefCell::new(map0);
    let mut got = Vec::new();
    let walked = index.score_into(
        &prompt,
        |h| {
            if *h == prompt[1] && !triggered.replace(true) {
                assert_eq!(index.intern_worker("w64"), Ok(64));
                let mut map64 = ChainBlockMap::default();
                index
                    .apply_stored(64, &run[..2], None, &mut map64)
                    .expect("store worker 64 prefix");
                index.apply_cleared(0, &mut map0_cell.borrow_mut());
            }
            h.0
        },
        false,
        |w, s| got.push((w, s)),
    );
    assert_eq!(walked, 1);
    assert_eq!(got, vec![(64, 2)]);

    // 3. Retry at W == MAX_WORDS (1,024 workers, words == MAX_WORDS) stays in MAX_WORDS (not None).
    {
        let index = ChainIndex::with_max_workers(1024);
        for w in 0..1024 {
            assert_eq!(index.intern_worker(&format!("w{w}")), Ok(w));
        }
        assert_eq!(index.coverage_words(), MAX_WORDS);
        let run = blocks_for(72, 0, 4);
        let prompt = hashes_of(&run);
        let mut map0 = ChainBlockMap::default();
        index
            .apply_stored(0, &run, None, &mut map0)
            .expect("seed worker 0");
        let triggered = Cell::new(false);
        let mut got = Vec::new();
        let walked = index.score_into(
            &prompt,
            |h| {
                if *h == prompt[1] && !triggered.replace(true) {
                    let mut map1023 = ChainBlockMap::default();
                    index
                        .apply_stored(1023, &run[..2], None, &mut map1023)
                        .expect("store worker 1023 prefix");
                }
                h.0
            },
            false,
            |w, s| got.push((w, s)),
        );
        assert_eq!(walked, 1);
        got.sort_unstable();
        assert_eq!(got, vec![(0, 4), (1023, 2)]);
    }
}

#[cfg(not(miri))]
#[test]
fn walk_from_versionless_hop0_coverage_growth_reports_new_worker() {
    use std::cell::{Cell, RefCell};

    // 1. Existing partial table with spare slots (workers 1..=3 in 8 slots): putting (128, 2) and
    // clearing 0..=3 leave `run.version` unchanged, so hop 0 must recheck `coverage_words()`.
    for early_exit in [false, true] {
        let index = ChainIndex::with_max_workers(256);
        for w in 0..128 {
            assert_eq!(index.intern_worker(&format!("w{w}")), Ok(w));
        }
        let run = blocks_for(73, 0, 4);
        let prompt = hashes_of(&run);
        let mut maps: Vec<ChainBlockMap> = (0..4).map(|_| ChainBlockMap::default()).collect();
        index
            .apply_stored(0, &run, None, &mut maps[0])
            .expect("seed worker 0");
        for w in 1..=3usize {
            index
                .apply_stored(w as u32, &run[..w], None, &mut maps[w])
                .expect("seed partial table");
        }
        assert_eq!(index.coverage_words(), 2);

        let triggered = Cell::new(false);
        let maps_cell = RefCell::new(maps);
        let mut got = Vec::new();
        let walked = index.score_into(
            &prompt,
            |h| {
                if *h == prompt[1] && !triggered.replace(true) {
                    assert_eq!(index.intern_worker("w128"), Ok(128));
                    let mut map128 = ChainBlockMap::default();
                    index
                        .apply_stored(128, &run[..2], None, &mut map128)
                        .expect("put worker 128 into existing partial table");
                    let mut maps = maps_cell.borrow_mut();
                    for (w, map) in maps.iter_mut().enumerate() {
                        index.apply_cleared(w as u32, map);
                    }
                }
                h.0
            },
            early_exit,
            |w, s| got.push((w, s)),
        );
        assert_eq!(walked, 1);
        let expected = if early_exit { 1 } else { 2 };
        assert_eq!(
            got,
            vec![(128, expected)],
            "early_exit={early_exit}: versionless partial-table handoff dropped worker 128"
        );
    }

    // 2. Versionless whole-run coverage growth (`partials == NONE`): interning worker 128, setting
    // its whole-run coverage bit in word 2, and clearing worker 0 leaves `run.version` unchanged.
    for early_exit in [false, true] {
        let index = ChainIndex::with_max_workers(256);
        for w in 0..128 {
            assert_eq!(index.intern_worker(&format!("w{w}")), Ok(w));
        }
        let run = blocks_for(74, 0, 4);
        let prompt = hashes_of(&run);
        let mut map0 = ChainBlockMap::default();
        index
            .apply_stored(0, &run, None, &mut map0)
            .expect("seed worker 0");
        assert_eq!(index.coverage_words(), 2);

        let triggered = Cell::new(false);
        let map0_cell = RefCell::new(map0);
        let mut got = Vec::new();
        let walked = index.score_into(
            &prompt,
            |h| {
                if *h == prompt[1] && !triggered.replace(true) {
                    assert_eq!(index.intern_worker("w128"), Ok(128));
                    let mut map128 = ChainBlockMap::default();
                    index
                        .apply_stored(128, &run, None, &mut map128)
                        .expect("store worker 128 whole run");
                    index.apply_cleared(0, &mut map0_cell.borrow_mut());
                }
                h.0
            },
            early_exit,
            |w, s| got.push((w, s)),
        );
        assert_eq!(walked, 1);
        let expected = if early_exit { 1 } else { 4 };
        assert_eq!(
            got,
            vec![(128, expected)],
            "early_exit={early_exit}: versionless whole-run coverage growth dropped worker 128"
        );
    }
}

#[test]
fn matched_blocks_unrolled_matches_and_mismatches_every_offset() {
    use std::cell::Cell;

    let mut p = Pair::new(64, 4);
    let run = blocks_for(80, 0, 25);
    p.store(0, &run, None);
    let full = hashes_of(&run);

    for len in 1..=full.len() {
        let calls = Cell::new(0usize);
        let mut scores = BTreeMap::new();
        p.index.score_into(
            &full[..len],
            |h| {
                calls.set(calls.get() + 1);
                h.0
            },
            false,
            |w, s| {
                scores.insert(w, s);
            },
        );
        assert_eq!(scores.get(&0).copied(), Some(len as u32), "len={len}");
        assert_eq!(calls.get(), len + 1, "hash_of calls len={len}");
    }

    for mismatch in 1..full.len() {
        let mut req = full.clone();
        req[mismatch] = ContentHash(req[mismatch].0 ^ 0xdead_beef);
        let calls = Cell::new(0usize);
        let mut scores = BTreeMap::new();
        p.index.score_into(
            &req,
            |h| {
                calls.set(calls.get() + 1);
                h.0
            },
            false,
            |w, s| {
                scores.insert(w, s);
            },
        );
        assert_eq!(
            scores,
            p.reference.find_matches(&req),
            "mismatch={mismatch}"
        );
        assert_eq!(
            calls.get(),
            mismatch + 2,
            "early stop at mismatch={mismatch}"
        );
    }

    let mut scores = BTreeMap::new();
    let (run_id, generation) = p.index.head_entry(full[0].0).expect("head");
    let mut wrong_first = full.clone();
    wrong_first[0] = ContentHash(wrong_first[0].0 ^ 1);
    let calls = Cell::new(0usize);
    p.index.score_from(
        (run_id, generation),
        &wrong_first,
        |h| {
            calls.set(calls.get() + 1);
            h.0
        },
        false,
        |w, s| {
            scores.insert(w, s);
        },
    );
    assert!(scores.is_empty());
    assert_eq!(calls.get(), 1);
}

#[test]
fn walk_from_skips_hashing_past_leaf_run_and_probes_branching_run() {
    use std::cell::Cell;

    let mut leaf = Pair::new(64, 4);
    let base = blocks_for(81, 0, 10);
    leaf.store(0, &base, None);
    let trailing = ContentHash(0x5555_aaaa_1234_5678);
    let mut req = hashes_of(&base);
    req.push(trailing);

    let saw_trailing = Cell::new(false);
    let mut got = BTreeMap::new();
    leaf.index.score_into(
        &req,
        |h| {
            if *h == trailing {
                saw_trailing.set(true);
            }
            h.0
        },
        false,
        |w, s| {
            got.insert(w, s);
        },
    );
    assert!(!saw_trailing.get(), "leaf run must not hash trailing block");
    assert_eq!(got, leaf.reference.find_matches(&req));

    let mut ext = base.clone();
    ext.push(blocks_for(82, 10, 1)[0]);
    leaf.store(1, &ext, None);
    let saw_trailing = Cell::new(false);
    let mut got = BTreeMap::new();
    leaf.index.score_into(
        &req,
        |h| {
            if *h == trailing {
                saw_trailing.set(true);
            }
            h.0
        },
        false,
        |w, s| {
            got.insert(w, s);
        },
    );
    assert!(
        saw_trailing.get(),
        "branching run must probe trailing block"
    );
    assert_eq!(got, leaf.reference.find_matches(&req));
}

#[test]
fn walk_from_exact_widths_multi_hop_and_retries() {
    use std::cell::Cell;

    for (max_w, intern) in [(64usize, 64u32), (128, 128), (256, 192)] {
        let mut p = Pair::new(max_w, intern);
        let c0 = blocks_for(83, 0, 27);
        let w_last = intern - 1;
        p.store(0, &c0[..9], None);
        p.store(1, &c0[..18], None);
        p.store(w_last, &c0, None);
        if intern > 64 {
            p.store(64, &c0[..18], None);
        }
        let mut branch = c0[..9].to_vec();
        branch.extend_from_slice(&blocks_for(84, 9, 4));
        p.store(2, &branch, None);

        for cut in [1usize, 9, 10, 18, 19, 27] {
            let req = hashes_of(&c0[..cut]);
            let want = p.reference.find_matches(&req);
            for early_exit in [false, true] {
                let expected: BTreeMap<u32, u32> = if early_exit {
                    want.keys().map(|&w| (w, 1)).collect()
                } else {
                    want.clone()
                };
                let mut got_si = BTreeMap::new();
                p.index.score_into(
                    &req,
                    |h| h.0,
                    early_exit,
                    |w, s| {
                        assert!(got_si.insert(w, s).is_none());
                    },
                );
                assert_eq!(got_si, expected, "score_into intern={intern} cut={cut}");
                let got_fm: BTreeMap<u32, u32> = p
                    .index
                    .find_matches(&req, early_exit)
                    .scores
                    .into_iter()
                    .collect();
                assert_eq!(got_fm, expected, "find_matches intern={intern} cut={cut}");
            }
            let within = [u64::MAX; MAX_WORDS];
            let mut kept = Vec::new();
            p.index
                .deepest_into(&req, |h| h.0, &within, MAX_WORDS * 64, |_| 0, &mut kept);
            let got_dp: BTreeMap<u32, u32> = kept.into_iter().collect();
            assert_eq!(got_dp, want, "deepest_into intern={intern} cut={cut}");
        }
    }

    let index = ChainIndex::with_max_workers(256);
    for w in 0..64 {
        assert_eq!(index.intern_worker(&format!("w{w}")), Ok(w));
    }
    let run = blocks_for(85, 0, 4);
    let prompt = hashes_of(&run);
    let mut map0 = ChainBlockMap::default();
    index
        .apply_stored(0, &run, None, &mut map0)
        .expect("seed worker 0");
    assert_eq!(index.coverage_words(), 1);
    let triggered = Cell::new(false);
    let mut got = Vec::new();
    let walked = index.score_into(
        &prompt,
        |h| {
            if *h == prompt[1] && !triggered.replace(true) {
                let mut map1 = ChainBlockMap::default();
                index
                    .apply_stored(1, &run[..2], None, &mut map1)
                    .expect("same-width version bump");
            }
            h.0
        },
        false,
        |w, s| got.push((w, s)),
    );
    assert_eq!(walked, 1);
    got.sort_unstable();
    assert_eq!(got, vec![(0, 4), (1, 2)]);
}

#[test]
fn head_entry_single_table_and_root_seqlock() {
    let index = ChainIndex::with_max_workers(64);
    let w0 = index.intern_worker("w0").expect("w0");
    let w1 = index.intern_worker("w1").expect("w1");
    let mut map0 = ChainBlockMap::default();
    let mut map1 = ChainBlockMap::default();
    let a = blocks_for(86, 0, 4);
    let (shard, _) = index.root_for_key(a[0].content_hash.0);
    let b = (87u64..)
        .map(|seed| blocks_for(seed, 0, 4))
        .find(|cand| {
            cand[0].content_hash != a[0].content_hash
                && index.root_for_key(cand[0].content_hash.0).0 == shard
        })
        .expect("same-shard peer");
    let absent = ContentHash(0x1111_2222_3333_4444);

    assert_eq!(index.head_entry(a[0].content_hash.0), None);
    index.apply_stored(w0, &a, None, &mut map0).expect("a");
    let root = &index.roots[shard as usize].run.run;
    assert_eq!(root.children.load(Ordering::Relaxed), NONE);
    let entry_a = index.head_entry(a[0].content_hash.0).expect("single a");
    assert_eq!(index.head_entry(absent.0), None);

    index.apply_stored(w1, &b, None, &mut map1).expect("b");
    assert_ne!(root.children.load(Ordering::Relaxed), NONE);
    assert_eq!(index.head_entry(a[0].content_hash.0), Some(entry_a));
    assert!(index.head_entry(b[0].content_hash.0).is_some());
    assert_eq!(index.head_entry(absent.0), None);

    #[cfg(not(miri))]
    {
        use std::sync::atomic::{AtomicBool, Ordering};
        let entered = AtomicBool::new(false);
        root.begin_update();
        let res = std::thread::scope(|s| {
            let h = s.spawn(|| {
                entered.store(true, Ordering::Release);
                index.head_entry(a[0].content_hash.0)
            });
            while !entered.load(Ordering::Acquire) {
                std::hint::spin_loop();
            }
            for _ in 0..8 {
                std::thread::yield_now();
            }
            root.end_update();
            h.join().expect("reader")
        });
        assert_eq!(res, Some(entry_a));
    }
}
