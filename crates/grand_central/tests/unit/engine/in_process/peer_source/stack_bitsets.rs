use std::collections::HashSet;

use super::*;

fn long_prompt(blocks: u32) -> Vec<u32> {
    (1_000..1_000 + blocks * BLOCK).collect()
}

fn bed_over_prompt(first_number: u32, tokens: &[u32], holds: &[(&str, u32)]) -> Bed {
    let mut document = PolicySpec::preset("passthrough").expect("a built-in preset");
    document.generation = 1;
    let settings = IndexSpec {
        peer_reads: Some(PeerReadSpec::default()),
        ..IndexSpec::default()
    };
    document.index.insert("*".into(), settings);
    let index = Arc::new(Index {
        first_number,
        ..Index::default()
    });
    let engine = Bed::engine(&document, &index);
    let spec = &engine.in_force().spec;
    let mut workers = HashMap::new();
    for &(name, blocks) in holds {
        let worker = Bed::built(name, &[]);
        let held = &tokens[..(blocks * BLOCK) as usize];
        let contents = compute_request_content_hashes(held, BLOCK as usize);
        let sequences = request_prefix_hashes(&contents);
        let stored: Vec<StoredBlock> = sequences
            .into_iter()
            .zip(contents)
            .map(|(seq_hash, content_hash)| StoredBlock {
                seq_hash,
                content_hash,
            })
            .collect();
        let number = index.chain.intern_worker(worker.url()).expect("a number");
        index
            .chain
            .apply_stored(number, &stored, None, &mut ChainBlockMap::new())
            .expect("blocks stored");
        index.peers.join(
            &*worker,
            || Some(first_number + number),
            || spec.peer_groups(&*worker),
        );
        workers.insert(worker.url().to_owned(), worker);
    }
    Bed {
        engine,
        index,
        workers,
    }
}

#[test]
fn small_u64_uses_stack_through_the_limit_and_falls_back_to_heap_past_it() {
    for len in [0, 1, STACK_WORDS - 1, STACK_WORDS, STACK_WORDS + 1] {
        let src: Vec<u64> = (1..=len as u64).collect();
        let mut buf = SmallU64::<STACK_WORDS>::from_slice(&src);
        assert_eq!(buf.heap.is_empty(), len <= STACK_WORDS, "len={len}");
        assert_eq!(buf.as_slice(), src.as_slice());
        if let Some(last) = buf.as_mut_slice().last_mut() {
            *last ^= 0x55;
        }
        let mut want = src;
        if let Some(last) = want.last_mut() {
            *last ^= 0x55;
        }
        assert_eq!(buf.as_slice(), want.as_slice());
    }

    for len in [0, 1, STACK_HASHES - 1, STACK_HASHES, STACK_HASHES + 1] {
        let want: Vec<u64> = (10..10 + len as u64).collect();
        let buf = SmallU64::<STACK_HASHES>::from_iter(want.iter().copied());
        assert_eq!(buf.heap.is_empty(), len <= STACK_HASHES, "len={len}");
        assert_eq!(buf.as_slice(), want.as_slice());
    }

    for at in [
        0_usize,
        63,
        64,
        STACK_WORDS * 64 - 1,
        STACK_WORDS * 64,
        NUMBERS - 1,
    ] {
        let buf = SmallU64::<STACK_WORDS>::single_bit(at);
        let words = at / 64 + 1;
        assert_eq!(buf.heap.is_empty(), words <= STACK_WORDS, "at={at}");
        assert_eq!(buf.as_slice().len(), words);
        assert_eq!(buf.as_slice()[at / 64], 1_u64 << (at % 64));
        assert!(buf.as_slice()[..at / 64].iter().all(|&word| word == 0));
    }
}

#[test]
fn peer_source_matches_across_retries_multi_word_numbers_empty_group_and_long_prompts() {
    // Word 0, word 1, boundary word 15, heap fallback word 16, and high worker number.
    for first_number in [
        0_u32,
        64,
        (STACK_WORDS as u32 - 1) * 64,
        STACK_WORDS as u32 * 64,
        4_096,
    ] {
        let bed = Bed::over(
            Index {
                first_number,
                ..Index::default()
            },
            None,
            &[Holds("reader", 8, &[]), Holds("holder", 40, &[])],
        );
        assert_eq!(bed.peer(), named("holder:7100", 32), "first={first_number}");

        // Empty peer group (only reader present).
        let alone = Bed::over(
            Index {
                first_number,
                ..Index::default()
            },
            None,
            &[Holds("reader", 8, &[])],
        );
        assert_eq!(alone.peer(), None, "first={first_number}");
    }

    // 0, 1, 3 retries succeed; 4 dead holders exhaust TRIES (4) and answer None.
    for dead_count in [0_usize, 1, 3, 4] {
        for first_number in [0_u32, 64, STACK_WORDS as u32 * 64] {
            let names: Vec<String> = (0..dead_count).map(|n| format!("dead-{n}")).collect();
            let mut holds: Vec<Holds<'_>> = vec![Holds("reader", 4, &[])];
            for (n, name) in names.iter().enumerate() {
                holds.push(Holds(name, 60 - (n as u32) * 4, &[]));
            }
            holds.push(Holds("live", 36, &[]));
            let bed = Bed::over(
                Index {
                    first_number,
                    ..Index::default()
                },
                None,
                &holds,
            );
            let reader = bed.workers[&address("reader")].as_ref();
            let at = |addr: &str| {
                if addr.contains("dead-") {
                    None
                } else {
                    bed.workers.get(addr).cloned()
                }
            };
            let got = bed
                .engine
                .peer_source(reader, MODEL, &prompt(), HashSeeds::PLAIN, at)
                .map(|peer| (peer.endpoint.to_string(), peer.tokens));
            let want = if dead_count < TRIES {
                named("live:7100", 32)
            } else {
                None
            };
            assert_eq!(got, want, "dead={dead_count}, first={first_number}");
        }
    }

    // Prompt past STACK_HASHES (80 blocks > 64) falls back cleanly to Vec<u64>.
    let tokens = long_prompt(80);
    let bed = bed_over_prompt(64, &tokens, &[("reader", 10), ("holder", 75)]);
    assert_eq!(bed.peer_for("reader", &tokens), named("holder:7100", 65));

    // Prompt shorter than one block yields 0 hashes and returns None cleanly.
    let short_reads = PeerReadSpec {
        min_tokens: 1,
        ..PeerReadSpec::default()
    };
    let bed = Bed::new(
        Some(short_reads),
        &[Holds("reader", 0, &[]), Holds("holder", 40, &[])],
    );
    assert_eq!(bed.peer_for("reader", &[1, 2, 3]), None);
}

#[test]
fn peer_source_tie_breaks_among_equal_depth_holders_across_words() {
    let readers: Vec<String> = (0..16).map(|i| format!("reader-{i}")).collect();
    for first_number in [64_u32, STACK_WORDS as u32 * 64] {
        let mut holds: Vec<Holds<'_>> = readers.iter().map(|r| Holds(r, 0, &[])).collect();
        holds.push(Holds("left", 40, &[]));
        holds.push(Holds("right", 40, &[]));
        let bed = Bed::over(
            Index {
                first_number,
                ..Index::default()
            },
            None,
            &holds,
        );
        let steady = bed.peer_for(&readers[0], &prompt()).expect("a holder");
        for _ in 0..16 {
            assert_eq!(bed.peer_for(&readers[0], &prompt()), Some(steady.clone()));
        }
        let mut seen = HashSet::new();
        for reader in &readers {
            let (endpoint, tokens) = bed.peer_for(reader, &prompt()).expect("a holder");
            assert_eq!(tokens, 40 * BLOCK);
            seen.insert(endpoint);
        }
        assert_eq!(
            seen,
            HashSet::from(["left:7100".to_owned(), "right:7100".to_owned()]),
            "first={first_number}: both equal-depth holders must be drawn across readers"
        );
    }
}

#[test]
fn peer_source_reuses_kept_buffer_clears_stale_entries_and_allows_reentrancy() {
    let bed = Bed::over(
        Index {
            first_number: 64,
            ..Index::default()
        },
        None,
        &[Holds("reader", 4, &[]), Holds("holder", 40, &[])],
    );
    KEPT.with(|cell| cell.set(vec![(999, 999)]));
    assert_eq!(bed.peer(), named("holder:7100", 36));
    let (len, cap) = KEPT.with(|cell| {
        let v = cell.take();
        let out = (v.len(), v.capacity());
        cell.set(v);
        out
    });
    assert_eq!(len, 0, "returned kept buffer is cleared");
    assert!(cap > 0, "kept buffer returned to thread-local cell");

    // A reentrant lookup inside worker_at succeeds without panicking.
    let reader = bed.workers[&address("reader")].as_ref();
    let tokens = prompt();
    let reentrant = |addr: &str| {
        let inner = bed
            .engine
            .peer_source(reader, MODEL, &tokens, HashSeeds::PLAIN, |a| {
                bed.workers.get(a).cloned()
            });
        assert_eq!(
            inner,
            Some(PeerSource::new("holder:7100".into(), 36 * BLOCK))
        );
        bed.workers.get(addr).cloned()
    };
    assert_eq!(
        bed.engine
            .peer_source(reader, MODEL, &tokens, HashSeeds::PLAIN, reentrant),
        Some(PeerSource::new("holder:7100".into(), 36 * BLOCK))
    );
}

struct CountingIndex {
    inner: Index,
    calls: AtomicU64,
}

impl CacheIndex for CountingIndex {
    fn worker_number(&self, address: &str) -> Option<u32> {
        self.inner.worker_number(address)
    }

    fn peers(&self) -> Option<&PeerGroups> {
        self.inner.peers()
    }

    fn numbers_reused(&self) -> u64 {
        self.inner.numbers_reused()
    }

    fn holds_a_block(&self) -> bool {
        self.inner.holds_a_block()
    }

    fn worker_blocks(&self, number: u32) -> usize {
        self.inner.worker_blocks(number)
    }

    fn deepest_into(
        &self,
        hashes: &[u64],
        size: u32,
        within: &[u64],
        cap: usize,
        below: &mut dyn FnMut(u32) -> u32,
        kept: &mut Vec<(u32, u32)>,
    ) {
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.inner
            .deepest_into(hashes, size, within, cap, below, kept);
    }
}

struct LendsCounting(Arc<CountingIndex>);

impl CacheIndexes for LendsCounting {
    fn index(&self, _: &str) -> Option<Arc<dyn CacheIndex>> {
        Some(Arc::clone(&self.0) as Arc<dyn CacheIndex>)
    }

    fn block_size(&self, _: &str) -> Option<u32> {
        Some(BLOCK)
    }
}

fn counting_lookup(min_tokens: u32, holds: &[Holds<'_>]) -> (Option<PeerSource>, u64) {
    let mut document = PolicySpec::preset("passthrough").expect("a built-in preset");
    document.generation = 1;
    let reads = PeerReadSpec {
        min_tokens,
        ..PeerReadSpec::default()
    };
    let settings = IndexSpec {
        peer_reads: Some(reads),
        ..IndexSpec::default()
    };
    document.index.insert("*".into(), settings);
    let index = Arc::new(CountingIndex {
        inner: Index::default(),
        calls: AtomicU64::new(0),
    });
    let engine = InProcess::new(Bed::applied(&document));
    engine
        .affinity
        .set_indexes(Arc::new(LendsCounting(Arc::clone(&index))));
    let spec = &engine.in_force().spec;
    let workers: HashMap<String, Arc<dyn Worker>> = holds
        .iter()
        .map(|held| {
            let worker = Bed::worker(&index.inner, spec, held);
            (worker.url().to_owned(), worker)
        })
        .collect();
    let reader = workers[&address("reader")].as_ref();
    let tokens = prompt();
    let at = |addr: &str| workers.get(addr).cloned();
    let peer = engine.peer_source(reader, MODEL, &tokens, HashSeeds::PLAIN, at);
    (peer, index.calls.load(Ordering::Relaxed))
}

#[test]
fn peer_source_short_circuits_empty_peers_and_exact_min_tokens_boundary() {
    // Only reader holds blocks (peers mask is empty, index is non-empty): must exit before deepest_into.
    let (peer, calls) = counting_lookup(16 * BLOCK, &[Holds("reader", 8, &[])]);
    assert_eq!((peer, calls), (None, 0));

    // Reader already holds 60 of 64 blocks (past(64) = 4 < 16): exits after alone lookup alone.
    let (peer, calls) = counting_lookup(
        16 * BLOCK,
        &[Holds("reader", 60, &[]), Holds("holder", 64, &[])],
    );
    assert_eq!((peer, calls), (None, 1));

    // Exact boundary past(64) == 16 * BLOCK == min_tokens must still read from the holder.
    let (peer, calls) = counting_lookup(
        16 * BLOCK,
        &[Holds("reader", 48, &[]), Holds("holder", 64, &[])],
    );
    assert_eq!(
        peer,
        Some(PeerSource::new("holder:7100".into(), 16 * BLOCK))
    );
    assert_eq!(calls, 2);
}
