//! Per-request cost of the cache-aware trees: the fused match-and-insert the
//! gateway runs once per routed request, plus the event-driven path's request
//! hashing and size check.
//!
//! Workload: 64 tenants (worker URLs) sharing a 512-token (2 KiB) system
//! prompt, each with its own 64-token (256-char) user turn. "hit" replays a
//! known prompt and routes it to its matched tenant, the steady state of a
//! warm tree; "hit_other" routes it to another tenant, the path on which
//! the insert replay attaches a tenant; "miss" appends a never-seen turn
//! each time; "hit_8_threads"
//! runs the hit path on eight threads against one tree and reports wall time
//! divided by operations.
#![expect(clippy::expect_used)]

use std::{
    cell::RefCell,
    collections::HashMap,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    thread,
    time::{Duration, Instant},
};

use criterion::{criterion_group, criterion_main, BatchSize, Criterion, Throughput};
use kv_index::{
    churn::{Churn, ChurnConfig, FreeOrder, Rng},
    compute_content_hash, compute_request_content_hashes, request_prefix_hashes, ChainBlockMap,
    ChainIndex, ChainIndexStats, ContentHash, GroupKind, ReferenceIndexer, SequenceHash,
    ShardedChainIndex, StoredBlock, TokenTree, Tree, WorkerGroups,
};

const TENANTS: usize = 64;
const SYSTEM_TOKENS: usize = 512;
const TURN_TOKENS: usize = 64;
const SYSTEM_CHARS: usize = 2048;
const TURN_CHARS: usize = 256;
const THREADS: usize = 8;

fn tenant(i: usize) -> String {
    format!("http://worker-{i:03}.inference.svc.cluster.local:8000")
}

fn mix(seed: u64) -> u64 {
    // splitmix64 step: cheap, deterministic, well spread.
    let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn token_prompt(turn: u64) -> Vec<u32> {
    let mut tokens: Vec<u32> = (0..SYSTEM_TOKENS as u64)
        .map(|i| (mix(i) % 150_000) as u32)
        .collect();
    tokens.extend((0..TURN_TOKENS as u64).map(|i| (mix(turn << 20 | i) % 150_000) as u32));
    tokens
}

fn text_prompt(turn: u64) -> String {
    const WORDS: [&str; 16] = [
        "the", "model", "answers", "with", "care", "and", "cites", "sources", "when", "asked",
        "about", "numbers", "dates", "names", "or", "places",
    ];
    let mut text = String::with_capacity(SYSTEM_CHARS + TURN_CHARS + 16);
    let mut i = 0u64;
    while text.len() < SYSTEM_CHARS {
        text.push_str(WORDS[(mix(i) % 16) as usize]);
        text.push(' ');
        i += 1;
    }
    text.push_str("\nUser: ");
    let mut j = 0u64;
    while text.len() < SYSTEM_CHARS + TURN_CHARS {
        text.push_str(WORDS[(mix(turn << 20 | j) % 16) as usize]);
        text.push(' ');
        j += 1;
    }
    text
}

fn warm_token_tree() -> (Arc<TokenTree>, Vec<String>, Vec<Vec<u32>>) {
    let tree = Arc::new(TokenTree::new());
    let tenants: Vec<String> = (0..TENANTS).map(tenant).collect();
    let prompts: Vec<Vec<u32>> = (0..TENANTS as u64).map(token_prompt).collect();
    for (prompt, tenant) in prompts.iter().zip(&tenants) {
        tree.insert_tokens(prompt, tenant);
    }
    (tree, tenants, prompts)
}

fn warm_string_tree() -> (Arc<Tree>, Vec<String>, Vec<String>) {
    let tree = Arc::new(Tree::new());
    let tenants: Vec<String> = (0..TENANTS).map(tenant).collect();
    let prompts: Vec<String> = (0..TENANTS as u64).map(text_prompt).collect();
    for (prompt, tenant) in prompts.iter().zip(&tenants) {
        tree.insert_text(prompt, tenant);
    }
    (tree, tenants, prompts)
}

/// Bench-owned tenant names by name, so the select closure can hand back the
/// matched tenant (the common hit outcome) with one lookup.
fn by_name(tenants: &[String]) -> HashMap<&str, &str> {
    tenants.iter().map(|t| (t.as_str(), t.as_str())).collect()
}

/// Rebuilt from scratch every `MISS_BATCH` misses (in the untimed setup), so
/// the miss path measures a tree of bounded, repeatable size.
const MISS_BATCH: u64 = 256;

fn bench_token_tree(c: &mut Criterion) {
    let (tree, tenants, prompts) = warm_token_tree();
    let names = by_name(&tenants);
    let mut group = c.benchmark_group("token_tree/match_and_insert");
    group.throughput(Throughput::Elements(1));

    let mut i = 0usize;
    group.bench_function("hit", |b| {
        b.iter(|| {
            let prompt = &prompts[i % TENANTS];
            i += 1;
            let result =
                tree.match_and_insert_with(prompt, |r| names.get(r.tenant.as_ref()).copied());
            assert!(result.matched_token_count >= SYSTEM_TOKENS);
            result.matched_token_count
        });
    });

    // The request routes to a tenant other than the one it matched: the insert
    // replay attaches the routed tenant on every path node (confirming each
    // edge first) instead of taking the skip branch that "hit" measures. Its
    // own warm tree, so the rows after it see the tree "hit" left.
    let (other_tree, other_tenants, other_prompts) = warm_token_tree();
    let next_names: HashMap<&str, &str> = other_tenants
        .iter()
        .zip(other_tenants.iter().cycle().skip(1))
        .map(|(tenant, next)| (tenant.as_str(), next.as_str()))
        .collect();
    let mut j = 0usize;
    group.bench_function("hit_other", |b| {
        b.iter(|| {
            let prompt = &other_prompts[j % TENANTS];
            j += 1;
            let result = other_tree
                .match_and_insert_with(prompt, |r| next_names.get(r.tenant.as_ref()).copied());
            assert!(result.matched_token_count >= SYSTEM_TOKENS);
            result.matched_token_count
        });
    });

    let miss_tree = RefCell::new(warm_token_tree().0);
    let mut turn = 1_000_000u64;
    group.bench_function("miss", |b| {
        b.iter_batched(
            || {
                turn += 1;
                if turn.is_multiple_of(MISS_BATCH) {
                    *miss_tree.borrow_mut() = warm_token_tree().0;
                }
                (token_prompt(turn), (turn % TENANTS as u64) as usize)
            },
            |(prompt, t)| {
                miss_tree
                    .borrow()
                    .match_and_insert_with(&prompt, |_| Some(tenants[t].as_str()))
                    .matched_token_count
            },
            BatchSize::SmallInput,
        );
    });

    group.bench_function("hit_8_threads", |b| {
        b.iter_custom(|iters| {
            let per_thread = iters.div_ceil(THREADS as u64);
            let next = Arc::new(AtomicUsize::new(0));
            let start = Instant::now();
            thread::scope(|s| {
                for _ in 0..THREADS {
                    let tree = Arc::clone(&tree);
                    let next = Arc::clone(&next);
                    let (names, prompts) = (&names, &prompts);
                    s.spawn(move || {
                        for _ in 0..per_thread {
                            let k = next.fetch_add(1, Ordering::Relaxed) % TENANTS;
                            tree.match_and_insert_with(&prompts[k], |r| {
                                names.get(r.tenant.as_ref()).copied()
                            });
                        }
                    });
                }
            });
            let elapsed = start.elapsed();
            // Normalise to the requested iteration count.
            Duration::from_secs_f64(
                elapsed.as_secs_f64() * iters as f64 / (per_thread * THREADS as u64) as f64,
            )
        });
    });
    group.finish();
}

fn bench_string_tree(c: &mut Criterion) {
    let (tree, tenants, prompts) = warm_string_tree();
    let names = by_name(&tenants);
    let mut group = c.benchmark_group("string_tree/match_and_insert");
    group.throughput(Throughput::Elements(1));

    let mut i = 0usize;
    group.bench_function("hit", |b| {
        b.iter(|| {
            let prompt = &prompts[i % TENANTS];
            i += 1;
            let result =
                tree.match_and_insert_with(prompt, |r| names.get(r.tenant.as_ref()).copied());
            assert!(result.matched_char_count >= SYSTEM_CHARS);
            result.matched_char_count
        });
    });

    // The request routes to a tenant other than the one it matched: the insert
    // replay attaches the routed tenant on every path node (confirming each
    // edge first) instead of taking the skip branch that "hit" measures. The
    // attachment happens once per tenant per tree, and criterion runs a whole
    // batch of setups before the first timed call, so each input carries its
    // own tree, rebuilt every TENANTS setups: every group of TENANTS
    // consecutive calls replays onto a tree no earlier call has touched. The
    // routine returns the tree, so its last drop falls outside the timed
    // region. Its own trees, so the rows after it see the tree "hit" left.
    let mut other_tree = warm_string_tree().0;
    let next_names: HashMap<&str, &str> = tenants
        .iter()
        .zip(tenants.iter().cycle().skip(1))
        .map(|(tenant, next)| (tenant.as_str(), next.as_str()))
        .collect();
    let mut j = 0u64;
    group.bench_function("hit_other", |b| {
        b.iter_batched(
            || {
                if j.is_multiple_of(TENANTS as u64) {
                    other_tree = warm_string_tree().0;
                }
                let k = (j % TENANTS as u64) as usize;
                j += 1;
                (Arc::clone(&other_tree), k)
            },
            |(tree, k)| {
                let result = tree.match_and_insert_with(&prompts[k], |r| {
                    next_names.get(r.tenant.as_ref()).copied()
                });
                assert!(result.matched_char_count >= SYSTEM_CHARS);
                (tree, result.matched_char_count)
            },
            BatchSize::SmallInput,
        );
    });

    let miss_tree = RefCell::new(warm_string_tree().0);
    let mut turn = 1_000_000u64;
    group.bench_function("miss", |b| {
        b.iter_batched(
            || {
                turn += 1;
                if turn.is_multiple_of(MISS_BATCH) {
                    *miss_tree.borrow_mut() = warm_string_tree().0;
                }
                (text_prompt(turn), (turn % TENANTS as u64) as usize)
            },
            |(prompt, t)| {
                miss_tree
                    .borrow()
                    .match_and_insert_with(&prompt, |_| Some(tenants[t].as_str()))
                    .matched_char_count
            },
            BatchSize::SmallInput,
        );
    });

    group.bench_function("hit_8_threads", |b| {
        b.iter_custom(|iters| {
            let per_thread = iters.div_ceil(THREADS as u64);
            let next = Arc::new(AtomicUsize::new(0));
            let start = Instant::now();
            thread::scope(|s| {
                for _ in 0..THREADS {
                    let tree = Arc::clone(&tree);
                    let next = Arc::clone(&next);
                    let (names, prompts) = (&names, &prompts);
                    s.spawn(move || {
                        for _ in 0..per_thread {
                            let k = next.fetch_add(1, Ordering::Relaxed) % TENANTS;
                            tree.match_and_insert_with(&prompts[k], |r| {
                                names.get(r.tenant.as_ref()).copied()
                            });
                        }
                    });
                }
            });
            let elapsed = start.elapsed();
            Duration::from_secs_f64(
                elapsed.as_secs_f64() * iters as f64 / (per_thread * THREADS as u64) as f64,
            )
        });
    });
    group.finish();
}

fn bench_event_path(c: &mut Criterion) {
    let mut group = c.benchmark_group("event_path");
    let prompt = token_prompt(7);
    let prompt_2048: Vec<u32> = (0..2048u64).map(|i| (mix(i) % 150_000) as u32).collect();

    group.throughput(Throughput::Elements((prompt.len() / 16) as u64));
    group.bench_function("content_hashes/576_tokens/block_16", |b| {
        b.iter(|| compute_request_content_hashes(&prompt, 16).len());
    });
    group.throughput(Throughput::Elements((prompt_2048.len() / 16) as u64));
    group.bench_function("content_hashes/2048_tokens/block_16", |b| {
        b.iter(|| compute_request_content_hashes(&prompt_2048, 16).len());
    });

    // An indexer with 64 workers each holding 32 blocks: the size check the
    // policy runs per request before taking the event-driven path.
    let indexer = ChainIndex::new();
    for w in 0..TENANTS {
        let worker_id = indexer.intern_worker(&tenant(w)).expect("worker id");
        let mut worker_blocks = ChainBlockMap::default();
        let blocks: Vec<StoredBlock> = (0..32usize)
            .map(|p| StoredBlock {
                seq_hash: SequenceHash::from(mix((w as u64) << 8 | p as u64)),
                content_hash: compute_content_hash(&prompt_2048[p * 16..(p + 1) * 16]),
            })
            .collect();
        indexer
            .apply_stored(worker_id, &blocks, None, &mut worker_blocks)
            .expect("store blocks");
    }
    group.throughput(Throughput::Elements(1));
    group.bench_function("indexer_current_size/64_workers", |b| {
        b.iter(|| indexer.current_size());
    });

    // A hybrid worker's view over a 128-block request (block 16): the
    // prefix hashes the rule reads, then the rule itself with the window's
    // tail at the depth (a handful of lookups) and with nothing retained on
    // the path (the whole path scanned): what a decision pays per hybrid
    // holder beyond the index's lookup.
    let hashes = compute_request_content_hashes(&prompt_2048, 16);
    let prefixes = request_prefix_hashes(&hashes);
    let named: Vec<(SequenceHash, ContentHash)> = hashes
        .iter()
        .enumerate()
        .map(|(p, &content)| (SequenceHash::from(mix(0xabc0_0000 | p as u64)), content))
        .collect();
    let tail = WorkerGroups::new();
    tail.main_stored(None, &named);
    tail.learn(1, Some(GroupKind::SlidingWindow { window: 64 }), 16);
    tail.learn(2, Some(GroupKind::State), 16);
    let kept: Vec<SequenceHash> = named[124..].iter().map(|(hash, _)| *hash).collect();
    tail.group_stored(1, &kept);
    tail.group_stored(2, &kept[3..]);
    let bare = WorkerGroups::new();
    bare.main_stored(None, &named);
    bare.learn(1, Some(GroupKind::SlidingWindow { window: 64 }), 16);
    bare.group_stored(1, &[named[0].0]);
    group.throughput(Throughput::Elements(prefixes.len() as u64));
    group.bench_function("group_cap/prefix_hashes/128_blocks", |b| {
        b.iter(|| request_prefix_hashes(&hashes).len());
    });
    group.bench_function("group_cap/tail_at_depth/128_blocks", |b| {
        b.iter(|| tail.cap(&prefixes, 128, 16).depth);
    });
    group.bench_function("group_cap/nothing_on_path/128_blocks", |b| {
        b.iter(|| bare.cap(&prefixes, 128, 16).depth);
    });
    group.finish();
}

/// Blocks of a content chain as an engine hashes them (the engine hash is the chain hash).
fn chain_blocks(stream: u64, len: usize) -> Vec<StoredBlock> {
    let contents: Vec<ContentHash> = (0..len)
        .map(|p| compute_content_hash(&[stream as u32, (stream >> 32) as u32, p as u32]))
        .collect();
    contents
        .iter()
        .zip(request_prefix_hashes(&contents))
        .map(|(&content_hash, seq_hash)| StoredBlock {
            seq_hash,
            content_hash,
        })
        .collect()
}

/// A chain index in which `holders` workers hold one 88-block chain: the shape of the Mooncake
/// replay, where nineteen of twenty stores land on a run another worker built.
fn shared_run(holders: usize) -> (ChainIndex, Vec<StoredBlock>) {
    let index = ChainIndex::with_max_workers(64);
    let blocks = chain_blocks(1, 88);
    for w in 0..holders {
        let worker = index.intern_worker(&tenant(w)).expect("worker id");
        let mut map = ChainBlockMap::default();
        index
            .apply_stored(worker, &blocks, None, &mut map)
            .expect("store");
    }
    (index, blocks)
}

/// One store of `blocks` for `worker` and the removal of the same blocks, on a lane map that
/// holds nothing else: the gateway apply step's store and removal calls (it calls them and
/// `apply_cleared` through `ShardedChainIndex`). Out of line so a count reads it by name.
#[inline(never)]
fn store_and_remove(
    index: &ChainIndex,
    worker: u32,
    blocks: &[StoredBlock],
    hashes: &[SequenceHash],
    map: &mut ChainBlockMap,
) {
    index
        .apply_stored(worker, blocks, None, map)
        .expect("store");
    index.apply_removed(worker, hashes, map);
}

/// Lane maps a store-and-removal row stores into in turn. A map draws the key of its hash
/// where it is built, and the instructions of a pair move with the draw, by more than a tenth
/// between two maps: a batch of whole rounds reads the mean over these maps.
const LANE_MAPS: usize = 1024;

/// Panics unless a round of `pair` leaves `index` as it found it: the blocks it held before
/// the first pair, and the counters it had after the first round. That round sizes every lane
/// map. Where a pair hangs a run, the first pair takes a run header and arena words, and each
/// later pair gets them back from the free lists. `runs_died` counts what happened, not what
/// the index holds: it rises by the `runs` a pair hangs and unlinks.
fn assert_pairs_leave_the_index_as_found(index: &ChainIndex, runs: usize, mut pair: impl FnMut()) {
    let held = index.debug_blocks();
    for _ in 0..LANE_MAPS {
        pair();
    }
    let before = index.stats();
    for _ in 0..LANE_MAPS {
        pair();
    }
    let after = index.stats();
    assert_eq!(
        after.runs_died,
        before.runs_died + LANE_MAPS * runs,
        "a store and its removal unlinked other runs than its own"
    );
    let after = ChainIndexStats {
        runs_died: before.runs_died,
        ..after
    };
    assert_eq!(
        format!("{after:?}"),
        format!("{before:?}"),
        "a store and its removal changed the index's counters"
    );
    assert_eq!(
        index.debug_blocks(),
        held,
        "a store and its removal changed the index's content"
    );
}

/// The store walk of the chain index per event block: a worker storing a chain other workers
/// already hold (the walk matches the run and writes the lane map), a store that diverges from
/// the shared chain halfway (the walk finds the divergence and hangs a new run there), and a fresh
/// chain under the root (a new run, allocation included) as the control.
///
/// Then `chain_index_store_and_remove`, the index's part of an engine's batch on a warm index:
/// the shared and the divergent store, each with the removal of the same blocks in the same
/// timed call. A pair leaves the index's blocks as it found them, so nothing is set up between
/// iterations and a count of a row reads the two calls and no set-up; the rows above keep theirs
/// inside the count. `split_at_44` names the divergence: one prefix holder, so no run splits.
fn bench_chain_index_store(c: &mut Criterion) {
    let mut group = c.benchmark_group("chain_index_store");
    group.throughput(Throughput::Elements(88));

    let (index, blocks) = shared_run(19);
    let worker = index.intern_worker("newcomer").expect("worker id");
    let hashes: Vec<SequenceHash> = blocks.iter().map(|block| block.seq_hash).collect();
    group.bench_function("shared_chain/88_blocks/19_holders", |b| {
        b.iter_batched(
            || {
                let mut map = ChainBlockMap::default();
                index
                    .apply_stored(worker, &blocks, None, &mut map)
                    .expect("store");
                index.apply_removed(worker, &hashes, &mut map);
                map
            },
            |mut map| {
                index
                    .apply_stored(worker, &blocks, None, &mut map)
                    .expect("store");
                map
            },
            BatchSize::SmallInput,
        );
    });

    let mut forked = blocks[..44].to_vec();
    forked.extend(chain_blocks(2, 88).into_iter().skip(44));
    let forked = {
        // Re-chain the fork's engine hashes from the shared prefix.
        let contents: Vec<ContentHash> = forked.iter().map(|block| block.content_hash).collect();
        contents
            .iter()
            .zip(request_prefix_hashes(&contents))
            .map(|(&content_hash, seq_hash)| StoredBlock {
                seq_hash,
                content_hash,
            })
            .collect::<Vec<_>>()
    };
    group.bench_function("divergent_chain/88_blocks/split_at_44", |b| {
        b.iter_batched(
            || {
                let (index, _) = shared_run(19);
                let worker = index.intern_worker("forker").expect("worker id");
                (index, worker)
            },
            |(index, worker)| {
                let mut map = ChainBlockMap::default();
                index
                    .apply_stored(worker, &forked, None, &mut map)
                    .expect("store");
                (index, map)
            },
            BatchSize::SmallInput,
        );
    });

    group.bench_function("fresh_chain/88_blocks", |b| {
        b.iter_batched(
            || {
                let index = ChainIndex::with_max_workers(64);
                let worker = index.intern_worker("first").expect("worker id");
                (index, worker)
            },
            |(index, worker)| {
                let mut map = ChainBlockMap::default();
                index
                    .apply_stored(worker, &blocks, None, &mut map)
                    .expect("store");
                (index, map)
            },
            BatchSize::SmallInput,
        );
    });
    group.finish();

    let mut group = c.benchmark_group("chain_index_store_and_remove");
    group.throughput(Throughput::Elements(88));
    // Each row on an index of its own, so it starts from nothing the rows above stored. A pair
    // of the divergent row hangs one run off the shared one and unlinks it again. The worker's
    // lane map is empty after a pair, so the next pair takes the next map.
    for (row, chain, runs) in [
        ("shared_chain/88_blocks/19_holders", &blocks[..], 0),
        ("divergent_chain/88_blocks/split_at_44", &forked[..], 1),
    ] {
        let (index, _) = shared_run(19);
        let worker = index.intern_worker("newcomer").expect("worker id");
        let hashes: Vec<SequenceHash> = chain.iter().map(|block| block.seq_hash).collect();
        let mut maps: Vec<ChainBlockMap> = Vec::new();
        maps.resize_with(LANE_MAPS, ChainBlockMap::default);
        let mut turn = 0usize;
        let mut pair = || {
            store_and_remove(&index, worker, chain, &hashes, &mut maps[turn % LANE_MAPS]);
            turn += 1;
        };
        assert_pairs_leave_the_index_as_found(&index, runs, &mut pair);
        group.bench_function(row, |b| b.iter(&mut pair));
    }
    group.finish();
}

/// A chain index in which `holders` workers hold one 8-block head and the first `deep` of them
/// the 64-block chain it starts: a prompt head the whole fleet holds, a few workers deeper.
fn fleet_head(holders: usize, deep: usize) -> (ChainIndex, Vec<ContentHash>) {
    let index = ChainIndex::with_max_workers(1024);
    let blocks = chain_blocks(2, 64);
    for w in 0..holders {
        let worker = index.intern_worker(&tenant(w)).expect("worker id");
        let held = if w < deep { 64 } else { 8 };
        let mut map = ChainBlockMap::default();
        index
            .apply_stored(worker, &blocks[..held], None, &mut map)
            .expect("store");
    }
    let request = blocks.iter().map(|block| block.content_hash).collect();
    (index, request)
}

/// One lookup with every holder listed, out of line so a count reads it by name.
#[inline(never)]
fn lookup_listed(index: &ChainIndex, request: &[ContentHash]) -> usize {
    let mut scored = 0usize;
    index.score_into(request, |content| content.0, false, |_, _| scored += 1);
    scored
}

/// One lookup that keeps the sixteen deepest holders, out of line as the listed one is. The
/// draw is a caller's: one step of a stream and a multiply.
#[inline(never)]
fn lookup_deepest(
    index: &ChainIndex,
    request: &[ContentHash],
    state: &mut u64,
    kept: &mut Vec<(u32, u32)>,
) -> usize {
    const EVERY: [u64; 16] = [u64::MAX; 16];
    index.deepest_into(
        request,
        |content| content.0,
        &EVERY,
        16,
        |under| {
            *state = mix(*state);
            ((u128::from(*state) * u128::from(under)) >> 64) as u32
        },
        kept,
    );
    kept.len()
}

/// The lookup of the chain index: a request of 88 blocks that twenty workers hold whole (the
/// Mooncake shape, one run walked), the same request against two shards holding it on both, and a request
/// whose 8-block head 64 and 512 workers hold, three of them all of it: every holder listed,
/// and the sixteen deepest read under a cap.
fn bench_chain_index_lookup(c: &mut Criterion) {
    let mut group = c.benchmark_group("chain_index_lookup");
    group.throughput(Throughput::Elements(1));
    let (index, blocks) = shared_run(20);
    let request: Vec<ContentHash> = blocks.iter().map(|block| block.content_hash).collect();
    group.bench_function("88_blocks/20_holders/1_shard", |b| {
        b.iter(|| {
            let mut scored = 0usize;
            index.score_into(&request, |content| content.0, false, |_, _| scored += 1);
            scored
        });
    });
    let sharded = ShardedChainIndex::new(2, 64);
    for w in 0..20 {
        let worker = sharded
            .intern_worker_in(w % 2, &tenant(w))
            .expect("worker id");
        let mut map = ChainBlockMap::default();
        sharded
            .apply_stored(worker, &blocks, None, &mut map)
            .expect("store");
    }
    group.bench_function("88_blocks/20_holders/2_shards", |b| {
        b.iter(|| {
            let mut scored = 0usize;
            sharded.score_into(&request, |content| content.0, false, |_, _| scored += 1);
            scored
        });
    });
    // A head the whole fleet holds: what a caller that keeps sixteen holders pays to have every
    // holder listed, and what the read under a cap costs it.
    for holders in [64usize, 512] {
        let (fleet, request) = fleet_head(holders, 3);
        group.bench_function(format!("64_blocks/{holders}_hold_the_head/listed"), |b| {
            b.iter(|| lookup_listed(&fleet, &request));
        });
        group.bench_function(
            format!("64_blocks/{holders}_hold_the_head/deepest_16"),
            |b| {
                let (mut state, mut kept) = (1u64, Vec::with_capacity(16));
                b.iter(|| lookup_deepest(&fleet, &request, &mut state, &mut kept));
            },
        );
    }
    group.finish();
}

/// One lookup as the gateway makes it: every holder scored into a map, which is dropped here.
/// Out of line, as the listed one is.
#[inline(never)]
fn lookup_matches(index: &ShardedChainIndex, request: &[ContentHash]) -> usize {
    index.find_matches(request, false).scores.len()
}

/// The holders one lookup of `request` finds, once they equal the reference indexer's, which
/// received the index's events.
fn holders_checked(
    index: &ShardedChainIndex,
    reference: &ReferenceIndexer,
    request: &[ContentHash],
) -> usize {
    let mut found: Vec<(u32, u32)> = index
        .find_matches(request, false)
        .scores
        .into_iter()
        .collect();
    found.sort_unstable();
    let expected: Vec<(u32, u32)> = reference.find_matches(request).into_iter().collect();
    assert_eq!(found, expected, "the index answers the reference indexer");
    found.len()
}

/// Requests of the churn generator that fill the fleet. Caches full to the last block take
/// over two million; a count runs the fill under callgrind, a quarter of a minute for these
/// on a free core, so it stops here.
const FLEET_REQUESTS: usize = 25_000;
/// Blocks the workers hold after the fill, of the 1,048,576 their caches take. The generator
/// is seeded, so another figure is another fleet. A change to what `kv_index::churn` draws can
/// move it, and so can an arena cap that refuses a store; none does in this fill. No test runs
/// the fill: such a change passes the tests and is first seen here, by the set-up's assert.
const FLEET_BLOCKS_HELD: usize = 372_534;
/// Requests the fleet row looks up in turn. A power of two: the harness doubles its warm-up
/// batches, which a count reads, so every batch of `FLEET_LIST` or more runs whole rounds.
/// A default run sizes its timed batches from the warm-up's time instead: each holds whole
/// rounds and fewer than `FLEET_LIST` lookups more.
const FLEET_LIST: usize = 64;
/// The churn bench's seed.
const FLEET_SEED: u64 = 20_261_006;

/// A one-shard index of 1,024 worker slots after the churn generator ran `FLEET_REQUESTS`
/// requests over 128 workers that keep 8,192 blocks each (the churn bench's chain pool, decode
/// tails and seed), and `FLEET_LIST` requests drawn as the generator draws them: a prefix of a
/// chain of its pool. The generator sends a chain to the worker that holds it, so each request
/// has one holder. Checked here: the blocks held, and each listed lookup against the reference
/// indexer, which received the same events.
fn churned_fleet() -> (ShardedChainIndex, Vec<Vec<ContentHash>>) {
    let index = ShardedChainIndex::new(1, 1024);
    let mut reference = ReferenceIndexer::new();
    let mut churn = Churn::new(
        ChurnConfig {
            workers: 128,
            chains: 4000,
            min_chain_len: 16,
            max_chain_len: 256,
            share: 0.7,
            cache_blocks: 8192,
            free_order: FreeOrder::TailFirst,
            decode_blocks: 4,
            decode_probability: 1.0,
            restart_every: 0,
            refill_requests: 0,
            seed: FLEET_SEED,
        },
        &index,
    );
    for _ in 0..FLEET_REQUESTS {
        churn.step(&index, Some(&mut reference));
    }
    assert_eq!(
        index.current_size(),
        FLEET_BLOCKS_HELD,
        "blocks the fleet holds"
    );
    let chains = &churn.pool.chains;
    let mut rng = Rng::new(FLEET_SEED + 1);
    let requests: Vec<Vec<ContentHash>> = (0..FLEET_LIST)
        .map(|_| {
            let chain = &chains[rng.below(chains.len())];
            chain.contents[..1 + rng.below(chain.contents.len())].to_vec()
        })
        .collect();
    let holders: usize = requests
        .iter()
        .map(|request| holders_checked(&index, &reference, request))
        .sum();
    assert_eq!(holders, FLEET_LIST, "one holder a listed request");
    (index, requests)
}

/// The lookup the gateway makes for a request whose model's index holds a block: `find_matches`
/// on a one-shard index of 1,024 worker slots. Two shapes: the 88-block chain twenty workers
/// hold whole of `chain_index_lookup`, and a fleet of 128 workers after churn, where one worker
/// holds a request's head. The fleet is built on its row's first call, so a run that leaves the
/// row out does not pay for it.
fn bench_find_matches(c: &mut Criterion) {
    let mut group = c.benchmark_group("find_matches");
    group.throughput(Throughput::Elements(1));

    let index = ShardedChainIndex::new(1, 1024);
    let mut reference = ReferenceIndexer::new();
    let blocks = chain_blocks(1, 88);
    for w in 0..20 {
        let worker = index.intern_worker(&tenant(w)).expect("worker id");
        let mut map = ChainBlockMap::default();
        index
            .apply_stored(worker, &blocks, None, &mut map)
            .expect("store");
        reference
            .apply_stored(worker, &blocks, None)
            .expect("reference store");
    }
    let request: Vec<ContentHash> = blocks.iter().map(|block| block.content_hash).collect();
    assert_eq!(index.current_size(), 20 * 88, "blocks the twenty hold");
    assert_eq!(holders_checked(&index, &reference, &request), 20);
    group.bench_function("88_blocks/20_holders", |b| {
        b.iter(|| lookup_matches(&index, &request));
    });

    let mut fleet = None;
    let mut next = 0usize;
    group.bench_function("fleet_128_workers/1_holder", |b| {
        let (index, requests) = &*fleet.get_or_insert_with(churned_fleet);
        b.iter(|| {
            let request = &requests[next % FLEET_LIST];
            next += 1;
            lookup_matches(index, request)
        });
    });
    group.finish();
}

criterion_group!(
    benches,
    bench_token_tree,
    bench_string_tree,
    bench_event_path,
    bench_chain_index_store,
    bench_chain_index_lookup,
    bench_find_matches
);
criterion_main!(benches);
