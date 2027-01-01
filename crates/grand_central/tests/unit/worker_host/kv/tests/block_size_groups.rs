use std::sync::Barrier;

use super::{ranks, *};

const MAIN_WIDTH: u32 = 16;
const WIDE_WIDTH: u32 = 32;

fn prompt_tokens(base: u32, len: usize) -> Vec<u32> {
    (0..len).map(|i| base + i as u32).collect()
}

fn store_blocks(
    group_idx: Option<u32>,
    kind: Option<&str>,
    sliding_window: Option<u32>,
    width: u32,
    hashes: &[i64],
    tokens: Option<&[u32]>,
) -> KvBlocksStored {
    let span = width as usize;
    let blocks = hashes
        .iter()
        .enumerate()
        .map(|(i, &block_hash)| KvBlock {
            block_hash,
            token_ids: tokens
                .map(|all| all[i * span..(i + 1) * span].to_vec())
                .unwrap_or_default(),
            block_size: width as i32,
            ..KvBlock::default()
        })
        .collect();
    KvBlocksStored {
        blocks,
        group_idx,
        kv_cache_spec_kind: kind.map(str::to_owned),
        kv_cache_spec_sliding_window: sliding_window,
        ..KvBlocksStored::default()
    }
}

fn main_blocks(hashes: &[i64], tokens: &[u32]) -> KvBlocksStored {
    store_blocks(
        Some(0),
        Some("full_attention"),
        None,
        MAIN_WIDTH,
        hashes,
        Some(tokens),
    )
}

fn wide_group(
    group: u32,
    kind: Option<&str>,
    hashes: &[i64],
    tokens: Option<&[u32]>,
) -> KvBlocksStored {
    let window = kind.and_then(|k| k.contains("sliding_window").then_some(64));
    store_blocks(Some(group), kind, window, WIDE_WIDTH, hashes, tokens)
}

#[cfg(feature = "controller")]
fn score_at_learned_size(tables: &Arc<KvTables>, row: WorkerId, prompt: &[u32]) -> u32 {
    use kv_index::salt::namespaced_request_content_hashes;

    let Some(size) = tables.block_size(MODEL) else {
        return 0;
    };
    let Some(lent) = tables.lend(MODEL) else {
        return 0;
    };
    let Some(number) = lent.number_of(row) else {
        return 0;
    };
    let hashes = namespaced_request_content_hashes(prompt, size as usize, None, None);
    let (chain, _) = lent.chain();
    chain
        .find_matches(&hashes, false)
        .scores
        .get(&number)
        .copied()
        .unwrap_or(0)
}

#[cfg(feature = "controller")]
fn assert_prefix_hits(tables: &Arc<KvTables>, row: WorkerId, prompt: &[u32], expected: u32) {
    assert_eq!(
        score_at_learned_size(tables, row, prompt),
        expected,
        "prompt chunked at learned width must hit main blocks"
    );
}

#[cfg(not(feature = "controller"))]
fn assert_prefix_hits(_tables: &Arc<KvTables>, _row: WorkerId, _prompt: &[u32], _expected: u32) {}

#[test]
fn wider_non_main_store_first_does_not_set_block_size() {
    let prompt = prompt_tokens(1, 32);
    for (kind, tokens) in [
        (Some("sliding_window"), Some(prompt.as_slice())),
        (Some("sliding_window_mla"), Some(prompt.as_slice())),
        (Some("mamba"), Some(prompt.as_slice())),
        (Some("sliding_window"), None),
    ] {
        let r = ranks::Ranked::new();
        let other = r.other(ranks::OTHER);
        let first = batch([Data::Stored(wide_group(1, kind, &[100], tokens))]);
        assert_eq!(
            r.sink.admit(r.lower, 0, facts(1), &first),
            BatchOutcome::Applied
        );
        assert_eq!(
            r.tables.block_size(MODEL),
            None,
            "non-main store ({kind:?}) must not set block_size before main"
        );
        let main = batch([Data::Stored(main_blocks(&[200, 201], &prompt))]);
        assert_eq!(
            r.sink.admit(other, 0, facts(1), &main),
            BatchOutcome::Applied
        );
        assert_eq!(
            r.tables.block_size(MODEL),
            Some(MAIN_WIDTH),
            "main store after {kind:?} must set main width"
        );
        assert_prefix_hits(&r.tables, other, &prompt, 2);
    }

    // Same worker: wider non-main store first, then main store, still learns main width.
    let f = Fixture::single(Some(64));
    let (_host, sink) = opened(&f);
    assert_eq!(
        sink.admit(
            f.row,
            0,
            facts(1),
            &batch([Data::Stored(wide_group(
                1,
                Some("sliding_window"),
                &[100],
                Some(&prompt),
            ))]),
        ),
        BatchOutcome::Applied
    );
    assert_eq!(
        f.tables.block_size(MODEL),
        Some(64),
        "seed stands until first main store"
    );
    assert_eq!(
        sink.admit(
            f.row,
            0,
            facts(2),
            &batch([Data::Stored(main_blocks(&[200, 201], &prompt))]),
        ),
        BatchOutcome::Applied
    );
    assert_eq!(f.tables.block_size(MODEL), Some(MAIN_WIDTH));
}

#[test]
fn wider_non_main_store_ahead_of_main_in_one_batch_keeps_main_size() {
    let prompt = prompt_tokens(101, 32);

    // Wider named non-main group ahead of a kind-less grouped main store in one batch (fresh rank).
    let f = Fixture::single(None);
    let (_host, sink) = opened(&f);
    let kindless_main = store_blocks(Some(0), None, None, MAIN_WIDTH, &[301, 302], Some(&prompt));
    let wide_ahead = batch([
        Data::Stored(wide_group(1, Some("sliding_window"), &[300], Some(&prompt))),
        Data::Stored(kindless_main),
    ]);
    assert_eq!(
        sink.admit(f.row, 0, facts(1), &wide_ahead),
        BatchOutcome::Applied
    );
    assert_eq!(f.tables.block_size(MODEL), Some(MAIN_WIDTH));

    // Named wider non-main group (tokenful and hashes-only) ahead of named main in one batch.
    for tokens in [Some(prompt.as_slice()), None] {
        let f = Fixture::single(None);
        let (_host, sink) = opened(&f);
        let named_ahead = batch([
            Data::Stored(wide_group(1, Some("sliding_window"), &[400], tokens)),
            Data::Stored(main_blocks(&[401, 402], &prompt)),
        ]);
        assert_eq!(
            sink.admit(f.row, 0, facts(1), &named_ahead),
            BatchOutcome::Applied
        );
        assert_eq!(f.tables.block_size(MODEL), Some(MAIN_WIDTH));
        assert_prefix_hits(&f.tables, f.row, &prompt, 2);
    }
}

#[test]
fn wider_non_main_store_after_main_keeps_main_size() {
    let prompt = prompt_tokens(201, 32);

    // Second worker sends a tokenful wider non-main store after first worker learned main.
    let r = ranks::Ranked::new();
    let other = r.other(ranks::OTHER);
    assert_eq!(
        r.sink.admit(
            r.lower,
            0,
            facts(1),
            &batch([Data::Stored(main_blocks(&[500, 501], &prompt))]),
        ),
        BatchOutcome::Applied
    );
    assert_eq!(r.tables.block_size(MODEL), Some(MAIN_WIDTH));
    assert_prefix_hits(&r.tables, r.lower, &prompt, 2);

    let wide = batch([Data::Stored(wide_group(
        1,
        Some("sliding_window"),
        &[502],
        Some(&prompt),
    ))]);
    assert_eq!(
        r.sink.admit(other, 0, facts(1), &wide),
        BatchOutcome::Applied
    );
    assert_eq!(r.tables.block_size(MODEL), Some(MAIN_WIDTH));
    assert_prefix_hits(&r.tables, r.lower, &prompt, 2);

    // Another DP rank of the same engine sends a tokenful wider non-main store after rank 0 main.
    let _upper = r.upper();
    assert_eq!(
        r.sink.admit(r.lower, 1, facts(1), &wide),
        BatchOutcome::Applied
    );
    assert_eq!(r.tables.block_size(MODEL), Some(MAIN_WIDTH));
    assert_prefix_hits(&r.tables, r.lower, &prompt, 2);

    // Same worker sends named non-main stores (tokenful and hashes-only) after main.
    assert_eq!(
        r.sink.admit(
            r.lower,
            0,
            facts(2),
            &batch([
                Data::Stored(wide_group(1, Some("sliding_window"), &[504], Some(&prompt))),
                Data::Stored(wide_group(2, Some("mamba"), &[505], None)),
            ]),
        ),
        BatchOutcome::Applied
    );
    assert_eq!(r.tables.block_size(MODEL), Some(MAIN_WIDTH));
    assert_prefix_hits(&r.tables, r.lower, &prompt, 2);
}

#[cfg(feature = "controller")]
#[test]
fn wrong_block_size_breaks_prefix_lookup() {
    let prompt = prompt_tokens(301, 32);
    let f = Fixture::single(None);
    let (_host, sink) = opened(&f);
    assert_eq!(
        sink.admit(
            f.row,
            0,
            facts(1),
            &batch([Data::Stored(main_blocks(&[600, 601], &prompt))]),
        ),
        BatchOutcome::Applied
    );
    assert_eq!(score_at_learned_size(&f.tables, f.row, &prompt), 2);
    f.tables.set_block_size(MODEL, WIDE_WIDTH);
    assert_eq!(
        score_at_learned_size(&f.tables, f.row, &prompt),
        0,
        "chunking a 16-token index at 32 must miss"
    );
}

#[test]
fn each_main_form_and_batch_maximum_sets_block_size_while_rejected_stores_do_not() {
    let p16 = prompt_tokens(401, 16);
    let p32 = prompt_tokens(501, 32);

    for (group_idx, kind) in [
        (Some(0), Some("full_attention")),
        (Some(1), Some("mla_attention")),
        (Some(2), Some("sink_full_attention")),
        (None, Some("full_attention")),
        (Some(0), None),
        (None, None),
    ] {
        let f = Fixture::single(None);
        let (_host, sink) = opened(&f);
        let ev = store_blocks(group_idx, kind, None, MAIN_WIDTH, &[700], Some(&p16));
        assert_eq!(
            sink.admit(f.row, 0, facts(1), &batch([Data::Stored(ev)])),
            BatchOutcome::Applied
        );
        assert_eq!(
            f.tables.block_size(MODEL),
            Some(MAIN_WIDTH),
            "({group_idx:?}, {kind:?}) must learn main width"
        );
        assert_prefix_hits(&f.tables, f.row, &p16, 1);
    }

    // Kind-less grouped continuation after a named main store still learns a wider main block.
    let f = Fixture::single(None);
    let (_host, sink) = opened(&f);
    assert_eq!(
        sink.admit(
            f.row,
            0,
            facts(1),
            &batch([Data::Stored(store_blocks(
                Some(0),
                Some("full_attention"),
                None,
                MAIN_WIDTH,
                &[705],
                Some(&p16),
            ))]),
        ),
        BatchOutcome::Applied
    );
    assert_eq!(
        sink.admit(
            f.row,
            0,
            facts(2),
            &batch([Data::Stored(store_blocks(
                Some(0),
                None,
                None,
                WIDE_WIDTH,
                &[706],
                Some(&p32),
            ))]),
        ),
        BatchOutcome::Applied
    );
    assert_eq!(f.tables.block_size(MODEL), Some(WIDE_WIDTH));

    // Wider main store ahead of narrower main store in one batch keeps the wider main width.
    let f = Fixture::single(None);
    let (_host, sink) = opened(&f);
    let wider_first = batch([
        Data::Stored(store_blocks(
            Some(0),
            Some("full_attention"),
            None,
            WIDE_WIDTH,
            &[701],
            Some(&p32),
        )),
        Data::Stored(store_blocks(
            Some(0),
            Some("full_attention"),
            None,
            MAIN_WIDTH,
            &[702],
            Some(&p16),
        )),
    ]);
    assert_eq!(
        sink.admit(f.row, 0, facts(1), &wider_first),
        BatchOutcome::Applied
    );
    assert_eq!(f.tables.block_size(MODEL), Some(WIDE_WIDTH));

    // Rejected main-shaped or non-main stores never set block_size.
    let mut disk = store_blocks(
        Some(0),
        Some("full_attention"),
        None,
        64,
        &[800],
        Some(&[1; 64]),
    );
    disk.tier = Some(KvCacheTier::Disk as i32);
    let mut foreign = store_blocks(None, None, None, 64, &[801], Some(&[2; 64]));
    foreign.ownership = Some("kvcr".into());
    let mut remote = store_blocks(None, None, None, 64, &[802], Some(&[3; 64]));
    remote.locality = Some(KvCacheLocality::Remote as i32);
    let tokenless = store_blocks(Some(0), Some("full_attention"), None, 64, &[803], None);
    let nameless_non_main = store_blocks(
        None,
        Some("sliding_window"),
        Some(64),
        64,
        &[804],
        Some(&[4; 64]),
    );
    let zero_width = store_blocks(Some(0), Some("full_attention"), None, 0, &[805], Some(&[]));

    for (label, ev) in [
        ("disk", disk),
        ("foreign", foreign),
        ("remote", remote),
        ("tokenless", tokenless),
        ("nameless_non_main", nameless_non_main),
        ("zero_width", zero_width),
    ] {
        let f = Fixture::single(None);
        let (_host, sink) = opened(&f);
        assert_eq!(
            sink.admit(f.row, 0, facts(1), &batch([Data::Stored(ev.clone())])),
            BatchOutcome::Applied
        );
        assert_eq!(
            f.tables.block_size(MODEL),
            None,
            "rejected store ({label}) must not set block_size"
        );
        assert_eq!(
            sink.admit(
                f.row,
                0,
                facts(2),
                &batch([Data::Stored(main_blocks(&[810, 811], &p32))]),
            ),
            BatchOutcome::Applied
        );
        assert_eq!(
            sink.admit(f.row, 0, facts(3), &batch([Data::Stored(ev)])),
            BatchOutcome::Applied
        );
        assert_eq!(
            f.tables.block_size(MODEL),
            Some(MAIN_WIDTH),
            "rejected store ({label}) after main must not raise block_size"
        );
    }
}

#[test]
fn concurrent_wider_non_main_and_main_workers_settle_on_main_width() {
    let prompt = prompt_tokens(601, 32);
    for round in 0..32 {
        let r = ranks::Ranked::new();
        let other = r.other(ranks::OTHER);
        let barrier = Barrier::new(2);
        let wide = batch([Data::Stored(wide_group(
            1,
            Some("sliding_window"),
            &[900],
            Some(&prompt),
        ))]);
        let main = batch([Data::Stored(main_blocks(&[901, 902], &prompt))]);
        std::thread::scope(|scope| {
            let t1 = scope.spawn(|| {
                barrier.wait();
                assert_eq!(
                    r.sink.admit(r.lower, 0, facts(1), &wide),
                    BatchOutcome::Applied
                );
            });
            let t2 = scope.spawn(|| {
                barrier.wait();
                assert_eq!(
                    r.sink.admit(other, 0, facts(1), &main),
                    BatchOutcome::Applied
                );
            });
            t1.join().expect("non-main thread");
            t2.join().expect("main thread");
        });
        assert_eq!(
            r.tables.block_size(MODEL),
            Some(MAIN_WIDTH),
            "round {round}"
        );
        assert_prefix_hits(&r.tables, other, &prompt, 2);
    }
}

#[test]
fn a_main_clear_inside_a_batch_resets_learned_width_for_later_stores() {
    let prompt = prompt_tokens(701, 32);
    let wide_main = store_blocks(
        Some(0),
        Some("full_attention"),
        None,
        WIDE_WIDTH,
        &[950],
        Some(&prompt),
    );
    let clear = KvCacheCleared::default();
    let narrow_main = main_blocks(&[951, 952], &prompt);
    for seed in [None, Some(64)] {
        let f = Fixture::single(seed);
        let (_host, sink) = opened(&f);
        let b = batch([
            Data::Stored(wide_main.clone()),
            Data::Cleared(clear.clone()),
            Data::Stored(narrow_main.clone()),
        ]);
        assert_eq!(
            sink.admit(f.row, 0, facts_of(1, &b), &b),
            BatchOutcome::Applied
        );
        assert_eq!(
            f.tables.block_size(MODEL),
            Some(MAIN_WIDTH),
            "seed={seed:?}"
        );
        assert_prefix_hits(&f.tables, f.row, &prompt, 2);
    }
}

#[test]
fn a_main_clear_after_a_store_in_the_same_batch_leaves_block_size_unchanged() {
    let prompt = prompt_tokens(801, 32);
    let wide_main = store_blocks(
        Some(0),
        Some("full_attention"),
        None,
        WIDE_WIDTH,
        &[960],
        Some(&prompt),
    );
    let clear = KvCacheCleared::default();
    for seed in [None, Some(64)] {
        let f = Fixture::single(seed);
        let (_host, sink) = opened(&f);
        let b = batch([
            Data::Stored(wide_main.clone()),
            Data::Cleared(clear.clone()),
        ]);
        assert_eq!(
            sink.admit(f.row, 0, facts_of(1, &b), &b),
            BatchOutcome::Applied
        );
        assert_eq!(f.tables.block_size(MODEL), seed, "seed={seed:?}");
    }
}

#[test]
fn a_foreign_clear_inside_a_batch_keeps_earlier_main_store_width() {
    let prompt = prompt_tokens(901, 32);
    let wide_main = store_blocks(
        Some(0),
        Some("full_attention"),
        None,
        WIDE_WIDTH,
        &[970],
        Some(&prompt),
    );
    let foreign_clear = KvCacheCleared {
        ownership: Some("kvcr".into()),
    };
    let f = Fixture::single(None);
    let (_host, sink) = opened(&f);
    let b = batch([Data::Stored(wide_main), Data::Cleared(foreign_clear)]);
    assert_eq!(
        sink.admit(f.row, 0, facts_of(1, &b), &b),
        BatchOutcome::Applied
    );
    assert_eq!(f.tables.block_size(MODEL), Some(WIDE_WIDTH));
    assert_prefix_hits(&f.tables, f.row, &prompt, 1);
}
