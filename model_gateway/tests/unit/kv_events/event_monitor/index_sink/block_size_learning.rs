use std::sync::{Arc, Barrier};

use openai_protocol::UNKNOWN_MODEL_ID;
use smg_grpc_client::common_proto::{
    kv_cache_event, KvBlock, KvBlocksStored, KvCacheEvent, KvCacheLocality, KvCacheTier,
    KvEventBatch,
};
use smg_worker::{
    identity::basic::Worker,
    kv_events::{
        batch_facts, batch_rank,
        port::{BatchOutcome, KvEventSink},
        MemberEnroll,
    },
};

use super::super::super::*;
use crate::{
    kv_events::index_backend::KvIndex,
    policies::{
        test_support::make_workers, CacheAwareConfig, CacheAwarePolicy, LoadBalancingPolicy,
        SelectWorkerInfo,
    },
};

const W1_URL: &str = "grpc://w1:9000";
const W2_URL: &str = "grpc://w2:9000";
const MAIN_WIDTH: usize = 16;
const WIDE_WIDTH: usize = 32;

struct Harness {
    monitor: Arc<KvEventMonitor>,
    index: Arc<KvIndex>,
    policy: CacheAwarePolicy,
    workers: Vec<Arc<dyn Worker>>,
    feed: Arc<OpenRow>,
    id: index_sink::RowId,
}

fn setup() -> Harness {
    let monitor = Arc::new(KvEventMonitor::new());
    let index = Arc::new(KvIndex::chain());
    monitor
        .indexers
        .insert(UNKNOWN_MODEL_ID.to_string(), Arc::clone(&index));
    let (feed, id) = monitor
        .sink
        .open(Arc::clone(&index), UNKNOWN_MODEL_ID, W1_URL, None, None)
        .expect("intern worker")
        .into_feed();
    let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
        eviction_interval_secs: 0,
        // Different from MAIN_WIDTH (16) and WIDE_WIDTH (32) so config fallback cannot mask learning.
        block_size: 64,
        ..Default::default()
    });
    let workers = make_workers(&[W1_URL, W2_URL]);
    for _ in 0..3 {
        workers[0].increment_load();
    }
    policy.init_workers(&workers);
    policy.set_kv_event_monitor(Some(Arc::clone(&monitor)));
    Harness {
        monitor,
        index,
        policy,
        workers,
        feed,
        id,
    }
}

fn admit(feed: &Arc<OpenRow>, id: index_sink::RowId, seq: u64, events: Vec<KvCacheEvent>) {
    admit_rank(feed, id, seq, None, events);
}

fn admit_rank(
    feed: &Arc<OpenRow>,
    id: index_sink::RowId,
    seq: u64,
    dp_rank: Option<i32>,
    events: Vec<KvCacheEvent>,
) {
    let batch = KvEventBatch {
        sequence_number: seq,
        dp_rank,
        events,
        ..Default::default()
    };
    let rank = batch_rank(&batch).expect("rank");
    assert_eq!(
        feed.admit(id, rank, batch_facts(&batch), &batch),
        BatchOutcome::Applied
    );
}

fn store_event(
    group_idx: Option<u32>,
    kind: Option<&str>,
    window: Option<u32>,
    width: usize,
    hashes: &[i64],
    tokens: Option<&[u32]>,
) -> KvCacheEvent {
    let blocks = hashes
        .iter()
        .enumerate()
        .map(|(i, &block_hash)| KvBlock {
            block_hash,
            token_ids: tokens
                .map(|t| t[i * width..(i + 1) * width].to_vec())
                .unwrap_or_default(),
            block_size: width as i32,
            ..Default::default()
        })
        .collect();
    KvCacheEvent {
        event_id: hashes.first().copied().unwrap_or(0) as u64,
        data: Some(kv_cache_event::Data::Stored(KvBlocksStored {
            blocks,
            group_idx,
            kv_cache_spec_kind: kind.map(str::to_owned),
            kv_cache_spec_sliding_window: window,
            ..Default::default()
        })),
    }
}

fn main_store(prompt: &[u32], seq_start: i64) -> KvCacheEvent {
    let hashes: Vec<i64> = (0..prompt.len() / MAIN_WIDTH)
        .map(|i| seq_start + i as i64)
        .collect();
    store_event(
        Some(0),
        Some("full_attention"),
        None,
        MAIN_WIDTH,
        &hashes,
        Some(prompt),
    )
}

fn wide_group_store(
    group: u32,
    kind: &str,
    window: Option<u32>,
    hashes: &[i64],
    tokens: Option<&[u32]>,
) -> KvCacheEvent {
    store_event(Some(group), Some(kind), window, WIDE_WIDTH, hashes, tokens)
}

fn route(policy: &CacheAwarePolicy, workers: &[Arc<dyn Worker>], prompt: &[u32]) -> usize {
    policy
        .select_worker(
            workers,
            &SelectWorkerInfo {
                tokens: Some(prompt),
                ..Default::default()
            },
        )
        .expect("select worker")
}

#[test]
fn non_main_wider_store_before_main_keeps_main_prompt_hitting() {
    let prompt: Vec<u32> = (1..=32).collect();
    let cold_prompt: Vec<u32> = (101..=132).collect();

    // Hashes-only non-main before main on a registration seed leaves the seed untouched.
    let Harness {
        monitor,
        policy,
        workers,
        feed,
        id,
        ..
    } = setup();
    monitor.set_block_size(UNKNOWN_MODEL_ID, 64);
    admit(
        &feed,
        id,
        1,
        vec![wide_group_store(
            1,
            "sliding_window",
            Some(64),
            &[101],
            None,
        )],
    );
    assert_eq!(
        monitor.block_size(UNKNOWN_MODEL_ID),
        Some(64),
        "hashes-only non-main store must leave registration seed untouched"
    );
    admit(&feed, id, 2, vec![main_store(&prompt, 100)]);
    assert_eq!(monitor.block_size(UNKNOWN_MODEL_ID), Some(MAIN_WIDTH));
    assert_eq!(
        route(&policy, &workers, &prompt),
        0,
        "cached prompt hits w1"
    );
    assert_eq!(
        route(&policy, &workers, &cold_prompt),
        1,
        "uncached prompt goes to unloaded w2"
    );

    // Tokenful non-main before main provisionally learns its signal width (32), then the first
    // confirmed main store (16) supersedes the signal width and keeps main prompts hitting.
    let Harness {
        monitor,
        policy,
        workers,
        feed,
        id,
        ..
    } = setup();
    monitor.set_block_size(UNKNOWN_MODEL_ID, 64);
    admit(
        &feed,
        id,
        1,
        vec![wide_group_store(
            1,
            "sliding_window",
            Some(64),
            &[101],
            Some(&prompt),
        )],
    );
    assert_eq!(monitor.block_size(UNKNOWN_MODEL_ID), Some(WIDE_WIDTH));
    assert_eq!(route(&policy, &workers, &prompt), 0);

    admit(&feed, id, 2, vec![main_store(&prompt, 200)]);
    assert_eq!(
        monitor.block_size(UNKNOWN_MODEL_ID),
        Some(MAIN_WIDTH),
        "confirmed main store must supersede provisional signal width"
    );
    assert_eq!(route(&policy, &workers, &prompt), 0);
    assert_eq!(route(&policy, &workers, &cold_prompt), 1);
}

#[test]
fn unseeded_window_only_and_state_only_models_learn_signal_width_and_hit() {
    let prompt_16: Vec<u32> = (1..=32).collect();
    let cold_16: Vec<u32> = (101..=132).collect();

    for (kind, window, width) in [
        ("sliding_window", Some(64), MAIN_WIDTH),
        ("sliding_window", Some(64), WIDE_WIDTH),
        ("mamba", None, MAIN_WIDTH),
    ] {
        let Harness {
            monitor,
            policy,
            workers,
            feed,
            id,
            ..
        } = setup();
        let hashes: Vec<i64> = (0..prompt_16.len() / width)
            .map(|i| 300 + i as i64)
            .collect();
        admit(
            &feed,
            id,
            1,
            vec![store_event(
                Some(0),
                Some(kind),
                window,
                width,
                &hashes,
                Some(&prompt_16),
            )],
        );
        assert_eq!(
            monitor.block_size(UNKNOWN_MODEL_ID),
            Some(width),
            "unseeded {kind} (width={width}) must learn its signal block size"
        );
        assert_eq!(
            route(&policy, &workers, &prompt_16),
            0,
            "unseeded {kind} (width={width}) prompt must hit w1"
        );
        assert_eq!(
            route(&policy, &workers, &cold_16),
            1,
            "unseeded {kind} (width={width}) cold prompt must fall to w2"
        );
    }
}

#[test]
fn unnormalized_kindless_store_on_known_non_main_group_keeps_main_block_size() {
    let Harness {
        monitor,
        policy,
        workers,
        feed,
        id,
        ..
    } = setup();
    let prompt: Vec<u32> = (1..=32).collect();

    admit(&feed, id, 1, vec![main_store(&prompt, 100)]);
    admit(
        &feed,
        id,
        2,
        vec![wide_group_store(
            1,
            "sliding_window",
            Some(64),
            &[101],
            None,
        )],
    );
    // Raw unnormalized tokenful store omitting `kv_cache_spec_kind` on declared non-main group 1.
    admit(
        &feed,
        id,
        3,
        vec![store_event(
            Some(1),
            None,
            None,
            WIDE_WIDTH,
            &[102],
            Some(&prompt),
        )],
    );
    assert_eq!(
        monitor.block_size(UNKNOWN_MODEL_ID),
        Some(MAIN_WIDTH),
        "kind-less tokenful store on declared non-main group must not overwrite main block size"
    );
    assert_eq!(route(&policy, &workers, &prompt), 0);
}

#[test]
fn same_batch_non_main_wider_store_before_main_keeps_main_prompt_hitting() {
    let Harness {
        monitor,
        policy,
        workers,
        feed,
        id,
        ..
    } = setup();
    let prompt: Vec<u32> = (1..=32).collect();

    admit(
        &feed,
        id,
        1,
        vec![
            wide_group_store(1, "sliding_window", Some(64), &[101], Some(&prompt)),
            main_store(&prompt, 100),
        ],
    );
    assert_eq!(monitor.block_size(UNKNOWN_MODEL_ID), Some(MAIN_WIDTH));
    assert_eq!(route(&policy, &workers, &prompt), 0);
}

#[test]
fn main_store_before_wider_non_main_keeps_main_prompt_hitting() {
    let Harness {
        monitor,
        policy,
        workers,
        feed,
        id,
        ..
    } = setup();
    let prompt: Vec<u32> = (1..=32).collect();

    admit(&feed, id, 1, vec![main_store(&prompt, 100)]);
    admit(
        &feed,
        id,
        2,
        vec![wide_group_store(
            1,
            "sliding_window",
            Some(64),
            &[101],
            None,
        )],
    );
    admit(
        &feed,
        id,
        3,
        vec![wide_group_store(
            1,
            "sliding_window",
            Some(64),
            &[101],
            Some(&prompt),
        )],
    );
    admit(
        &feed,
        id,
        4,
        vec![wide_group_store(2, "mamba", None, &[101], Some(&prompt))],
    );
    assert_eq!(monitor.block_size(UNKNOWN_MODEL_ID), Some(MAIN_WIDTH));
    assert_eq!(route(&policy, &workers, &prompt), 0);
}

#[test]
fn two_workers_wider_non_main_never_overrides_main_block_size() {
    let prompt: Vec<u32> = (1..=32).collect();
    let cold_prompt: Vec<u32> = (201..=232).collect();
    for _ in 0..16 {
        let Harness {
            monitor,
            index,
            policy,
            workers,
            feed: feed1,
            id: id1,
        } = setup();
        // w1 holds load 3, w2 holds load 6 so a cache miss falls back to w1 (0), proving w2 (1) hits.
        for _ in 0..6 {
            workers[1].increment_load();
        }
        let (feed2, id2) = monitor
            .sink
            .open(Arc::clone(&index), UNKNOWN_MODEL_ID, W2_URL, None, None)
            .expect("intern second worker")
            .into_feed();
        let barrier = Arc::new(Barrier::new(2));
        let b1 = Arc::clone(&barrier);
        let p1 = prompt.clone();
        let t1 = std::thread::spawn(move || {
            b1.wait();
            admit(
                &feed1,
                id1,
                1,
                vec![wide_group_store(
                    1,
                    "sliding_window",
                    Some(64),
                    &[100],
                    Some(&p1),
                )],
            );
            admit(
                &feed1,
                id1,
                2,
                vec![wide_group_store(2, "mamba", None, &[101], None)],
            );
        });
        let b2 = Arc::clone(&barrier);
        let p2 = prompt.clone();
        let t2 = std::thread::spawn(move || {
            b2.wait();
            admit(&feed2, id2, 1, vec![main_store(&p2, 200)]);
        });
        t1.join().expect("t1");
        t2.join().expect("t2");
        assert_eq!(monitor.block_size(UNKNOWN_MODEL_ID), Some(MAIN_WIDTH));
        assert_eq!(route(&policy, &workers, &prompt), 1, "main prompt hits w2");
        assert_eq!(
            route(&policy, &workers, &cold_prompt),
            0,
            "cold prompt falls to lower-load w1"
        );
    }
}

#[test]
fn two_ranks_of_one_worker_wider_non_main_never_overrides_main_block_size() {
    let prompt: Vec<u32> = (1..=32).collect();
    for wide_first in [true, false] {
        let monitor = Arc::new(KvEventMonitor::new());
        let index = Arc::new(KvIndex::chain());
        monitor
            .indexers
            .insert(UNKNOWN_MODEL_ID.to_string(), Arc::clone(&index));
        let pending = monitor.sink.prepare_engine("grpc://eng:9000");
        let (feed, id) = monitor
            .sink
            .open(
                Arc::clone(&index),
                UNKNOWN_MODEL_ID,
                "grpc://eng:9000@0",
                Some(0),
                Some(pending),
            )
            .expect("open rank 0")
            .into_feed();
        assert_eq!(
            monitor
                .sink
                .enroll_member_checked("grpc://eng:9000", "grpc://eng:9000@1", Some(1)),
            MemberEnroll::Attached
        );
        let policy = CacheAwarePolicy::with_config(CacheAwareConfig {
            eviction_interval_secs: 0,
            block_size: 64,
            ..Default::default()
        });
        let workers = make_workers(&["grpc://eng:9000@0", "grpc://eng:9000@1"]);
        for _ in 0..3 {
            workers[0].increment_load();
        }
        policy.init_workers(&workers);
        policy.set_kv_event_monitor(Some(Arc::clone(&monitor)));

        if wide_first {
            admit_rank(
                &feed,
                id,
                1,
                Some(1),
                vec![wide_group_store(
                    1,
                    "sliding_window",
                    Some(64),
                    &[101],
                    Some(&prompt),
                )],
            );
            admit_rank(
                &feed,
                id,
                2,
                Some(1),
                vec![wide_group_store(2, "mamba", None, &[102], None)],
            );
            admit_rank(&feed, id, 1, Some(0), vec![main_store(&prompt, 100)]);
        } else {
            admit_rank(&feed, id, 1, Some(0), vec![main_store(&prompt, 100)]);
            admit_rank(
                &feed,
                id,
                1,
                Some(1),
                vec![wide_group_store(
                    1,
                    "sliding_window",
                    Some(64),
                    &[101],
                    Some(&prompt),
                )],
            );
            admit_rank(
                &feed,
                id,
                2,
                Some(1),
                vec![wide_group_store(2, "mamba", None, &[102], None)],
            );
        }
        assert_eq!(
            monitor.block_size(UNKNOWN_MODEL_ID),
            Some(MAIN_WIDTH),
            "wide_first={wide_first}"
        );
        assert_eq!(
            route(&policy, &workers, &prompt),
            0,
            "wide_first={wide_first}: rank 0 cached prompt hits"
        );
    }
}

#[test]
fn non_indexed_wider_stores_do_not_override_main_block_size() {
    let prompt: Vec<u32> = (1..=32).collect();
    let make_cases = || {
        let mut disk = store_event(
            Some(0),
            Some("full_attention"),
            None,
            WIDE_WIDTH,
            &[1],
            Some(&prompt),
        );
        if let Some(kv_cache_event::Data::Stored(s)) = &mut disk.data {
            s.tier = Some(KvCacheTier::Disk as i32);
        }
        let mut remote = store_event(
            Some(0),
            Some("full_attention"),
            None,
            WIDE_WIDTH,
            &[2],
            Some(&prompt),
        );
        if let Some(kv_cache_event::Data::Stored(s)) = &mut remote.data {
            s.locality = Some(KvCacheLocality::Remote as i32);
        }
        let mut foreign = store_event(
            Some(0),
            Some("full_attention"),
            None,
            WIDE_WIDTH,
            &[3],
            Some(&prompt),
        );
        if let Some(kv_cache_event::Data::Stored(s)) = &mut foreign.data {
            s.ownership = Some("kvcr".to_string());
        }
        let nameless = store_event(
            None,
            Some("sliding_window"),
            Some(64),
            WIDE_WIDTH,
            &[5],
            Some(&prompt),
        );
        let tokenless = store_event(
            Some(0),
            Some("full_attention"),
            None,
            WIDE_WIDTH,
            &[4],
            None,
        );
        (
            [
                ("disk", disk.clone()),
                ("remote", remote.clone()),
                ("foreign", foreign.clone()),
                ("tokenless", tokenless.clone()),
                ("nameless", nameless.clone()),
            ],
            [
                ("disk", disk),
                ("remote", remote),
                ("foreign", foreign),
                ("tokenless", tokenless),
                ("nameless", nameless),
            ],
        )
    };
    let (before_main, after_main) = make_cases();

    for (name, event) in before_main {
        let Harness {
            monitor,
            policy,
            workers,
            feed,
            id,
            ..
        } = setup();
        admit(&feed, id, 1, vec![event]);
        assert_eq!(
            monitor.block_size(UNKNOWN_MODEL_ID),
            None,
            "{name} before main must not learn block_size"
        );
        admit(&feed, id, 2, vec![main_store(&prompt, 100)]);
        assert_eq!(monitor.block_size(UNKNOWN_MODEL_ID), Some(MAIN_WIDTH));
        assert_eq!(
            route(&policy, &workers, &prompt),
            0,
            "{name}: prompt hits w1"
        );
    }

    for (name, event) in after_main {
        let Harness {
            monitor,
            policy,
            workers,
            feed,
            id,
            ..
        } = setup();
        admit(&feed, id, 1, vec![main_store(&prompt, 100)]);
        admit(&feed, id, 2, vec![event]);
        assert_eq!(
            monitor.block_size(UNKNOWN_MODEL_ID),
            Some(MAIN_WIDTH),
            "{name} after main must not override main block_size"
        );
        assert_eq!(
            route(&policy, &workers, &prompt),
            0,
            "{name}: prompt hits w1"
        );
    }
}

#[test]
fn main_store_forms_all_learn_block_size() {
    let prompt: Vec<u32> = (1..=32).collect();
    let cases: [(&str, Option<u32>, Option<&str>, BlockSizeSource); 5] = [
        (
            "single-group (None, None)",
            None,
            None,
            BlockSizeSource::Main,
        ),
        (
            "grouped kind-less, provisional (Some(0), None)",
            Some(0),
            None,
            BlockSizeSource::Signal,
        ),
        (
            "full_attention",
            Some(0),
            Some("full_attention"),
            BlockSizeSource::Main,
        ),
        (
            "mla_attention",
            Some(0),
            Some("mla_attention"),
            BlockSizeSource::Main,
        ),
        (
            "sink_full_attention",
            Some(0),
            Some("sink_full_attention"),
            BlockSizeSource::Main,
        ),
    ];
    for (name, group_idx, kind, expected_source) in cases {
        let Harness {
            monitor,
            policy,
            workers,
            feed,
            id,
            ..
        } = setup();
        admit(
            &feed,
            id,
            1,
            vec![store_event(
                group_idx,
                kind,
                None,
                MAIN_WIDTH,
                &[100, 101],
                Some(&prompt),
            )],
        );
        assert_eq!(
            monitor.block_sizes.get(UNKNOWN_MODEL_ID).map(|e| *e),
            Some(KvBlockSize {
                tokens: MAIN_WIDTH,
                source: expected_source,
            }),
            "{name} must record expected block_size and source"
        );
        assert_eq!(
            route(&policy, &workers, &prompt),
            0,
            "{name}: prompt hits w1"
        );
    }
}

#[test]
fn unindexed_other_rank_batch_respects_source_precedence_and_skips_non_indexed() {
    let same = KvBlockSize {
        tokens: MAIN_WIDTH,
        source: BlockSizeSource::Main,
    };
    assert!(!index_sink::supersedes(same, same));
    assert!(index_sink::supersedes(
        same,
        KvBlockSize {
            tokens: WIDE_WIDTH,
            source: BlockSizeSource::Signal,
        }
    ));

    let prompt: Vec<u32> = (1..=32).collect();
    let (index, sink, _row, id) = {
        let index = Arc::new(KvIndex::chain());
        let sink = Arc::new(IndexSink::new(Arc::new(DashMap::new())));
        let row = sink
            .open(Arc::clone(&index), "m", W1_URL, Some(1), None)
            .expect("intern rank 1");
        let id = row.id;
        (index, sink, row, id)
    };

    let mut disk = store_event(
        Some(0),
        Some("full_attention"),
        None,
        WIDE_WIDTH,
        &[1],
        Some(&prompt),
    );
    if let Some(kv_cache_event::Data::Stored(s)) = &mut disk.data {
        s.tier = Some(KvCacheTier::Disk as i32);
    }
    let tokenless = store_event(
        Some(0),
        Some("full_attention"),
        None,
        WIDE_WIDTH,
        &[2],
        None,
    );
    let nameless = store_event(
        None,
        Some("sliding_window"),
        Some(64),
        WIDE_WIDTH,
        &[3],
        Some(&prompt),
    );
    let other_skip = KvEventBatch {
        sequence_number: 1,
        dp_rank: Some(0),
        events: vec![disk, tokenless, nameless],
        ..Default::default()
    };
    assert_eq!(
        sink.admit(
            id,
            batch_rank(&other_skip).unwrap(),
            batch_facts(&other_skip),
            &other_skip
        ),
        BatchOutcome::Applied
    );
    assert_eq!(index.current_size(), 0);
    assert_eq!(sink.block_size("m"), None);

    let other_signal = KvEventBatch {
        sequence_number: 2,
        dp_rank: Some(0),
        events: vec![wide_group_store(
            1,
            "sliding_window",
            Some(64),
            &[4],
            Some(&prompt),
        )],
        ..Default::default()
    };
    assert_eq!(
        sink.admit(
            id,
            batch_rank(&other_signal).unwrap(),
            batch_facts(&other_signal),
            &other_signal
        ),
        BatchOutcome::Applied
    );
    assert_eq!(sink.block_size("m"), Some(WIDE_WIDTH as u32));

    let other_main = KvEventBatch {
        sequence_number: 3,
        dp_rank: Some(0),
        events: vec![main_store(&prompt, 10)],
        ..Default::default()
    };
    assert_eq!(
        sink.admit(
            id,
            batch_rank(&other_main).unwrap(),
            batch_facts(&other_main),
            &other_main
        ),
        BatchOutcome::Applied
    );
    assert_eq!(sink.block_size("m"), Some(MAIN_WIDTH as u32));
}

#[test]
fn kindless_first_grouped_store_does_not_pin_window_only_model_to_partial_width() {
    let prompt_16: Vec<u32> = (1..=16).collect();
    let prompt_32: Vec<u32> = (1..=32).collect();
    let cold_32: Vec<u32> = (101..=132).collect();

    // Indexed path: kind-less 16-token store on unlearned group 1 followed by 32-token
    // sliding_window store on group 1 must learn 32 and route 32-token prompts to w1.
    let Harness {
        monitor,
        policy,
        workers,
        feed,
        id,
        ..
    } = setup();
    admit(
        &feed,
        id,
        1,
        vec![store_event(
            Some(1),
            None,
            None,
            MAIN_WIDTH,
            &[100],
            Some(&prompt_16),
        )],
    );
    assert_eq!(monitor.block_size(UNKNOWN_MODEL_ID), Some(MAIN_WIDTH));

    admit(
        &feed,
        id,
        2,
        vec![wide_group_store(
            1,
            "sliding_window",
            Some(64),
            &[101],
            Some(&prompt_32),
        )],
    );
    assert_eq!(
        monitor.block_size(UNKNOWN_MODEL_ID),
        Some(WIDE_WIDTH),
        "window-only 32-token store after kind-less 16-token grouped store must raise block_size to 32"
    );
    assert_eq!(route(&policy, &workers, &prompt_32), 0);
    assert_eq!(route(&policy, &workers, &cold_32), 1);

    // Unindexed `other_rank` fallback path must keep kind-less grouped stores provisional too.
    let index = Arc::new(KvIndex::chain());
    let sink = Arc::new(IndexSink::new(Arc::new(DashMap::new())));
    let row = sink
        .open(Arc::clone(&index), "m", W1_URL, Some(1), None)
        .expect("intern rank 1");
    let other_kindless = KvEventBatch {
        sequence_number: 1,
        dp_rank: Some(0),
        events: vec![store_event(
            Some(1),
            None,
            None,
            MAIN_WIDTH,
            &[1],
            Some(&prompt_16),
        )],
        ..Default::default()
    };
    assert_eq!(
        sink.admit(
            row.id,
            batch_rank(&other_kindless).unwrap(),
            batch_facts(&other_kindless),
            &other_kindless
        ),
        BatchOutcome::Applied
    );
    assert_eq!(sink.block_size("m"), Some(MAIN_WIDTH as u32));

    let other_window = KvEventBatch {
        sequence_number: 2,
        dp_rank: Some(0),
        events: vec![wide_group_store(
            1,
            "sliding_window",
            Some(64),
            &[2],
            Some(&prompt_32),
        )],
        ..Default::default()
    };
    assert_eq!(
        sink.admit(
            row.id,
            batch_rank(&other_window).unwrap(),
            batch_facts(&other_window),
            &other_window
        ),
        BatchOutcome::Applied
    );
    assert_eq!(sink.block_size("m"), Some(WIDE_WIDTH as u32));
}

#[test]
fn other_rank_kindless_wide_plus_partial_main_in_same_group_preserves_wide_main() {
    let prompt_16: Vec<u32> = (1..=16).collect();
    let prompt_32: Vec<u32> = (1..=32).collect();

    // Exact parity check: an `other_rank` batch with a kind-less 32-token store followed by a
    // 16-token `full_attention` store on the SAME group 0 must record Main(32), matching an
    // attached rank.
    let block_sizes = Arc::new(DashMap::new());
    let index = Arc::new(KvIndex::chain());
    let sink = Arc::new(IndexSink::new(Arc::clone(&block_sizes)));
    let row = sink
        .open(Arc::clone(&index), "m", W1_URL, Some(1), None)
        .expect("intern rank 1");
    let same_group_batch = KvEventBatch {
        sequence_number: 1,
        dp_rank: Some(0),
        events: vec![
            store_event(Some(2), None, None, WIDE_WIDTH, &[1], Some(&prompt_32)),
            store_event(
                Some(2),
                Some("full_attention"),
                None,
                MAIN_WIDTH,
                &[2],
                Some(&prompt_16),
            ),
            store_event(
                Some(2),
                Some("full_attention"),
                None,
                MAIN_WIDTH,
                &[3],
                Some(&prompt_16),
            ),
        ],
        ..Default::default()
    };
    assert_eq!(
        sink.admit(
            row.id,
            batch_rank(&same_group_batch).unwrap(),
            batch_facts(&same_group_batch),
            &same_group_batch
        ),
        BatchOutcome::Applied
    );
    assert_eq!(
        block_sizes.get("m").map(|e| *e),
        Some(KvBlockSize {
            tokens: WIDE_WIDTH,
            source: BlockSizeSource::Main,
        }),
        "other_rank batch confirming group 0 must keep wide 32-token Main width"
    );

    // Secondary group 1 kind-less 32 + sliding_window 32 + group 0 full_attention 16 must yield
    // Main(16), not Main(32).
    let block_sizes2 = Arc::new(DashMap::new());
    let index2 = Arc::new(KvIndex::chain());
    let sink2 = Arc::new(IndexSink::new(Arc::clone(&block_sizes2)));
    let row2 = sink2
        .open(Arc::clone(&index2), "m2", W1_URL, Some(1), None)
        .expect("intern rank 1");
    let secondary_batch = KvEventBatch {
        sequence_number: 1,
        dp_rank: Some(0),
        events: vec![
            store_event(Some(1), None, None, WIDE_WIDTH, &[10], Some(&prompt_32)),
            wide_group_store(1, "sliding_window", Some(64), &[11], Some(&prompt_32)),
            store_event(
                Some(0),
                Some("full_attention"),
                None,
                MAIN_WIDTH,
                &[12],
                Some(&prompt_16),
            ),
        ],
        ..Default::default()
    };
    assert_eq!(
        sink2.admit(
            row2.id,
            batch_rank(&secondary_batch).unwrap(),
            batch_facts(&secondary_batch),
            &secondary_batch
        ),
        BatchOutcome::Applied
    );
    assert_eq!(
        block_sizes2.get("m2").map(|e| *e),
        Some(KvBlockSize {
            tokens: MAIN_WIDTH,
            source: BlockSizeSource::Main,
        }),
        "other_rank batch with secondary group 1 must record Main(16)"
    );

    // Unclassified kind-less group 1 (32) + confirmed main group 0 (16) without a sliding_window
    // declaration yet: group 1 stays Signal(32) and group 0's Main(16) supersedes it.
    let block_sizes3 = Arc::new(DashMap::new());
    let index3 = Arc::new(KvIndex::chain());
    let sink3 = Arc::new(IndexSink::new(Arc::clone(&block_sizes3)));
    let row3 = sink3
        .open(Arc::clone(&index3), "m3", W1_URL, Some(1), None)
        .expect("intern rank 1");
    let diff_group_batch = KvEventBatch {
        sequence_number: 1,
        dp_rank: Some(0),
        events: vec![
            store_event(Some(1), None, None, WIDE_WIDTH, &[20], Some(&prompt_32)),
            store_event(
                Some(0),
                Some("full_attention"),
                None,
                MAIN_WIDTH,
                &[21],
                Some(&prompt_16),
            ),
        ],
        ..Default::default()
    };
    assert_eq!(
        sink3.admit(
            row3.id,
            batch_rank(&diff_group_batch).unwrap(),
            batch_facts(&diff_group_batch),
            &diff_group_batch
        ),
        BatchOutcome::Applied
    );
    assert_eq!(
        block_sizes3.get("m3").map(|e| *e),
        Some(KvBlockSize {
            tokens: MAIN_WIDTH,
            source: BlockSizeSource::Main,
        }),
        "kind-less store for unconfirmed group 1 must stay Signal and be superseded by group 0 Main(16)"
    );

    // Attached-rank parity on the exact same `diff_group_batch`: attached rank must also record
    // Main(16) and route 16-token prompts to w1.
    let Harness {
        monitor: att_monitor,
        policy: att_policy,
        workers: att_workers,
        feed: att_feed,
        id: att_id,
        ..
    } = setup();
    admit(
        &att_feed,
        att_id,
        1,
        vec![
            store_event(Some(1), None, None, WIDE_WIDTH, &[20], Some(&prompt_32)),
            store_event(
                Some(0),
                Some("full_attention"),
                None,
                MAIN_WIDTH,
                &[21],
                Some(&prompt_16),
            ),
        ],
    );
    assert_eq!(
        att_monitor.block_sizes.get(UNKNOWN_MODEL_ID).map(|e| *e),
        Some(KvBlockSize {
            tokens: MAIN_WIDTH,
            source: BlockSizeSource::Main,
        }),
        "attached rank must match other_rank Main(16) on diff_group_batch"
    );
    assert_eq!(route(&att_policy, &att_workers, &prompt_16), 0);

    // Overflow main group ID (>= 64) on `other_rank` + `MainAndGroup` Signal parity.
    let block_sizes4 = Arc::new(DashMap::new());
    let index4 = Arc::new(KvIndex::chain());
    let sink4 = Arc::new(IndexSink::new(Arc::clone(&block_sizes4)));
    let row4 = sink4
        .open(Arc::clone(&index4), "m4", W1_URL, Some(1), None)
        .expect("intern rank 1");
    let overflow_group_batch = KvEventBatch {
        sequence_number: 1,
        dp_rank: Some(0),
        events: vec![
            store_event(Some(64), None, None, WIDE_WIDTH, &[30], Some(&prompt_32)),
            store_event(
                Some(64),
                Some("full_attention"),
                None,
                MAIN_WIDTH,
                &[31],
                Some(&prompt_16),
            ),
        ],
        ..Default::default()
    };
    assert_eq!(
        sink4.admit(
            row4.id,
            batch_rank(&overflow_group_batch).unwrap(),
            batch_facts(&overflow_group_batch),
            &overflow_group_batch
        ),
        BatchOutcome::Applied
    );
    assert_eq!(
        block_sizes4.get("m4").map(|e| *e),
        Some(KvBlockSize {
            tokens: WIDE_WIDTH,
            source: BlockSizeSource::Main,
        }),
        "overflow group ID 64 must match confirmed main in other_rank batch"
    );

    let block_sizes5 = Arc::new(DashMap::new());
    let index5 = Arc::new(KvIndex::chain());
    let sink5 = Arc::new(IndexSink::new(Arc::clone(&block_sizes5)));
    let row5 = sink5
        .open(Arc::clone(&index5), "m5", W1_URL, Some(1), None)
        .expect("intern rank 1");
    let main_and_group_batch = KvEventBatch {
        sequence_number: 1,
        dp_rank: Some(0),
        events: vec![
            store_event(
                Some(0),
                Some("sliding_window"),
                Some(64),
                MAIN_WIDTH,
                &[40],
                Some(&prompt_16),
            ),
            store_event(
                Some(0),
                Some("sliding_window"),
                Some(64),
                MAIN_WIDTH,
                &[41],
                None,
            ),
            store_event(Some(0), None, None, WIDE_WIDTH, &[42], Some(&prompt_32)),
        ],
        ..Default::default()
    };
    assert_eq!(
        sink5.admit(
            row5.id,
            batch_rank(&main_and_group_batch).unwrap(),
            batch_facts(&main_and_group_batch),
            &main_and_group_batch
        ),
        BatchOutcome::Applied
    );
    assert_eq!(
        block_sizes5.get("m5").map(|e| *e),
        Some(KvBlockSize {
            tokens: WIDE_WIDTH,
            source: BlockSizeSource::Signal,
        }),
        "MainAndGroup kind-less 32-token store on other_rank must record Signal(32)"
    );
}
