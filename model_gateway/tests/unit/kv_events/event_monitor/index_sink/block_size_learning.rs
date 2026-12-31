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

    // Separate batches: hashes-only non-main before main on a registration seed.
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

    // Tokenful named non-main before main on a registration seed (no provisional learning).
    let Harness {
        monitor, feed, id, ..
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
    assert_eq!(
        monitor.block_size(UNKNOWN_MODEL_ID),
        Some(64),
        "tokenful named non-main store must leave registration seed untouched"
    );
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
    let cases: [(&str, Option<u32>, Option<&str>); 5] = [
        ("single-group (None, None)", None, None),
        ("grouped kind-less main (Some(0), None)", Some(0), None),
        ("full_attention", Some(0), Some("full_attention")),
        ("mla_attention", Some(0), Some("mla_attention")),
        ("sink_full_attention", Some(0), Some("sink_full_attention")),
    ];
    for (name, group_idx, kind) in cases {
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
            monitor.block_size(UNKNOWN_MODEL_ID),
            Some(MAIN_WIDTH),
            "{name} must learn main block_size"
        );
        assert_eq!(
            route(&policy, &workers, &prompt),
            0,
            "{name}: prompt hits w1"
        );
    }
}
