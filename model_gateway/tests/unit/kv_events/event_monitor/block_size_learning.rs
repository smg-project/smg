use std::sync::{Arc, Barrier};

use dashmap::DashMap;
use openai_protocol::UNKNOWN_MODEL_ID;
use smg_grpc_client::common_proto::{
    kv_cache_event, KvBlock, KvBlocksStored, KvCacheEvent, KvCacheLocality, KvCacheTier,
    KvEventBatch,
};
use smg_worker::{
    identity::basic::Worker,
    kv_events::{
        batch_facts, batch_rank,
        port::{BatchOutcome, KvEventSink, ResyncReason},
        MemberEnroll,
    },
};
use tracing_test::traced_test;

use super::*;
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
        // Different from both MAIN_WIDTH (16) and WIDE_WIDTH (32) so config fallback cannot mask learning.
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

fn wide_group_store(group: u32, hashes: &[i64], tokens: Option<&[u32]>) -> KvCacheEvent {
    store_event(
        Some(group),
        Some("sliding_window"),
        Some(64),
        WIDE_WIDTH,
        hashes,
        tokens,
    )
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
    let Harness {
        monitor,
        policy,
        workers,
        feed,
        id,
        ..
    } = setup();
    let prompt: Vec<u32> = (1..=32).collect();
    let cold_prompt: Vec<u32> = (101..=132).collect();

    admit(&feed, id, 1, vec![wide_group_store(1, &[101], None)]);
    assert_eq!(monitor.block_size(UNKNOWN_MODEL_ID), None);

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
            wide_group_store(1, &[101], Some(&prompt)),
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
    assert_eq!(monitor.block_size(UNKNOWN_MODEL_ID), Some(MAIN_WIDTH));
    assert_eq!(route(&policy, &workers, &prompt), 0);

    admit(&feed, id, 2, vec![wide_group_store(1, &[101], None)]);
    admit(
        &feed,
        id,
        3,
        vec![wide_group_store(1, &[101], Some(&prompt))],
    );
    // Kind-less follow-up for the already-learned non-main group must also be ignored.
    admit(
        &feed,
        id,
        4,
        vec![store_event(
            Some(1),
            None,
            None,
            WIDE_WIDTH,
            &[101],
            Some(&prompt),
        )],
    );
    assert_eq!(monitor.block_size(UNKNOWN_MODEL_ID), Some(MAIN_WIDTH));
    assert_eq!(route(&policy, &workers, &prompt), 0);
}

#[test]
fn wrong_block_size_breaks_the_prompt_lookup() {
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
    assert_eq!(route(&policy, &workers, &prompt), 0);

    // Proof that the routing check fails if block_sizes holds the wider group's width.
    monitor.block_sizes.insert(
        UNKNOWN_MODEL_ID.to_string(),
        KvBlockSize {
            source: BlockSizeSource::Main,
            tokens: WIDE_WIDTH,
        },
    );
    assert_eq!(
        route(&policy, &workers, &prompt),
        1,
        "chunking a 16-token index at 32 must miss w1 and fall through to w2"
    );
}

#[test]
fn tokenful_non_main_only_learns_provisionally_and_yields_to_main() {
    let Harness {
        monitor,
        index,
        policy,
        workers,
        feed: feed1,
        id: id1,
    } = setup();
    let (feed2, id2) = monitor
        .sink
        .open(Arc::clone(&index), UNKNOWN_MODEL_ID, W2_URL, None, None)
        .expect("intern second worker")
        .into_feed();
    let window_prompt: Vec<u32> = (1..=32).collect();
    let main_prompt: Vec<u32> = (201..=232).collect();

    // Registration seed is replaced by a tokenful window-only store so window-only models still hit.
    monitor.set_block_size(UNKNOWN_MODEL_ID, 64);
    admit(
        &feed1,
        id1,
        1,
        vec![wide_group_store(1, &[100], Some(&window_prompt))],
    );
    assert_eq!(monitor.block_size(UNKNOWN_MODEL_ID), Some(WIDE_WIDTH));
    assert_eq!(route(&policy, &workers, &window_prompt), 0);

    // Kind-less continuation of the signal group stays provisional, never promoted to Main.
    admit(
        &feed1,
        id1,
        2,
        vec![store_event(
            Some(1),
            None,
            None,
            WIDE_WIDTH,
            &[101],
            Some(&window_prompt),
        )],
    );
    assert_eq!(
        monitor.block_sizes.get(UNKNOWN_MODEL_ID).map(|s| *s),
        Some(KvBlockSize {
            source: BlockSizeSource::NonMain,
            tokens: WIDE_WIDTH,
        })
    );

    // Give w2 more load than w1 so a cache miss falls back to w1 (0), proving w2 (1) wins on a hit.
    for _ in 0..6 {
        workers[1].increment_load();
    }
    let cold_prompt: Vec<u32> = (401..=432).collect();

    // Once any worker sends a narrower Main store, it replaces the provisional NonMain width.
    admit(&feed2, id2, 1, vec![main_store(&main_prompt, 300)]);
    assert_eq!(
        monitor.block_sizes.get(UNKNOWN_MODEL_ID).map(|s| *s),
        Some(KvBlockSize {
            source: BlockSizeSource::Main,
            tokens: MAIN_WIDTH,
        })
    );
    assert_eq!(
        route(&policy, &workers, &main_prompt),
        1,
        "main prompt hits w2"
    );
    assert_eq!(
        route(&policy, &workers, &cold_prompt),
        0,
        "cold prompt falls to lower-load w1"
    );
}

#[test]
fn non_indexed_stores_and_same_batch_main_do_not_poison_block_size() {
    let sizes: DashMap<String, KvBlockSize> = DashMap::new();
    let mut groups = index_sink::LearnedGroups::default();
    let prompt: Vec<u32> = (1..=32).collect();

    // Disk-tier, remote, foreign-owner, nameless non-main, and tokenless stores are ignored.
    let mut disk = store_event(None, None, None, 64, &[1], Some(&[1; 64]));
    if let Some(kv_cache_event::Data::Stored(s)) = &mut disk.data {
        s.tier = Some(KvCacheTier::Disk as i32);
    }
    let mut remote = store_event(None, None, None, 64, &[2], Some(&[2; 64]));
    if let Some(kv_cache_event::Data::Stored(s)) = &mut remote.data {
        s.locality = Some(KvCacheLocality::Remote as i32);
    }
    let mut foreign = store_event(None, None, None, 64, &[3], Some(&[3; 64]));
    if let Some(kv_cache_event::Data::Stored(s)) = &mut foreign.data {
        s.ownership = Some("kvcr".to_string());
    }
    let nameless = store_event(
        None,
        Some("sliding_window"),
        Some(64),
        64,
        &[4],
        Some(&[4; 64]),
    );
    let tokenless = store_event(Some(0), Some("full_attention"), None, 64, &[5], None);
    let batch = KvEventBatch {
        sequence_number: 1,
        events: vec![disk, remote, foreign, nameless, tokenless],
        ..Default::default()
    };
    KvEventMonitor::learn_block_size(&sizes, "m", &batch, &mut groups);
    assert_eq!(sizes.get("m").map(|s| *s), None);

    // Same batch: tokenful wide non-main ahead of width-0 main must not learn the non-main width.
    let zero_main = store_event(Some(0), Some("full_attention"), None, 0, &[6], Some(&[]));
    let batch2 = KvEventBatch {
        sequence_number: 2,
        events: vec![wide_group_store(1, &[7], Some(&prompt)), zero_main],
        ..Default::default()
    };
    KvEventMonitor::learn_block_size(&sizes, "m", &batch2, &mut groups);
    assert_eq!(sizes.get("m").map(|s| *s), None);
}

#[test]
fn promoted_signal_group_clears_signal_state() {
    let sizes: DashMap<String, KvBlockSize> = DashMap::new();
    let mut groups = index_sink::LearnedGroups::default();
    let w32: Vec<u32> = (1..=32).collect();
    let w16: Vec<u32> = (1..=16).collect();

    // Group 1 starts as a tokenful sliding-window signal at 32.
    let b1 = KvEventBatch {
        sequence_number: 1,
        events: vec![wide_group_store(1, &[1], Some(&w32))],
        ..Default::default()
    };
    KvEventMonitor::learn_block_size(&sizes, "m", &b1, &mut groups);
    assert_eq!(sizes.get("m").map(|s| s.tokens), Some(32));

    // Group 1 is promoted to main at width 16.
    let b2 = KvEventBatch {
        sequence_number: 2,
        events: vec![store_event(
            Some(1),
            Some("full_attention"),
            None,
            16,
            &[2],
            Some(&w16),
        )],
        ..Default::default()
    };
    KvEventMonitor::learn_block_size(&sizes, "m", &b2, &mut groups);
    assert_eq!(
        sizes.get("m").map(|s| *s),
        Some(KvBlockSize {
            source: BlockSizeSource::Main,
            tokens: 16,
        })
    );

    // Subsequent kind-less store on group 1 at width 32 must read as Main (raising 16 -> 32),
    // proving `signals` was cleared on promotion.
    let b3 = KvEventBatch {
        sequence_number: 3,
        events: vec![store_event(Some(1), None, None, 32, &[3], Some(&w32))],
        ..Default::default()
    };
    KvEventMonitor::learn_block_size(&sizes, "m", &b3, &mut groups);
    assert_eq!(
        sizes.get("m").map(|s| *s),
        Some(KvBlockSize {
            source: BlockSizeSource::Main,
            tokens: 32,
        })
    );
}

#[test]
#[traced_test]
fn repeat_same_width_main_store_does_not_relog_and_records_previous() {
    let sizes: DashMap<String, KvBlockSize> = DashMap::new();
    let mut groups = index_sink::LearnedGroups::default();
    let prompt: Vec<u32> = (1..=32).collect();
    let batch16 = KvEventBatch {
        sequence_number: 1,
        events: vec![main_store(&prompt, 100)],
        ..Default::default()
    };
    let batch32 = KvEventBatch {
        sequence_number: 2,
        events: vec![store_event(
            Some(0),
            Some("full_attention"),
            None,
            32,
            &[200],
            Some(&prompt),
        )],
        ..Default::default()
    };
    KvEventMonitor::learn_block_size(&sizes, "m", &batch16, &mut groups);
    KvEventMonitor::learn_block_size(&sizes, "m", &batch16, &mut groups);
    KvEventMonitor::learn_block_size(&sizes, "m", &batch32, &mut groups);
    logs_assert(|lines: &[&str]| {
        let learned: Vec<&str> = lines
            .iter()
            .copied()
            .filter(|l| l.contains("Learned block_size from KV event"))
            .collect();
        if learned.len() != 2 {
            return Err(format!(
                "expected 2 log lines, saw {}: {learned:?}",
                learned.len()
            ));
        }
        if !learned[0].contains("block_size=16") || learned[0].contains("previous=") {
            return Err(format!(
                "first learn should have no previous: {}",
                learned[0]
            ));
        }
        if !learned[1].contains("block_size=32") || !learned[1].contains("previous=16") {
            return Err(format!(
                "second learn should record previous=16: {}",
                learned[1]
            ));
        }
        Ok(())
    });
}

#[test]
fn kindless_non_main_on_other_rank_worker_or_replaced_member_never_raises_main() {
    let index = Arc::new(KvIndex::chain());
    let block_sizes = Arc::new(DashMap::new());
    let sink = Arc::new(IndexSink::new(Arc::clone(&block_sizes)));
    let pending = sink.prepare_engine("grpc://eng:9000");
    let (feed, id) = sink
        .open(
            Arc::clone(&index),
            "m",
            "grpc://eng:9000@0",
            Some(0),
            Some(pending),
        )
        .expect("open")
        .into_feed();
    assert_eq!(
        sink.enroll_member_checked("grpc://eng:9000", "grpc://eng:9000@1", Some(1)),
        MemberEnroll::Attached
    );
    let (feed_other, id_other) = sink
        .open(Arc::clone(&index), "m", "grpc://w2:9000", None, None)
        .expect("open second worker")
        .into_feed();
    let w16: Vec<u32> = (1..=16).collect();
    let w32: Vec<u32> = (1..=32).collect();

    // Rank 0 establishes Main (16) on group 0 and NonMain (32) on group 1.
    admit_rank(
        &feed,
        id,
        1,
        Some(0),
        vec![
            store_event(Some(0), Some("full_attention"), None, 16, &[1], Some(&w16)),
            wide_group_store(1, &[1], None),
        ],
    );
    assert_eq!(sink.block_size("m"), Some(16));

    // Rank 1 (same engine) and a separate worker both receive a kind-less tokenful store on
    // group 1 (width 32) before seeing any kind: neither may overwrite Main (16).
    admit_rank(
        &feed,
        id,
        1,
        Some(1),
        vec![store_event(Some(1), None, None, 32, &[2], Some(&w32))],
    );
    admit(
        &feed_other,
        id_other,
        1,
        vec![store_event(Some(1), None, None, 32, &[3], Some(&w32))],
    );
    assert_eq!(sink.block_size("m"), Some(16));

    // Rank 1 teaches group 1 as Main (16), then is replaced: the replacement rank 1's kind-less
    // store on group 1 (width 32) must not inherit the old worker's confirmed main group.
    admit_rank(
        &feed,
        id,
        2,
        Some(1),
        vec![store_event(
            Some(1),
            Some("full_attention"),
            None,
            16,
            &[4],
            Some(&w16),
        )],
    );
    assert_eq!(
        sink.enroll_member_checked("grpc://eng:9000", "grpc://eng-new:9000@1", Some(1)),
        MemberEnroll::Attached
    );
    admit_rank(
        &feed,
        id,
        3,
        Some(1),
        vec![store_event(Some(1), None, None, 32, &[5], Some(&w32))],
    );
    assert_eq!(sink.block_size("m"), Some(16));

    // Same for member removal + re-enroll on rank 1 with group 2.
    admit_rank(
        &feed,
        id,
        4,
        Some(1),
        vec![store_event(
            Some(2),
            Some("full_attention"),
            None,
            16,
            &[6],
            Some(&w16),
        )],
    );
    sink.remove_member("grpc://eng:9000", "grpc://eng-new:9000@1");
    assert_eq!(
        sink.enroll_member_checked("grpc://eng:9000", "grpc://eng-third:9000@1", Some(1)),
        MemberEnroll::Attached
    );
    admit_rank(
        &feed,
        id,
        5,
        Some(1),
        vec![store_event(Some(2), None, None, 64, &[7], Some(&[7; 64]))],
    );
    assert_eq!(sink.block_size("m"), Some(16));

    // Resync preserves group roles (matching apply_cleared) and keeps Main (16) intact.
    feed.resync(id, Some(0), ResyncReason::DataLoss);
    admit_rank(
        &feed,
        id,
        1,
        Some(0),
        vec![
            store_event(Some(1), None, None, 32, &[8], Some(&w32)),
            store_event(Some(0), Some("full_attention"), None, 16, &[9], Some(&w16)),
        ],
    );
    assert_eq!(sink.block_size("m"), Some(16));
}

#[test]
fn concurrent_non_main_and_main_workers_settle_on_main_width() {
    let prompt: Vec<u32> = (1..=32).collect();
    for _ in 0..32 {
        let monitor = Arc::new(KvEventMonitor::new());
        let index = Arc::new(KvIndex::chain());
        monitor
            .indexers
            .insert(UNKNOWN_MODEL_ID.to_string(), Arc::clone(&index));
        let (feed1, id1) = monitor
            .sink
            .open(Arc::clone(&index), UNKNOWN_MODEL_ID, W1_URL, None, None)
            .expect("w1")
            .into_feed();
        let (feed2, id2) = monitor
            .sink
            .open(Arc::clone(&index), UNKNOWN_MODEL_ID, W2_URL, None, None)
            .expect("w2")
            .into_feed();
        let barrier = Arc::new(Barrier::new(2));
        let b1 = Arc::clone(&barrier);
        let p1 = prompt.clone();
        let t1 = std::thread::spawn(move || {
            b1.wait();
            admit(&feed1, id1, 1, vec![wide_group_store(1, &[100], Some(&p1))]);
        });
        let b2 = Arc::clone(&barrier);
        let p2 = prompt.clone();
        let t2 = std::thread::spawn(move || {
            b2.wait();
            admit(&feed2, id2, 1, vec![main_store(&p2, 200)]);
        });
        t1.join().expect("t1");
        t2.join().expect("t2");
        assert_eq!(
            monitor.block_sizes.get(UNKNOWN_MODEL_ID).map(|s| *s),
            Some(KvBlockSize {
                source: BlockSizeSource::Main,
                tokens: MAIN_WIDTH,
            })
        );
    }
}
