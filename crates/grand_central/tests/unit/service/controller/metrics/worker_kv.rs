use std::sync::Arc;

use metrics_exporter_prometheus::PrometheusBuilder;
use smg_worker::{
    kv_events::{
        port::{BatchFacts, ResyncReason},
        KvBatchDisposition, KvGapOutcome,
    },
    metrics::writers::{describe_series, Metrics as WorkerSeries},
    registry::WorkerRegistry,
};

use super::super::{
    Metrics, KV_EVENTS_UNAVAILABLE, KV_EVENT_BATCHES_TOTAL, KV_EVENT_DEGRADED_RANKS,
    KV_EVENT_GAPS_TOTAL, KV_EVENT_MISSED_BATCHES_TOTAL, KV_EVENT_RESYNCS_TOTAL,
    KV_EVENT_STREAM_ERRORS_TOTAL, KV_INDEX_BLOCKS, KV_INDEX_ENTRIES,
};
use crate::{
    engine::{Role, WireModes},
    service::controller::{decision_slots::DecideStats, metrics::LoadTotals, readiness::State},
    store::{MemoryStore, Registrant, Signals, StoreStats, WorkerFacts},
    worker_host::{KvTables, Members, Objects},
};

const KV_FAMILIES: [&str; 9] = [
    KV_EVENTS_UNAVAILABLE,
    KV_EVENT_BATCHES_TOTAL,
    KV_EVENT_DEGRADED_RANKS,
    KV_EVENT_GAPS_TOTAL,
    KV_EVENT_MISSED_BATCHES_TOTAL,
    KV_EVENT_RESYNCS_TOTAL,
    KV_EVENT_STREAM_ERRORS_TOTAL,
    KV_INDEX_BLOCKS,
    KV_INDEX_ENTRIES,
];

fn scrape(metrics: &Metrics) -> String {
    metrics.render(
        || State::Leader,
        &LoadTotals::default(),
        &DecideStats::default(),
        StoreStats::default,
    )
}

fn kv_samples(page: &str) -> Vec<&str> {
    let mut lines: Vec<_> = page
        .lines()
        .filter(|line| KV_FAMILIES.iter().any(|&name| line.starts_with(name)))
        .collect();
    lines.sort_unstable();
    lines
}

fn events_facts(url: &str, model: &str, events: bool) -> WorkerFacts {
    WorkerFacts {
        key: url.to_owned(),
        engine: url.to_owned(),
        incarnation: 1,
        role: Role::Single,
        wire_modes: WireModes::GRPC,
        models: vec![model.to_owned()],
        dp_size: 1,
        signals: Signals {
            events,
            ..Signals::default()
        },
        ..WorkerFacts::default()
    }
}

#[test]
fn the_kv_series_read_as_the_worker_crates_own_writes() {
    let store = MemoryStore::new();
    let tables = Arc::new(KvTables::default());
    let registry = Arc::new(WorkerRegistry::<Members>::new());
    let objects = Arc::new(Objects::new(Arc::clone(&registry)).with_kv_tables(Arc::clone(&tables)));
    let url = "grpc://w:1";
    let row = objects
        .upsert(&store, events_facts(url, "m", true), Registrant::Control)
        .expect("upsert")
        .id();
    let worker = registry.get_by_url(url).expect("registered");
    let rt = worker.runtime_state().expect("runtime");
    rt.init_kv_event_stats(true);
    rt.set_kv_events_unavailable(true);
    rt.record_kv_event_batch(KvBatchDisposition::Applied);
    rt.record_kv_event_resync(ResyncReason::OutOfRange);
    rt.record_kv_event_gap(KvGapOutcome::UnrecoveredKept, 3);
    rt.record_kv_event_stream_error(tonic::Code::Unavailable);

    let blocks = [
        kv_index::StoredBlock {
            seq_hash: kv_index::SequenceHash(10),
            content_hash: kv_index::ContentHash(100),
        },
        kv_index::StoredBlock {
            seq_hash: kv_index::SequenceHash(11),
            content_hash: kv_index::ContentHash(101),
        },
    ];
    tables.admit_through(
        row,
        0,
        BatchFacts {
            sequence: 1,
            clears: false,
            snapshot: None,
        },
        &mut |lane| {
            let mut map = std::mem::take(lane.map());
            lane.stored(&blocks, None, &mut map).expect("store");
            *lane.map() = map;
        },
    );
    tables.admit_through(
        row,
        0,
        BatchFacts {
            sequence: 5,
            clears: false,
            snapshot: None,
        },
        &mut |_| {},
    );
    tables.admit_through(
        row,
        0,
        BatchFacts {
            sequence: 5,
            clears: false,
            snapshot: None,
        },
        &mut |_| {},
    );

    let metrics = Metrics::new();
    metrics.worker_kv(Arc::clone(&objects));
    let rendered = scrape(&metrics);

    let recorder = PrometheusBuilder::new().build_recorder();
    metrics::with_local_recorder(&recorder, || {
        describe_series();
        WorkerSeries::init_kv_event_series(url);
        WorkerSeries::set_kv_events_unavailable(url, true);
        WorkerSeries::record_kv_event_batch(url, "applied");
        WorkerSeries::record_kv_event_resync(url, "out_of_range");
        WorkerSeries::record_kv_event_gap(url, "unrecovered_kept", 3);
        WorkerSeries::record_kv_event_stream_error(url, "unavailable");
        WorkerSeries::set_kv_event_degraded_ranks(url, 1);
        WorkerSeries::set_kv_index_blocks(url, 2);
        WorkerSeries::set_kv_index_size("m", 2, 2);
    });
    let of = |text: &str| {
        let mut lines: Vec<String> = text
            .lines()
            .filter(|line| {
                KV_FAMILIES.iter().any(|name| {
                    line.contains(&format!("{name} ")) || line.contains(&format!("{name}{{"))
                })
            })
            .map(str::to_owned)
            .collect();
        lines.sort();
        lines
    };
    assert_eq!(of(&rendered), of(&recorder.handle().render()));

    let revision = objects.read_row(row).expect("row").revision;
    objects.remove(&store, row, revision).expect("removed");
    let after = scrape(&metrics);
    assert!(kv_samples(&after).is_empty(), "{after}");
}

#[test]
fn a_loads_only_stream_exports_load_only_batches_without_seeding_event_integrity_series() {
    let store = MemoryStore::new();
    let tables = Arc::new(KvTables::default());
    let registry = Arc::new(WorkerRegistry::<Members>::new());
    let objects = Arc::new(Objects::new(Arc::clone(&registry)).with_kv_tables(tables));
    let url = "grpc://loads-only:1";
    objects
        .upsert(&store, events_facts(url, "m", false), Registrant::Control)
        .expect("upsert");
    let worker = registry.get_by_url(url).expect("registered");
    let rt = worker.runtime_state().expect("runtime");
    rt.init_kv_event_stats(false);
    rt.record_kv_event_batch(KvBatchDisposition::LoadOnly);
    rt.record_kv_event_batch(KvBatchDisposition::LoadOnly);

    let metrics = Metrics::new();
    metrics.worker_kv(objects);
    assert_eq!(
        kv_samples(&scrape(&metrics)),
        [r#"smg_kv_event_batches_total{worker="grpc://loads-only:1",disposition="load_only"} 2"#]
    );
}

#[test]
fn dp_ranks_export_per_rank_index_gauges_and_rank_zero_stream_counters() {
    let store = MemoryStore::new();
    let tables = Arc::new(KvTables::default());
    let registry = Arc::new(WorkerRegistry::<Members>::new());
    let objects = Arc::new(Objects::new(Arc::clone(&registry)).with_kv_tables(Arc::clone(&tables)));
    let engine = "grpc://dp:1";
    let mut rows = Vec::new();
    for dp_rank in 0..2u16 {
        let mut facts = events_facts(&format!("{engine}@{dp_rank}"), "m", true);
        facts.engine = engine.to_owned();
        facts.dp_rank = dp_rank;
        facts.dp_size = 2;
        rows.push(
            objects
                .upsert(&store, facts, Registrant::Control)
                .expect("upsert")
                .id(),
        );
    }
    let rank0 = registry.get_by_url("grpc://dp:1@0").expect("rank 0");
    let rt0 = rank0.runtime_state().expect("runtime");
    rt0.init_kv_event_stats(true);
    rt0.record_kv_event_gap(KvGapOutcome::UnrecoveredKept, 2);

    let block = [kv_index::StoredBlock {
        seq_hash: kv_index::SequenceHash(20),
        content_hash: kv_index::ContentHash(200),
    }];
    for seq in [1, 4, 4] {
        tables.admit_through(
            rows[1],
            1,
            BatchFacts {
                sequence: seq,
                clears: false,
                snapshot: None,
            },
            &mut |lane| {
                if seq == 1 {
                    let mut map = std::mem::take(lane.map());
                    lane.stored(&block, None, &mut map).expect("store");
                    *lane.map() = map;
                }
            },
        );
    }

    let metrics = Metrics::new();
    metrics.worker_kv(objects);
    let page = scrape(&metrics);
    let lines = kv_samples(&page);
    assert!(lines.contains(&r#"smg_kv_index_blocks{worker="grpc://dp:1@0"} 0"#));
    assert!(lines.contains(&r#"smg_kv_index_blocks{worker="grpc://dp:1@1"} 1"#));
    assert!(lines.contains(&r#"smg_kv_event_degraded_ranks{worker="grpc://dp:1@0"} 0"#));
    assert!(lines.contains(&r#"smg_kv_event_degraded_ranks{worker="grpc://dp:1@1"} 1"#));
    assert!(lines.contains(
        &r#"smg_kv_event_gaps_total{worker="grpc://dp:1@0",outcome="unrecovered_kept"} 1"#
    ));
    assert!(!lines
        .iter()
        .any(|line| line.starts_with(KV_EVENT_GAPS_TOTAL) && line.contains("grpc://dp:1@1")));
}

#[test]
fn a_large_unrecovered_gap_exports_degraded_gauge_until_clear_or_worker_removal() {
    let store = MemoryStore::new();
    let tables = Arc::new(KvTables::default());
    let registry = Arc::new(WorkerRegistry::<Members>::new());
    let objects = Arc::new(Objects::new(Arc::clone(&registry)).with_kv_tables(Arc::clone(&tables)));
    let url = "grpc://w-gap:1";
    let row = objects
        .upsert(&store, events_facts(url, "m", true), Registrant::Control)
        .expect("upsert")
        .id();
    let pre_gap = [
        kv_index::StoredBlock {
            seq_hash: kv_index::SequenceHash(10),
            content_hash: kv_index::ContentHash(100),
        },
        kv_index::StoredBlock {
            seq_hash: kv_index::SequenceHash(11),
            content_hash: kv_index::ContentHash(101),
        },
    ];
    let post_gap = [kv_index::StoredBlock {
        seq_hash: kv_index::SequenceHash(20),
        content_hash: kv_index::ContentHash(200),
    }];
    tables.admit_through(
        row,
        0,
        BatchFacts {
            sequence: 1,
            clears: false,
            snapshot: None,
        },
        &mut |lane| {
            let mut map = std::mem::take(lane.map());
            lane.stored(&pre_gap, None, &mut map).expect("store");
            *lane.map() = map;
        },
    );

    let far = 2_000;
    let gap_facts = BatchFacts {
        sequence: far,
        clears: false,
        snapshot: None,
    };
    tables.admit_through(row, 0, gap_facts, &mut |_| {});
    tables.admit_through(row, 0, gap_facts, &mut |lane| {
        let mut map = std::mem::take(lane.map());
        lane.stored(&post_gap, None, &mut map).expect("store");
        *lane.map() = map;
    });

    let metrics = Metrics::new();
    metrics.worker_kv(Arc::clone(&objects));
    let after_gap = scrape(&metrics);
    let lines = kv_samples(&after_gap);
    assert!(lines.contains(&r#"smg_kv_index_blocks{worker="grpc://w-gap:1"} 1"#));
    assert!(lines.contains(&r#"smg_kv_event_degraded_ranks{worker="grpc://w-gap:1"} 1"#));

    tables.admit_through(
        row,
        0,
        BatchFacts {
            sequence: far + 1,
            clears: true,
            snapshot: None,
        },
        &mut |lane| {
            let mut map = std::mem::take(lane.map());
            lane.cleared(&mut map);
            *lane.map() = map;
        },
    );
    let after_clear = scrape(&metrics);
    let lines = kv_samples(&after_clear);
    assert!(lines.contains(&r#"smg_kv_index_blocks{worker="grpc://w-gap:1"} 0"#));
    assert!(lines.contains(&r#"smg_kv_event_degraded_ranks{worker="grpc://w-gap:1"} 0"#));

    let far2 = far + 2_000;
    let gap2_facts = BatchFacts {
        sequence: far2,
        clears: false,
        snapshot: None,
    };
    tables.admit_through(row, 0, gap2_facts, &mut |_| {});
    tables.admit_through(row, 0, gap2_facts, &mut |_| {});
    let degraded_again = scrape(&metrics);
    assert!(kv_samples(&degraded_again)
        .contains(&r#"smg_kv_event_degraded_ranks{worker="grpc://w-gap:1"} 1"#));

    let revision = objects.read_row(row).expect("row").revision;
    objects.remove(&store, row, revision).expect("removed");
    let after_remove = scrape(&metrics);
    assert!(kv_samples(&after_remove).is_empty(), "{after_remove}");
}
