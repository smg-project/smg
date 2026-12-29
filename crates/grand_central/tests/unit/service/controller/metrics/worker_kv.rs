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
    KV_EVENT_STREAM_ERRORS_TOTAL, KV_EVENT_SUBSCRIPTION_FAILURES_TOTAL, KV_INDEX_BLOCKS,
    KV_INDEX_ENTRIES,
};
use crate::{
    engine::{Role, WireModes},
    service::controller::{decision_slots::DecideStats, metrics::LoadTotals, readiness::State},
    store::{MembershipChange, MemoryStore, Registrant, Signals, StoreStats, WorkerFacts},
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
            publisher_incarnation: 0,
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
            publisher_incarnation: 0,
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
            publisher_incarnation: 0,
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
                publisher_incarnation: 0,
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
fn an_overflowed_worker_exports_degraded_and_not_indexed_on_controller_scrape() {
    use smg_worker::{
        common_proto::{kv_cache_event::Data, KvBlock, KvBlocksStored, KvCacheEvent, KvEventBatch},
        kv_events::{port::KvEventSink as _, KvEventHost as _},
    };

    use crate::worker_host::KvHost;

    let (store, registry, objects) = at_the_limit();
    let over_url = "grpc://over:1";
    let over_row = objects
        .upsert(
            &store,
            events_facts(over_url, "m", true),
            Registrant::Control,
        )
        .expect("upsert over")
        .id();
    let worker = registry.get_by_url(over_url).expect("registered");
    let rt = worker.runtime_state().expect("runtime");
    rt.init_kv_event_stats(true);

    let host = KvHost::new(Arc::clone(&objects));
    let (sink, _) = host
        .open(host.enroll(&worker, "m"), &worker, "m")
        .expect("open feed");
    let batch = KvEventBatch {
        events: vec![KvCacheEvent {
            data: Some(Data::Stored(KvBlocksStored {
                blocks: vec![KvBlock {
                    block_hash: 1,
                    token_ids: vec![1; 16],
                    block_size: 16,
                    ..KvBlock::default()
                }],
                ..KvBlocksStored::default()
            })),
            ..KvCacheEvent::default()
        }],
        ..KvEventBatch::default()
    };
    sink.admit(
        over_row,
        0,
        BatchFacts {
            sequence: 1,
            clears: false,
            snapshot: None,
            publisher_incarnation: 0,
        },
        &batch,
    );

    let metrics = Metrics::new();
    metrics.worker_kv(Arc::clone(&objects));
    let page = scrape(&metrics);
    let lines = kv_samples(&page);
    assert!(
        lines.contains(&r#"smg_kv_index_blocks{worker="grpc://over:1"} 0"#),
        "{page}"
    );
    assert!(
        lines.contains(&r#"smg_kv_event_degraded_ranks{worker="grpc://over:1"} 1"#),
        "{page}"
    );
    assert!(
        lines.contains(
            &r#"smg_kv_event_batches_total{worker="grpc://over:1",disposition="not_indexed"} 1"#
        ),
        "{page}"
    );

    assert_eq!(refusals(&page), [counted(over_url, 1)]);

    let recorder = PrometheusBuilder::new().build_recorder();
    metrics::with_local_recorder(&recorder, || {
        describe_series();
        WorkerSeries::record_kv_event_subscription_failure(over_url, "intern_failed");
    });
    let of = |text: &str| -> Vec<String> {
        let named = text
            .lines()
            .filter(|line| line.contains(KV_EVENT_SUBSCRIPTION_FAILURES_TOTAL));
        named.map(str::to_owned).collect()
    };
    let gateways = of(&recorder.handle().render());
    assert_eq!(gateways.len(), 3, "help, type and one sample: {gateways:?}");
    assert_eq!(of(&page), gateways);

    let state = |url: &str, priority: i32, events: bool| {
        let mut facts = events_facts(url, "m", events);
        facts.priority = priority;
        objects
            .upsert(&store, facts, Registrant::Control)
            .expect("upsert")
            .id()
    };
    let leave = |row| {
        let revision = objects.read_row(row).expect("row").revision;
        objects.remove(&store, row, revision).expect("removed");
    };

    // No stream ever ran for this one, and it publishes nothing by the time of the scrape.
    let quiet_url = "grpc://quiet:1";
    state(quiet_url, 0, true);
    let quiet_row = state(quiet_url, 0, false);
    assert_eq!(state(over_url, 1, true), over_row);
    let page = scrape(&metrics);
    assert_eq!(
        refusals(&page),
        [counted(over_url, 2), counted(quiet_url, 1)]
    );
    assert!(!kv_samples(&page)
        .iter()
        .any(|line| line.contains(quiet_url)));
    leave(quiet_row);

    leave(state("grpc://w0:1", 1, true));
    assert_eq!(state(over_url, 2, true), over_row);
    let page = scrape(&metrics);
    assert_eq!(refusals(&page), [counted(over_url, 2)]);
    assert!(
        kv_samples(&page).contains(&r#"smg_kv_event_degraded_ranks{worker="grpc://over:1"} 0"#),
        "{page}"
    );

    leave(over_row);
    let after = scrape(&metrics);
    assert!(!after.contains(over_url), "{after}");
    assert!(
        !after.contains(KV_EVENT_SUBSCRIPTION_FAILURES_TOTAL),
        "{after}"
    );
}

#[test]
fn a_replacement_at_the_same_url_counts_its_refusals_on_until_the_worker_is_removed() {
    let (store, registry, objects) = at_the_limit();
    let metrics = Metrics::new();
    metrics.worker_kv(Arc::clone(&objects));
    let state = |url: &str, incarnation: u64, events: bool| {
        let mut facts = events_facts(url, "m", events);
        facts.incarnation = incarnation;
        objects
            .upsert(&store, facts, Registrant::Control)
            .expect("upsert")
    };
    let replaced = |url: &str, incarnation: u64, events: bool| {
        let change = state(url, incarnation, events);
        assert!(
            matches!(change, MembershipChange::Replaced { .. }),
            "{change:?}"
        );
        change.id()
    };
    let leave = |row| {
        let revision = objects.read_row(row).expect("row").revision;
        objects.remove(&store, row, revision).expect("removed");
    };
    let labelled = |url: &str| {
        let id = registry.get_id_by_url(url).expect("registered");
        format!("grpc://***@2130706433 [{}]", id.as_str())
    };
    let degraded = |page: &str, worker: &str| -> Option<String> {
        let open = format!("{KV_EVENT_DEGRADED_RANKS}{{worker=\"{worker}\"}} ");
        let mut lines = page.lines();
        lines.find_map(|line| line.strip_prefix(&open).map(str::to_owned))
    };

    // Two registrations that only their registry IDs tell apart once the addresses are masked.
    let (url, other_url) = ("grpc://pebble@2130706433", "grpc://flint@2130706433");
    state(url, 1, true);
    let other_row = state(other_url, 1, true).id();
    let (worker, other) = (labelled(url), labelled(other_url));
    assert_ne!(worker, other);
    let exports = |times: u32, stands: Option<&str>| {
        let page = scrape(&metrics);
        let mut expected = [counted(&worker, times), counted(&other, 1)];
        expected.sort_unstable();
        assert_eq!(refusals(&page), expected);
        assert_eq!(degraded(&page, &worker).as_deref(), stands);
        assert_eq!(labelled(url), worker);
        assert!(!page.contains("pebble") && !page.contains("flint"));
    };
    exports(1, Some("1"));

    replaced(url, 2, true);
    exports(2, Some("1"));
    replaced(url, 3, false);
    exports(2, None);
    replaced(url, 4, true);
    exports(3, Some("1"));

    leave(state("grpc://w0:1", 1, true).id());
    replaced(url, 5, true);
    exports(3, Some("0"));
    // It holds the lane its replacement takes.
    let row = replaced(url, 6, true);
    exports(3, Some("0"));

    leave(row);
    let page = scrape(&metrics);
    assert_eq!(refusals(&page), [counted(&other, 1)]);
    assert!(!page.contains(&worker), "{page}");
    leave(other_row);
    let tables = objects.kv_tables().expect("tables");
    assert!(tables.refused_rows().is_empty());

    // The same address registered again is another worker.
    state("grpc://w0:1", 2, true);
    state(url, 7, true);
    let again = labelled(url);
    assert_ne!(again, worker);
    assert_eq!(refusals(&scrape(&metrics)), [counted(&again, 1)]);
}

/// A holder whose KV index for model `m` has no place for one more row.
fn at_the_limit() -> (
    MemoryStore,
    Arc<WorkerRegistry<Members>>,
    Arc<Objects<Members>>,
) {
    const INDEX_WORKERS: usize = 1_024;

    let store = MemoryStore::new();
    let registry = Arc::new(WorkerRegistry::<Members>::new());
    let tables = Arc::new(KvTables::default());
    let objects = Arc::new(Objects::new(Arc::clone(&registry)).with_kv_tables(tables));
    for n in 0..INDEX_WORKERS {
        let facts = events_facts(&format!("grpc://w{n}:1"), "m", true);
        objects
            .upsert(&store, facts, Registrant::Control)
            .expect("upsert");
    }
    (store, registry, objects)
}

fn counted(url: &str, times: u32) -> String {
    format!(
        "{KV_EVENT_SUBSCRIPTION_FAILURES_TOTAL}{{worker=\"{url}\",reason=\"intern_failed\"}} {times}"
    )
}

fn refusals(page: &str) -> Vec<&str> {
    let open = format!("{KV_EVENT_SUBSCRIPTION_FAILURES_TOTAL}{{");
    let mut lines: Vec<_> = page
        .lines()
        .filter(|line| line.starts_with(&open))
        .collect();
    lines.sort_unstable();
    lines
}
