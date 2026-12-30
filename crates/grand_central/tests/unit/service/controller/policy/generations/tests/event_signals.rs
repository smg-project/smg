use std::{
    collections::HashSet,
    mem,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc, Arc,
    },
    thread,
    time::Duration,
};

use smg_grpc_client::engine_port::GrpcConnector;
use smg_worker::{
    common_proto::{kv_cache_event::Data, KvBlock, KvBlocksStored, KvCacheEvent, KvEventBatch},
    identity::builder::rank_url,
    kv_events::{
        port::{BatchFacts, BatchOutcome, KvEventSink, ResyncReason, SnapshotChunk},
        KvEventHost, SubscriptionKind, MAX_CONCURRENT_SINK_REMOVALS, SINK_REMOVAL_PERMITS,
    },
    load::monitor::WorkerMonitor,
    registry::WorkerRegistry,
    test_support::LoadReaders,
};
use tokio::{
    sync::watch,
    task::JoinSet,
    time::{sleep, timeout},
};

use super::{super::Generations, election, ring_warm::on_outside_warm, sent, yaml, LEAST_LOAD};
use crate::{
    document::{
        operator::{test_support::Logged, ApplyOutcome},
        spec::PolicySpec,
    },
    engine::view::{Role, WireModes, WorkerId},
    service::{
        controller::{
            replication::{election::LeasePlace, standby::Lag, tests::journaled_from},
            workers::membership::MembershipCalls,
            Controller,
        },
        replication::{Event as LogEvent, Log},
    },
    stages::registry::StageRegistry,
    store::{
        memory::seam, GatewayId, Journal, MembershipChange, MemoryStore, Position, Reachability,
        Registrant, Signals, WorkerFacts, WorkerRow, WorkerStatus,
    },
    tests::logs::{subscribe, ThreadSubscriber},
    worker_host::{KvFeed, KvHost, KvTables, Members, Objects, DISCOVERY},
};

const TERM: u64 = 3;
const MODEL: &str = "served";
const WAIT: Duration = Duration::from_secs(5);
const POLL: Duration = Duration::from_millis(1);

const RING_AND_CACHE_AWARE: &str = "\
apiVersion: smg.policy/v1
view:
  routing_key:
    sources:
      - header: x-smg-routing-key
profiles:
  ring_cache:
    filter: [healthy, not-overloaded, not-tried]
    score:
      - consistent-hash:
          weight: 4.0
      - prefix-affinity:
          weight: 4.0
      - least-load
    pick: best
bindings:
  - match: { model: \"*\" }
    profile: ring_cache
";

fn pd_pair_yaml(prefill: &str, decode: &str) -> String {
    format!(
        "apiVersion: smg.policy/v1
profiles:
  cache_aware:
    filter: [healthy]
    score:
      - prefix-affinity: {{ weight: 4.0 }}
      - least-load
    pick: best
  least_load:
    filter: [healthy]
    score: [least-load]
    pick: best
bindings:
  - plan: pd-pair
    profile: {{ prefill: {prefill}, decode: {decode} }}
"
    )
}

fn cache_aware_yaml() -> String {
    let mut spec = PolicySpec::preset("cache_aware").expect("preset");
    spec.generation = 0;
    serde_yaml::to_string(&spec).expect("yaml")
}

fn discovery(url: &str) -> Registrant {
    Registrant::provider(DISCOVERY, url).expect("provider")
}

fn catalog() -> Arc<StageRegistry> {
    Arc::new(Controller::served_catalog(StageRegistry::builtin()))
}

struct Lines {
    written: Logged,
    _kept: ThreadSubscriber,
}

impl Lines {
    fn kept() -> Self {
        let written = Logged::default();
        let writer = written.clone();
        let subscriber = tracing_subscriber::fmt()
            .with_ansi(false)
            .with_writer(move || writer.clone())
            .finish();
        Self {
            written,
            _kept: subscribe(subscriber),
        }
    }

    fn text(&self) -> String {
        let said = mem::take(&mut *self.written.0.lock());
        String::from_utf8(said).expect("utf-8 logs")
    }
}

struct Replica {
    store: Arc<MemoryStore>,
    log: Arc<Log>,
    tables: Arc<KvTables>,
    objects: Arc<Objects<Members>>,
    door: Arc<MembershipCalls>,
    generations: Arc<Generations>,
}

impl Replica {
    fn new() -> Self {
        Self::with_term(Some(TERM))
    }

    fn standby() -> Self {
        Self::with_term(None)
    }

    fn with_term(term: Option<u64>) -> Self {
        let (store, log, _) = journaled_from(&LeasePlace::Process, 0);
        if let Some(term) = term {
            MemoryStore::set_term(store.as_ref(), term);
        }
        let tables = Arc::new(KvTables::default());
        let objects = Arc::new(
            Objects::new(Arc::new(WorkerRegistry::new()))
                .with_connector(Arc::new(GrpcConnector))
                .with_kv_tables(Arc::clone(&tables)),
        );
        let door = Arc::new(MembershipCalls::based(
            Arc::clone(&store),
            Arc::clone(&log),
            0,
            Arc::clone(&objects),
        ));
        let lag = Lag::new(Duration::ZERO).1;
        let generations = Arc::new(Generations::stating(
            Arc::clone(&store),
            catalog(),
            Arc::clone(&objects),
            None,
            lag,
            Some(Arc::clone(&door)),
        ));
        Self {
            store,
            log,
            tables,
            objects,
            door,
            generations,
        }
    }

    fn lay(&self, facts: WorkerFacts, maker: Registrant) -> WorkerId {
        self.objects
            .upsert(&self.store, facts, maker)
            .expect("store accepts write")
            .id()
    }

    fn lay_grpc(&self, url: &str, role: Role) -> WorkerId {
        let facts = WorkerFacts {
            key: url.to_owned(),
            engine: url.to_owned(),
            role,
            models: vec![MODEL.to_owned()],
            wire_modes: WireModes::GRPC,
            ..WorkerFacts::default()
        };
        self.lay(facts, discovery(url))
    }

    fn lay_dp_rank(&self, engine: &str, rank: u16, role: Role) -> WorkerId {
        let key = rank_url(engine, usize::from(rank));
        let facts = WorkerFacts {
            key,
            engine: engine.to_owned(),
            role,
            models: vec![MODEL.to_owned()],
            wire_modes: WireModes::GRPC,
            dp_rank: rank,
            dp_size: 2,
            ..WorkerFacts::default()
        };
        self.lay(facts, discovery(engine))
    }

    fn row(&self, url: &str) -> WorkerRow {
        self.objects.read_row_under(url).expect("row stands")
    }

    fn asks(&self, url: &str) -> bool {
        self.row(url).facts.signals.events
    }

    fn snapshot(&self, engine: &str) -> [BatchOutcome; 2] {
        let host = KvHost::new(Arc::clone(&self.objects));
        let lowest = self
            .objects
            .registry()
            .get_by_url(&rank_url(engine, 0))
            .expect("rank 0 object");
        let (sink, row) = host
            .open(host.enroll(&lowest, MODEL), &lowest, MODEL)
            .expect("rank 0 feed");
        snapshot_through(sink.as_ref(), row)
    }
}

fn snapshot_through<S: KvEventSink<Batch = KvEventBatch, Id = WorkerId>>(
    sink: &S,
    row: WorkerId,
) -> [BatchOutcome; 2] {
    sink.resync(row, None, ResyncReason::Snapshot);
    [0_u16, 1].map(|rank| {
        let block = KvBlock {
            block_hash: i64::from(rank) + 1,
            token_ids: vec![7, u32::from(rank) + 1],
            block_size: 16,
            ..KvBlock::default()
        };
        let batch = KvEventBatch {
            events: vec![KvCacheEvent {
                data: Some(Data::Stored(KvBlocksStored {
                    blocks: vec![block],
                    ..KvBlocksStored::default()
                })),
                ..KvCacheEvent::default()
            }],
            ..KvEventBatch::default()
        };
        sink.admit(
            row,
            rank,
            BatchFacts {
                sequence: 1,
                snapshot: Some(SnapshotChunk::default()),
                ..BatchFacts::default()
            },
            &batch,
        )
    })
}

#[test]
fn reload_leaves_control_http_draining_empty_and_non_dialed_lanes_untouched() {
    let logs = Lines::kept();
    let r = Replica::new();
    r.objects.follow_as(GatewayId(1));

    let dialed_url = "grpc://10.90.1.1:9000";
    let control_url = "grpc://10.90.1.2:9000";
    let http_url = "http://10.90.1.3:8000";
    let draining_url = "grpc://10.90.1.4:9000";
    let empty_url = "grpc://10.90.1.5:9000";
    let foreign_url = "grpc://10.90.1.6:9000";

    let dialed_id = r.lay_grpc(dialed_url, Role::Single);
    let control_id = r.lay(
        WorkerFacts {
            key: control_url.to_owned(),
            engine: control_url.to_owned(),
            models: vec![MODEL.to_owned()],
            wire_modes: WireModes::GRPC,
            ..WorkerFacts::default()
        },
        Registrant::Control,
    );
    let http_id = r.lay(
        WorkerFacts {
            key: http_url.to_owned(),
            engine: http_url.to_owned(),
            models: vec![MODEL.to_owned()],
            wire_modes: WireModes::HTTP,
            ..WorkerFacts::default()
        },
        discovery(http_url),
    );
    let draining_id = r.lay_grpc(draining_url, Role::Single);
    let draining_row = r.row(draining_url);
    assert!(r
        .objects
        .drain_row(&r.store, draining_row.id, draining_row.revision));
    let empty_id = r.lay(
        WorkerFacts {
            key: empty_url.to_owned(),
            engine: empty_url.to_owned(),
            models: Vec::new(),
            wire_modes: WireModes::GRPC,
            ..WorkerFacts::default()
        },
        discovery(empty_url),
    );
    let foreign_id = r.lay(
        WorkerFacts {
            key: foreign_url.to_owned(),
            engine: foreign_url.to_owned(),
            models: vec![MODEL.to_owned()],
            wire_modes: WireModes::GRPC,
            reachable_from: Reachability::Gateway(GatewayId(99)),
            ..WorkerFacts::default()
        },
        discovery(foreign_url),
    );

    yaml(&r.generations, cache_aware_yaml()).expect("apply cache_aware");

    let lanes = r.tables.lane_metrics();
    assert!(r.asks(dialed_url) && lanes.contains_key(&dialed_id));
    assert!(!r.asks(control_url) && !lanes.contains_key(&control_id));
    assert!(!r.asks(http_url) && !lanes.contains_key(&http_id));
    assert!(!r.asks(draining_url) && !lanes.contains_key(&draining_id));
    assert!(!r.asks(empty_url) && !lanes.contains_key(&empty_id));
    assert!(
        r.asks(foreign_url) && !lanes.contains_key(&foreign_id),
        "non-dialed row updates signal without allocating a local KV lane"
    );
    let said = logs.text();
    assert!(
        said.contains("state their cache-event signal again") && said.contains("moved=2"),
        "expected restatement log for 2 moved rows, got: {said}"
    );

    // Uncommitted apply (fenced non-leader) must not restate signals.
    let elector = election();
    let (f_store, f_log, _) = journaled_from(&LeasePlace::Process, 0);
    let f_objects = Arc::new(
        Objects::new(Arc::new(WorkerRegistry::new())).with_kv_tables(Arc::new(KvTables::default())),
    );
    let f_door = Arc::new(MembershipCalls::based(
        Arc::clone(&f_store),
        f_log,
        0,
        Arc::clone(&f_objects),
    ));
    let f_gen = Generations::stating(
        Arc::clone(&f_store),
        catalog(),
        Arc::clone(&f_objects),
        Some(elector.fence()),
        Lag::new(Duration::ZERO).1,
        Some(f_door),
    );
    let url = "grpc://10.90.1.7:9000";
    f_objects
        .upsert(
            &f_store,
            WorkerFacts {
                key: url.to_owned(),
                engine: url.to_owned(),
                models: vec![MODEL.to_owned()],
                wire_modes: WireModes::GRPC,
                ..WorkerFacts::default()
            },
            discovery(url),
        )
        .expect("row");
    let outcome = yaml(&f_gen, cache_aware_yaml()).expect("waits without lead");
    assert_eq!(
        outcome,
        ApplyOutcome::Waits(0),
        "fenced non-leader must wait"
    );
    assert!(
        !f_objects
            .read_row_under(url)
            .expect("row")
            .facts
            .signals
            .events,
        "uncommitted apply must not flip signals"
    );
}

#[test]
fn reload_serializes_with_dp_and_plain_to_dp_lay_ready_via_membership_turn() {
    let r = Arc::new(Replica::new());
    let engine = "grpc://10.90.2.1:9000";
    let plain_id = r.lay_grpc(engine, Role::Single);
    let plain_rev = r.row(engine).revision;

    let (mid_lay_tx, mid_lay_rx) = mpsc::channel();
    let (entering_lock_tx, entering_lock_rx) = mpsc::channel();
    let applied = Arc::new(AtomicBool::new(false));
    let applied_flag = Arc::clone(&applied);

    let lay_replica = Arc::clone(&r);
    let lay_thread = thread::spawn(move || {
        lay_replica.door.in_turn(|| {
            lay_replica.lay_dp_rank(engine, 0, Role::Single);
            mid_lay_tx.send(()).expect("signal mid lay_ready");
            entering_lock_rx
                .recv_timeout(WAIT)
                .expect("reloader reached membership turn");
            assert!(
                !applied_flag.load(Ordering::SeqCst),
                "reload must not complete while MembershipCalls.turn is held"
            );
            assert!(
                !lay_replica.asks(&rank_url(engine, 0)) && !lay_replica.asks(engine),
                "reload must not flip @0 or retiring plain row mid-lay_ready"
            );
            lay_replica.lay_dp_rank(engine, 1, Role::Single);
            assert!(lay_replica
                .objects
                .remove(&lay_replica.store, plain_id, plain_rev)
                .is_some());
        });
    });

    mid_lay_rx.recv_timeout(WAIT).expect("lay_ready wrote @0");
    let reload_replica = Arc::clone(&r);
    let reload_thread = thread::spawn(move || {
        on_outside_warm(move || {
            entering_lock_tx
                .send(())
                .expect("signal reloader entering membership turn");
        });
        yaml(&reload_replica.generations, RING_AND_CACHE_AWARE).expect("reload applies");
        applied.store(true, Ordering::SeqCst);
    });

    lay_thread.join().expect("lay thread finishes");
    reload_thread.join().expect("reload thread finishes");

    assert!(r.objects.read_row_under(engine).is_none());
    assert!(r.asks(&rank_url(engine, 0)) && r.asks(&rank_url(engine, 1)));
    assert_eq!(
        r.snapshot(engine),
        [BatchOutcome::Applied, BatchOutcome::Applied]
    );

    // Reverse order: Generations::apply holds MembershipCalls.turn across commit + restate.
    let door_probe = Arc::clone(&r.door);
    let spawned = Arc::new(parking_lot::Mutex::new(None));
    let spawned_hook = Arc::clone(&spawned);
    seam::on_turn(move || {
        let (started_tx, started_rx) = mpsc::channel();
        let (entered_tx, entered_rx) = mpsc::channel();
        let door = Arc::clone(&door_probe);
        let handle = thread::spawn(move || {
            started_tx.send(()).expect("probe started");
            door.in_turn(|| {
                entered_tx.send(()).expect("probe entered door turn");
            });
        });
        started_rx.recv_timeout(WAIT).expect("probe thread started");
        assert!(
            entered_rx.recv_timeout(Duration::from_millis(50)).is_err(),
            "MembershipCalls.turn must stay held across store commit and signal restatement"
        );
        *spawned_hook.lock() = Some((handle, entered_rx));
    });
    yaml(&r.generations, LEAST_LOAD).expect("reload to least_load");
    let (handle, entered_rx) = spawned.lock().take().expect("seam ran");
    entered_rx
        .recv_timeout(WAIT)
        .expect("door turn unblocks after reload");
    handle.join().expect("probe thread joins");
    assert!(!r.asks(&rank_url(engine, 0)) && !r.asks(&rank_url(engine, 1)));
}

#[test]
fn reload_frees_outgoing_lanes_before_enabling_incoming_at_index_cap_and_holds_objects_turn() {
    let r = Replica::new();
    let mut prefill_urls = Vec::with_capacity(1_023);
    for i in 0..1_023_usize {
        let url = format!("grpc://10.91.{}.{}:9000", i / 256, i % 256);
        r.lay_grpc(&url, Role::Prefill);
        prefill_urls.push(url);
    }
    let decode_engine = "grpc://10.92.0.1:9000";
    let d0 = r.lay_dp_rank(decode_engine, 0, Role::Decode);
    let d1 = r.lay_dp_rank(decode_engine, 1, Role::Decode);

    yaml(&r.generations, pd_pair_yaml("cache_aware", "least_load")).expect("gen 1 prefill events");
    assert_eq!(r.tables.lane_metrics().len(), 1_023);
    assert!(!r.tables.lane_metrics().contains_key(&d0));
    assert!(!r.tables.lane_metrics().contains_key(&d1));

    let cp_objects = Arc::clone(&r.objects);
    let cp_store = Arc::clone(&r.store);
    let cp_handle = Arc::new(parking_lot::Mutex::new(None));
    let cp_hook = Arc::clone(&cp_handle);
    seam::on_turn(move || {
        let (started_tx, started_rx) = mpsc::channel();
        let (done_tx, done_rx) = mpsc::channel();
        let objects = Arc::clone(&cp_objects);
        let store = Arc::clone(&cp_store);
        let handle = thread::spawn(move || {
            started_tx.send(()).expect("checkpoint thread started");
            let cut = objects.checkpoint(&store);
            done_tx.send(cut).expect("checkpoint sent");
        });
        started_rx
            .recv_timeout(WAIT)
            .expect("checkpoint thread reached turn");
        assert!(
            done_rx.recv_timeout(Duration::from_millis(50)).is_err(),
            "Objects.turn must stay held across store commit and restatement"
        );
        *cp_hook.lock() = Some((handle, done_rx));
    });

    yaml(&r.generations, pd_pair_yaml("least_load", "cache_aware")).expect("gen 2 decode events");

    let (handle, done_rx) = cp_handle.lock().take().expect("seam ran");
    let cut = done_rx.recv_timeout(WAIT).expect("checkpoint completes");
    handle.join().expect("checkpoint thread joins");

    let d0_row = cut.rows.iter().find(|row| row.id == d0).expect("d0 in cut");
    let d1_row = cut.rows.iter().find(|row| row.id == d1).expect("d1 in cut");
    assert!(
        d0_row.facts.signals.events && d1_row.facts.signals.events,
        "checkpoint after commit must observe restated decode signals"
    );
    assert!(
        cut.rows
            .iter()
            .filter(|row| row.facts.role == Role::Prefill)
            .all(|row| !row.facts.signals.events),
        "checkpoint after commit must observe disabled prefill signals"
    );

    let lanes = r.tables.lane_metrics();
    assert_eq!(lanes.len(), 2);
    assert!(lanes.contains_key(&d0) && lanes.contains_key(&d1));
    assert_eq!(
        r.snapshot(decode_engine),
        [BatchOutcome::Applied, BatchOutcome::Applied]
    );
    assert!(prefill_urls.iter().all(|url| !r.asks(url)));
}

#[tokio::test]
async fn kv_feed_reconciles_signals_switches_loads_events_restarts_bounce_and_clears_on_shutdown() {
    let logs = Lines::kept();
    let r = Replica::new();
    let single = "grpc://127.0.0.1:49031";
    let engine = "grpc://127.0.0.1:49032";
    let r0 = rank_url(engine, 0);
    let r1 = rank_url(engine, 1);
    let single_id = r.lay_grpc(single, Role::Single);
    let r0_id = r.lay_dp_rank(engine, 0, Role::Single);
    r.lay_dp_rank(engine, 1, Role::Single);

    let before_single = r.objects.registry().get_by_url(single).expect("single");
    let before_r0 = r.objects.registry().get_by_url(&r0).expect("r0");

    let (feed, host) = KvFeed::with_host(Arc::clone(&r.objects));
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(r.objects.registry()),
        Arc::new(LoadReaders::Blind),
        1,
        false,
        false,
    ));
    feed.set_loads_wanted(&monitor);

    let (stop, stopped) = watch::channel(false);
    let both = async {
        tokio::join!(biased; feed.run(stopped), async {
            let loads_single = timeout(WAIT, async {
                loop {
                    if let (Some(id), None) = feed.collector().slot_ids(single).await {
                        break id;
                    }
                    sleep(POLL).await;
                }
            })
            .await
            .expect("single opens loads stream");
            let loads_r0 = timeout(WAIT, async {
                loop {
                    if let (Some(id), None) = feed.collector().slot_ids(&r0).await {
                        break id;
                    }
                    sleep(POLL).await;
                }
            })
            .await
            .expect("dp opens loads stream");
            assert!(!host.sink().has_feed(single_id));
            assert!(!host.sink().has_feed(r0_id));

            // Switch Loads -> Events in place.
            yaml(&r.generations, cache_aware_yaml()).expect("gen 1 cache_aware");
            let events_single = timeout(WAIT, async {
                loop {
                    if let (Some(id), None) = feed.collector().slot_ids(single).await {
                        if id != loads_single && host.sink().has_feed(single_id) {
                            break id;
                        }
                    }
                    sleep(POLL).await;
                }
            })
            .await
            .expect("single switches to events");
            let events_r0 = timeout(WAIT, async {
                loop {
                    if let (Some(id), None) = feed.collector().slot_ids(&r0).await {
                        if id != loads_r0 && host.sink().has_feed(r0_id) {
                            break id;
                        }
                    }
                    sleep(POLL).await;
                }
            })
            .await
            .expect("dp r0 switches to events");
            assert!(Arc::ptr_eq(
                &r.objects.registry().get_by_url(single).expect("single"),
                &before_single
            ));
            assert!(Arc::ptr_eq(
                &r.objects.registry().get_by_url(&r0).expect("r0"),
                &before_r0
            ));
            assert_eq!(
                feed.stream_of(
                    &r.objects.registry().get_id_by_url(&r1).expect("r1 id"),
                    &r.objects.registry().get_by_url(&r1).expect("r1"),
                ),
                Some(SubscriptionKind::Loads)
            );
            assert_eq!(
                snapshot_through(host.sink().as_ref(), r0_id),
                [BatchOutcome::Applied, BatchOutcome::Applied]
            );

            // Rapid off -> on bounce before KvFeed wakes forces restart_worker_stream.
            yaml(&r.generations, LEAST_LOAD).expect("gen 2 least_load");
            yaml(&r.generations, cache_aware_yaml()).expect("gen 3 cache_aware");
            let restarted_r0 = timeout(WAIT, async {
                loop {
                    if let (Some(id), None) = feed.collector().slot_ids(&r0).await {
                        if id != events_r0 && host.sink().has_feed(r0_id) {
                            break id;
                        }
                    }
                    sleep(POLL).await;
                }
            })
            .await
            .expect("dp r0 restarts for fresh snapshot on off-then-on bounce");
            let restarted_single = timeout(WAIT, async {
                loop {
                    if let (Some(id), None) = feed.collector().slot_ids(single).await {
                        if id != events_single && host.sink().has_feed(single_id) {
                            break id;
                        }
                    }
                    sleep(POLL).await;
                }
            })
            .await
            .expect("single restarts for fresh snapshot on off-then-on bounce");
            assert_eq!(
                snapshot_through(host.sink().as_ref(), r0_id),
                [BatchOutcome::Applied, BatchOutcome::Applied]
            );
            let said = logs.text();
            assert!(
                said.contains("Restarting KV event subscription for a fresh snapshot"),
                "expected fresh-snapshot restart log, got: {said}"
            );

            // Switch Events -> Loads in place.
            yaml(&r.generations, LEAST_LOAD).expect("gen 4 least_load");
            timeout(WAIT, async {
                loop {
                    if let (Some(id), None) = feed.collector().slot_ids(single).await {
                        if id != restarted_single && !host.sink().has_feed(single_id) {
                            break;
                        }
                    }
                    sleep(POLL).await;
                }
            })
            .await
            .expect("single returns to loads");
            timeout(WAIT, async {
                loop {
                    if let (Some(id), None) = feed.collector().slot_ids(&r0).await {
                        if id != restarted_r0 && !host.sink().has_feed(r0_id) {
                            break;
                        }
                    }
                    sleep(POLL).await;
                }
            })
            .await
            .expect("dp r0 returns to loads");

            stop.send_replace(true);
        });
    };
    timeout(WAIT, both).await.expect("feed test finishes");

    // After KvFeed stops, signals_reset is empty and stays empty across further reloads.
    assert!(r.objects.take_signals_reset().is_empty());
    yaml(&r.generations, cache_aware_yaml()).expect("gen 5 cache_aware");
    yaml(&r.generations, LEAST_LOAD).expect("gen 6 least_load");
    assert!(
        r.objects.take_signals_reset().is_empty(),
        "signals_reset must stay empty when no KvFeed subscribes"
    );

    // Without LoadMonitor, Events -> None ends the stream cleanly.
    let no_loads = Replica::new();
    let url = "grpc://127.0.0.1:49033";
    no_loads.lay_grpc(url, Role::Single);
    yaml(&no_loads.generations, cache_aware_yaml()).expect("gen 1 cache_aware");
    let bare_feed = KvFeed::new(Arc::clone(&no_loads.objects));
    let mut told = HashSet::new();
    bare_feed.reconcile_signals_for_test(&mut told).await;
    assert!(bare_feed.collector().slot_ids(url).await.0.is_some());
    yaml(&no_loads.generations, LEAST_LOAD).expect("gen 2 least_load");
    bare_feed.reconcile_signals_for_test(&mut told).await;
    assert_eq!(bare_feed.collector().slot_ids(url).await, (None, None));
    bare_feed.collector().stop().await;
}

#[tokio::test]
async fn reconcile_signals_records_url_so_lag_stops_removed_worker() {
    let r = Replica::new();
    let url = "grpc://127.0.0.1:49041";
    let id = r.lay_grpc(url, Role::Single);
    yaml(&r.generations, cache_aware_yaml()).expect("apply cache_aware");
    let rev = r.row(url).revision;

    let feed = KvFeed::new(Arc::clone(&r.objects));
    let mut told = HashSet::new();
    let mut removals = JoinSet::new();

    timeout(WAIT, async {
        feed.reconcile_signals_for_test(&mut told).await;
        assert!(
            told.contains(url),
            "reconcile_signals must record url in told"
        );
        assert!(feed.collector().slot_ids(url).await.0.is_some());

        assert!(r.objects.remove(&r.store, id, rev).is_some());
        feed.reconcile_for_test(&mut told, &mut removals).await;
        while let Some(res) = removals.join_next().await {
            res.expect("removal task joins");
        }
        assert_eq!(feed.collector().slot_ids(url).await, (None, None));
    })
    .await
    .expect("lag recovery finishes");
    feed.collector().stop().await;
}

#[tokio::test]
async fn standby_following_generation_and_relabel_entries_updates_standby() {
    let leader = Replica::new();
    let url = "grpc://127.0.0.1:49051";
    let leader_id = leader.lay_grpc(url, Role::Single);
    let initial = leader.objects.checkpoint(&leader.store);
    let place_before = initial.at;
    yaml(&leader.generations, cache_aware_yaml()).expect("leader applies cache_aware");
    let event = sent(&leader.generations);

    let mut entries = Vec::new();
    leader
        .log
        .read(place_before, usize::MAX, &mut entries)
        .expect("read leader log");
    let relabel = entries
        .iter()
        .find_map(|entry| match &entry.event {
            LogEvent::Member {
                epoch,
                change: change @ MembershipChange::Relabelled { id },
                row: Some(row),
                ..
            } if *id == leader_id => Some((entry.at, *epoch, *change, (**row).clone())),
            _ => None,
        })
        .expect("leader logged Relabelled for signal change");
    assert!(relabel.3.facts.signals.events);

    // Part A: standby follows replicated Event::Generation without inventing local entries,
    // then applies the leader's replicated Relabelled entry.
    let standby = Replica::standby();
    assert!(standby.objects.restore_from(&standby.store, initial));
    let feed = KvFeed::new(Arc::clone(&standby.objects));
    let (stop, stopped) = watch::channel(false);
    let both = async {
        tokio::join!(biased; feed.run(stopped), async {
            assert_eq!(feed.collector().slot_ids(url).await, (None, None));
            let gen_at = entries
                .iter()
                .find(|entry| matches!(entry.event, LogEvent::Generation { .. }))
                .expect("generation entry")
                .at;
            let guard = standby.log.adopt(gen_at).expect("adopt generation");
            standby
                .generations
                .following(&event)
                .expect("following")
                .land(Some(gen_at))
                .expect("standby lands generation");
            assert!(guard.landed());
            assert!(
                !standby.asks(url),
                "standby waits for leader's Relabelled entry instead of mutating locally"
            );

            let (at, epoch, change, row) = relabel;
            let guard = standby.log.adopt(at).expect("adopt relabel");
            assert!(standby
                .objects
                .follow_at(&standby.store, at, epoch, change, Some(row)));
            assert!(guard.landed());
            assert!(standby.asks(url));
            assert!(standby.tables.lane_metrics().contains_key(&leader_id));
            timeout(WAIT, async {
                loop {
                    if feed.collector().slot_ids(url).await.0.is_some() {
                        break;
                    }
                    sleep(POLL).await;
                }
            })
            .await
            .expect("standby KvFeed opens events stream");
            stop.send_replace(true);
        });
    };
    timeout(WAIT, both)
        .await
        .expect("standby generation follow");

    // Part B: leader's snapshot already carries the restated signal and revision.
    let restored = Replica::standby();
    let cut = leader.objects.checkpoint(&leader.store);
    let mut following = restored
        .generations
        .following_snapshot(&event)
        .expect("following snapshot");
    let landed = restored
        .objects
        .restore_from_with(&restored.store, cut, |store, cut, dropped| {
            following.restore_handed(store, cut, dropped)
        })
        .expect("restore succeeds");
    assert!(landed);
    assert!(restored.asks(url));
    assert_eq!(restored.row(url).revision, leader.row(url).revision);
    assert!(restored
        .tables
        .lane_metrics()
        .contains_key(&restored.row(url).id));
}

#[tokio::test]
async fn slow_removal_does_not_block_unrelated_signal_reconcile() {
    let r = Replica::new();
    let url_a = "grpc://127.0.0.1:49061";
    let url_b = "grpc://127.0.0.1:49062";
    let row_a = r.lay(
        WorkerFacts {
            key: url_a.to_owned(),
            engine: url_a.to_owned(),
            models: vec![MODEL.to_owned()],
            wire_modes: WireModes::GRPC,
            signals: Signals {
                events: true,
                ..Signals::default()
            },
            ..WorkerFacts::default()
        },
        Registrant::Control,
    );
    let rev_a = r.row(url_a).revision;
    r.lay_grpc(url_b, Role::Single);

    let (feed, host) = KvFeed::with_host(Arc::clone(&r.objects));
    let (stop, stopped) = watch::channel(false);
    let both = async {
        tokio::join!(biased; feed.run(stopped), async {
            let slot_a = timeout(WAIT, async {
                loop {
                    if let (Some(id), None) = feed.collector().slot_ids(url_a).await {
                        if host.sink().has_feed(row_a) {
                            break id;
                        }
                    }
                    sleep(POLL).await;
                }
            })
            .await
            .expect("engine A opens events stream and sink feed");
            assert_eq!(feed.collector().slot_ids(url_b).await, (None, None));

            let permits = SINK_REMOVAL_PERMITS
                .acquire_many(MAX_CONCURRENT_SINK_REMOVALS as u32)
                .await
                .expect("removal permits");
            assert!(r.objects.remove(&r.store, row_a, rev_a).is_some());
            timeout(WAIT, async {
                loop {
                    if feed.collector().slot_ids(url_a).await == (None, Some(slot_a)) {
                        break;
                    }
                    sleep(POLL).await;
                }
            })
            .await
            .expect("engine A parked on sink removal permit");

            yaml(&r.generations, cache_aware_yaml()).expect("reload enables engine B");
            timeout(WAIT, async {
                loop {
                    if feed.collector().slot_ids(url_b).await.0.is_some() {
                        break;
                    }
                    sleep(POLL).await;
                }
            })
            .await
            .expect("engine B reconciles without waiting on engine A's removal");
            assert_eq!(
                feed.collector().slot_ids(url_a).await,
                (None, Some(slot_a)),
                "engine A is still parked while B started"
            );

            drop(permits);
            timeout(WAIT, async {
                loop {
                    if feed.collector().slot_ids(url_a).await == (None, None) {
                        break;
                    }
                    sleep(POLL).await;
                }
            })
            .await
            .expect("engine A finishes removal once permits release");
            stop.send_replace(true);
        });
    };
    timeout(WAIT * 3, both)
        .await
        .expect("slow removal isolation");
}

#[test]
fn restate_releases_held_write_lock_between_rows_so_readers_proceed() {
    use parking_lot::Mutex as SyncMutex;

    struct Interposed {
        inner: Arc<Log>,
        relabels: AtomicUsize,
        on_second_relabel: SyncMutex<Option<Box<dyn FnOnce() + Send>>>,
    }

    impl Journal for Interposed {
        fn member(
            &self,
            at: Option<Position>,
            term: Option<u64>,
            epoch: u64,
            change: MembershipChange,
            row: Option<&WorkerRow>,
            left: Option<&WorkerRow>,
        ) -> bool {
            if matches!(change, MembershipChange::Relabelled { .. })
                && self.relabels.fetch_add(1, Ordering::SeqCst) == 1
            {
                if let Some(hook) = self.on_second_relabel.lock().take() {
                    hook();
                }
            }
            self.inner.member(at, term, epoch, change, row, left)
        }

        fn status(
            &self,
            at: Option<Position>,
            term: Option<u64>,
            epoch: u64,
            id: WorkerId,
            from: WorkerStatus,
            to: WorkerStatus,
            overloaded: bool,
            models: Arc<[String]>,
        ) -> bool {
            self.inner
                .status(at, term, epoch, id, from, to, overloaded, models)
        }

        fn generation(&self, at: Option<Position>, generation: u64) {
            self.inner.generation(at, generation);
        }

        fn term_rose(&self, term: u64) {
            self.inner.term_rose(term);
        }

        fn term_followed(&self, at: Position) {
            self.inner.term_followed(at);
        }

        fn head(&self) -> Position {
            self.inner.head()
        }

        fn followed(&self) -> Option<u64> {
            self.inner.followed()
        }

        fn led(&self) -> Option<u64> {
            self.inner.led()
        }

        fn released(&self) {
            self.inner.released();
        }

        fn restart(&self, at: Position) -> bool {
            Journal::restart(self.inner.as_ref(), at)
        }
    }

    let (_, log, _) = journaled_from(&LeasePlace::Process, 0);
    let journal = Arc::new(Interposed {
        inner: Arc::clone(&log),
        relabels: AtomicUsize::new(0),
        on_second_relabel: SyncMutex::new(None),
    });
    let store = Arc::new(MemoryStore::journaled(
        Arc::clone(&journal) as Arc<dyn Journal>
    ));
    MemoryStore::set_term(store.as_ref(), TERM);
    let tables = Arc::new(KvTables::default());
    let objects =
        Arc::new(Objects::new(Arc::new(WorkerRegistry::new())).with_kv_tables(Arc::clone(&tables)));
    let generations = Generations::stating(
        Arc::clone(&store),
        catalog(),
        Arc::clone(&objects),
        None,
        Lag::new(Duration::ZERO).1,
        None,
    );
    let url_a = "grpc://10.90.7.1:9000";
    let url_b = "grpc://10.90.7.2:9000";
    for url in [url_a, url_b] {
        objects
            .upsert(
                &store,
                WorkerFacts {
                    key: url.to_owned(),
                    engine: url.to_owned(),
                    models: vec![MODEL.to_owned()],
                    wire_modes: WireModes::GRPC,
                    ..WorkerFacts::default()
                },
                discovery(url),
            )
            .expect("worker");
    }
    let oid_a = objects.registry().get_id_by_url(url_a).expect("oid a");
    let oid_b = objects.registry().get_id_by_url(url_b).expect("oid b");
    let reader_objects = Arc::clone(&objects);
    let observed = Arc::new(SyncMutex::new(None));
    let observed_hook = Arc::clone(&observed);
    *journal.on_second_relabel.lock() = Some(Box::new(move || {
        let (tx, rx) = mpsc::channel();
        let o = Arc::clone(&reader_objects);
        let (a, b) = (oid_a.clone(), oid_b.clone());
        let handle = thread::spawn(move || {
            let a_on = o.row_of(&a).expect("row a").facts.signals.events;
            let b_on = o.row_of(&b).expect("row b").facts.signals.events;
            let _ = tx.send((a_on, b_on));
        });
        let pair = rx
            .recv_timeout(WAIT)
            .expect("held.read() must succeed between rows of restate_event_signals_locked");
        handle.join().expect("reader joins");
        *observed_hook.lock() = Some(pair);
    }));

    yaml(&generations, cache_aware_yaml()).expect("apply cache_aware");
    let (a_on, b_on) = observed.lock().expect("hook ran between rows");
    assert_ne!(
        a_on, b_on,
        "reader between row 1 and row 2 must see one row restated and the other still pending"
    );
}

#[tokio::test]
async fn reconcile_signals_restarts_stream_when_events_return_mid_pass_after_reset_taken() {
    let r = Replica::new();
    let url = "grpc://127.0.0.1:49071";
    let row = r.lay_grpc(url, Role::Single);
    yaml(&r.generations, cache_aware_yaml()).expect("gen 1 cache_aware");

    let (feed, host) = KvFeed::with_host(Arc::clone(&r.objects));
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(r.objects.registry()),
        Arc::new(LoadReaders::Blind),
        1,
        false,
        false,
    ));
    feed.set_loads_wanted(&monitor);
    let _signals = r.objects.subscribe_event_signals();
    let _ = r.objects.take_signals_reset();
    let mut told = HashSet::new();

    feed.reconcile_signals_for_test(&mut told).await;
    let slot_before = timeout(WAIT, async {
        loop {
            if let (Some(id), None) = feed.collector().slot_ids(url).await {
                if host.sink().has_feed(row) {
                    break id;
                }
            }
            sleep(POLL).await;
        }
    })
    .await
    .expect("worker opens initial Events stream and sink feed");

    // Disable events so the lane is forgotten and the reset is queued.
    yaml(&r.generations, LEAST_LOAD).expect("gen 2 least_load");

    // Re-enable events strictly after reconcile_signals reads `desired = Loads` and before
    // reconcile_worker acquires the collector slot lock.
    let bounce_gens = Arc::clone(&r.generations);
    let hook_ran = Arc::new(AtomicBool::new(false));
    let hook_flag = Arc::clone(&hook_ran);
    let _guard = KvFeed::<Members>::on_after_desired_read(url, move || {
        yaml(&bounce_gens, cache_aware_yaml()).expect("gen 3 cache_aware bounce");
        hook_flag.store(true, Ordering::SeqCst);
    });

    feed.reconcile_signals_for_test(&mut told).await;
    assert!(hook_ran.load(Ordering::SeqCst), "bounce hook must fire");
    let (Some(slot_after_pass1), None) = feed.collector().slot_ids(url).await else {
        panic!("worker must hold a Loads slot after pass 1 downgrades");
    };
    assert_ne!(
        slot_after_pass1, slot_before,
        "pass 1 must tear down the old Events slot even when events return before the slot lock"
    );

    // Next wake upgrades Loads -> Events onto a brand-new slot for a fresh snapshot.
    feed.reconcile_signals_for_test(&mut told).await;
    let slot_final = timeout(WAIT, async {
        loop {
            if let (Some(id), None) = feed.collector().slot_ids(url).await {
                if id != slot_after_pass1 && host.sink().has_feed(row) {
                    break id;
                }
            }
            sleep(POLL).await;
        }
    })
    .await
    .expect("pass 2 opens fresh Events stream after downgrade");
    assert_ne!(slot_final, slot_before);
    feed.collector().stop().await;
}

#[tokio::test]
async fn an_event_of_a_replaced_worker_leaves_a_waiting_upgrade_to_its_successor() {
    let r = Replica::new();
    let url = "grpc://127.0.0.1:49075";
    let current = || {
        let registry = r.objects.registry();
        let id = registry.get_id_by_url(url).expect("the worker's id");
        (id, registry.get_by_url(url).expect("the worker"))
    };
    r.lay_grpc(url, Role::Single);
    let replaced = current();
    let row = r.lay_grpc(url, Role::Single);
    let successor = current();
    assert!(!Arc::ptr_eq(&replaced.1, &successor.1), "a new object");

    let (feed, host) = KvFeed::with_host(Arc::clone(&r.objects));
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(r.objects.registry()),
        Arc::new(LoadReaders::Blind),
        1,
        false,
        false,
    ));
    feed.set_loads_wanted(&monitor);
    let mut told = HashSet::new();
    feed.reconcile_for_test(&mut told, &mut JoinSet::new())
        .await;
    let loads = feed.collector().slot_ids(url).await.0;
    assert!(loads.is_some(), "the successor streams its loads");

    // Both registrations are still to be read when the reload asks for events.
    yaml(&r.generations, cache_aware_yaml()).expect("gen 1 cache_aware");
    feed.reconcile_signals_before_events_for_test(&mut told, vec![replaced, successor])
        .await;
    timeout(WAIT, async {
        while !host.sink().has_feed(row) {
            sleep(POLL).await;
        }
    })
    .await
    .expect("the successor's stream carries events");
    assert_ne!(feed.collector().slot_ids(url).await.0, loads);
    feed.collector().stop().await;
}

#[tokio::test]
async fn kv_feed_run_wakes_again_when_events_return_mid_reconcile_pass() {
    let r = Replica::new();
    let url_a = "grpc://127.0.0.1:49081";
    let url_b = "grpc://127.0.0.1:49082";
    let row_a = r.lay_grpc(url_a, Role::Single);
    let row_b = r.lay_grpc(url_b, Role::Single);
    yaml(&r.generations, cache_aware_yaml()).expect("gen 1 cache_aware");

    let (feed, host) = KvFeed::with_host(Arc::clone(&r.objects));
    let monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(r.objects.registry()),
        Arc::new(LoadReaders::Blind),
        1,
        false,
        false,
    ));
    feed.set_loads_wanted(&monitor);

    let (stop, stopped) = watch::channel(false);
    let both = async {
        tokio::join!(biased; feed.run(stopped), async {
            let slot_a = timeout(WAIT, async {
                loop {
                    if let (Some(id), None) = feed.collector().slot_ids(url_a).await {
                        if host.sink().has_feed(row_a) {
                            break id;
                        }
                    }
                    sleep(POLL).await;
                }
            })
            .await
            .expect("engine A opens events stream and sink feed");
            let slot_b = timeout(WAIT, async {
                loop {
                    if let (Some(id), None) = feed.collector().slot_ids(url_b).await {
                        if host.sink().has_feed(row_b) {
                            break id;
                        }
                    }
                    sleep(POLL).await;
                }
            })
            .await
            .expect("engine B opens events stream and sink feed");

            // Park both engines mid-pass after take_signals_reset() ran.
            let permits = SINK_REMOVAL_PERMITS
                .acquire_many(MAX_CONCURRENT_SINK_REMOVALS as u32)
                .await
                .expect("removal permits");
            yaml(&r.generations, LEAST_LOAD).expect("gen 2 least_load");

            timeout(WAIT, async {
                loop {
                    if feed.collector().slot_ids(url_a).await == (None, Some(slot_a))
                        && feed.collector().slot_ids(url_b).await == (None, Some(slot_b))
                    {
                        break;
                    }
                    sleep(POLL).await;
                }
            })
            .await
            .expect("neither engine's Events -> Loads teardown waits for the other's");

            yaml(&r.generations, cache_aware_yaml()).expect("gen 3 cache_aware");
            drop(permits);

            // Automatic second signals.changed() wake must return both engines to fresh Events slots.
            timeout(WAIT, async {
                loop {
                    let cur_a = feed.collector().slot_ids(url_a).await;
                    let cur_b = feed.collector().slot_ids(url_b).await;
                    if let ((Some(new_a), None), (Some(new_b), None)) = (cur_a, cur_b) {
                        if new_a != slot_a
                            && new_b != slot_b
                            && host.sink().has_feed(row_a)
                            && host.sink().has_feed(row_b)
                        {
                            break;
                        }
                    }
                    sleep(POLL).await;
                }
            })
            .await
            .expect("both engines recover onto fresh Events slots after mid-pass wake");
            stop.send_replace(true);
        });
    };
    timeout(WAIT * 3, both)
        .await
        .expect("mid-pass wake recovery test finishes");
}

#[test]
fn restate_stops_on_first_refusal_preserving_committed_resets_and_not_enabling_rank_zero() {
    let r = Replica::new();
    yaml(&r.generations, pd_pair_yaml("least_load", "cache_aware"))
        .expect("apply pd-pair decode cache_aware");

    let prefill_url = "grpc://10.90.8.1:9000";
    let prefill_id = r.lay(
        WorkerFacts {
            key: prefill_url.to_owned(),
            engine: prefill_url.to_owned(),
            role: Role::Prefill,
            models: vec![MODEL.to_owned()],
            wire_modes: WireModes::GRPC,
            signals: Signals {
                events: true,
                ..Signals::default()
            },
            ..WorkerFacts::default()
        },
        discovery(prefill_url),
    );
    let prefill_oid = r
        .objects
        .registry()
        .get_id_by_url(prefill_url)
        .expect("prefill oid");
    let decode_engine = "grpc://10.90.8.2:9000";
    let d0 = r.lay_dp_rank(decode_engine, 0, Role::Decode);
    let d1 = r.lay_dp_rank(decode_engine, 1, Role::Decode);
    let d0_url = rank_url(decode_engine, 0);
    let d1_url = rank_url(decode_engine, 1);
    assert!(r.tables.lane_metrics().contains_key(&prefill_id));
    assert!(!r.tables.lane_metrics().contains_key(&d0));
    assert!(!r.tables.lane_metrics().contains_key(&d1));

    let mut signals = r.objects.subscribe_event_signals();
    let _ = r.objects.take_signals_reset();

    // Call 0 commits prefill disable; call 1 refuses decode rank 1; call 2+ would return true.
    let calls = AtomicUsize::new(0);
    let moved = r.objects.turn(|| {
        r.objects
            .restate_event_signals_locked(&r.store, Some(TERM), &|| {
                calls.fetch_add(1, Ordering::SeqCst) != 1
            })
    });
    assert!(
        !r.asks(&d0_url) && !r.tables.lane_metrics().contains_key(&d0),
        "rank 0 must not be enabled after rank 1 is refused"
    );
    assert!(!r.asks(&d1_url) && !r.tables.lane_metrics().contains_key(&d1));
    assert_eq!(moved, 1);
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    assert!(!r.asks(prefill_url) && !r.tables.lane_metrics().contains_key(&prefill_id));
    assert!(
        signals.has_changed().expect("watch open"),
        "committed prefill disable must still notify signals_changed"
    );
    assert_eq!(
        r.objects.take_signals_reset(),
        HashSet::from([prefill_oid]),
        "committed rank-0 disable must preserve its signals_reset entry"
    );

    // Refusal on the very first row (rank 1 returns false, then true) leaves both ranks off.
    let _ = signals.borrow_and_update();
    let first_calls = AtomicUsize::new(0);
    let moved_none = r.objects.turn(|| {
        r.objects
            .restate_event_signals_locked(&r.store, Some(TERM), &|| {
                first_calls.fetch_add(1, Ordering::SeqCst) != 0
            })
    });
    assert_eq!(moved_none, 0);
    assert_eq!(first_calls.load(Ordering::SeqCst), 1);
    assert!(!r.asks(&d0_url) && !r.asks(&d1_url));
    assert!(!r.tables.lane_metrics().contains_key(&d0));
    assert!(!r.tables.lane_metrics().contains_key(&d1));
    assert!(!signals.has_changed().expect("watch open"));
    assert!(r.objects.take_signals_reset().is_empty());

    // Accepting the first decode write and refusing the second must enable only rank 1.
    let order_calls = AtomicUsize::new(0);
    let moved_upper = r.objects.turn(|| {
        r.objects
            .restate_event_signals_locked(&r.store, Some(TERM), &|| {
                order_calls.fetch_add(1, Ordering::SeqCst) == 0
            })
    });
    assert_eq!(moved_upper, 1);
    assert_eq!(order_calls.load(Ordering::SeqCst), 2);
    assert!(
        r.asks(&d1_url) && r.tables.lane_metrics().contains_key(&d1),
        "upper rank 1 must be enabled ahead of rank 0"
    );
    assert!(
        !r.asks(&d0_url) && !r.tables.lane_metrics().contains_key(&d0),
        "rank 0 must remain off when the second decode write is refused"
    );
    assert!(signals.has_changed().expect("watch open"));
    assert!(r.objects.take_signals_reset().is_empty());

    // Once leadership is steady, retry enables the remaining rank 0 and both accept snapshots.
    let _ = signals.borrow_and_update();
    let moved_retry = r.objects.turn(|| {
        r.objects
            .restate_event_signals_locked(&r.store, Some(TERM), &|| true)
    });
    assert_eq!(moved_retry, 1);
    assert!(r.asks(&d1_url) && r.asks(&d0_url));
    assert!(r.tables.lane_metrics().contains_key(&d1));
    assert!(r.tables.lane_metrics().contains_key(&d0));
    assert!(signals.has_changed().expect("watch open"));
    assert_eq!(
        r.snapshot(decode_engine),
        [BatchOutcome::Applied, BatchOutcome::Applied]
    );
}
