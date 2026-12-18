use smg_worker::{
    health::port::{HealthSink, ProbeAnswer},
    worker::WorkerStatus as ObjectStatus,
};
use tokio::{net::TcpListener, sync::oneshot, task::JoinSet};

use super::*;
use crate::{
    document::spec::OVERLOAD_WAITING_REQUESTS,
    engine::view::WireModes,
    service::controller::Config,
    store::{HealthPolicy, HealthWrite, Overload, Registrant, WorkerFacts, WorkerStatus},
};

impl WorkerObjects {
    /// [`Self::stating`] the default thresholds of a start, for a case that
    /// sets no others.
    pub(in crate::service::controller) fn new(store: Arc<MemoryStore>) -> Self {
        Self::stating(store, Config::DEFAULT_WORKER_OVERLOAD, FoundDial::default())
    }

    /// The holder, for a case that reads what stands.
    pub(in crate::service::controller) fn objects(&self) -> &Objects<Members> {
        &self.objects
    }
}

const URL: &str = "http://w:8000";

fn facts(incarnation: u64, dp_size: u16) -> WorkerFacts {
    WorkerFacts {
        key: URL.to_string(),
        engine: URL.to_string(),
        incarnation,
        models: vec!["m".to_string()],
        dp_size,
        ..WorkerFacts::default()
    }
}

/// A replica's store and its worker objects.
fn replica() -> (Arc<MemoryStore>, WorkerObjects) {
    let store = Arc::new(MemoryStore::default());
    let workers = WorkerObjects::new(Arc::clone(&store));
    (store, workers)
}

/// Lay `facts` through the holder, as a registration call lays them.
fn register(store: &MemoryStore, workers: &WorkerObjects, facts: WorkerFacts) {
    let change = workers.objects().upsert(store, facts, Registrant::Control);
    assert!(change.is_some(), "the store took the registration");
}

/// The indexes a replica's worker objects hand its store lend the trees
/// of sent prefixes its holder was handed: the ones the holder tells a
/// row that leaves. The engine is lent a model's tree for a single
/// request, and none for a side's phase.
#[test]
fn the_replicas_indexes_lend_the_trees_its_holder_tells() {
    use crate::engine::Phase;

    let (_store, workers) = replica();
    let indexes = workers.cache_indexes();
    let lent = indexes.token_tree("m", Phase::Single).expect("a tree");
    let told = workers
        .objects()
        .sent_trees()
        .expect("the holder keeps trees");
    assert!(Arc::ptr_eq(&lent, &told.token_tree("m")));
    assert!(indexes.token_tree("m", Phase::Decode).is_none());
}

/// A replica's object states its row's overload thresholds, each over
/// the program's default, which its start states. The start's own
/// default is the worker crate's two numbers, and the count is the
/// document's. Its usage is the 64-bit 0.8 an engine reports. A start
/// that states its own two has them stated by the object of a row that
/// names none, and a row's own count stands over the start's as over
/// the default. A signal a start states none for has no default: the
/// object of a row that names none for it states none.
#[test]
fn an_object_states_its_rows_thresholds_over_the_programs_default() {
    const STRICT: &str = "http://strict:8000";
    let defaults = OverloadThresholds {
        waiting_requests: Some(8),
        token_usage: Some(0.8),
    };
    assert_eq!(Config::DEFAULT_WORKER_OVERLOAD, defaults);
    assert_eq!(OVERLOAD_WAITING_REQUESTS, 8);

    let started = OverloadThresholds {
        waiting_requests: Some(4),
        token_usage: Some(0.625),
    };
    let count_alone = OverloadThresholds {
        token_usage: None,
        ..started
    };
    let usage_alone = OverloadThresholds {
        waiting_requests: None,
        ..started
    };
    let neither = OverloadThresholds::default();
    assert_eq!(
        (neither.waiting_requests, neither.token_usage),
        (None, None)
    );
    for start in [defaults, started, count_alone, usage_alone, neither] {
        let store = Arc::new(MemoryStore::default());
        let workers = WorkerObjects::stating(Arc::clone(&store), start, FoundDial::default());
        register(&store, &workers, facts(1, 1));
        let strict = WorkerFacts {
            key: STRICT.to_string(),
            engine: STRICT.to_string(),
            overload: Overload {
                kv_usage_permille: None,
                waiting_requests: Some(2),
            },
            ..facts(1, 1)
        };
        register(&store, &workers, strict);
        let stated = |url: &str| {
            let registry = workers.objects().registry();
            let object = registry.get_by_url(url).expect("the row's object");
            object.metadata().overload
        };
        assert_eq!(stated(URL), start);
        let own = OverloadThresholds {
            waiting_requests: Some(2),
            ..start
        };
        assert_eq!(stated(STRICT), own);
    }
}

/// Two moves in a row end with the table at the object's newest
/// status. The second move stands on the object until its tell: the
/// replica's holder copies no status of its store's table back onto
/// an object. With such a copy the second move is lost: the object
/// goes back to the first status, and its tell finds nothing to tell.
#[test]
fn two_moves_in_a_row_end_with_the_table_at_the_objects_newest_status() {
    let (store, workers) = replica();
    let holder = workers.objects();
    // A row each probe moves.
    let stated = WorkerFacts {
        health: HealthPolicy {
            failure_threshold: 1,
            success_threshold: 1,
            ..HealthPolicy::default()
        },
        ..facts(1, 1)
    };
    let change = holder.upsert(&store, stated, Registrant::Control);
    let row = change.expect("registered").id();
    let id = holder.object(row).expect("the object");
    let registry = holder.registry().as_ref();
    let object = || registry.get(&id).expect("it stands");
    let revision = object().revision();
    // One probe, judged by the registry's own state machine as the
    // health adapter hands it on: the object alone moves.
    let probe = |passed: bool| {
        HealthSink::probe_outcome(registry, &id, passed, revision, object().status())
    };
    let tell = |moved: ProbeAnswer| {
        let ProbeAnswer::Moved { old, new } = moved else {
            panic!("the probe moved nothing: {moved:?}");
        };
        holder.tell_status(&store, &id, revision, (old, new), &|| true)
    };
    let table = || holder.told_row(&store, row).map(|row| row.status);
    let statuses = || (table(), object().status());
    // The first move, told.
    assert!(tell(probe(true)).moved().is_some());
    let ready = (Some(WorkerStatus::Ready), ObjectStatus::Ready);
    assert_eq!(statuses(), ready);
    // The second move stands on the object, and its tell has not run.
    let second = probe(false);
    let trails = (Some(WorkerStatus::Ready), ObjectStatus::NotReady);
    assert_eq!(statuses(), trails, "the table trails until the tell");
    let told = HealthWrite::Moved {
        from: WorkerStatus::Ready,
        to: WorkerStatus::NotReady,
    };
    assert_eq!(tell(second), told);
    let down = (Some(WorkerStatus::NotReady), ObjectStatus::NotReady);
    assert_eq!(statuses(), down);
}

/// A mock engine that serves `model` behind a port of its own: its
/// address, what stops it and its task.
///
/// The engine starts from fresh overrides. The mock worker keeps what a
/// case told an engine to answer under the engine's port, for the life of
/// the process, and the system hands a port out again. An engine that took
/// the overrides that stand would answer as a finished engine of another
/// case was told to: with no model info, where that case left it so. A case
/// that asks the port's overrides behind this call is handed these.
pub(crate) async fn engine(model: &str) -> (String, oneshot::Sender<()>, JoinSet<()>) {
    engine_asking(model, None).await
}

/// [`engine`] for an engine whose every gRPC call, health included, must
/// carry `key` as `authorization: Bearer KEY`, where `key` is set.
pub(crate) async fn engine_asking(
    model: &str,
    key: Option<&str>,
) -> (String, oneshot::Sender<()>, JoinSet<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("a port");
    let addr = listener.local_addr().expect("the port's address");
    mock_worker::overrides::fresh_for_port(addr.port());
    let config = mock_worker::config::Config {
        grpc_base_port: addr.port(),
        grpc_count: 1,
        grpc_dp_size: 1,
        grpc_wire: mock_worker::config::SchedulerWire::Vllm,
        loads_like: mock_worker::engine::LoadsLike::Vllm,
        realistic: true,
        model_id: model.to_string(),
        grpc_api_key: key.map(|key| mock_worker::config::ApiKey(key.to_owned())),
        ..mock_worker::config::Config::default()
    };
    let (stop, stopped) = oneshot::channel::<()>();
    let mut task = JoinSet::new();
    task.spawn(mock_worker::grpc::serve_with_listener_until(
        Arc::new(config),
        listener,
        async move {
            let _ = stopped.await;
        },
    ));
    (format!("http://{addr}"), stop, task)
}

/// The facts of a gRPC worker under `key` whose engine answers at
/// `engine`.
fn grpc_worker(key: &str, engine: &str) -> WorkerFacts {
    WorkerFacts {
        key: key.to_string(),
        engine: engine.to_string(),
        incarnation: 1,
        models: vec!["m".to_string()],
        dp_size: 1,
        wire_modes: WireModes::GRPC,
        engine_kind: "vllm".to_string(),
        ..WorkerFacts::default()
    }
}

/// A row of a gRPC worker builds an object that reaches its engine. The
/// holder hands each object the gRPC connector, and the object's own
/// connection reads the engine's health, its model's labels and its load.
#[tokio::test]
async fn a_rows_object_reaches_its_engine_over_the_controllers_connector() {
    let (url, stop, _engine) = engine("served").await;
    let (store, workers) = replica();
    register(&store, &workers, grpc_worker(&url, &url));
    let registry = workers.objects().registry();
    let object = registry.get_by_url(&url).expect("the row's object");
    let connection = object
        .engine_connection()
        .await
        .expect("a connect")
        .expect("a gRPC worker's connection");
    assert!(connection.health_check().await.expect("a verdict"));
    let labels = connection.model_labels().await.expect("the labels");
    assert!(labels.values().any(|value| value == "served"), "{labels:?}");
    let loads = connection.get_loads().await.expect("a load answer");
    assert_eq!(loads.dp_rank_count, 1);

    drop(stop);
}

/// A row whose engine's address moved reads the new engine. The row
/// keeps its key, so its object is replaced in place, and the replacement
/// connects for itself: the standing object's connection is the old
/// engine's.
#[tokio::test]
async fn a_row_whose_engine_moved_reads_the_new_engine() {
    const KEY: &str = "http://worker:8000";
    let (first, _stop_first, _first_engine) = engine("first").await;
    let (second, _stop_second, _second_engine) = engine("second").await;
    let (store, workers) = replica();
    let registry = workers.objects().registry();
    // The model the engine behind the row's object says it serves.
    let served = || async {
        let object = registry.get_by_url(KEY).expect("the row's object");
        let connection = object
            .engine_connection()
            .await
            .expect("a connect")
            .expect("a gRPC worker's connection");
        connection.model_labels().await.expect("the labels")
    };

    register(&store, &workers, grpc_worker(KEY, &first));
    let labels = served().await;
    assert!(labels.values().any(|value| value == "first"), "{labels:?}");

    register(&store, &workers, grpc_worker(KEY, &second));
    let labels = served().await;
    assert!(labels.values().any(|value| value == "second"), "{labels:?}");
}

/// The replica dials every row that dials over HTTP with one client of
/// its own, which the first such row's lay builds: a row a control call
/// wrote and a row its discovery made, where the start gave no client
/// identity and no CA, hold the same one. So no object builds a client of
/// its own at its first poll. A gRPC row's object holds none.
#[test]
fn the_replicas_http_rows_hold_one_client_from_their_lay() {
    use crate::worker_host::DISCOVERY;

    const SECOND: &str = "http://second:8000";
    const FOUND: &str = "http://found:8000";
    const GRPC: &str = "http://grpc:8000";
    let (store, workers) = replica();
    let at = |key: &str| WorkerFacts {
        key: key.to_string(),
        engine: key.to_string(),
        ..facts(1, 1)
    };
    register(&store, &workers, facts(1, 1));
    register(&store, &workers, at(SECOND));
    let found = Registrant::provider(DISCOVERY, FOUND).expect("a whole maker");
    let change = workers.objects().upsert(&store, at(FOUND), found);
    assert!(change.is_some(), "the store took the found row");
    register(&store, &workers, grpc_worker(GRPC, GRPC));
    let held = |url: &str| {
        let registry = workers.objects().registry();
        let object = registry.get_by_url(url).expect("the row's object");
        object.http_client_handle_if_initialized()
    };
    let first = held(URL).expect("a client from the row's lay");
    for url in [SECOND, FOUND] {
        let other = held(url).expect("a client from the row's lay");
        assert!(Arc::ptr_eq(&first, &other), "{url}: the replica's one");
    }
    assert!(held(GRPC).is_none(), "a gRPC row's object");
}

/// A row the replica's discovery made keeps the start's found client where
/// the start gave one. A row a control call wrote takes the replica's own,
/// which the found clients are not: what the start gave for the workers
/// its discovery finds reaches no other worker.
#[test]
fn a_found_row_keeps_the_starts_found_client_beside_the_replicas_own() {
    use smg_worker::worker::HttpPoolConfig;

    use crate::worker_host::DISCOVERY;

    const FOUND: &str = "http://found:8000";
    let store = Arc::new(MemoryStore::default());
    let theirs = Arc::new(http_clients(None, Vec::new()));
    let found = FoundDial {
        clients: Some(Arc::clone(&theirs)),
        ..FoundDial::default()
    };
    let start = Config::DEFAULT_WORKER_OVERLOAD;
    let workers = WorkerObjects::stating(Arc::clone(&store), start, found);
    register(&store, &workers, facts(1, 1));
    let stated = WorkerFacts {
        key: FOUND.to_string(),
        engine: FOUND.to_string(),
        ..facts(1, 1)
    };
    let maker = Registrant::provider(DISCOVERY, FOUND).expect("a whole maker");
    let change = workers.objects().upsert(&store, stated, maker);
    assert!(change.is_some(), "the store took the found row");
    let held = |url: &str| {
        let registry = workers.objects().registry();
        let object = registry.get_by_url(url).expect("the row's object");
        let client = object.http_client_handle_if_initialized();
        client.expect("a client from the row's lay")
    };
    let found_client = theirs.get(&HttpPoolConfig::default(), false);
    let found_client = found_client.expect("the found clients build one");
    assert!(Arc::ptr_eq(&held(FOUND), &found_client), "the found row");
    assert!(!Arc::ptr_eq(&held(URL), &found_client), "a control call's");
}

/// The replica's clients let a pooled connection idle for
/// [`POOL_IDLE_TIMEOUT_SECS`] and no longer, as the worker crate's own
/// client does: the client a default pool takes is the one of a pool that
/// states that timeout, and not the one of a pool that states none. So a
/// worker that left keeps no connection in the pool the workers that stay
/// share. The found clients come from the same maker.
#[test]
fn the_replicas_clients_end_a_connection_that_idles() {
    use smg_worker::worker::HttpPoolConfig;

    assert_eq!(POOL_IDLE_TIMEOUT_SECS, 90);
    let clients = http_clients(None, Vec::new());
    let of = |idle: Option<u64>| {
        let pool = HttpPoolConfig {
            pool_idle_timeout_secs: idle,
            ..HttpPoolConfig::default()
        };
        clients.get(&pool, false).expect("the clients build one")
    };
    let own = of(None);
    assert!(Arc::ptr_eq(&own, &of(Some(POOL_IDLE_TIMEOUT_SECS))));
    assert!(
        !Arc::ptr_eq(&own, &of(Some(0))),
        "a pool with no idle bound"
    );
}
