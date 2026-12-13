use std::sync::{
    atomic::{AtomicUsize, Ordering as AtomicOrdering},
    Mutex,
};

use axum::http::{header::RETRY_AFTER, StatusCode};
use futures::future::join_all;
use metrics_exporter_prometheus::PrometheusBuilder;
use openai_protocol::model_card::ModelCard;
use smg_worker::{
    identity::basic::{ConnectionMode, RuntimeType, WorkerType},
    test_support::{no_health_check, ScriptedAnswers},
};

use super::*;
use crate::{
    middleware::test_support::json_of,
    routers::{
        common::retry::is_retryable_response,
        error::{extract_error_code_from_response, HEADER_X_SMG_ERROR_CODE},
        grpc::backend_client::BasicWorkerBuilder,
    },
};

async fn admit_alone(
    decode: &Arc<dyn Worker>,
    rooms: usize,
) -> Result<Option<PdAdmissionGuard>, Response> {
    let alone = || {
        decode
            .max_running_requests()
            .map(|window| (rooms, usize::from(window)))
    };
    admit_decode(decode, alone, "m", rooms).await
}

fn decode_worker(url: &str, window: Option<u16>) -> Arc<dyn Worker> {
    let mut labels = std::collections::HashMap::new();
    if let Some(window) = window {
        labels.insert("max_running_requests".to_string(), window.to_string());
    }
    Arc::new(
        BasicWorkerBuilder::new(url)
            .model(ModelCard::new("m"))
            .worker_type(WorkerType::Decode)
            .connection_mode(ConnectionMode::Grpc)
            .labels(labels)
            .health_config(no_health_check())
            .build(),
    )
}

#[tokio::test(start_paused = true)]
async fn an_old_decode_handle_sees_the_first_window_and_its_later_changes() {
    let old = decode_worker("grpc://127.0.0.1:9931", None);
    assert!(has_free_room(old.as_ref()));
    assert!(matches!(try_admit_decode(&old, 1), Tried::Claimed(_)));
    let one = decode_worker(old.url(), Some(1));
    assert!(one.inherit_shared_state_from(old.as_ref()));
    let held = admit_decode(&one, || None, "m", 1)
        .await
        .expect("first")
        .expect("one room");
    assert!(!has_free_room(old.as_ref()));
    assert!(matches!(try_admit_decode(&old, 1), Tried::Full));
    let mut waiting = std::pin::pin!(admit_decode(&old, || None, "m", 1));
    assert!(futures::poll!(&mut waiting).is_pending());

    let two = decode_worker(old.url(), Some(2));
    assert!(two.inherit_shared_state_from(one.as_ref()));
    let granted = waiting.await.expect("waiter").expect("second room");
    assert_eq!(two.pd_admitted(), 2);
    let mut queued = std::pin::pin!(admit_decode(&old, || None, "m", 1));
    assert!(futures::poll!(&mut queued).is_pending());
    let open = decode_worker(old.url(), None);
    assert!(open.inherit_shared_state_from(two.as_ref()));
    let counted = queued.await.expect("no limit").expect("counted");
    assert_eq!(open.pd_admitted(), 3);
    assert_eq!(open.pd_waiting_rooms(), 0);
    assert!(matches!(try_admit_decode(&one, 1), Tried::Claimed(_)));
    assert!(admit_decode(&two, || None, "m", 3)
        .await
        .expect("open")
        .is_some());
    drop((held, granted, counted));
    assert_eq!(open.pd_admitted(), 0);
}

#[tokio::test(start_paused = true)]
async fn a_dispatch_out_before_the_first_window_counts_against_it() {
    let open = decode_worker("grpc://127.0.0.1:9932", None);
    let early = admit_decode(&open, || None, "m", 1)
        .await
        .expect("no limit")
        .expect("counted");
    let one = decode_worker(open.url(), Some(1));
    assert!(one.inherit_shared_state_from(open.as_ref()));
    assert!(matches!(try_admit_decode(&one, 1), Tried::Full));
    drop(early);
    assert!(matches!(try_admit_decode(&one, 1), Tried::Claimed(_)));
}

#[tokio::test(start_paused = true)]
async fn a_queued_claim_obeys_a_smaller_running_window_after_replacement() {
    let old = decode_worker("grpc://127.0.0.1:9930", Some(8));
    let claim = |rooms| admit_decode(&old, || None, "m", rooms);
    let first = claim(1).await.expect("first").expect("one room");
    let batch = claim(6).await.expect("batch").expect("six rooms");
    let held = claim(1).await.expect("last").expect("one room");
    let mut waiting = std::pin::pin!(claim(1));
    assert!(futures::poll!(&mut waiting).is_pending());

    let new = decode_worker(old.url(), Some(2));
    assert!(new.inherit_shared_state_from(old.as_ref()));
    drop(first);
    assert!(futures::poll!(&mut waiting).is_pending());
    assert_eq!(new.pd_admitted(), 7);
    drop(batch);
    let granted = waiting.await.expect("waiter").expect("one room");
    assert_eq!(new.pd_admitted(), 2);
    assert!(matches!(try_admit_decode(&old, 1), Tried::Full));
    drop((held, granted));
    assert_eq!(new.pd_admitted(), 0);
}

#[tokio::test(start_paused = true)]
async fn a_queued_batch_sheds_as_soon_as_it_outgrows_the_running_window() {
    use std::task::Poll;

    let old = decode_worker("grpc://127.0.0.1:9932", Some(4));
    let held = admit_decode(&old, || None, "m", 4)
        .await
        .expect("four rooms");
    let mut ahead = std::pin::pin!(admit_decode(&old, || None, "m", 1));
    assert!(futures::poll!(&mut ahead).is_pending());
    let mut waiting = std::pin::pin!(admit_decode(&old, || None, "m", 3));
    assert!(futures::poll!(&mut waiting).is_pending());

    let new = decode_worker(old.url(), Some(2));
    assert!(new.inherit_shared_state_from(old.as_ref()));
    let Poll::Ready(Err(response)) = futures::poll!(&mut waiting) else {
        panic!("the batch cannot fit even after all claims return");
    };
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(new.pd_waiting_rooms(), 1);
    assert_eq!(new.pd_admitted(), 4);
    drop(held);
    assert!(ahead.await.expect("the narrow request fits").is_some());
}

fn window_report(
    runtime: RuntimeType,
    mode: ConnectionMode,
    first: Option<u16>,
    ranks: i32,
) -> ScriptedAnswers {
    use prost_types::{value::Kind, Struct, Value};
    use smg_grpc_client::{engine_labels::ServerInfo, sglang_proto, tokenspeed_proto, vllm_proto};

    let count = i32::from(first.unwrap_or(0));
    let field = |name: &str, value: i32| Struct {
        fields: [(
            name.to_owned(),
            Value {
                kind: Some(Kind::NumberValue(f64::from(value))),
            },
        )]
        .into(),
    };
    let labels = match (mode, runtime) {
        (ConnectionMode::Grpc, RuntimeType::Sglang | RuntimeType::Unspecified) => {
            ServerInfo::Sglang(Box::new(sglang_proto::GetServerInfoResponse {
                server_args: Some(field("dp_size", ranks)),
                scheduler_info: Some(field("max_running_requests", count)),
                ..Default::default()
            }))
            .to_labels()
        }
        (ConnectionMode::Grpc, RuntimeType::TokenSpeed) => {
            ServerInfo::TokenSpeed(Box::new(tokenspeed_proto::GetServerInfoResponse {
                server_args: Some(field("data_parallel_size", ranks)),
                scheduler_info: Some(field("max_running_requests", count)),
                ..Default::default()
            }))
            .to_labels()
        }
        (ConnectionMode::Grpc, RuntimeType::Vllm) => {
            ServerInfo::Vllm(Box::new(vllm_proto::GetServerInfoResponse {
                data_parallel_size: ranks,
                max_num_seqs: count,
                ..Default::default()
            }))
            .to_labels()
        }
        _ => [
            ("max_running_requests".to_owned(), count.to_string()),
            ("dp_size".to_owned(), ranks.to_string()),
        ]
        .into(),
    };
    let fields: Vec<_> = labels
        .iter()
        .map(|(key, value)| (key.as_str(), value.as_str()))
        .collect();
    ScriptedAnswers::reporting(Ok(&fields))
}

#[tokio::test]
async fn the_running_window_follows_registration_and_loads_on_every_wire() {
    use axum::{routing::get, Json, Router};
    use smg_worker::{
        common_proto::EngineLoad,
        connection::engine::HealthAnswer,
        health::manager::{WorkerManager, WorkerManagerConfig},
        identity::basic::RunningWindow,
        registry::event::WorkerEvent,
        settings::UnhealthyRemovalScope,
        test_support::{LoadReaders, WorkerMonitor, WorkerRegistry},
        worker::{HealthCheckConfig, WorkerStatus},
    };
    use tokio::{net::TcpListener, sync::watch, time::timeout};

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("listen");
    let http = format!("http://{}", listener.local_addr().expect("address"));
    let (reply, info) = watch::channel(serde_json::Value::Null);
    let app = Router::new()
        .route("/health", get(|| async { StatusCode::OK }))
        .route(
            "/server_info",
            get(move || async move { Json(info.borrow().clone()) }),
        );
    let cases = async {
        for runtime in [
            RuntimeType::Unspecified,
            RuntimeType::Sglang,
            RuntimeType::Vllm,
            RuntimeType::Trtllm,
            RuntimeType::Mlx,
            RuntimeType::TokenSpeed,
            RuntimeType::Generic,
            RuntimeType::External,
        ] {
            for (mode, url) in [
                (ConnectionMode::Http, http.as_str()),
                (ConnectionMode::Grpc, "grpc://a:9000"),
                (ConnectionMode::Zmq, "tcp://a:9000"),
            ] {
                for (first, ranks, later, expected) in [
                    (Some(8), 1, 3, Some(3)),
                    (None, 1, 4, Some(4)),
                    (Some(8), 2, 4, Some(4)),
                    (None, 1, 0, None),
                ] {
                    let case = format!("{runtime} {mode} {first:?} then {later}");
                    let key = if runtime == RuntimeType::Vllm {
                        "max_num_seqs"
                    } else {
                        "max_running_requests"
                    };
                    reply.send_replace(serde_json::json!({(key): first, "dp_size": ranks}));
                    let engine = window_report(runtime, mode, first, ranks);
                    engine.set_health(Ok(HealthAnswer {
                        healthy: true,
                        message: String::new(),
                    }));
                    let decode = || {
                        BasicWorkerBuilder::new(url)
                            .connection_mode(mode)
                            .runtime_type(runtime)
                            .worker_type(WorkerType::Decode)
                            .health_config(HealthCheckConfig {
                                success_threshold: 1,
                                ..Default::default()
                            })
                    };
                    let registry = Arc::new(WorkerRegistry::new());
                    let old: Arc<dyn Worker> = Arc::new(decode().build());
                    let id = registry.register(Arc::clone(&old)).expect("worker");
                    assert!(
                        matches!(try_admit_decode(&old, 1), Tried::Claimed(_)),
                        "{case}"
                    );
                    let worker: Arc<dyn Worker> =
                        Arc::new(decode().engine_connection(engine).build());
                    worker
                        .runtime_state()
                        .expect("runtime")
                        .request_engine_window();
                    assert!(registry.replace(&id, Arc::clone(&worker)), "{case}");
                    let state = worker.runtime_state().expect("shared runtime");
                    let mut events = registry.subscribe_events();
                    let config = WorkerManagerConfig {
                        default_check_interval_secs: 60,
                        remove_unhealthy: UnhealthyRemovalScope::Disabled,
                    };
                    let mut manager =
                        WorkerManager::start(Arc::clone(&registry), config.clone(), None);
                    let revision = worker.revision();
                    assert!(
                        matches!(
                            events.recv().await,
                            Ok(WorkerEvent::StatusChanged {
                                new_status: WorkerStatus::Ready,
                                ..
                            })
                        ),
                        "{case}"
                    );
                    manager.shutdown().await;
                    assert_eq!(admission_window(worker.as_ref()), first, "{case}");
                    assert_eq!(admission_window(old.as_ref()), first, "{case}");
                    assert_eq!(
                        state.engine_window(revision),
                        Some(worker.running_window()),
                        "{case}"
                    );
                    assert_eq!(
                        matches!(worker.running_window(), RunningWindow::Provisional(_)),
                        ranks > 1,
                        "{case}"
                    );
                    if mode == ConnectionMode::Http && first.is_none() && later > 0 {
                        reply.send_replace(serde_json::json!({(key): later}));
                        let mut retry = WorkerManager::start_with_sink_due(
                            Arc::clone(&registry),
                            registry.clone(),
                            config,
                            None,
                            |_| Some(Duration::ZERO),
                        );
                        while worker.running_window() == RunningWindow::Unreported {
                            tokio::task::yield_now().await;
                        }
                        retry.shutdown().await;
                        assert_eq!(admission_window(old.as_ref()), expected, "{case}");
                    }
                    let monitor = Arc::new(WorkerMonitor::new(
                        registry,
                        Arc::new(LoadReaders::Aware),
                        1,
                        false,
                        false,
                    ));
                    let push = |rank, limit| {
                        let load = EngineLoad {
                            max_running_requests: limit,
                            ..Default::default()
                        };
                        monitor.apply_pushed_load(&worker, rank, &load, Instant::now().into_std());
                    };
                    if ranks > 1 {
                        let (a, b) = match (runtime, mode) {
                            (RuntimeType::Trtllm, _) => (later / 2, later / 2),
                            (RuntimeType::TokenSpeed, ConnectionMode::Grpc) => (4, later / 2),
                            _ => (8, later),
                        };
                        push(0, a);
                        assert_eq!(admission_window(worker.as_ref()), first, "{case}");
                        assert!(
                            matches!(worker.running_window(), RunningWindow::Provisional(_)),
                            "{case}"
                        );
                        push(1, b);
                    } else {
                        push(0, later);
                    }
                    let window = RunningWindow::from(expected);
                    assert_eq!(state.engine_window(revision), Some(window), "{case}");
                    assert_eq!(worker.running_window(), window, "{case}");
                    assert_eq!(admission_window(worker.as_ref()), expected, "{case}");
                    assert_eq!(admission_window(old.as_ref()), expected, "{case}");
                    if let Some(limit) = expected {
                        let Tried::Claimed(_held) = try_admit_decode(&worker, usize::from(limit))
                        else {
                            panic!("{case} did not admit the window");
                        };
                        assert!(!has_free_room(old.as_ref()), "{case}");
                        assert!(matches!(try_admit_decode(&old, 1), Tried::Full), "{case}");
                        let mut next = std::pin::pin!(admit_decode(&old, || None, "m", 1));
                        assert!(futures::poll!(&mut next).is_pending(), "{case}");
                    } else {
                        assert!(has_free_room(worker.as_ref()), "{case}");
                        assert!(
                            matches!(try_admit_decode(&old, 1), Tried::Claimed(_)),
                            "{case}"
                        );
                    }
                }
            }
        }
    };
    tokio::select! {
        result = axum::serve(listener, app) => panic!("server stopped {result:?}"),
        result = timeout(Duration::from_secs(20), Box::pin(cases)) => result.expect("every engine answered"),
    }
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[tokio::test]
async fn a_called_registration_bounds_the_gateway_as_it_joins_changes_its_limit_leaves_and_returns()
{
    for (initial, ranks) in [(2, 1), (0, 1), (4, 2), (0, 2)] {
        Box::pin(register_and_dispatch(initial, ranks)).await;
    }
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
async fn register_and_dispatch(initial: u16, ranks: u16) {
    use axum::{routing::get, Json, Router};
    use serde_json::json;
    use smg_grand_central::service::{
        controller::{Controller, Scope, State},
        proto::{self, grand_central_client::GrandCentralClient},
    };
    use smg_worker::load::{
        capacity::{CapacitySource, CapacityTrackerSettings, WorkerCapacity},
        monitor::LEAST_POLL_INTERVAL,
    };
    use tokio::{
        net::TcpListener,
        sync::{oneshot, watch},
        time::timeout,
    };
    use tonic::{metadata::AsciiMetadataValue, Request};

    use crate::{
        app_context::{
            worker_follower_tests::{controller_config, loopback, MODEL},
            AppContext,
        },
        config::{RouterConfig, RoutingMode},
        workflow::worker_events::spawn_worker_event_reactions,
    };

    let listener = TcpListener::bind(loopback()).await.expect("a worker port");
    let url = format!(
        "http://{}",
        listener.local_addr().expect("the worker address")
    );
    let (report, window) = watch::channel(initial);
    let loads = window.clone();
    let engine = Router::new()
        .route("/health", get(|| async { StatusCode::OK }))
        .route(
            "/server_info",
            get(move || async move {
                let limit = if ranks == 1 {
                    *window.borrow()
                } else {
                    initial
                };
                Json(json!({"max_running_requests": limit, "dp_size": ranks}))
            }),
        )
        .route(
            "/v1/loads",
            get(move || async move {
                if ranks == 1 {
                    return Err(StatusCode::NOT_FOUND);
                }
                let limit = *loads.borrow();
                let first = initial.max(limit);
                let second = if limit == initial { 0 } else { limit };
                Ok(Json(json!({"dp_rank_count": ranks, "loads": [
                    {"dp_rank": 0, "max_running_requests": first},
                    {"dp_rank": 1, "max_running_requests": second}
                ]})))
            }),
        );
    let mut config = controller_config();
    config.load_poll_interval = LEAST_POLL_INTERVAL;
    let mut controller = Controller::bind(config).await.expect("the controller");
    for name in ["gateway", "control"] {
        controller.identity_as_told(name).expect("the listener");
    }
    let addresses = controller.addresses();
    let address = addresses.of(Scope::Gateway).expect("gateway listener");
    let control = addresses.of(Scope::Control).expect("control listener");
    let workers = controller.workers();
    let mut readiness = controller.readiness();
    let (stop, stopped) = oneshot::channel::<()>();
    let served = controller.serve(async {
        let _ = stopped.await;
    });
    let gateway = async {
        let recorder = PrometheusBuilder::new().build_recorder();
        let _recording = metrics::set_default_local_recorder(&recorder);
        let scrape = recorder.handle();
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let config = RouterConfig {
            mode: RoutingMode::PrefillDecode {
                prefill_urls: Vec::new(),
                decode_urls: Vec::new(),
                prefill_policy: None,
                decode_policy: None,
            },
            grand_central: true,
            grand_central_address: Some(address.to_string()),
            disable_tokenizer_autoload: true,
            ..RouterConfig::default()
        };
        let app = Arc::new(
            AppContext::from_config(config, 60, None, None)
                .await
                .expect("the gateway"),
        );
        assert!(app.follows_controller());
        spawn_worker_event_reactions(&app);
        let registry = &app.worker_registry;
        let mut events = registry.subscribe_events();
        let mut client = GrandCentralClient::connect(format!("http://{control}"))
            .await
            .expect("the control listener accepts");
        let mut policy = proto::HealthPolicy::default();
        policy.success_threshold = 1;
        policy.check_interval_ms = 1000;
        let mut spec = proto::WorkerSpec::default();
        spec.url.clone_from(&url);
        spec.wire = proto::WireMode::Http as i32;
        spec.role = proto::Role::Decode as i32;
        spec.models = vec![MODEL.to_owned()];
        spec.health_policy = Some(policy);
        fn as_operator<T>(mut request: Request<T>) -> Request<T> {
            request.metadata_mut().insert(
                "x-smg-principal",
                AsciiMetadataValue::from_static("operator"),
            );
            request
        }
        let register = |spec| {
            let mut add = proto::RegisterWorkerRequest::default();
            add.spec = Some(spec);
            as_operator(Request::new(add))
        };
        client
            .register_worker(register(spec.clone()))
            .await
            .expect("the worker registers");

        let decode = loop {
            events.recv().await.expect("a worker event");
            if let Some(worker) = registry.get_by_url(&url).filter(|w| w.is_healthy()) {
                break worker;
            }
        };
        assert_eq!(decode.worker_type(), &WorkerType::Decode);
        let check_window = |expected| {
            let row = workers.read_row_under(&url).expect("registered row");
            assert_eq!(row.facts.max_running, expected);
            assert_eq!(decode.running_window().count(), expected);
        };
        check_window((initial > 0).then_some(u32::from(initial)));
        let capacity =
            WorkerCapacity::spawn(Arc::clone(registry), CapacityTrackerSettings::default());
        let announced = async |limit| {
            let label = format!("worker=\"{url}\"");
            let value = format!(" {limit}");
            while !scrape.render().lines().any(|line| {
                line.starts_with("smg_pd_admission_window{")
                    && line.contains(&label)
                    && line.ends_with(&value)
            }) {
                tokio::task::yield_now().await;
            }
        };
        if initial == 0 {
            assert_eq!(capacity.source(), CapacitySource::Mixed);
            assert!(has_free_room(decode.as_ref()));
            assert!(matches!(try_admit_decode(&decode, 1), Tried::Claimed(_)));
        } else {
            assert_eq!(capacity.current(), initial);
        }
        announced(initial).await;
        if initial != 2 {
            let mut updates = capacity.watch();
            report.send(2).expect("the engine still serves");
            assert_eq!(
                *updates.wait_for(|n| *n == 2).await.expect("a new capacity"),
                2
            );
            announced(2).await;
        }
        check_window(Some(2));
        assert_eq!(capacity.source(), CapacitySource::WorkerReported);
        assert_eq!(capacity.current(), 2);

        let claim = || admit_decode(&decode, || None, MODEL, 1);
        let first = claim().await.expect("first request").expect("one room");
        let second = claim().await.expect("second request").expect("one room");
        let mut third = std::pin::pin!(claim());
        assert!(futures::poll!(&mut third).is_pending());
        assert_eq!(decode.pd_admitted(), 2);
        assert_eq!(decode.pd_waiting_rooms(), 1);
        drop(first);
        let last = third.await.expect("third request").expect("the freed room");
        assert_eq!(decode.pd_admitted(), 2);
        assert_eq!(decode.pd_waiting_rooms(), 0);
        drop((second, last));
        assert_eq!(decode.pd_admitted(), 0);
        // It leaves and returns: first with a smaller limit of its own, then with the engine's.
        let mut updates = capacity.watch();
        report.send(3).expect("the engine still serves");
        let returns: &[(Option<&str>, u16)] = if ranks == 1 {
            &[(Some("1"), 1), (None, 3)]
        } else {
            &[]
        };
        for &(label, window) in returns {
            let row = workers.read_row_under(&url).expect("registered row");
            let mut leave = proto::DeregisterWorkerRequest::default();
            leave.worker_id = row.id.0;
            leave.revision = row.revision;
            client
                .deregister_worker(as_operator(Request::new(leave)))
                .await
                .expect("the worker leaves");
            while registry.get_by_url(&url).is_some()
                || capacity.source() == CapacitySource::WorkerReported
            {
                tokio::select! {
                    event = events.recv() => {
                        event.expect("a worker event");
                    }
                    changed = updates.changed() => changed.expect("the capacity watch"),
                }
            }
            let mut again = spec.clone();
            if let Some(label) = label {
                again
                    .labels
                    .insert("max_running_requests".into(), label.into());
            }
            client
                .register_worker(register(again))
                .await
                .expect("the worker registers again");
            updates
                .wait_for(|n| *n == window)
                .await
                .expect("the new capacity");
            let decode = loop {
                if let Some(worker) = registry.get_by_url(&url).filter(|w| w.is_healthy()) {
                    break worker;
                }
                events.recv().await.expect("a worker event");
            };
            assert_eq!(decode.running_window().count(), Some(u32::from(window)));
            let mut held = Vec::new();
            for _ in 0..window {
                let claim = admit_decode(&decode, || None, MODEL, 1)
                    .await
                    .expect("request");
                held.push(claim.expect("a room"));
            }
            assert!(matches!(try_admit_decode(&decode, 1), Tried::Full));
        }
        stop.send(()).expect("the controller still serves");
    };
    let (served, followed) = tokio::select! {
        result = axum::serve(listener, engine) => panic!("engine stopped {result:?}"),
        result = async { tokio::join!(served, timeout(Duration::from_secs(20), Box::pin(gateway))) } => result,
    };
    followed.expect("the gateway follows the worker");
    served.expect("the controller stops");
}

/// One try with no wait claims a free room and holds nothing where the
/// window is full. It yields to an older place that is in line for the
/// room, so a dispatch that would move here passes no waiting request.
/// Where no window is reported the gate counts the rooms without a bound.
#[test]
fn one_try_claims_now_or_holds_nothing() {
    let decode = decode_worker("grpc://one-try:9000", Some(1));
    let Tried::Claimed(claim) = try_admit_decode(&decode, 1) else {
        panic!("a free room is claimed");
    };
    assert_eq!(decode.pd_admitted(), 1);
    assert!(matches!(try_admit_decode(&decode, 1), Tried::Full));
    assert_eq!(decode.pd_waiting_rooms(), 0, "the try left its place");

    // A request waits for the room, and the room frees: the try yields.
    let waiting = decode.pd_enqueue(1);
    drop(claim);
    assert_eq!(decode.pd_admitted(), 0);
    assert!(matches!(try_admit_decode(&decode, 1), Tried::Full));
    assert_eq!(decode.pd_admitted(), 0);
    decode.pd_dequeue(waiting);
    assert!(matches!(try_admit_decode(&decode, 1), Tried::Claimed(_)));
    assert_eq!(
        decode.pd_admitted(),
        0,
        "a claim dropped gives its room back"
    );

    let open = decode_worker("grpc://no-window:9000", None);
    assert!(matches!(try_admit_decode(&open, 1), Tried::Claimed(_)));
}

/// The selection's read of the gate: a worker without a window always
/// has a room (the gate abstains there); with one, the rooms claimed and
/// the rooms the waiting places need both take from it.
#[tokio::test]
async fn a_free_room_is_one_no_claim_and_no_waiting_place_has_taken() {
    assert!(has_free_room(
        decode_worker("grpc://127.0.0.1:9910", None).as_ref()
    ));
    let decode = decode_worker("grpc://127.0.0.1:9911", Some(2));
    assert!(has_free_room(decode.as_ref()));
    let first = admit_alone(&decode, 1)
        .await
        .expect("no shed")
        .expect("a claim");
    assert!(has_free_room(decode.as_ref()), "one of two rooms is free");
    let place = decode.pd_enqueue(1);
    assert!(
        !has_free_room(decode.as_ref()),
        "the free room is spoken for by the waiting place"
    );
    decode.pd_dequeue(place);
    assert!(has_free_room(decode.as_ref()), "the place gave it back");
    let second = admit_alone(&decode, 1)
        .await
        .expect("no shed")
        .expect("a claim");
    assert!(!has_free_room(decode.as_ref()), "the window is full");
    drop(first);
    assert!(
        has_free_room(decode.as_ref()),
        "a released room is free again"
    );
    drop(second);
}

/// A wide place ahead counts every room it needs: the gate itself would
/// let a narrower newcomer pass it, the selection answers no, and the
/// request goes to a sibling with a room when there is one.
#[test]
fn a_waiting_batch_counts_every_room_it_needs() {
    let decode = decode_worker("grpc://127.0.0.1:9912", Some(4));
    let batch = decode.pd_enqueue(3);
    assert_eq!(decode.pd_waiting_rooms(), 3);
    assert!(
        has_free_room(decode.as_ref()),
        "one room beyond the batch's three"
    );
    let behind = decode.pd_enqueue(2);
    assert!(!has_free_room(decode.as_ref()));
    decode.pd_dequeue(behind);
    decode.pd_dequeue(batch);
    decode.pd_dequeue(batch);
    assert_eq!(
        decode.pd_waiting_rooms(),
        0,
        "a place given back twice counts once"
    );
    assert!(has_free_room(decode.as_ref()));
}

/// An engine that reports no window never holds a dispatch, however deep the
/// gateway's in-flight count or its line already is; its rooms are still counted.
#[tokio::test(start_paused = true)]
async fn unknown_window_never_waits_or_sheds() {
    let decode = decode_worker("grpc://127.0.0.1:9901", None);
    for _ in 0..1_000 {
        decode.increment_load();
    }
    let older = decode.pd_enqueue(1);
    let mut claim = std::pin::pin!(admit_decode(&decode, || None, "m", 1));
    let std::task::Poll::Ready(admission) = futures::poll!(&mut claim) else {
        panic!("a dispatch without a bound waited behind an older place");
    };
    let admission = admission.expect("no shed");
    assert!(admission.is_some(), "an unreported window counts the room");
    assert!(matches!(try_admit_decode(&decode, 1), Tried::Claimed(_)));
    assert_eq!(decode.pd_admitted(), 1);
    drop(admission);
    decode.pd_dequeue(older);
    assert_eq!(decode.pd_admitted(), 0);
}

/// Below the window there is nothing to wait for — but the room is still
/// claimed, and released with the guard.
#[tokio::test(start_paused = true)]
async fn a_free_window_admits_without_waiting_and_releases_on_drop() {
    let decode = decode_worker("grpc://127.0.0.1:9902", Some(4));
    let started = Instant::now();
    let admission = admit_alone(&decode, 1)
        .await
        .expect("no shed")
        .expect("a claim");
    assert_eq!(
        started.elapsed(),
        Duration::ZERO,
        "no wait below the window"
    );
    assert_eq!(decode.pd_admitted(), 1, "admission claims its room");

    drop(admission);
    assert_eq!(decode.pd_admitted(), 0, "the claim releases with the guard");
}

/// The claim, not a read, is what bounds the window: N requests racing a
/// window of one must produce exactly one admission, and the loser sheds.
#[tokio::test(start_paused = true)]
async fn concurrent_requests_never_exceed_a_window_of_one() {
    set_pd_admission_wait_secs(1);
    let decode = decode_worker("grpc://127.0.0.1:9903", Some(1));

    let live = AtomicUsize::new(0);
    let peak = AtomicUsize::new(0);
    let attempts = (0..8).map(|_| async {
        let outcome = admit_alone(&decode, 1).await;
        if outcome.as_ref().is_ok_and(Option::is_some) {
            let now = live.fetch_add(1, AtomicOrdering::SeqCst) + 1;
            peak.fetch_max(now, AtomicOrdering::SeqCst);
            // Hold the claim past every other attempt's deadline.
            tokio::time::sleep(Duration::from_secs(5)).await;
            live.fetch_sub(1, AtomicOrdering::SeqCst);
        }
        outcome
    });
    let outcomes = join_all(attempts).await;

    let admitted = outcomes
        .iter()
        .filter(|outcome| outcome.as_ref().is_ok_and(Option::is_some))
        .count();
    assert_eq!(admitted, 1, "a window of one admits exactly one request");
    assert_eq!(peak.load(AtomicOrdering::SeqCst), 1, "never two at once");
    assert_eq!(
        outcomes.iter().filter(|o| o.is_err()).count(),
        7,
        "every request that could not claim a room is shed"
    );
    set_pd_admission_wait_secs(DEFAULT_PD_ADMISSION_WAIT_SECS);
}

/// A batched plan claims one room per sub-request, so its siblings cannot
/// slip past a gate that only ever checked for one.
#[tokio::test(start_paused = true)]
async fn a_batched_plan_claims_one_room_per_sub_request() {
    set_pd_admission_wait_secs(1);
    let decode = decode_worker("grpc://127.0.0.1:9904", Some(4));

    let batch = admit_alone(&decode, 4)
        .await
        .expect("no shed")
        .expect("a claim");
    assert_eq!(decode.pd_admitted(), 4, "one room per sub-request");

    // The window is now full: a single-room request must shed, not slip in.
    assert!(
        admit_alone(&decode, 1).await.is_err(),
        "a full window admits nothing more"
    );

    drop(batch);
    assert!(admit_alone(&decode, 1).await.is_ok());
    set_pd_admission_wait_secs(DEFAULT_PD_ADMISSION_WAIT_SECS);
}

#[tokio::test(start_paused = true)]
async fn a_plan_wider_than_the_window_is_refused_at_once_without_retry_after() {
    let code = "pd_request_wider_than_decode_window";
    let decode = decode_worker("grpc://127.0.0.1:9905", Some(4));
    let started = Instant::now();

    // Five rooms on this decode; the widest decode that could serve the
    // request runs another runtime, which needs ten of its eight.
    let response = admit_decode(&decode, || Some((10, 8)), "m", 5)
        .await
        .expect_err("refused");

    assert_eq!(started.elapsed(), Duration::ZERO);
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    assert_eq!(extract_error_code_from_response(&response), code);
    assert_eq!(response.headers()[HEADER_X_SMG_ERROR_CODE], code);
    assert!(response.headers().get(RETRY_AFTER).is_none());
    assert!(!is_retryable_response(&response));
    let body = json_of(response).await;
    assert_eq!(body["error"]["code"], code);
    assert_eq!(body["error"]["type"], "invalid_request_error");
    let message = body["error"]["message"].as_str().expect("error message");
    for detail in [
        "model 'm'",
        "needs 10 concurrent requests on the widest decode that can serve it",
        "at most 8 concurrent requests",
        "Split it into smaller requests",
    ] {
        assert!(
            message.contains(detail),
            "missing {detail:?} in {message:?}"
        );
    }
    assert_eq!(decode.pd_admitted(), 0, "a refusal claims nothing");
    assert_eq!(decode.pd_waiting_rooms(), 0, "a refusal takes no place");
}

#[tokio::test(start_paused = true)]
async fn only_a_503_increments_both_admission_shed_counters() {
    for (window, busy, never_fits, expected) in [
        (Some(4), 0, Some((5, 4)), Err(StatusCode::BAD_REQUEST)),
        (Some(4), 4, Some((5, 4)), Err(StatusCode::BAD_REQUEST)),
        (Some(4), 0, None, Err(StatusCode::SERVICE_UNAVAILABLE)),
        (Some(5), 0, Some((5, 4)), Ok(5)),
        (
            Some(5),
            1,
            Some((5, 4)),
            Err(StatusCode::SERVICE_UNAVAILABLE),
        ),
        (Some(8), 0, Some((5, 4)), Ok(5)),
        (Some(8), 3, Some((5, 4)), Ok(5)),
        (
            Some(8),
            4,
            Some((5, 4)),
            Err(StatusCode::SERVICE_UNAVAILABLE),
        ),
        // No window (a zero reads as none) counts the rooms without a bound.
        (Some(0), 0, Some((5, 4)), Ok(5)),
        (None, 0, Some((5, 4)), Ok(5)),
    ] {
        let decode = decode_worker("grpc://127.0.0.1:9915", window);
        let _held = if busy == 0 {
            None
        } else {
            admit_alone(&decode, busy).await.expect("initial claim")
        };
        let ask = || {
            assert_eq!(window, Some(4), "only an oversized plan asks");
            never_fits
        };
        let recorder = PrometheusBuilder::new().build_recorder();
        let result = {
            let _guard = metrics::set_default_local_recorder(&recorder);
            admit_decode(&decode, ask, "m", 5).await
        };
        let shed = expected == Err(StatusCode::SERVICE_UNAVAILABLE);
        let outcome = match &result {
            Ok(Some(_)) => Ok(decode.pd_admitted() - busy),
            Ok(None) => Ok(0),
            Err(response) => {
                assert_eq!(response.headers().contains_key(RETRY_AFTER), shed);
                assert!(!is_retryable_response(response));
                Err(response.status())
            }
        };
        assert_eq!(
            outcome, expected,
            "window {window:?}, busy {busy}, never fits {never_fits:?}"
        );
        let rendered = recorder.handle().render();
        for (name, sample) in [
            ("smg_pd_admission_sheds_total", " 1"),
            (
                "smg_worker_overload_shed_total",
                r#"{stage="pd_admission"} 1"#,
            ),
        ] {
            let recorded = rendered.lines().find_map(|line| line.strip_prefix(name));
            assert_eq!(
                recorded,
                shed.then_some(sample),
                "{name}, window {window:?}, busy {busy}, never fits {never_fits:?}"
            );
        }
        drop(result);
        assert_eq!(decode.pd_admitted(), busy);
        assert_eq!(decode.pd_waiting_rooms(), 0);
    }
}

#[tokio::test]
async fn the_http_response_counter_identifies_a_plan_wider_than_the_window() {
    use std::convert::Infallible;

    use axum::{body::Body, extract::Request};
    use tower::{service_fn, Layer, ServiceExt};

    use crate::{
        middleware::HttpMetricsLayer,
        observability::{
            inflight_tracker::InFlightRequestTracker, metrics::test_support::assert_metric,
        },
    };

    let decode = decode_worker("grpc://127.0.0.1:9916", Some(4));
    let gate = service_fn(|_| async {
        let refusal = admit_alone(&decode, 5).await.expect_err("too wide");
        Ok::<_, Infallible>(refusal)
    });
    let recorder = PrometheusBuilder::new().build_recorder();
    let _recording = metrics::set_default_local_recorder(&recorder);
    let response = HttpMetricsLayer::new(InFlightRequestTracker::new())
        .layer(gate)
        .oneshot(Request::new(Body::empty()))
        .await
        .expect("the gate answers");
    json_of(response).await;
    assert_metric(
        &recorder.handle().render(),
        "smg_http_responses_total",
        &[
            r#"status_code="400""#,
            r#"error_code="pd_request_wider_than_decode_window""#,
        ],
        "1",
    );
}

/// A room freeing mid-wait releases the request instead of shedding it.
#[tokio::test(start_paused = true)]
async fn a_freed_room_admits_the_waiting_request() {
    let claimed = AtomicUsize::new(1);
    let free_a_room = async {
        tokio::time::sleep(Duration::from_millis(500)).await;
        claimed.store(0, AtomicOrdering::SeqCst);
    };
    let gate = claim_within(Duration::from_secs(30), None, || {
        claimed
            .compare_exchange(0, 1, AtomicOrdering::SeqCst, AtomicOrdering::SeqCst)
            .is_ok()
    });

    let ((), claim) = tokio::join!(free_a_room, gate);

    assert_eq!(claim, Claim::Waited);
}

/// A window that never frees sheds at the deadline, not before it.
#[tokio::test(start_paused = true)]
async fn a_full_window_sheds_at_the_deadline() {
    let started = Instant::now();
    let claim = claim_within(Duration::from_secs(30), None, || false).await;
    assert_eq!(claim, Claim::Refused);
    assert!(
        started.elapsed() >= Duration::from_secs(30),
        "the shed must wait out the whole admission window, waited {:?}",
        started.elapsed()
    );
}

/// A zero wait is the "shed immediately" setting: no sleep, no admission.
#[tokio::test(start_paused = true)]
async fn a_zero_wait_sheds_without_sleeping() {
    let started = Instant::now();
    let claim = claim_within(Duration::ZERO, None, || false).await;
    assert_eq!(claim, Claim::Refused);
    assert_eq!(started.elapsed(), Duration::ZERO);
}

/// A decode worker that reports no window is announced once, as a WARN,
/// with the gauge at zero; one that reports a window publishes it.
#[test]
fn an_unreported_window_is_announced_and_published_as_zero() {
    use crate::observability::logging::test_support::every_line;
    let logs = every_line();
    use crate::observability::metrics::test_support::render_with_recorder;

    let rendered = render_with_recorder(|| {
        announce_decode_window(decode_worker("grpc://127.0.0.1:9907?token=private", None).as_ref());
        announce_decode_window(decode_worker("grpc://127.0.0.1:9908", Some(64)).as_ref());
    });
    logs.assert(|lines: &[&str]| {
        let warned: Vec<&&str> = lines
            .iter()
            .filter(|line| line.contains("PD admission is off for this decode worker"))
            .collect();
        match warned.as_slice() {
            [line] if line.contains("grpc://127.0.0.1:9907") && !line.contains("private") => Ok(()),
            _ => Err(format!(
                "one warning, for the worker without a window, expected: {warned:?}"
            )),
        }
    });
    for (worker, value) in [("9907", " 0"), ("9908", " 64")] {
        let line = rendered
            .lines()
            .find(|line| {
                line.starts_with("smg_pd_admission_window{")
                    && line.contains(&format!("worker=\"grpc://127.0.0.1:{worker}\""))
            })
            .unwrap_or_else(|| panic!("no window gauge for {worker}:\n{rendered}"));
        assert!(line.ends_with(value), "{line}");
    }
}

/// Only decode workers carry the gate's window; a prefill worker without
/// one is not announced.
#[test]
fn only_decode_workers_are_announced() {
    use crate::observability::logging::test_support::every_line;
    let logs = every_line();
    use crate::observability::metrics::test_support::render_with_recorder;

    let prefill: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://127.0.0.1:9909")
            .model(ModelCard::new("m"))
            .worker_type(WorkerType::Prefill)
            .connection_mode(ConnectionMode::Grpc)
            .health_config(no_health_check())
            .build(),
    );
    let rendered = render_with_recorder(|| announce_decode_window(prefill.as_ref()));
    assert!(!logs.contain("PD admission is off"));
    assert!(!rendered.contains("smg_pd_admission_window{"), "{rendered}");
}

/// A room that frees goes to the request that has waited longest. With
/// the window full and two requests waiting, a newcomer that tries in the
/// instant the room frees — before either sleeping waiter wakes — claims
/// nothing: the first waiter is admitted, then the second, then the
/// newcomer.
#[tokio::test(start_paused = true)]
async fn a_freed_room_goes_to_the_oldest_waiter_not_to_a_newcomer() {
    let decode = decode_worker("grpc://127.0.0.1:9910", Some(1));
    let order = Mutex::new(Vec::new());
    let holder = admit_alone(&decode, 1)
        .await
        .expect("no shed")
        .expect("a claim");

    // Arrive after `at`; once admitted, hold the room a moment so who
    // comes next is observable.
    async fn arrive(
        decode: &Arc<dyn Worker>,
        order: &Mutex<Vec<&'static str>>,
        name: &'static str,
        at: Duration,
    ) {
        tokio::time::sleep(at).await;
        let admission = admit_alone(decode, 1)
            .await
            .expect("no shed")
            .expect("a claim");
        order.lock().unwrap().push(name);
        tokio::time::sleep(Duration::from_millis(10)).await;
        drop(admission);
    }
    // The room frees at 20 ms, and the newcomer tries in that same
    // instant: well inside both waiters' retry interval.
    let free_the_room = async {
        tokio::time::sleep(Duration::from_millis(20)).await;
        drop(holder);
    };
    tokio::time::timeout(
        Duration::from_secs(5),
        futures::future::join4(
            arrive(&decode, &order, "first waiter", Duration::ZERO),
            arrive(&decode, &order, "second waiter", Duration::from_millis(10)),
            free_the_room,
            arrive(&decode, &order, "newcomer", Duration::from_millis(20)),
        ),
    )
    .await
    .expect("everyone is admitted well within the budget");

    assert_eq!(
        *order.lock().unwrap(),
        ["first waiter", "second waiter", "newcomer"],
        "rooms are handed out in arrival order"
    );
    assert_eq!(decode.pd_admitted(), 0);
}

/// A dispatch that stops waiting (its client went away) gives its place
/// back: the waiter behind it is served when the room frees, not left
/// behind a place nobody holds until the budget sheds it.
#[tokio::test(start_paused = true)]
async fn a_waiter_that_stops_waiting_gives_its_place_to_the_next() {
    let decode = decode_worker("grpc://127.0.0.1:9911", Some(1));
    let holder = admit_alone(&decode, 1)
        .await
        .expect("no shed")
        .expect("a claim");

    // Both take their places with the window full; then the first is
    // dropped mid-wait.
    let mut abandoned = Box::pin(admit_alone(&decode, 1));
    assert!(futures::poll!(abandoned.as_mut()).is_pending());
    let mut behind = Box::pin(admit_alone(&decode, 1));
    assert!(futures::poll!(behind.as_mut()).is_pending());
    drop(abandoned);

    drop(holder);
    let started = Instant::now();
    let admission = tokio::time::timeout(Duration::from_secs(5), behind)
        .await
        .expect("served, not stuck behind a place nobody holds")
        .expect("no shed")
        .expect("a claim");
    assert_eq!(
        started.elapsed(),
        Duration::ZERO,
        "woken by the release, not served at a later retry"
    );
    drop(admission);
}

/// A room released wakes the oldest waiter at once: it claims without
/// waiting for its next retry, so a freed room does not idle under a full
/// window.
#[tokio::test(start_paused = true)]
async fn a_released_room_wakes_the_oldest_waiter_at_once() {
    let decode = decode_worker("grpc://127.0.0.1:9913", Some(1));
    let holder = admit_alone(&decode, 1)
        .await
        .expect("no shed")
        .expect("a claim");
    let mut waiter = Box::pin(admit_alone(&decode, 1));
    assert!(
        futures::poll!(waiter.as_mut()).is_pending(),
        "the window is full"
    );

    drop(holder);
    let started = Instant::now();
    let admission = waiter.await.expect("no shed").expect("a claim");
    assert_eq!(
        started.elapsed(),
        Duration::ZERO,
        "woken by the release, not by the retry interval"
    );
    drop(admission);
}

/// A request that needs more rooms than are free does not hold back the
/// narrower requests behind it: they take the rooms that free one at a
/// time, and the wide request claims when its rooms are free together.
#[tokio::test(start_paused = true)]
async fn a_wide_request_at_the_front_does_not_hold_back_the_narrow_ones_behind_it() {
    let decode = decode_worker("grpc://127.0.0.1:9914", Some(2));
    let first_room = admit_alone(&decode, 1)
        .await
        .expect("no shed")
        .expect("a claim");
    let second_room = admit_alone(&decode, 1)
        .await
        .expect("no shed")
        .expect("a claim");

    // The wide request is the oldest waiter, a narrow one behind it.
    let mut wide = Box::pin(admit_alone(&decode, 2));
    assert!(futures::poll!(wide.as_mut()).is_pending());
    let mut narrow = Box::pin(admit_alone(&decode, 1));
    assert!(futures::poll!(narrow.as_mut()).is_pending());

    // One room frees: the narrow request takes it, the wide one waits on.
    drop(first_room);
    let narrow = tokio::time::timeout(Duration::from_secs(5), narrow)
        .await
        .expect("the narrow request is not held back by the wide one")
        .expect("no shed")
        .expect("a claim");
    assert!(
        futures::poll!(wide.as_mut()).is_pending(),
        "two rooms are not free together yet"
    );
    assert_eq!(decode.pd_admitted(), 2);

    // The other held room frees: still one room free, the wide one waits.
    drop(second_room);
    assert!(futures::poll!(wide.as_mut()).is_pending());

    // The narrow request ends: its rooms are free together, it claims.
    drop(narrow);
    let wide = tokio::time::timeout(Duration::from_secs(5), wide)
        .await
        .expect("the wide request claims once its rooms are free together")
        .expect("no shed")
        .expect("a claim");
    assert_eq!(decode.pd_admitted(), 2);
    drop(wide);
}

/// The budget is still the bound: a waiter whose room never frees sheds
/// at the deadline, and its place goes with it, so the next request that
/// finds the room free claims it at once.
#[tokio::test(start_paused = true)]
async fn the_shed_at_the_deadline_gives_the_place_back() {
    set_pd_admission_wait_secs(1);
    let decode = decode_worker("grpc://127.0.0.1:9912", Some(1));
    let holder = admit_alone(&decode, 1)
        .await
        .expect("no shed")
        .expect("a claim");

    let started = Instant::now();
    let response = admit_alone(&decode, 1)
        .await
        .expect_err("a room that never frees sheds");
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert!(
        started.elapsed() >= Duration::from_secs(1),
        "the shed waits out the budget"
    );

    drop(holder);
    let started = Instant::now();
    let admission = admit_alone(&decode, 1)
        .await
        .expect("no shed")
        .expect("a claim");
    assert_eq!(
        started.elapsed(),
        Duration::ZERO,
        "a shed waiter holds no place"
    );
    drop(admission);
    set_pd_admission_wait_secs(DEFAULT_PD_ADMISSION_WAIT_SECS);
}

/// The shed is the overload guard's 503, terminal for the retry layer and
/// carrying the client's pacing hint.
#[tokio::test(start_paused = true)]
async fn the_shed_is_the_overload_503_with_retry_after() {
    set_pd_admission_wait_secs(1);
    let decode = decode_worker("grpc://127.0.0.1:9906", Some(2));
    assert!(decode.try_admit_pd(2, 2), "fill the window");

    let response = admit_alone(&decode, 1)
        .await
        .expect_err("a full window sheds");
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        extract_error_code_from_response(&response),
        "worker_overload_protection_shed"
    );
    assert!(
        response
            .headers()
            .get(RETRY_AFTER)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.parse::<u64>().ok())
            .is_some_and(|secs| secs >= 1),
        "Retry-After must carry whole seconds"
    );
    assert!(
        !is_retryable_response(&response),
        "the wait already outlived any backoff a retry would add"
    );
    set_pd_admission_wait_secs(DEFAULT_PD_ADMISSION_WAIT_SECS);
}
