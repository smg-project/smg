use std::{array, net::Ipv4Addr, sync::Arc};

use openai_protocol::{
    model_card::ModelCard,
    worker::{HealthCheckConfig, WorkerStatus},
};
use smg_grand_central::document::{OverloadSpec, Pairing, PolicySpec};
use smg_worker::identity::basic::{ConnectionMode, Worker};
use tokio::net::TcpSocket;
use tower::ServiceExt;

use super::*;
use crate::{
    config::PdReadinessConfig,
    middleware::test_support::json_of,
    routers::grpc::{backend_client::BasicWorkerBuilder, common::stages::encode::test_capability},
    server::http_client,
};

fn worker(
    url: &str,
    model: &str,
    worker_type: WorkerType,
    connection_mode: ConnectionMode,
    status: WorkerStatus,
) -> Arc<dyn Worker> {
    let worker = BasicWorkerBuilder::new(url)
        .worker_type(worker_type)
        .connection_mode(connection_mode)
        .model(ModelCard::new(model))
        .health_config(HealthCheckConfig {
            disable_health_check: true,
            ..Default::default()
        })
        .status(status)
        .build();
    Arc::new(worker)
}

fn http_worker(url: &str, status: WorkerStatus) -> Arc<dyn Worker> {
    worker(
        url,
        "llama-3",
        WorkerType::Regular,
        ConnectionMode::Http,
        status,
    )
}

fn config(mode: RoutingMode) -> RouterConfig {
    RouterConfig {
        mode,
        ..RouterConfig::default()
    }
}

fn regular_config() -> RouterConfig {
    config(RoutingMode::Regular {
        worker_urls: vec![],
    })
}

fn probe_state() -> Arc<ProbeState> {
    ProbeState::new(InFlightRequestTracker::new())
}

fn recompute(state: &ProbeState, registry: &WorkerRegistry, router_config: &RouterConfig) {
    state.recompute_with(registry, router_config, |_| true, MmProcessingMode::Auto);
}

#[test]
fn readiness_follows_worker_add_ready_not_ready_remove() {
    let state = probe_state();
    let registry = WorkerRegistry::new();
    let router_config = regular_config();

    recompute(&state, &registry, &router_config);
    let snapshot = state.readiness();
    assert!(!snapshot.workers_ready);
    assert_eq!(snapshot.total_workers, 0);
    assert_eq!(snapshot.healthy_workers, 0);

    let id = registry
        .register(http_worker("http://w1:8080", WorkerStatus::Pending))
        .unwrap();
    recompute(&state, &registry, &router_config);
    let snapshot = state.readiness();
    assert!(!snapshot.workers_ready);
    assert_eq!(snapshot.total_workers, 1);
    assert_eq!(snapshot.healthy_workers, 0);

    registry.transition_status(&id, WorkerStatus::Ready);
    recompute(&state, &registry, &router_config);
    let snapshot = state.readiness();
    assert!(snapshot.workers_ready);
    assert!(snapshot.tokenizers_ready);
    assert_eq!(snapshot.healthy_workers, 1);

    registry.transition_status(&id, WorkerStatus::NotReady);
    recompute(&state, &registry, &router_config);
    assert!(!state.readiness().workers_ready);

    registry.transition_status(&id, WorkerStatus::Ready);
    registry.remove(&id);
    recompute(&state, &registry, &router_config);
    let snapshot = state.readiness();
    assert!(!snapshot.workers_ready);
    assert_eq!(snapshot.total_workers, 0);
    assert_eq!(snapshot.healthy_workers, 0);
}

#[test]
fn pd_mode_requires_healthy_prefill_and_decode() {
    let state = probe_state();
    let registry = WorkerRegistry::new();
    let router_config = config(RoutingMode::PrefillDecode {
        prefill_urls: vec![],
        decode_urls: vec![],
        prefill_policy: None,
        decode_policy: None,
    });

    let prefill_id = registry
        .register(worker(
            "http://p1:8080",
            "llama-3",
            WorkerType::Prefill,
            ConnectionMode::Http,
            WorkerStatus::Ready,
        ))
        .unwrap();
    recompute(&state, &registry, &router_config);
    assert!(
        !state.readiness().workers_ready,
        "prefill alone must not be ready"
    );

    registry
        .register(worker(
            "http://d1:8080",
            "llama-3",
            WorkerType::Decode,
            ConnectionMode::Http,
            WorkerStatus::Ready,
        ))
        .unwrap();
    recompute(&state, &registry, &router_config);
    assert!(state.readiness().workers_ready);

    registry.transition_status(&prefill_id, WorkerStatus::NotReady);
    recompute(&state, &registry, &router_config);
    assert!(!state.readiness().workers_ready);
}

#[tokio::test]
async fn pd_readiness_uses_expected_count_as_stable_percentage_denominator() {
    let state = probe_state();
    let registry = WorkerRegistry::new();
    let router_config = RouterConfig {
        pd_readiness: Some(PdReadinessConfig {
            prefill: ReadinessRoleConfig {
                expected_workers: Some(8),
                min_healthy_workers: 4,
                min_healthy_percent: Some(80),
            },
            decode: ReadinessRoleConfig {
                expected_workers: Some(1),
                min_healthy_workers: 1,
                min_healthy_percent: Some(100),
            },
        }),
        ..config(RoutingMode::PrefillDecode {
            prefill_urls: vec![],
            decode_urls: vec![],
            prefill_policy: None,
            decode_policy: None,
        })
    };

    registry
        .register(worker(
            "http://d1:8080",
            "llama-3",
            WorkerType::Decode,
            ConnectionMode::Http,
            WorkerStatus::Ready,
        ))
        .unwrap();
    for index in 1..=6 {
        registry
            .register(worker(
                &format!("http://p{index}:8080"),
                "llama-3",
                WorkerType::Prefill,
                ConnectionMode::Http,
                WorkerStatus::Ready,
            ))
            .unwrap();
    }

    recompute(&state, &registry, &router_config);
    let snapshot = state.readiness();
    let roles = snapshot
        .roles
        .expect("PD readiness must expose role counts");
    assert_eq!(roles.prefill.required_workers, 7);
    assert_eq!(roles.prefill.healthy_workers, 6);
    assert!(!snapshot.workers_ready);
    let response = state.readiness_response();
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    let body = axum::body::to_bytes(response.into_body(), 64 * 1024)
        .await
        .unwrap();
    let body: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(body["reason"], "insufficient healthy workers");
    assert_eq!(body["roles"]["prefill"]["required"], 7);

    registry
        .register(worker(
            "http://p7:8080",
            "llama-3",
            WorkerType::Prefill,
            ConnectionMode::Http,
            WorkerStatus::Ready,
        ))
        .unwrap();
    recompute(&state, &registry, &router_config);
    assert!(state.readiness().workers_ready);

    // The configured expectation remains the denominator after registry
    // removal; it must not silently become 6/6 = 100%.
    let id = registry.get_id_by_url("http://p7:8080").unwrap();
    registry.remove(&id);
    recompute(&state, &registry, &router_config);
    let snapshot = state.readiness();
    let roles = snapshot.roles.unwrap();
    assert_eq!(roles.prefill.expected_workers, Some(8));
    assert_eq!(roles.prefill.required_workers, 7);
    assert!(!snapshot.workers_ready);
}

#[test]
fn pd_role_thresholds_take_precedence_over_igw_shortcut() {
    let state = probe_state();
    let registry = WorkerRegistry::new();
    let router_config = RouterConfig {
        enable_igw: true,
        pd_readiness: Some(PdReadinessConfig {
            prefill: ReadinessRoleConfig {
                expected_workers: Some(2),
                min_healthy_workers: 1,
                min_healthy_percent: Some(100),
            },
            decode: ReadinessRoleConfig::default(),
        }),
        ..config(RoutingMode::PrefillDecode {
            prefill_urls: vec![],
            decode_urls: vec![],
            prefill_policy: None,
            decode_policy: None,
        })
    };

    recompute(&state, &registry, &router_config);
    assert!(!state.readiness().workers_ready);

    registry
        .register(http_worker("http://w1:8080", WorkerStatus::Ready))
        .unwrap();
    recompute(&state, &registry, &router_config);
    assert!(
        !state.readiness().workers_ready,
        "a regular IGW worker must not satisfy PD role thresholds"
    );

    for (url, worker_type) in [
        ("http://p1:8080", WorkerType::Prefill),
        ("http://d1:8080", WorkerType::Decode),
    ] {
        registry
            .register(worker(
                url,
                "llama-3",
                worker_type,
                ConnectionMode::Http,
                WorkerStatus::Ready,
            ))
            .unwrap();
    }
    recompute(&state, &registry, &router_config);
    assert!(
        !state.readiness().workers_ready,
        "one prefill must remain below the configured threshold of two"
    );

    registry
        .register(worker(
            "http://p2:8080",
            "llama-3",
            WorkerType::Prefill,
            ConnectionMode::Http,
            WorkerStatus::Ready,
        ))
        .unwrap();
    recompute(&state, &registry, &router_config);
    assert!(state.readiness().workers_ready);
}

#[test]
fn epd_role_thresholds_take_precedence_over_igw_shortcut() {
    let state = probe_state();
    let registry = WorkerRegistry::new();
    let router_config = RouterConfig {
        enable_igw: true,
        pd_readiness: Some(PdReadinessConfig {
            decode: ReadinessRoleConfig {
                min_healthy_workers: 2,
                ..Default::default()
            },
            ..Default::default()
        }),
        ..config(RoutingMode::EncodePrefillDecode {
            encode_urls: vec![],
            prefill_urls: vec![],
            decode_urls: vec![],
            encode_policy: None,
            prefill_policy: None,
            decode_policy: None,
        })
    };

    registry
        .register(http_worker("http://w1:8080", WorkerStatus::Ready))
        .unwrap();
    recompute(&state, &registry, &router_config);
    assert!(!state.readiness().workers_ready);

    for (url, worker_type) in [
        ("http://e1:8080", WorkerType::Encode),
        ("http://p1:8080", WorkerType::Prefill),
        ("http://d1:8080", WorkerType::Decode),
    ] {
        registry
            .register(worker(
                url,
                "llama-3",
                worker_type,
                ConnectionMode::Http,
                WorkerStatus::Ready,
            ))
            .unwrap();
    }
    recompute(&state, &registry, &router_config);
    assert!(!state.readiness().workers_ready);
    registry
        .register(worker(
            "http://d2:8080",
            "llama-3",
            WorkerType::Decode,
            ConnectionMode::Http,
            WorkerStatus::Ready,
        ))
        .unwrap();
    recompute(&state, &registry, &router_config);
    assert!(state.readiness().workers_ready);
}

#[test]
fn grpc_workers_gate_readiness_on_tokenizer_registration() {
    let state = probe_state();
    let registry = WorkerRegistry::new();
    let router_config = regular_config();

    registry
        .register(worker(
            "grpc://g1:9000",
            "llama-3",
            WorkerType::Regular,
            ConnectionMode::Grpc,
            WorkerStatus::Ready,
        ))
        .unwrap();

    state.recompute_with(&registry, &router_config, |_| false, MmProcessingMode::Auto);
    let snapshot = state.readiness();
    assert!(snapshot.workers_ready);
    assert!(!snapshot.tokenizers_ready);
    let response = state.readiness_response();
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);

    state.recompute_with(
        &registry,
        &router_config,
        |model_id| model_id == "llama-3",
        MmProcessingMode::Auto,
    );
    assert!(state.readiness().tokenizers_ready);
    assert_eq!(state.readiness_response().status(), StatusCode::OK);

    let no_autoload = RouterConfig {
        disable_tokenizer_autoload: true,
        ..regular_config()
    };
    state.recompute_with(&registry, &no_autoload, |_| false, MmProcessingMode::Auto);
    assert!(state.readiness().tokenizers_ready);
}

/// ZMQ workers ride the same gRPC pipeline and the same fire-and-forget
/// tokenizer autoload, and their wire is token-only, so they must gate
/// readiness exactly like gRPC workers.
#[test]
fn zmq_workers_gate_readiness_on_tokenizer_registration() {
    let state = probe_state();
    let registry = WorkerRegistry::new();
    let router_config = regular_config();

    registry
        .register(worker(
            "ipc:///tmp/smg-z1",
            "llama-3",
            WorkerType::Regular,
            ConnectionMode::Zmq,
            WorkerStatus::Ready,
        ))
        .unwrap();

    state.recompute_with(&registry, &router_config, |_| false, MmProcessingMode::Auto);
    let snapshot = state.readiness();
    assert!(snapshot.workers_ready);
    assert!(!snapshot.tokenizers_ready);
    assert_eq!(
        state.readiness_response().status(),
        StatusCode::SERVICE_UNAVAILABLE
    );

    state.recompute_with(
        &registry,
        &router_config,
        |model_id| model_id == "llama-3",
        MmProcessingMode::Auto,
    );
    assert!(state.readiness().tokenizers_ready);
    assert_eq!(state.readiness_response().status(), StatusCode::OK);
}

#[test]
fn http_workers_are_exempt_from_tokenizer_gate() {
    let state = probe_state();
    let registry = WorkerRegistry::new();
    let router_config = regular_config();

    registry
        .register(http_worker("http://w1:8080", WorkerStatus::Ready))
        .unwrap();

    state.recompute_with(&registry, &router_config, |_| false, MmProcessingMode::Auto);
    let snapshot = state.readiness();
    assert!(snapshot.workers_ready);
    assert!(snapshot.tokenizers_ready);
}

#[tokio::test]
async fn multi_model_grpc_worker_gates_readiness_on_every_advertised_model() {
    let state = probe_state();
    let registry = WorkerRegistry::new();
    let router_config = regular_config();
    let multi: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://g-multi:9000")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .models(vec![ModelCard::new("m1"), ModelCard::new("m2")])
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .status(WorkerStatus::Ready)
            .build(),
    );
    registry.register(Arc::clone(&multi)).unwrap();

    state.recompute_with(
        &registry,
        &router_config,
        |model_id| model_id == "m1",
        MmProcessingMode::Auto,
    );
    assert!(!state.readiness().tokenizers_ready);
    let response = state.readiness_response();
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    let body = json_of(response).await;
    assert_eq!(body["reason"], "tokenizer not yet registered");
    assert_eq!(
        body["models"],
        json!([
            {"model": "m1", "ready": true, "healthy_workers": 1, "total_workers": 1},
            {"model": "m2", "ready": false, "reason": "tokenizer_not_ready",
             "healthy_workers": 1, "total_workers": 1},
        ])
    );

    state.recompute_with(
        &registry,
        &router_config,
        |model_id| matches!(model_id, "m1" | "m2"),
        MmProcessingMode::Auto,
    );
    assert!(state.readiness().tokenizers_ready);
    let response = state.readiness_response();
    assert_eq!(response.status(), StatusCode::OK);
    let body = json_of(response).await;
    assert_eq!(
        body["models"],
        json!([
            {"model": "m1", "ready": true, "healthy_workers": 1, "total_workers": 1},
            {"model": "m2", "ready": true, "healthy_workers": 1, "total_workers": 1},
        ])
    );

    assert!(registry.refresh_models(
        &multi,
        vec![
            ModelCard::new("m1"),
            ModelCard::new("m2"),
            ModelCard::new("m3"),
        ],
    ));
    state.recompute_with(
        &registry,
        &router_config,
        |model_id| matches!(model_id, "m1" | "m2"),
        MmProcessingMode::Auto,
    );
    assert!(!state.readiness().tokenizers_ready);
    state.recompute_with(
        &registry,
        &router_config,
        |model_id| matches!(model_id, "m1" | "m2" | "m3"),
        MmProcessingMode::Auto,
    );
    assert!(state.readiness().tokenizers_ready);
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
mod a_followed_worker {
    use std::collections::BTreeMap;

    use smg_grand_central::{
        engine::{Role, WireModes},
        service::controller::{Controller, Scope, State},
        store::{HealthPolicy, Registrant, WorkerFacts},
    };
    use smg_worker::test_support::RefusedAddress;
    use tokio::sync::oneshot;

    use super::*;
    use crate::{
        app_context::{
            worker_follower_tests::{controller_config, controller_shutdown},
            AppContext,
        },
        workflow::{
            tokenizer_registration::test_support::tokenizer_dir,
            worker_events::spawn_worker_event_reactions, JobQueue, JobQueueConfig, WorkflowEngines,
        },
    };

    const WAIT: Duration = Duration::from_secs(10);

    async fn answer(state: &ProbeState) -> (StatusCode, serde_json::Value) {
        let response = state.readiness_response();
        (response.status(), json_of(response).await)
    }

    #[tokio::test]
    async fn a_followed_grpc_workers_tokenizer_loads_and_readiness_turns_ready() {
        const MODEL: &str = "followed-model";
        const PLAIN_MODEL: &str = "followed-plain-model";
        let mut controller = Controller::bind(controller_config()).await.expect("bind");
        controller
            .identity_as_told("gateway")
            .expect("a listener of the configuration");
        let address = controller
            .addresses()
            .of(Scope::Gateway)
            .expect("the gateway's listener");
        let mut leads = controller.readiness();
        let (store, holder) = (controller.store(), controller.workers());
        let (stop, stopped) = oneshot::channel::<()>();
        let serve = controller.serve(controller_shutdown(stopped));
        let (unserved, plain) = (RefusedAddress::reserve(), RefusedAddress::reserve());
        let url = format!("grpc://{}", unserved.addr());
        let plain_url = format!("http://{}", plain.addr());
        let tokenizer = tokenizer_dir();
        let source = tokenizer.path().to_str().expect("a UTF-8 path");
        let tell = |url: &str, model: &str, wire_modes: WireModes| {
            let stated = WorkerFacts {
                key: url.to_owned(),
                engine: url.to_owned(),
                incarnation: 1,
                role: Role::Single,
                wire_modes,
                models: vec![model.to_owned()],
                dp_size: 1,
                labels: BTreeMap::from([("tokenizer_path".to_owned(), source.to_owned())]),
                health: HealthPolicy {
                    probes: false,
                    ..HealthPolicy::default()
                },
                ..WorkerFacts::default()
            };
            let id = holder
                .upsert(&store, stated, Registrant::Control)
                .expect("the controller's store takes the row")
                .id();
            let revision = holder.read_row(id).expect("the row stands").revision;
            holder.connect_row(&store, id, revision);
            id
        };
        let followed = async {
            assert_eq!(leads.wait_for(State::Leader).await, Some(State::Leader));
            let config = RouterConfig {
                grand_central: true,
                grand_central_address: Some(address.to_string()),
                ..RouterConfig::default()
            };
            let app = AppContext::from_config(config, 60, None, None)
                .await
                .expect("the gateway starts");
            let app = Arc::new(app);
            app.worker_job_queue
                .set(JobQueue::new(
                    JobQueueConfig::default(),
                    Arc::downgrade(&app),
                ))
                .ok();
            app.workflow_engines
                .set(WorkflowEngines::new(&app.router_config))
                .ok();
            spawn_worker_event_reactions(&app);
            let state = ProbeState::new(app.inflight_tracker.clone());

            // The HTTP worker first: the task handles its event before the gRPC worker's.
            tell(&plain_url, PLAIN_MODEL, WireModes::HTTP);
            let id = tell(&url, MODEL, WireModes::GRPC);
            let healthy = || {
                let workers = app.worker_registry.get_all();
                workers.iter().filter(|worker| worker.is_healthy()).count()
            };
            tokio::time::timeout(WAIT, async {
                while healthy() < 2 {
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
            })
            .await
            .expect("both workers the controller told are followed");

            let ready = tokio::time::timeout(WAIT, async {
                loop {
                    state.recompute_with(
                        &app.worker_registry,
                        &app.router_config,
                        |model| app.tokenizer_registry.get(model).is_some(),
                        MmProcessingMode::Auto,
                    );
                    if answer(&state).await.0 == StatusCode::OK {
                        break;
                    }
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
            })
            .await;
            let (status, body) = answer(&state).await;
            assert!(ready.is_ok(), "readiness stays at {status}: {body}");
            let grpc = app.worker_registry.get_by_url(&url);
            let grpc = grpc.expect("the gRPC worker is followed");
            assert!(grpc.connection_mode().uses_grpc_pipeline());
            assert!(app.tokenizer_registry.contains(MODEL));
            assert!(
                !app.tokenizer_registry.contains(PLAIN_MODEL),
                "an HTTP worker's model gets no tokenizer here"
            );

            let revision = holder.read_row(id).expect("the row stands").revision;
            holder
                .remove(&store, id, revision)
                .expect("the controller's store takes the removal");
            tokio::time::timeout(WAIT, async {
                while app.tokenizer_registry.contains(MODEL) {
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
            })
            .await
            .expect("the tokenizer leaves with the worker");
            stop.send(()).expect("the controller serves");
        };
        let (served, ()) = tokio::join!(serve, followed);
        served.expect("the controller stops");
    }
}

#[test]
fn recompute_resolves_tokenizers_through_registry() {
    let state = probe_state();
    let registry = WorkerRegistry::new();
    let tokenizer_registry = TokenizerRegistry::new();
    let router_config = regular_config();

    registry
        .register(worker(
            "grpc://g1:9000",
            "llama-3",
            WorkerType::Regular,
            ConnectionMode::Grpc,
            WorkerStatus::Ready,
        ))
        .unwrap();

    state.recompute(&registry, &tokenizer_registry, &router_config);
    let snapshot = state.readiness();
    assert!(snapshot.workers_ready);
    assert!(!snapshot.tokenizers_ready);
}

const PREPARED_MODEL: &str = "served-qwen";

const PREPARED_ENCODER: &str = "grpc://127.0.0.1:9501";

const PREPARED_DECODE: &str = "grpc://127.0.0.1:9503";

fn prepared_config() -> RouterConfig {
    use openai_protocol::worker::RuntimeType;

    let mut router_config = config(RoutingMode::EncodePrefillDecode {
        encode_urls: vec![],
        prefill_urls: vec![],
        decode_urls: vec![],
        encode_policy: None,
        prefill_policy: None,
        decode_policy: None,
    });
    router_config.disable_tokenizer_autoload = true;
    router_config.startup_worker_runtime_type = Some(RuntimeType::Sglang);
    router_config
}

fn prepared_pool(decode_kv: &str) -> WorkerRegistry {
    prepared_pool_with_processor(decode_kv, "smg")
}

fn prepared_pool_with_processor(decode_kv: &str, processor: &str) -> WorkerRegistry {
    use openai_protocol::worker::RuntimeType;

    let registry = WorkerRegistry::new();
    for (url, role, kv) in [
        (PREPARED_ENCODER, WorkerType::Encode, "mooncake"),
        ("grpc://127.0.0.1:9502", WorkerType::Prefill, "mooncake"),
        (PREPARED_DECODE, WorkerType::Decode, decode_kv),
    ] {
        let mut cap = test_capability(role, 1);
        cap.kv_backend = kv.into();
        registry
            .register(Arc::new(
                BasicWorkerBuilder::new(url)
                    .model(ModelCard::new(PREPARED_MODEL))
                    .worker_type(role)
                    .runtime_type(RuntimeType::Sglang)
                    .connection_mode(ConnectionMode::Grpc)
                    .status(WorkerStatus::Ready)
                    .health_config(HealthCheckConfig {
                        disable_health_check: true,
                        ..Default::default()
                    })
                    .label(
                        "mm_processor",
                        if role == WorkerType::Encode {
                            processor
                        } else {
                            ""
                        },
                    )
                    .label("sglang_prepared", serde_json::to_string(&cap).unwrap())
                    .build(),
            ))
            .unwrap();
    }
    registry
}

#[tokio::test]
async fn prepared_epd_readiness_requires_compatible_pipeline() {
    let state = probe_state();
    let registry = prepared_pool("nixl");
    let router_config = prepared_config();
    let tokenizers = TokenizerRegistry::new();
    state.recompute(&registry, &tokenizers, &router_config);
    let snapshot = state.readiness();
    assert!(!snapshot.workers_ready);
    assert_eq!(
        snapshot.models[0].reason,
        Some("no_compatible_epd_pipeline")
    );
}

#[tokio::test]
async fn prepared_epd_reports_text_only_during_an_encoder_outage() {
    let registry = prepared_pool("mooncake");
    let encoder = registry.get_by_url(PREPARED_ENCODER).unwrap();
    let state = probe_state();
    let mut config = prepared_config();
    for status in [
        WorkerStatus::Ready,
        WorkerStatus::NotReady,
        WorkerStatus::Ready,
    ] {
        encoder.set_status(status);
        recompute(&state, &registry, &config);
        let response = state.readiness_response();
        assert_eq!(response.status(), StatusCode::OK);
        let body = json_of(response).await;
        let full = status == WorkerStatus::Ready;
        assert_eq!(body["roles"]["encode"]["ready"], full);
        assert_eq!(body["models"][0]["ready"], full);
        if full {
            assert!(body.get("degraded").is_none());
            assert!(body.get("degraded_mode").is_none());
        } else {
            assert_eq!(body["degraded"], true);
            assert_eq!(body["degraded_mode"], "text_only");
            assert_eq!(body["models"][0]["reason"], "no_healthy_encode_worker");
        }
    }

    registry.remove_by_url(PREPARED_ENCODER).unwrap();
    recompute(&state, &registry, &config);
    let response = state.readiness_response();
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(json_of(response).await["degraded_mode"], "text_only");

    config.disable_tokenizer_autoload = false;
    state.recompute(&registry, &TokenizerRegistry::new(), &config);
    let response = state.readiness_response();
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert!(json_of(response).await.get("degraded").is_none());

    recompute(&state, &registry, &config);
    state.inflight_tracker.begin_drain();
    assert_eq!(
        state.readiness_response().status(),
        StatusCode::SERVICE_UNAVAILABLE
    );
}

#[tokio::test]
async fn text_only_follows_encoder_admission_before_health_changes() {
    use smg_worker::runtime::StallReason;

    let registry = prepared_pool("mooncake");
    let encoder = registry.get_by_url(PREPARED_ENCODER).unwrap();
    let state = probe_state();
    let check = |text_only| {
        assert!(encoder.is_healthy());
        recompute(&state, &registry, &prepared_config());
        assert_eq!(state.readiness_response().status(), StatusCode::OK);
        assert_eq!(state.readiness().text_only, text_only);
    };
    encoder.set_stall(Some(StallReason::Unreachable));
    check(true);
    encoder.set_stall(None);
    check(false);
    encoder.set_overloaded(true);
    registry.set_overload_shed(true);
    check(true);
    registry.set_overload_shed(false);
    check(false);
}

#[tokio::test]
async fn a_ready_encoder_without_media_processing_does_not_restore_image_service() {
    let state = probe_state();
    let registry = prepared_pool_with_processor("mooncake", "");
    recompute(&state, &registry, &prepared_config());
    assert!(state.readiness().text_only);
    assert!(!state.readiness().models[0].ready);
}

#[tokio::test]
async fn image_and_text_admit_different_revisions() {
    use openai_protocol::worker::RuntimeType;
    use smg_worker::runtime::StallReason;

    use crate::{config::types::PolicyConfig, routers::grpc::common::stages::WorkerSelectionStage};

    let registry = prepared_pool("mooncake");
    for (port, role) in [
        (9511, WorkerType::Encode),
        (9512, WorkerType::Prefill),
        (9513, WorkerType::Decode),
    ] {
        let mut cap = test_capability(role, 1);
        cap.model_revision = "other".into();
        let worker = BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{port}"))
            .model(ModelCard::new(PREPARED_MODEL))
            .worker_type(role)
            .runtime_type(RuntimeType::Sglang)
            .connection_mode(ConnectionMode::Grpc)
            .status(WorkerStatus::Ready)
            .label("mm_processor", "smg")
            .label(prepared_input::PAIRING_KEY_LABEL, "other")
            .label("sglang_prepared", serde_json::to_string(&cap).unwrap())
            .build();
        registry.register(Arc::new(worker)).unwrap();
    }
    let other = registry.get_by_url("grpc://127.0.0.1:9512").unwrap();
    let spare = registry.get_by_url("grpc://127.0.0.1:9511").unwrap();
    spare.set_overloaded(true);
    other.set_overloaded(true);
    let state = probe_state();
    let decode = registry.get_by_url(PREPARED_DECODE).unwrap();
    decode.set_overloaded(true);
    let mut config = prepared_config();
    config.grand_central = false;
    config.policy = PolicyConfig::RoundRobin;
    recompute(&state, &registry, &config);
    assert!(state.readiness().workers_ready && !state.readiness().text_only);
    config.grand_central = true;
    recompute(&state, &registry, &config);
    assert!(state.readiness().workers_ready && !state.readiness().text_only);

    let workers = registry.get_routing_snapshot(PREPARED_MODEL);
    let pairs = workers.pd_pairs(PdWire::Grpc, PdPairingMode::Lenient);
    let select = WorkerSelectionStage::reference_candidates(&workers, &pairs, false);
    let first = select(true);
    let encoder = registry.get_by_url(PREPARED_ENCODER).unwrap();
    encoder.set_stall(Some(StallReason::Unreachable));
    let retry = select(false);
    for url in ["grpc://127.0.0.1:9502", PREPARED_DECODE] {
        assert!(first.contains(url) && retry.contains(url));
    }
    encoder.set_stall(None);

    other.set_status(WorkerStatus::NotReady);
    let workers = registry.get_routing_snapshot(PREPARED_MODEL);
    assert_eq!(
        epd_capacity(
            &workers,
            &prepared_config(),
            PdPairingMode::Lenient,
            false,
            false
        ),
        EpdCapacity::Unavailable
    );
    other.set_overloaded(false);
    other.set_status(WorkerStatus::Ready);
    decode.set_status(WorkerStatus::NotReady);
    recompute(&state, &registry, &config);
    let response = state.readiness_response();
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(json_of(response).await["degraded_mode"], "text_only");

    spare.set_status(WorkerStatus::NotReady);
    recompute(&state, &registry, &prepared_config());
    assert!(state.readiness().workers_ready && state.readiness().text_only);
}

#[tokio::test]
async fn overload_uses_eligible_encoder_classes_and_handoffs() {
    use openai_protocol::worker::RuntimeType;

    let registry = prepared_pool("mooncake");
    let mut config = prepared_config();
    config.grand_central = true;
    let state = probe_state();
    let add = |port, role, runtime| {
        BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{port}"))
            .model(ModelCard::new(PREPARED_MODEL))
            .worker_type(role)
            .runtime_type(runtime)
            .connection_mode(ConnectionMode::Grpc)
            .status(WorkerStatus::Ready)
            .label("mm_processor", "smg")
    };
    let encoder = registry.get_by_url(PREPARED_ENCODER).unwrap();
    encoder.set_overloaded(true);
    let mut invalid = test_capability(WorkerType::Encode, 1);
    invalid.version = 2;
    registry
        .register(Arc::new(
            add(9600, WorkerType::Encode, RuntimeType::Sglang)
                .label("sglang_prepared", serde_json::to_string(&invalid).unwrap())
                .build(),
        ))
        .unwrap();
    recompute(&state, &registry, &config);
    assert!(state.readiness().workers_ready && !state.readiness().text_only);

    registry
        .register(Arc::new(
            add(9601, WorkerType::Encode, RuntimeType::Vllm)
                .label("supports_ec_transfer", "true")
                .label("ec_role", "ec_producer")
                .label("ec_connector", "test")
                .build(),
        ))
        .unwrap();
    recompute(&state, &registry, &config);
    assert!(state.readiness().text_only);

    config.grand_central = false;
    recompute(&state, &registry, &config);
    assert!(state.readiness().workers_ready && !state.readiness().text_only);
    encoder.set_overloaded(false);
    registry
        .get_by_url(PREPARED_DECODE)
        .unwrap()
        .set_overloaded(true);
    registry
        .register(Arc::new(
            add(9602, WorkerType::Decode, RuntimeType::Vllm).build(),
        ))
        .unwrap();
    recompute(&state, &registry, &config);
    assert!(!state.readiness().workers_ready);
    registry.remove_by_url("grpc://127.0.0.1:9602").unwrap();
    registry
        .register(Arc::new(
            add(9603, WorkerType::Decode, RuntimeType::Vllm)
                .label("supports_vision", "false")
                .build(),
        ))
        .unwrap();
    recompute(&state, &registry, &config);
    assert!(state.readiness().workers_ready && !state.readiness().text_only);

    config.grand_central = true;
    registry
        .register(Arc::new(
            add(9606, WorkerType::Prefill, RuntimeType::Vllm)
                .label("supports_ec_transfer", "true")
                .label("ec_role", "ec_consumer")
                .label("ec_connector", "test")
                .build(),
        ))
        .unwrap();
    recompute(&state, &registry, &config);
    assert!(state.readiness().workers_ready && !state.readiness().text_only);
    registry.remove_by_url("grpc://127.0.0.1:9606").unwrap();
    registry.remove_by_url("grpc://127.0.0.1:9601").unwrap();

    registry.remove_by_url("grpc://127.0.0.1:9603").unwrap();
    encoder.set_overloaded(true);
    for (port, role, status) in [
        (9604, WorkerType::Encode, WorkerStatus::NotReady),
        (9605, WorkerType::Decode, WorkerStatus::Ready),
    ] {
        let mut cap = test_capability(role, 1);
        cap.model_revision = "other".into();
        registry
            .register(Arc::new(
                add(port, role, RuntimeType::Sglang)
                    .status(status)
                    .label("sglang_prepared", serde_json::to_string(&cap).unwrap())
                    .build(),
            ))
            .unwrap();
    }
    recompute(&state, &registry, &config);
    assert!(!state.readiness().workers_ready);
}

#[tokio::test]
async fn text_only_requires_an_admitted_pair_for_one_model() {
    let state = probe_state();
    let registry = prepared_pool("nixl");
    registry.remove_by_url(PREPARED_ENCODER).unwrap();
    recompute(&state, &registry, &prepared_config());
    assert!(!state.readiness().workers_ready);
    assert!(!state.readiness().models[0].ready);

    let registry = pool_the_words_tell_apart();
    registry.remove_by_url(PREPARED_ENCODER).unwrap();
    for pairing in [PdPairingMode::Lenient, PdPairingMode::Strict] {
        let config = RouterConfig {
            pd_pairing_mode: pairing,
            ..prepared_config()
        };
        for shed in [false, true] {
            registry.set_overload_shed(shed);
            recompute(&state, &registry, &config);
            assert_eq!(
                state.readiness().workers_ready,
                holds_a_pipeline(pairing, shed)
            );
        }
    }
    registry.remove_by_url(PREPARED_DECODE).unwrap();
    recompute(&state, &registry, &prepared_config());
    assert!(!state.readiness().workers_ready);
}

#[tokio::test]
async fn a_supplied_epd_binding_does_not_enable_text_fallback() {
    let mut spec = PolicySpec::epd_presets("round_robin", "round_robin", "round_robin").unwrap();
    spec.view.labels = vec!["tier=gold".into()];
    spec.bindings[0].labels.clone_from(&spec.view.labels);
    let config = running(spec, PdPairingMode::Lenient, false);
    config
        .hosted_policy(
            config.policy_spec.as_ref().unwrap(),
            &config.stage_table(None),
        )
        .unwrap();
    let registry = prepared_pool("mooncake");
    registry.remove_by_url(PREPARED_ENCODER).unwrap();
    let state = probe_state();
    recompute(&state, &registry, &config);
    assert!(!state.readiness().workers_ready);
}

#[tokio::test]
async fn text_fallback_respects_the_whole_decode_pool_and_runtime() {
    use openai_protocol::worker::RuntimeType;

    use crate::config::types::PolicyConfig;

    for runtime in [RuntimeType::Sglang, RuntimeType::Vllm, RuntimeType::Trtllm] {
        let registry = WorkerRegistry::new();
        let state = probe_state();
        let add = |port, role, key: &str, runtime, mori: bool| {
            let builder = BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{port}"))
                .model(ModelCard::new(PREPARED_MODEL))
                .worker_type(role)
                .runtime_type(runtime)
                .connection_mode(ConnectionMode::Grpc)
                .status(WorkerStatus::Ready)
                .label(prepared_input::PAIRING_KEY_LABEL, key);
            let builder = if mori {
                builder.kv_connector("MoRIIOConnector")
            } else {
                builder
            };
            let w = Arc::new(builder.build());
            registry.register(w.clone()).unwrap();
            w
        };
        let register = |port, role, key: &str| add(port, role, key, runtime, false);
        let prefill = register(9502, WorkerType::Prefill, "a");
        let decode = register(9503, WorkerType::Decode, "a");
        let mut config = prepared_config();
        config.policy = PolicyConfig::RoundRobin;
        let ready = |config: &RouterConfig| {
            recompute(&state, &registry, config);
            state.readiness().workers_ready
        };
        decode.set_overloaded(true);
        if runtime == RuntimeType::Trtllm {
            assert!(!ready(&config));
            continue;
        }
        assert!(ready(&config));
        if runtime == RuntimeType::Vllm {
            registry.remove_by_url(PREPARED_DECODE).unwrap();
            add(9503, WorkerType::Decode, "a", runtime, true);
            assert!(!ready(&config));
            continue;
        }
        let free = register(9504, WorkerType::Decode, "b");
        assert!(!ready(&config));

        prefill.set_overloaded(true);
        assert!(ready(&config));

        decode.set_overloaded(false);
        free.set_status(WorkerStatus::NotReady);
        register(9505, WorkerType::Prefill, "b");
        assert!(!ready(&config));
        config.policy = PolicyConfig::cache_aware(0.5, 32, 1.1, 60, 1000);
        assert!(ready(&config));

        config.policy = PolicyConfig::RoundRobin;
        decode.set_overloaded(true);
        add(9506, WorkerType::Prefill, "c", RuntimeType::Trtllm, false);
        add(9507, WorkerType::Decode, "c", RuntimeType::Trtllm, false).set_overloaded(true);
        assert!(!ready(&config));
    }
}

fn pool_the_words_tell_apart() -> WorkerRegistry {
    let registry = prepared_pool("mooncake");
    let decode = registry.get_by_url(PREPARED_DECODE);
    decode.expect("the decode worker").set_overloaded(true);
    registry
}

fn holds_a_pipeline(pairing: PdPairingMode, shed: bool) -> bool {
    pairing != PdPairingMode::Strict && !shed
}

fn entry_of_a_start(router_config: &RouterConfig, registry: &WorkerRegistry) -> ModelReadiness {
    registry.set_overload_shed(router_config.shed_word_in_force());
    let policies = Arc::new(PolicyRegistry::of_config(router_config));
    let state = ProbeState::following(InFlightRequestTracker::new(), None, Some(&policies));
    recompute(&state, registry, router_config);
    let entry = state.readiness().models[0].clone();
    let bare = probe_state();
    recompute(&bare, registry, router_config);
    assert_eq!(bare.readiness().models, std::slice::from_ref(&entry));
    entry
}

#[tokio::test]
async fn with_no_policy_spec_readiness_judges_a_pipeline_by_the_two_settings() {
    let registry = pool_the_words_tell_apart();
    let workers = registry.get_by_model(PREPARED_MODEL);
    let modes = [
        PdPairingMode::Off,
        PdPairingMode::Lenient,
        PdPairingMode::Strict,
    ];
    let sheds_and_options = [(false, false), (false, true), (true, false), (true, true)];
    for pairing in modes {
        for (shed, grand_central) in sheds_and_options {
            let said = format!("{pairing:?}, shed {shed}, Grand Central {grand_central}");
            let router_config = RouterConfig {
                grand_central,
                pd_pairing_mode: pairing,
                worker_overload_shed: shed,
                ..prepared_config()
            };
            let ready = prepared_pipeline_ready(
                &workers,
                router_config.pd_pairing_mode,
                router_config.worker_overload_shed,
            );
            assert_eq!(ready, holds_a_pipeline(pairing, shed), "{said}");

            let entry = entry_of_a_start(&router_config, &registry);
            let policies = PolicyRegistry::of_config(&router_config);
            assert_eq!(policies.pd_pairing_mode(), pairing, "{said}");
            assert_eq!(registry.overload_shed_enabled(), shed, "{said}");
            assert_eq!(entry.ready, ready, "{said}");
            let reason = (!ready).then_some("no_compatible_epd_pipeline");
            assert_eq!(entry.reason, reason, "{said}");
        }
    }
}

fn supplied(pairing: Pairing, shed: bool) -> PolicySpec {
    let mut spec = PolicySpec::pair_presets("round_robin", "round_robin").expect("paired presets");
    spec.plans.pd_pair.pairing = pairing;
    for binding in &mut spec.bindings {
        let mut overload = OverloadSpec::default();
        overload.shed_when_all_vetoed = shed;
        binding.overload = Some(overload);
    }
    spec
}

fn running(spec: PolicySpec, pairing: PdPairingMode, shed: bool) -> RouterConfig {
    RouterConfig {
        grand_central: true,
        policy_spec: Some(spec),
        pd_pairing_mode: pairing,
        worker_overload_shed: shed,
        ..prepared_config()
    }
}

#[tokio::test]
async fn under_a_supplied_spec_a_model_whose_pairs_are_refused_reads_not_ready() {
    let registry = pool_the_words_tell_apart();
    assert!(holds_a_pipeline(PdPairingMode::Lenient, false));
    for (pairing, shed) in [(Pairing::Strict, false), (Pairing::Lenient, true)] {
        let router_config = running(supplied(pairing, shed), PdPairingMode::Lenient, false);
        let entry = entry_of_a_start(&router_config, &registry);
        assert_eq!(registry.overload_shed_enabled(), shed, "{pairing:?}");
        let reason = Some("no_compatible_epd_pipeline");
        assert_eq!(entry.reason, reason, "{pairing:?}, shed {shed}");
    }
}

#[tokio::test]
async fn under_a_supplied_spec_a_model_whose_pairs_are_placed_reads_ready() {
    let registry = pool_the_words_tell_apart();
    for (pairing, shed) in [
        (PdPairingMode::Strict, false),
        (PdPairingMode::Lenient, true),
    ] {
        let said = format!("{pairing:?}, shed {shed}");
        assert!(!holds_a_pipeline(pairing, shed), "{said}");
        let router_config = running(supplied(Pairing::Lenient, false), pairing, shed);
        let entry = entry_of_a_start(&router_config, &registry);
        assert!(!registry.overload_shed_enabled(), "{said}");
        assert_eq!(entry.reason, None, "{said}");
        assert!(entry.ready, "{said}");
    }
}

#[tokio::test]
async fn worker_media_placement_names_models_without_media_processing_while_ready() {
    use smg_worker::{identity::basic::RuntimeType, labels::SUPPORTS_VISION_LABEL};

    fn vision_worker(url: &str, labels: &[(&str, &str)]) -> Arc<dyn Worker> {
        let mut builder = BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Vllm)
            .model(ModelCard::new("qwen-vl"))
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .status(WorkerStatus::Ready)
            .label(SUPPORTS_VISION_LABEL, "true");
        for (key, value) in labels {
            builder = builder.label(*key, *value);
        }
        Arc::new(builder.build())
    }

    let state = probe_state();
    let registry = WorkerRegistry::new();
    let router_config = regular_config();
    registry
        .register(vision_worker("grpc://v1:9000", &[]))
        .unwrap();

    state.recompute_with(
        &registry,
        &router_config,
        |_| true,
        MmProcessingMode::Worker,
    );
    let snapshot = state.readiness();
    assert!(snapshot.workers_ready && snapshot.tokenizers_ready);
    assert_eq!(
        snapshot.models_without_media_processing,
        vec!["qwen-vl".to_string()]
    );
    let response = state.readiness_response();
    assert_eq!(response.status(), StatusCode::OK);
    assert!(response.extensions().get::<ProbeResponse>().is_some());
    let body = json_of(response).await;
    assert_eq!(body["status"], "ready");
    assert_eq!(body["healthy_workers"], 1);
    assert_eq!(body["models_without_media_processing"], json!(["qwen-vl"]));

    for placement in [MmProcessingMode::Auto, MmProcessingMode::Router] {
        state.recompute_with(&registry, &router_config, |_| true, placement);
        assert!(state.readiness().models_without_media_processing.is_empty());
        let body = json_of(state.readiness_response()).await;
        assert_eq!(body["status"], "ready");
        assert!(body.get("models_without_media_processing").is_none());
    }

    registry
        .register(vision_worker(
            "grpc://v2:9000",
            &[("mm_processor", "inprocess")],
        ))
        .unwrap();
    state.recompute_with(
        &registry,
        &router_config,
        |_| true,
        MmProcessingMode::Worker,
    );
    assert!(state.readiness().models_without_media_processing.is_empty());
    let response = state.readiness_response();
    assert_eq!(response.status(), StatusCode::OK);
    let body = json_of(response).await;
    assert_eq!(body["healthy_workers"], 2);
    assert!(body.get("models_without_media_processing").is_none());

    let empty = WorkerRegistry::new();
    state.recompute_with(&empty, &router_config, |_| true, MmProcessingMode::Worker);
    let response = state.readiness_response();
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    let body = json_of(response).await;
    assert_eq!(body["reason"], "insufficient healthy workers");
    assert!(body.get("models_without_media_processing").is_none());
}

#[tokio::test]
async fn readiness_names_each_served_model_with_a_reason() {
    let state = probe_state();
    let registry = WorkerRegistry::new();
    let router_config = regular_config();
    let m1 = registry
        .register(worker(
            "http://a:8080",
            "m1",
            WorkerType::Regular,
            ConnectionMode::Http,
            WorkerStatus::Ready,
        ))
        .unwrap();
    let m2 = registry
        .register(worker(
            "grpc://b:9000",
            "m2",
            WorkerType::Regular,
            ConnectionMode::Grpc,
            WorkerStatus::NotReady,
        ))
        .unwrap();
    let only_m1_tokenizer = |model: &str| model == "m1";

    state.recompute_with(
        &registry,
        &router_config,
        only_m1_tokenizer,
        MmProcessingMode::Auto,
    );
    let response = state.readiness_response();
    assert_eq!(response.status(), StatusCode::OK);
    let body = json_of(response).await;
    assert_eq!(body["status"], "ready");
    assert_eq!(
        body["models"],
        json!([
            {"model": "m1", "ready": true, "healthy_workers": 1, "total_workers": 1},
            {"model": "m2", "ready": false, "reason": "no_healthy_worker",
             "healthy_workers": 0, "total_workers": 1},
        ])
    );

    registry.transition_status(&m2, WorkerStatus::Ready);
    state.recompute_with(
        &registry,
        &router_config,
        only_m1_tokenizer,
        MmProcessingMode::Auto,
    );
    let response = state.readiness_response();
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    let body = json_of(response).await;
    assert_eq!(body["reason"], "tokenizer not yet registered");
    assert_eq!(body["models"][0]["ready"], true);
    assert_eq!(
        body["models"][1],
        json!({"model": "m2", "ready": false, "reason": "tokenizer_not_ready",
               "healthy_workers": 1, "total_workers": 1})
    );

    state.recompute_with(&registry, &router_config, |_| true, MmProcessingMode::Auto);
    let body = json_of(state.readiness_response()).await;
    assert_eq!(body["status"], "ready");
    let models = body["models"].as_array().unwrap();
    assert_eq!(models.len(), 2);
    assert!(models
        .iter()
        .all(|model| model["ready"] == true && model.get("reason").is_none()));

    registry.transition_status(&m2, WorkerStatus::Draining);
    state.recompute_with(&registry, &router_config, |_| true, MmProcessingMode::Auto);
    let response = state.readiness_response();
    assert_eq!(response.status(), StatusCode::OK);
    let body = json_of(response).await;
    assert_eq!(body["models"][1]["reason"], "draining");
    assert_eq!(body["models"][1]["healthy_workers"], 0);

    registry.remove(&m2);
    state.recompute_with(&registry, &router_config, |_| true, MmProcessingMode::Auto);
    let body = json_of(state.readiness_response()).await;
    assert_eq!(
        body["models"],
        json!([{"model": "m1", "ready": true, "healthy_workers": 1, "total_workers": 1}])
    );

    registry.remove(&m1);
    state.recompute_with(&registry, &router_config, |_| true, MmProcessingMode::Auto);
    let response = state.readiness_response();
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    let body = json_of(response).await;
    assert_eq!(body["reason"], "insufficient healthy workers");
    assert_eq!(body["models"], json!([]));
}

#[tokio::test]
async fn pd_readiness_names_the_role_a_model_lacks() {
    let state = probe_state();
    let registry = WorkerRegistry::new();
    let router_config = config(RoutingMode::PrefillDecode {
        prefill_urls: vec![],
        decode_urls: vec![],
        prefill_policy: None,
        decode_policy: None,
    });
    for (url, model, role) in [
        ("http://p1:8080", "m1", WorkerType::Prefill),
        ("http://d1:8080", "m1", WorkerType::Decode),
        ("http://p2:8080", "m2", WorkerType::Prefill),
    ] {
        registry
            .register(worker(
                url,
                model,
                role,
                ConnectionMode::Http,
                WorkerStatus::Ready,
            ))
            .unwrap();
    }
    recompute(&state, &registry, &router_config);
    let response = state.readiness_response();
    assert_eq!(response.status(), StatusCode::OK);
    let body = json_of(response).await;
    assert_eq!(body["roles"]["decode"]["healthy"], 1);
    assert_eq!(
        body["models"],
        json!([
            {"model": "m1", "ready": true, "healthy_workers": 2, "total_workers": 2},
            {"model": "m2", "ready": false, "reason": "no_healthy_decode_worker",
             "healthy_workers": 1, "total_workers": 1},
        ])
    );
}

#[tokio::test]
async fn epd_readiness_asks_encode_of_a_model_with_an_encode_worker() {
    let state = probe_state();
    let registry = WorkerRegistry::new();
    let router_config = config(RoutingMode::EncodePrefillDecode {
        encode_urls: vec![],
        prefill_urls: vec![],
        decode_urls: vec![],
        encode_policy: None,
        prefill_policy: None,
        decode_policy: None,
    });
    for (url, model, role, status) in [
        (
            "http://e1:8080",
            "vision",
            WorkerType::Encode,
            WorkerStatus::NotReady,
        ),
        (
            "http://p1:8080",
            "vision",
            WorkerType::Prefill,
            WorkerStatus::Ready,
        ),
        (
            "http://d1:8080",
            "vision",
            WorkerType::Decode,
            WorkerStatus::Ready,
        ),
        (
            "http://e2:8080",
            "other-vision",
            WorkerType::Encode,
            WorkerStatus::Ready,
        ),
        (
            "http://p2:8080",
            "text",
            WorkerType::Prefill,
            WorkerStatus::Ready,
        ),
        (
            "http://d2:8080",
            "text",
            WorkerType::Decode,
            WorkerStatus::Ready,
        ),
    ] {
        registry
            .register(worker(url, model, role, ConnectionMode::Http, status))
            .unwrap();
    }
    recompute(&state, &registry, &router_config);
    let body = json_of(state.readiness_response()).await;
    assert_eq!(
        body["models"],
        json!([
            {"model": "other-vision", "ready": false, "reason": "no_healthy_prefill_worker",
             "healthy_workers": 1, "total_workers": 1},
            {"model": "text", "ready": true, "healthy_workers": 2, "total_workers": 2},
            {"model": "vision", "ready": false, "reason": "no_healthy_encode_worker",
             "healthy_workers": 2, "total_workers": 3},
        ])
    );
}

#[test]
fn drain_flips_readiness_but_not_liveness() {
    let inflight_tracker = InFlightRequestTracker::new();
    let state = ProbeState::new(inflight_tracker.clone());
    let registry = WorkerRegistry::new();
    let router_config = regular_config();

    registry
        .register(http_worker("http://w1:8080", WorkerStatus::Ready))
        .unwrap();
    recompute(&state, &registry, &router_config);
    assert_eq!(state.readiness_response().status(), StatusCode::OK);

    inflight_tracker.begin_drain();
    assert_eq!(
        state.readiness_response().status(),
        StatusCode::SERVICE_UNAVAILABLE,
        "readiness must flip as soon as drain begins"
    );
    assert_eq!(
        liveness_response().status(),
        StatusCode::OK,
        "liveness must stay OK while draining"
    );
}

#[tokio::test]
async fn probe_responses_carry_the_logging_marker() {
    let inflight_tracker = InFlightRequestTracker::new();
    let state = ProbeState::new(inflight_tracker.clone());

    let not_ready = state.readiness_response();
    assert_eq!(not_ready.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert!(not_ready.extensions().get::<ProbeResponse>().is_some());

    assert!(liveness_response()
        .extensions()
        .get::<ProbeResponse>()
        .is_some());

    inflight_tracker.begin_drain();
    let draining = state.readiness_response();
    assert_eq!(draining.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert!(draining.extensions().get::<ProbeResponse>().is_some());
}

async fn get_probe(router: &Router, path: &str) -> (StatusCode, String) {
    use axum::body::{to_bytes, Body};

    let response = router
        .clone()
        .oneshot(
            http::Request::builder()
                .uri(path)
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let status = response.status();
    let bytes = to_bytes(response.into_body(), 64 * 1024).await.unwrap();
    (status, String::from_utf8(bytes.to_vec()).unwrap())
}

#[tokio::test]
async fn probe_router_serves_readiness_from_shared_state() {
    let inflight_tracker = InFlightRequestTracker::new();
    let state = ProbeState::new(inflight_tracker.clone());
    let registry = WorkerRegistry::new();
    let router_config = regular_config();
    let router = probe_router(state.clone());

    let (status, body) = get_probe(&router, "/readiness").await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert!(body.contains("insufficient healthy workers"), "got: {body}");

    let (status, body) = get_probe(&router, "/liveness").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body, "OK");
    let (status, _) = get_probe(&router, "/health").await;
    assert_eq!(status, StatusCode::OK);

    registry
        .register(http_worker("http://w1:8080", WorkerStatus::Ready))
        .unwrap();
    recompute(&state, &registry, &router_config);
    let (status, body) = get_probe(&router, "/readiness").await;
    assert_eq!(status, StatusCode::OK);
    assert!(body.contains("\"healthy_workers\":1"), "got: {body}");
    assert!(body.contains("\"total_workers\":1"), "got: {body}");

    inflight_tracker.begin_drain();
    let (status, body) = get_probe(&router, "/readiness").await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert!(body.contains("draining"), "got: {body}");
    let (status, _) = get_probe(&router, "/liveness").await;
    assert_eq!(status, StatusCode::OK);
}

#[tokio::test]
async fn probe_listener_accepts_ipv6_with_or_without_brackets() {
    if std::net::TcpListener::bind("[::1]:0").is_err() {
        return;
    }
    let state = ProbeState::new(InFlightRequestTracker::new());
    for host in ["::1", "[::1]"] {
        let addr =
            start_probe_listener(host, 0, state.clone(), ConnectionTimeouts::disabled()).unwrap();
        assert!(addr.ip().is_ipv6(), "host {host} bound {addr}");
    }
    let err =
        start_probe_listener("probe-host", 0, state, ConnectionTimeouts::disabled()).unwrap_err();
    assert!(err.contains("invalid bind host 'probe-host'"), "got: {err}");
}

#[tokio::test]
async fn probe_listener_serves_on_dedicated_runtime() {
    let inflight_tracker = InFlightRequestTracker::new();
    let state = ProbeState::new(inflight_tracker.clone());
    let registry = WorkerRegistry::new();
    let router_config = regular_config();

    let addr = start_probe_listener(
        "127.0.0.1",
        0,
        state.clone(),
        ConnectionTimeouts::disabled(),
    )
    .unwrap();
    let base = format!("http://{addr}");

    let client = http_client();
    let resp = client.get(format!("{base}/liveness")).send().await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(resp.text().await.unwrap(), "OK");

    let resp = client
        .get(format!("{base}/readiness"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);

    registry
        .register(http_worker("http://w1:8080", WorkerStatus::Ready))
        .unwrap();
    recompute(&state, &registry, &router_config);
    let resp = client
        .get(format!("{base}/readiness"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    inflight_tracker.begin_drain();
    let resp = client
        .get(format!("{base}/readiness"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert!(resp.text().await.unwrap().contains("draining"));
    let resp = client.get(format!("{base}/health")).send().await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
}

#[tokio::test]
async fn maintainer_recomputes_on_registry_events() {
    let state = probe_state();
    let registry = Arc::new(WorkerRegistry::new());
    let tokenizer_registry = Arc::new(TokenizerRegistry::new());
    let router_config = regular_config();

    // Hold strong Arcs to both registries: the maintainer holds them only by `Weak`.
    let handle = spawn_readiness_maintainer(
        state.clone(),
        registry.clone(),
        tokenizer_registry.clone(),
        router_config,
    );

    registry
        .register(http_worker("http://w1:8080", WorkerStatus::Ready))
        .unwrap();

    let became_ready = tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            if state.readiness().workers_ready {
                return;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await;
    assert!(
        became_ready.is_ok(),
        "maintainer did not pick up the Registered event"
    );

    handle.abort();
}

#[tokio::test(start_paused = true)]
async fn maintainer_checkpoint_sees_a_status_set_on_the_worker_itself() {
    let state = probe_state();
    let registry = Arc::new(WorkerRegistry::new());
    let tokenizer_registry = Arc::new(TokenizerRegistry::new());
    let worker = http_worker("http://w1:8080", WorkerStatus::Ready);
    registry.register(Arc::clone(&worker)).unwrap();

    let handle = spawn_readiness_maintainer(
        state.clone(),
        registry.clone(),
        tokenizer_registry.clone(),
        regular_config(),
    );
    assert!(
        state.readiness().workers_ready,
        "the initial recompute sees the Ready worker"
    );

    worker.set_status(WorkerStatus::NotReady);
    tokio::time::sleep(CHECKPOINT_INTERVAL + Duration::from_millis(1)).await;
    assert!(
        !state.readiness().workers_ready,
        "the checkpoint re-derived readiness without a worker event"
    );

    handle.abort();
}

#[tokio::test]
async fn maintainer_exits_when_registry_dropped() {
    let state = probe_state();
    let registry = Arc::new(WorkerRegistry::new());
    let tokenizer_registry = Arc::new(TokenizerRegistry::new());

    let handle = spawn_readiness_maintainer(
        state,
        registry.clone(),
        tokenizer_registry.clone(),
        regular_config(),
    );

    drop(registry);
    drop(tokenizer_registry);

    let exited = tokio::time::timeout(Duration::from_secs(5), handle).await;
    assert!(
        matches!(exited, Ok(Ok(()))),
        "maintainer must exit once the registries are dropped, got {exited:?}"
    );
}

mod under_a_share_of_auto;

#[cfg(any(target_os = "linux", target_os = "macos"))]
mod under_a_controller {
    use std::net::SocketAddr;

    use smg_grand_central::{
        engine::{Role, WireModes},
        service::{
            controller::{Controller, Scope, State},
            worker_follower::WorkerFollowerSettings,
        },
        store::{HealthPolicy, MemoryStore, Registrant, WorkerFacts},
        worker_host::Objects,
    };
    use smg_worker::test_support::RefusedAddress;
    use tokio::sync::oneshot;

    use super::*;
    use crate::{
        app_context::worker_follower_tests::{controller_config, controller_shutdown},
        server::{build_app_context, start_observability, Extensions, ServerConfig},
    };

    const WAIT: Duration = Duration::from_secs(10);

    const SHARES_BY_THE_COUNT: &str = "apiVersion: smg.policy/v1\nprofiles:\n  default:\n    filter: [healthy]\n    pick: random\nadmissions:\n  batch:\n    rate_limits:\n    - requests_per_minute: 600\nbindings:\n- match: {model: \"*\"}\n  profile: default\n  admission: batch\n";

    fn follower_of(address: SocketAddr, registry: &Arc<WorkerRegistry>) -> Arc<ListFollower> {
        let settings =
            WorkerFollowerSettings::of(address.to_string(), None, "test-gateway".to_owned());
        Arc::new(ListFollower::start(
            settings,
            Arc::new(MemoryStore::new()),
            Arc::new(Objects::new(Arc::clone(registry))),
            || {},
        ))
    }

    async fn answer(state: &ProbeState) -> (StatusCode, serde_json::Value) {
        let response = state.readiness_response();
        (response.status(), json_of(response).await)
    }

    #[tokio::test]
    async fn a_gateway_under_a_controller_is_not_ready_before_the_first_worker_list() {
        let unserved = RefusedAddress::reserve();
        let registry = Arc::new(WorkerRegistry::new());
        let follower = follower_of(unserved.addr(), &registry);
        let inflight_tracker = InFlightRequestTracker::new();
        let state = ProbeState::following(inflight_tracker.clone(), Some(&follower), None);
        let under_none = probe_state();

        registry
            .register(http_worker("http://w1:8080", WorkerStatus::Ready))
            .unwrap();
        for state in [&state, &under_none] {
            recompute(state, &registry, &regular_config());
        }
        assert_eq!(answer(&under_none).await.0, StatusCode::OK);
        let response = state.readiness_response();
        assert!(response.extensions().get::<ProbeResponse>().is_some());
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            json_of(response).await,
            json!({
                "status": "not ready",
                "reason": "no worker list from the controller yet (--grand-central-address)"
            })
        );

        inflight_tracker.begin_drain();
        let (status, body) = answer(&state).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(body["reason"], "draining");
    }

    #[tokio::test]
    async fn the_first_worker_list_hands_readiness_to_the_registry() {
        let mut controller = Controller::bind(controller_config()).await.expect("bind");
        controller
            .identity_as_told("gateway")
            .expect("a listener of the configuration");
        let address = controller
            .addresses()
            .of(Scope::Gateway)
            .expect("the gateway's listener");
        let mut leads = controller.readiness();
        let (stop, stopped) = oneshot::channel::<()>();
        let serve = controller.serve(controller_shutdown(stopped));
        let registry = Arc::new(WorkerRegistry::new());
        let followed = async {
            assert_eq!(leads.wait_for(State::Leader).await, Some(State::Leader));
            let follower = follower_of(address, &registry);
            let state = ProbeState::following(InFlightRequestTracker::new(), Some(&follower), None);
            recompute(&state, &registry, &regular_config());
            assert_eq!(
                answer(&state).await.1["reason"],
                NO_LIST_FROM_THE_CONTROLLER
            );
            tokio::time::timeout(WAIT, async {
                while answer(&state).await.1["reason"] == NO_LIST_FROM_THE_CONTROLLER {
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
            })
            .await
            .expect("the first worker list arrives");
            let (status, body) = answer(&state).await;
            assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
            assert_eq!(body["reason"], "insufficient healthy workers");

            registry
                .register(http_worker("http://w1:8080", WorkerStatus::Ready))
                .unwrap();
            recompute(&state, &registry, &regular_config());
            assert_eq!(answer(&state).await.0, StatusCode::OK);
            stop.send(()).expect("the controller serves");
            (state, follower)
        };
        let (served, (state, follower)) = tokio::join!(serve, followed);
        served.expect("the controller stops");
        assert_eq!(answer(&state).await.0, StatusCode::OK);

        drop(follower);
        let (status, body) = answer(&state).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(body["reason"], NO_LIST_FROM_THE_CONTROLLER);
    }

    #[tokio::test]
    async fn the_gateways_readiness_follows_the_words_of_a_pushed_spec() {
        let router_config = RouterConfig {
            grand_central: true,
            grand_central_address: Some("127.0.0.1:1".to_owned()),
            pd_pairing_mode: PdPairingMode::Lenient,
            worker_overload_shed: false,
            ..prepared_config()
        };
        let config = ServerConfig::minimal(router_config.clone());
        let app = build_app_context(&config, Extensions::new())
            .await
            .expect("the gateway starts");
        let (policies, workers) = (&app.policy_registry, &app.worker_registry);
        let engine = policies.engine().expect("the gateway's own engine");
        for worker in pool_the_words_tell_apart().get_all() {
            workers.register(worker).expect("a worker of the pool");
        }
        let state = start_observability(&config, &app, None)
            .await
            .expect("the probe state of the gateway's own server");
        let entry = || state.readiness().models[0].clone();
        assert!(entry().ready, "the settings' own words hold a pipeline");

        let push = |pairing: Pairing, shed: bool| {
            let mut document = supplied(pairing, shed);
            document.generation = engine.spec().generation() + 1;
            let spec = router_config
                .hosted_policy(&document, &router_config.stage_table(None))
                .expect("the pushed spec is checked");
            let put = policies.put_pushed(engine, workers, document, spec);
            assert!(put.is_ok(), "the engine takes its next number");
        };
        for (pairing, shed) in [(Pairing::Lenient, true), (Pairing::Strict, false)] {
            push(pairing, shed);
            recompute(&state, workers, &router_config);
            let reason = Some("no_compatible_epd_pipeline");
            assert_eq!(entry().reason, reason, "{pairing:?}, shed {shed}");
        }

        push(Pairing::Lenient, false);
        let turned = tokio::time::timeout(WAIT, async {
            while !entry().ready {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        });
        turned.await.expect("a checkpoint reads the pushed words");
    }

    #[tokio::test]
    async fn a_fresh_gateway_under_a_new_leader_is_not_ready_until_its_first_count() {
        let file = tempfile::NamedTempFile::new().expect("a spec file");
        std::fs::write(file.path(), SHARES_BY_THE_COUNT).expect("the spec is written");
        let mut controller = Controller::bind(controller_config()).await.expect("bind");
        controller
            .identity_as_told("gateway")
            .expect("a listener of the configuration");
        controller
            .spec_file(file.path())
            .await
            .expect("the controller takes the file's spec");
        let address = controller
            .addresses()
            .of(Scope::Gateway)
            .expect("the gateway's listener");
        let mut leads = controller.readiness();
        let (store, holder) = (controller.store(), controller.workers());
        let (stop, stopped) = oneshot::channel::<()>();
        let serve = controller.serve(controller_shutdown(stopped));
        let unserved = RefusedAddress::reserve();
        let url = format!("http://{}", unserved.addr());
        let followed = async {
            assert_eq!(leads.wait_for(State::Leader).await, Some(State::Leader));
            let router_config = RouterConfig {
                grand_central: true,
                grand_central_address: Some(address.to_string()),
                ..RouterConfig::default()
            };
            let config = ServerConfig::minimal(router_config.clone());
            let app = build_app_context(&config, Extensions::new())
                .await
                .expect("the gateway starts");
            let state = start_observability(&config, &app, None)
                .await
                .expect("the probe state of the gateway's own server");
            let engine = app
                .policy_registry
                .engine()
                .expect("the gateway's own engine");

            let stated = WorkerFacts {
                key: url.clone(),
                engine: url.clone(),
                incarnation: 1,
                role: Role::Single,
                wire_modes: WireModes::HTTP,
                models: vec!["followed-model".to_owned()],
                dp_size: 1,
                health: HealthPolicy {
                    probes: false,
                    ..HealthPolicy::default()
                },
                ..WorkerFacts::default()
            };
            let id = holder
                .upsert(&store, stated, Registrant::Control)
                .expect("the controller's store takes the row")
                .id();
            let revision = holder.read_row(id).expect("the row stands").revision;
            holder.connect_row(&store, id, revision);
            let healthy = || {
                let workers = app.worker_registry.get_all();
                workers.iter().any(|worker| worker.is_healthy())
            };

            tokio::time::timeout(WAIT, async {
                while !(healthy() && engine.awaits_hosts()) {
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
                while answer(&state).await.1["reason"] == NO_LIST_FROM_THE_CONTROLLER {
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
            })
            .await
            .expect("the worker and the pushed spec arrive ahead of a first count");
            let (status, body) = answer(&state).await;
            assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
            assert_eq!(body["reason"], NO_COUNT_OF_GATEWAYS, "{body}");

            let ready = tokio::time::timeout(2 * WAIT, async {
                loop {
                    recompute(&state, &app.worker_registry, &router_config);
                    if answer(&state).await.0 == StatusCode::OK {
                        break;
                    }
                    tokio::time::sleep(Duration::from_millis(50)).await;
                }
            })
            .await;
            let (status, body) = answer(&state).await;
            assert!(ready.is_ok(), "readiness stays at {status}: {body}");
            assert!(!engine.awaits_hosts());
            let mut page = String::new();
            engine.render_series(&mut page);
            assert!(
                page.lines().any(|line| line == "smg_policy_hosts 1"),
                "the engine holds the controller's count: {page}"
            );
            stop.send(()).expect("the controller serves");
        };
        let (served, ()) = tokio::join!(serve, followed);
        served.expect("the controller stops");
    }
}

#[test]
fn startup_with_future_is_send() {
    use crate::server::{startup, startup_with, Extensions, ServerConfig};

    fn assert_send<T: Send>(_: &T) {}

    let s = startup(ServerConfig::minimal(RouterConfig::default()));
    assert_send(&s);
    let sw = startup_with(
        ServerConfig::minimal(RouterConfig::default()),
        Extensions::new(),
    );
    assert_send(&sw);
}

/// Reserves `N` distinct loopback ports on Linux via non-listening `SO_REUSEADDR` sockets so
/// parallel tests cannot claim them before bind or rebind; on Linux a reserved port accepts
/// only `SO_REUSEADDR` binds.
#[must_use = "ports stay reserved only while the guard lives"]
struct ReservedPorts<const N: usize> {
    ports: [u16; N],
    _guards: Option<[TcpSocket; N]>,
}

fn reserve_distinct_unused_ports<const N: usize>() -> ReservedPorts<N> {
    let sockets: [TcpSocket; N] = array::from_fn(|_| {
        let socket = TcpSocket::new_v4().expect("create IPv4 TCP socket");
        socket.set_reuseaddr(true).expect("enable SO_REUSEADDR");
        socket
            .bind(SocketAddr::from((Ipv4Addr::LOCALHOST, 0)))
            .expect("bind ephemeral port");
        socket
    });
    let ports = sockets
        .each_ref()
        .map(|socket| socket.local_addr().expect("local addr").port());
    let guards = cfg!(target_os = "linux").then_some(sockets);
    ReservedPorts {
        ports,
        _guards: guards,
    }
}

/// On a current-thread runtime an aborted but unjoined task still holds its port, so a missing
/// join fails the immediate rebind.
#[tokio::test]
async fn startup_with_bind_failure_releases_metrics_and_probe_ports_for_immediate_rebind() {
    use metrics_exporter_prometheus::PrometheusBuilder;

    use crate::{
        observability::metrics::PrometheusConfig,
        server::{startup_with_metrics_handle, Extensions, ServerConfig},
    };

    let occupied_data = std::net::TcpListener::bind("127.0.0.1:0").expect("bind data port");
    let data_addr = occupied_data.local_addr().expect("data addr");
    let data_port = data_addr.port();

    let recorder = PrometheusBuilder::new().build_recorder();
    let expected_http_err = format!("Failed to bind the HTTP listener on {data_addr}");

    // Also run with no probe so no probe-shutdown yield masks an unjoined metrics task.
    for with_probe in [true, false] {
        let reserved = {
            let mut tries = 0u8;
            loop {
                let reserved = reserve_distinct_unused_ports::<2>();
                let [m_port, p_port] = reserved.ports;

                let router_config = RouterConfig {
                    host: "127.0.0.1".to_string(),
                    port: data_port,
                    health_check_port: with_probe.then_some(p_port),
                    disable_tokenizer_autoload: true,
                    ..RouterConfig::default()
                };
                let config = ServerConfig {
                    prometheus_config: Some(PrometheusConfig {
                        host: "127.0.0.1".to_string(),
                        port: m_port,
                        duration_buckets: None,
                    }),
                    ..ServerConfig::minimal(router_config)
                };

                let Err(err) =
                    startup_with_metrics_handle(config, Extensions::new(), Some(recorder.handle()))
                        .await
                else {
                    panic!(
                        "startup_with must fail when data port is already occupied (with_probe = {with_probe})"
                    );
                };
                let msg = err.to_string();
                if msg.contains(&expected_http_err) {
                    break reserved;
                }
                // Retry with fresh ephemeral ports if a side listener hit a
                // transient port collision before reaching HTTP listener bind.
                let is_side_port_collision = msg.contains("failed to bind metrics server")
                    || (with_probe && msg.contains("failed to bind probe listener"));
                tries += 1;
                assert!(
                    is_side_port_collision && tries < 8,
                    "expected HTTP listener bind failure ({expected_http_err}, with_probe = {with_probe}), got: {msg} (on Linux, reserved ports accept only SO_REUSEADDR binds)"
                );
            }
        };
        let [metrics_port, probe_port] = reserved.ports;

        std::net::TcpListener::bind(("127.0.0.1", metrics_port)).unwrap_or_else(|e| {
            panic!(
                "metrics port {metrics_port} must be immediately rebindable after startup_with fails (with_probe = {with_probe}): {e}"
            )
        });
        if with_probe {
            std::net::TcpListener::bind(("127.0.0.1", probe_port)).unwrap_or_else(|e| {
                panic!(
                    "probe port {probe_port} must be immediately rebindable after startup_with fails (with_probe = {with_probe}): {e}"
                )
            });
        }

        drop(reserved);
    }
    drop(occupied_data);
}

#[tokio::test]
async fn startup_with_rejects_unmatched_ca_source_digest_before_prometheus_init() {
    use crate::{
        config::RouterConfigBuilder,
        observability::metrics::PrometheusConfig,
        server::{startup_with_metrics_handle, Extensions, ServerConfig},
        test_certs::TestCertificates,
    };

    let certs1 = TestCertificates::generate().expect("certs1");
    let certs2 = TestCertificates::generate().expect("certs2");
    let ca1 = std::fs::read(&certs1.ca_cert_path).expect("ca1");
    let ca2 = std::fs::read(&certs2.ca_cert_path).expect("ca2");

    let dir = tempfile::tempdir().expect("tempdir");
    let ca_path = dir.path().join("early-validate-ca.crt");
    let ca_path_str = ca_path.to_str().expect("utf8").to_string();
    std::fs::write(&ca_path, &ca1).expect("write ca1");

    let mut router_config = RouterConfigBuilder::default()
        .add_ca_certificates(vec![ca_path_str.clone()])
        .build()
        .expect("build RouterConfig");
    router_config.ca_certificates[0] = ca2;

    // Leave `prebuilt_metrics_handle` as `None`: if CA digest validation ran after the Prometheus
    // recorder install, a second call would panic in `set_global_recorder`.
    let make_config = || ServerConfig {
        secrets_auto_reload: true,
        prometheus_config: Some(PrometheusConfig {
            host: "127.0.0.1".to_string(),
            port: 29001,
            duration_buckets: None,
        }),
        ..ServerConfig::minimal(router_config.clone())
    };

    for attempt in 0..2 {
        let err = startup_with_metrics_handle(make_config(), Extensions::new(), None)
            .await
            .expect_err("unmatched CA source digest must fail startup");
        let msg = err.to_string();
        assert!(
            msg.contains(&ca_path_str),
            "attempt {attempt} must name mismatched CA source path ({ca_path_str}), got: {msg}"
        );
    }
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[tokio::test]
async fn startup_with_rejects_mismatched_controller_client_key_before_prometheus_init() {
    use crate::{
        config::RouterConfig,
        observability::metrics::PrometheusConfig,
        server::{startup_with_metrics_handle, Extensions, ServerConfig},
        test_certs::TestCertificates,
    };

    let certs = TestCertificates::generate().expect("certs");
    let (cert1, _key1) = certs.node_identity("gw-1").expect("gw-1 identity");
    let (_cert2, key2) = certs.node_identity("gw-2").expect("gw-2 identity");
    let missing_ca = certs.temp_dir.path().join("missing-ca.pem");

    let cases = [
        (
            RouterConfig {
                grand_central: true,
                grand_central_address: Some("127.0.0.1:30100".to_owned()),
                grand_central_ca_cert_path: Some(certs.ca_cert_str().to_owned()),
                grand_central_client_cert_path: Some(cert1.display().to_string()),
                grand_central_client_key_path: Some(key2.display().to_string()),
                ..RouterConfig::default()
            },
            "--grand-central-client-key-path",
            "does not match",
        ),
        (
            RouterConfig {
                grand_central: true,
                grand_central_address: Some("127.0.0.1:30100".to_owned()),
                grand_central_ca_cert_path: Some(missing_ca.display().to_string()),
                ..RouterConfig::default()
            },
            "--grand-central-ca-cert-path",
            "missing-ca.pem",
        ),
    ];

    for (router_config, expected_flag, expected_reason) in cases {
        let make_config = || ServerConfig {
            prometheus_config: Some(PrometheusConfig {
                host: "127.0.0.1".to_string(),
                port: 29002,
                duration_buckets: None,
            }),
            ..ServerConfig::minimal(router_config.clone())
        };
        for attempt in 0..2 {
            let err = startup_with_metrics_handle(make_config(), Extensions::new(), None)
                .await
                .expect_err("unusable controller TLS must fail startup");
            let msg = err.to_string();
            assert!(
                msg.contains(expected_flag) && msg.contains(expected_reason),
                "attempt {attempt}: expected {expected_flag} and {expected_reason}, got: {msg}"
            );
        }
    }
}
