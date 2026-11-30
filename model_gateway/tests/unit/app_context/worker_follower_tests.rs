//! A gateway under a controller (`grand_central_address`): the start follows
//! the controller's worker list into the gateway's own registry, the
//! gateway's own engine places a request on a worker only the controller was
//! told, and a worker the controller removed is sent nothing more. And the
//! name the gateway states to its controller.
//!
//! The cases stand on the two targets that build the follower.
#![cfg(any(target_os = "linux", target_os = "macos"))]

use std::{
    net::{Ipv4Addr, SocketAddr},
    sync::atomic::{AtomicUsize, Ordering},
};

use axum::http::{header::CONTENT_TYPE, StatusCode};
use openai_protocol::generate::GenerateRequest;
use smg_grand_central::{
    engine::Role,
    service::{
        controller::{Config, Controller, Listener, Scope, State},
        worker_follower::WorkerFollowerSettings,
    },
    store::{token, HealthPolicy, MemoryStore, Registrant, WorkerFacts},
    worker_host::Objects,
};
use tokio::sync::oneshot;

use super::*;
use crate::routers::http::router::Router;

const MODEL: &str = "sample-model";
/// How long a step of another task may take: far more than a busy machine
/// needs.
const WITHIN: Duration = Duration::from_secs(20);

/// A loopback address whose port the system picks.
pub(crate) fn loopback() -> SocketAddr {
    SocketAddr::from((Ipv4Addr::LOCALHOST, 0))
}

/// The stock controller's shape on loopback ports the system picks, with
/// short shutdown bounds: for every case of the gateway that serves a
/// controller.
pub(crate) fn controller_config() -> Config {
    let listener = |name: &str, scope| Listener::of(name.to_owned(), loopback(), vec![scope], None);
    let mut config = Config::of(
        "test-controller".to_owned(),
        vec![
            listener("gateway", Scope::Gateway),
            listener("control", Scope::Control),
            listener("replication", Scope::Replication),
        ],
        loopback(),
    );
    config.shutdown_settle = Duration::ZERO;
    config.shutdown_grace = Duration::from_secs(5);
    config.decide_shards = 1;
    config
}

/// A loopback worker that answers every `/generate`, and the count of the
/// requests it was sent.
#[expect(
    clippy::disallowed_methods,
    reason = "test stub server lives for the duration of the test process"
)]
async fn counting_worker() -> (String, Arc<AtomicUsize>) {
    let count = Arc::new(AtomicUsize::new(0));
    let seen = Arc::clone(&count);
    let answers = axum::Router::new().route(
        "/generate",
        axum::routing::post(move || {
            seen.fetch_add(1, Ordering::SeqCst);
            async { ([(CONTENT_TYPE, "application/json")], r#"{"text":"ok"}"#) }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a loopback port");
    let address = listener.local_addr().expect("the port's address");
    tokio::spawn(async move {
        axum::serve(listener, answers)
            .await
            .expect("the stub serves");
    });
    (format!("http://{address}"), count)
}

/// Waits until `reached` holds, or panics with `what` once [`WITHIN`] has
/// passed: the follower's task is a task of its own.
async fn until(what: &str, mut reached: impl FnMut() -> bool) {
    let waited = tokio::time::timeout(WITHIN, async {
        while !reached() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    });
    waited
        .await
        .unwrap_or_else(|_| panic!("timed out waiting for {what}"));
}

/// The status of one `/generate` request of [`MODEL`] through the gateway's
/// regular HTTP router.
async fn generate(router: &Router) -> StatusCode {
    let request: GenerateRequest =
        serde_json::from_value(serde_json::json!({ "text": "hello", "model": MODEL }))
            .expect("a generate request");
    router
        .route_typed_request(None, None, request, "/generate", MODEL)
        .await
        .status()
}

/// The gateway's configuration names a controller's address and no worker.
/// A worker the controller alone is told comes to stand in the gateway's own
/// registry, the gateway's own engine places a request on it, and the worker
/// answers it. Once the controller removed the worker, the registry holds
/// none, and the next request is sent to nobody: its model has no worker.
#[tokio::test]
async fn a_gateway_under_a_controller_serves_a_request_on_a_worker_the_controller_told() {
    let mut controller = Controller::bind(controller_config())
        .await
        .expect("the controller binds");
    controller
        .identity_as_told("gateway")
        .expect("a listener of the configuration");
    let address = controller
        .addresses()
        .of(Scope::Gateway)
        .expect("the gateway scope is mounted");
    let mut readiness = controller.readiness();
    let (store, holder) = (controller.store(), controller.workers());
    let (stop, stopped) = oneshot::channel::<()>();
    let served = controller.serve(async {
        let _ = stopped.await;
    });

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let config = RouterConfig {
            grand_central: true,
            grand_central_address: Some(address.to_string()),
            ..RouterConfig::default()
        };
        assert_eq!(config.mode.worker_count(), 0);
        let app = AppContext::from_config(config, 60, None, None)
            .await
            .expect("the gateway starts");
        let app = Arc::new(app);
        assert!(app.follows_controller());
        assert!(app.policy_registry.engine().is_some());
        assert!(app.worker_registry.get_all().is_empty());

        // A worker the controller alone is told, made ready there as a
        // registration makes one.
        let (url, sent) = counting_worker().await;
        let stated = WorkerFacts {
            key: url.clone(),
            engine: url.clone(),
            incarnation: 1,
            role: Role::Single,
            models: vec![MODEL.to_owned()],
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

        // The follower lays it in the gateway's own registry.
        let followed = || {
            let workers = app.worker_registry.get_all();
            workers.len() == 1 && workers[0].url() == url && workers[0].is_healthy()
        };
        until("the worker the controller told", followed).await;

        let router = Router::new(&app).await.expect("the HTTP router");
        assert_eq!(generate(&router).await, StatusCode::OK);
        assert_eq!(sent.load(Ordering::SeqCst), 1);

        // The controller removes the worker: the gateway's registry lets it
        // go, and the next request is sent to nobody. It is answered as a
        // request for a model nobody serves is.
        let revision = holder.read_row(id).expect("the row stands").revision;
        holder
            .remove(&store, id, revision)
            .expect("the controller's store takes the removal");
        until("the removal the controller told", || {
            app.worker_registry.get_all().is_empty()
        })
        .await;
        assert_eq!(generate(&router).await, StatusCode::NOT_FOUND);
        assert_eq!(sent.load(Ordering::SeqCst), 1);

        stop.send(()).expect("the controller still serves");
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("the controller stops clean");
}

/// A gateway whose configuration names no address follows nothing: its
/// context holds no follower, under either decider.
#[tokio::test]
async fn a_gateway_under_no_address_holds_no_follower() {
    for grand_central in [false, true] {
        let config = RouterConfig {
            grand_central,
            ..RouterConfig::default()
        };
        let app = AppContext::from_config(config, 60, None, None)
            .await
            .expect("the gateway starts");
        assert!(!app.follows_controller());
        assert!(app.worker_follower.is_none());
    }
}

/// A context built from a configuration nobody validated meets the
/// validator's refusal of its address, in the validator's words, and dials
/// nothing.
#[tokio::test]
async fn a_start_under_an_address_the_validator_refuses_ends_in_its_words() {
    let config = RouterConfig {
        grand_central: false,
        grand_central_address: Some("controller:30100".to_owned()),
        ..RouterConfig::default()
    };
    let refused = AppContext::from_config(config, 60, None, None)
        .await
        .expect_err("the start is refused");
    assert!(
        refused.starts_with("Grand Central: ") && refused.contains("--grand-central on"),
        "{refused}"
    );
}

/// The gateway states its host's name and its listen port where a
/// controller takes the two for a name: one token of at most 253 bytes. For
/// any other, and for a host that states none, it states a name of its own
/// making, which a controller takes too, and two of those differ.
#[test]
fn the_gateway_states_its_hosts_name_where_a_controller_takes_it() {
    // With the port's five digits and its dash the name is 253 bytes long.
    let longest = "n".repeat(247);
    for taken in ["smg-router-7c9f4", longest.as_str()] {
        let stated = gateway_name(Some(taken.to_owned()), 30000);
        assert_eq!(stated, format!("{taken}-30000"));
        // The same over a restart, and apart for a second gateway of the
        // host, which listens on another port.
        assert_eq!(stated, gateway_name(Some(taken.to_owned()), 30000));
        assert_ne!(stated, gateway_name(Some(taken.to_owned()), 30001));
    }
    let too_long = "n".repeat(248);
    for (refused, port) in [
        (None, 30000),
        (Some(""), 30000),
        (Some("two,names"), 30000),
        (Some("a name"), 30000),
        (Some(too_long.as_str()), 30000),
        // A port the system picks is a test's or a library host's: two of
        // them on one host state two names.
        (Some("smg-router-7c9f4"), 0),
    ] {
        let made = gateway_name(refused.map(str::to_owned), port);
        assert!(
            made.starts_with("smg-") && token(&made),
            "{refused:?} on port {port}: {made}"
        );
        assert_ne!(made, gateway_name(refused.map(str::to_owned), port));
    }
}

/// A served controller takes the longest name this gateway makes: the
/// follower that states it is told the first list. The bound is the
/// contract's, 253 bytes, and each side writes it: this case fails where
/// the controller's falls under the gateway's.
#[tokio::test]
async fn a_served_controller_takes_the_longest_name_the_gateway_makes() {
    let mut controller = Controller::bind(controller_config())
        .await
        .expect("the controller binds");
    controller
        .identity_as_told("gateway")
        .expect("a listener of the configuration");
    let address = controller
        .addresses()
        .of(Scope::Gateway)
        .expect("the gateway scope is mounted");
    let mut readiness = controller.readiness();
    let (stop, stopped) = oneshot::channel::<()>();
    let served = controller.serve(async {
        let _ = stopped.await;
    });

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let longest = gateway_name(Some("n".repeat(247)), 30000);
        assert_eq!(longest.len(), 253);
        let settings = WorkerFollowerSettings::of(address.to_string(), None, longest);
        let registry = Arc::new(WorkerRegistry::new());
        let follower = ListFollower::start(
            settings,
            Arc::new(MemoryStore::new()),
            Arc::new(Objects::new(registry)),
            || {},
        );
        until("the first list under the longest name", || {
            follower.has_first_snapshot()
        })
        .await;
        follower.stop().await;
        stop.send(()).expect("the controller still serves");
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("the controller stops clean");
}

/// A prefill and decode pair the controller told, each side with a KV
/// connector, reads on the gateway the connector mode a pair the gateway
/// registered itself reads: its dispatch hands the pair's blocks on as it
/// does there. The connector crosses among the labels of the controller's
/// row, and the object the follower lays states it where the dispatch reads
/// it. A side that read as naming no connector would have its decode
/// compute the prompt again.
///
/// One prefill's row holds its engine's KV transfer id too, among its
/// labels, and the object the follower lays states it: a handoff to that
/// side is minted for the id. A side whose row holds none states none.
#[tokio::test]
async fn a_followed_pair_reads_the_connector_mode_a_registered_pair_reads() {
    use openai_protocol::worker::RuntimeType;
    use smg_worker::identity::basic::WorkerType;

    use crate::routers::{
        common::kv_transfer::{connector_mode_for_worker, KvConnectorMode},
        grpc::backend_client::BasicWorkerBuilder,
    };

    let mut controller = Controller::bind(controller_config())
        .await
        .expect("the controller binds");
    controller
        .identity_as_told("gateway")
        .expect("a listener of the configuration");
    let address = controller
        .addresses()
        .of(Scope::Gateway)
        .expect("the gateway scope is mounted");
    let mut readiness = controller.readiness();
    let (store, holder) = (controller.store(), controller.workers());
    let (stop, stopped) = oneshot::channel::<()>();
    let served = controller.serve(async {
        let _ = stopped.await;
    });

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let config = RouterConfig {
            grand_central: true,
            grand_central_address: Some(address.to_string()),
            ..RouterConfig::default()
        };
        let app = AppContext::from_config(config, 60, None, None)
            .await
            .expect("the gateway starts");
        assert!(app.follows_controller());

        // Two pairs the controller alone is told. Each side names its KV
        // connector as a registration's row names it: among its labels.
        let told = [
            ("http://nixl-prefill:8000", Role::Prefill, "NixlConnector"),
            ("http://nixl-decode:8000", Role::Decode, "NixlConnector"),
            (
                "http://mooncake-prefill:8000",
                Role::Prefill,
                "MooncakeConnector",
            ),
            (
                "http://mooncake-decode:8000",
                Role::Decode,
                "MooncakeConnector",
            ),
        ];
        // The side whose row holds a KV transfer engine id, and the id.
        let minted_for = ("http://mooncake-prefill:8000", "engine-7c9f4");
        for (url, role, connector) in told {
            let engine_id = (url == minted_for.0).then_some(("kv_engine_id", minted_for.1));
            let labels = [("kv_connector", connector)]
                .into_iter()
                .chain(engine_id)
                .map(|(name, value)| (name.to_owned(), value.to_owned()))
                .collect();
            let stated = WorkerFacts {
                key: url.to_owned(),
                engine: url.to_owned(),
                incarnation: 1,
                role,
                engine_kind: "vllm".to_owned(),
                models: vec![MODEL.to_owned()],
                dp_size: 1,
                bootstrap_port: Some(8998),
                labels,
                health: HealthPolicy {
                    probes: false,
                    ..HealthPolicy::default()
                },
                ..WorkerFacts::default()
            };
            holder
                .upsert(&store, stated, Registrant::Control)
                .expect("the controller's store takes the row");
        }
        until("the pairs the controller told", || {
            app.worker_registry.get_all().len() == told.len()
        })
        .await;

        for (url, role, connector) in told {
            let followed = app
                .worker_registry
                .get_by_url(url)
                .expect("the followed side");
            let kind = match role {
                Role::Prefill => WorkerType::Prefill,
                _ => WorkerType::Decode,
            };
            // The id a handoff to the side is minted for: its row's own.
            let stated = (url == minted_for.0).then_some(minted_for.1);
            assert_eq!(followed.kv_engine_id().as_deref(), stated, "{url}");
            // What a registration of the same side states: its connector,
            // and its engine's id where the engine states one.
            let mut registered = BasicWorkerBuilder::new(url)
                .worker_type(kind)
                .runtime_type(RuntimeType::Vllm)
                .kv_connector(connector)
                .bootstrap_port(Some(8998));
            if let Some(id) = stated {
                registered = registered.kv_engine_id(id);
            }
            let registered = registered.build();
            let mode = connector_mode_for_worker(followed.as_ref());
            assert_eq!(mode, connector_mode_for_worker(&registered), "{url}");
            assert_ne!(mode, KvConnectorMode::Passthrough, "{url}");
        }

        stop.send(()).expect("the controller still serves");
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("the controller stops clean");
}
