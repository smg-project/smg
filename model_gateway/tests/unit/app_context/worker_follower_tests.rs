#![cfg(any(target_os = "linux", target_os = "macos"))]

use std::{
    collections::HashMap,
    net::{Ipv4Addr, SocketAddr},
    path::Path,
    sync::{
        atomic::{AtomicUsize, Ordering},
        mpsc,
    },
    time::Instant,
};

use axum::{
    body::Body,
    http::{
        header::{CONTENT_LENGTH, CONTENT_TYPE},
        HeaderMap, HeaderValue, Method, Request, StatusCode, Version,
    },
    response::Response,
};
use bytes::Bytes;
use futures::future::{select, Either};
use openai_protocol::{
    generate::GenerateRequest,
    model_card::ModelCard,
    transcription::{AudioFile, TranscriptionRequest},
    worker::WorkerStatus,
    UNKNOWN_MODEL_ID,
};
use smg_grand_central::{
    document::{BindingSpec, SpecError},
    engine::{fingerprint, Role, WireModes},
    service::{
        client::Link,
        controller::{Config, Controller, LeasePlace, Listener, Scope, State},
        proto::{GatewayAckRow, LeaseRow},
        worker_follower::WorkerFollowerSettings,
    },
    store::{
        token, GatewayId, HealthPolicy, HttpVersion, MemoryStore, Reachability, Registrant,
        WorkerFacts,
    },
    worker_host::{self, Objects},
};
use smg_worker::{
    health::{
        circuit_breaker::{CircuitBreaker, CircuitBreakerConfig as WorkerBreaker, CircuitState},
        resilience::resolve_resilience,
    },
    identity::basic::{BasicWorker, ConnectionMode, Worker, WorkerType},
    test_support::no_health_check,
    worker::ResilienceUpdate,
};
use tokio::sync::{oneshot, watch, Notify};

use super::*;
use crate::{
    config::PdPairingMode,
    middleware::{scheduler::PRIORITY_HEADER, test_support::json_of, TenantRequestMeta},
    routers::{
        common::{
            pair_index::PdWire,
            placement::{
                self,
                hold::{banded_spec, holding_spec, holding_spec_by, tenant_bound_spec},
                select_pair, PlacementFailure, PlacementInputs, Stated,
            },
            snapshot::{RoutingPool, WorkerRegistryExt},
        },
        grpc::backend_client::BasicWorkerBuilder,
        http::router::Router,
        RouterTrait,
    },
    tenant::{RouteRequestMeta, TenantKey},
};

mod block_size;
mod breaker_defaults;
mod followed_overload;
mod heard_cache_events;
mod limit_count_only;
mod limit_trued_up;
mod mirrored_copies;
mod pd_admission_window;
pub(crate) mod unproven_list;

pub(crate) const MODEL: &str = "sample-model";
pub(crate) const ANSWER_WAIT_MS: i64 = 50;
const TRANSCRIPTIONS: &str = "/v1/audio/transcriptions";
const WITHIN: Duration = Duration::from_secs(20);

pub(crate) fn loopback() -> SocketAddr {
    SocketAddr::from((Ipv4Addr::LOCALHOST, 0))
}

/// Share one shutdown future type across tests so `Controller::serve` compiles once
/// for all of their one-shot channels. Dropping the sender also requests shutdown.
pub(crate) async fn controller_shutdown(stopped: oneshot::Receiver<()>) {
    let _ = stopped.await;
}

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

#[expect(
    clippy::disallowed_methods,
    reason = "test stub server lives for the duration of the test process"
)]
async fn counting_worker() -> (String, Arc<AtomicUsize>) {
    let count = Arc::new(AtomicUsize::new(0));
    let seen = Arc::clone(&count);
    let answer = move || {
        seen.fetch_add(1, Ordering::SeqCst);
        async { ([(CONTENT_TYPE, "application/json")], r#"{"text":"ok"}"#) }
    };
    let answers = axum::Router::new()
        .route("/generate", axum::routing::post(answer.clone()))
        .route(TRANSCRIPTIONS, axum::routing::post(answer));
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

/// Waits until `reached` holds, or panics with `what`.
pub(crate) async fn until(what: &str, reached: impl FnMut() -> bool) {
    placement::hold::until(what, reached).await;
}

const HELD: Duration = Duration::from_millis(300);

/// Keep the returned answers while the last request must wait: each placement holds its send.
pub(crate) async fn until_one_waits<F>(mut start: impl FnMut() -> F) -> (Vec<F::Output>, F)
where
    F: std::future::Future + Unpin,
{
    let mut ahead = Vec::new();
    let began = Instant::now();
    loop {
        assert!(began.elapsed() < WITHIN, "a request waits behind the send");
        let mut asked = start();
        match tokio::time::timeout(HELD, &mut asked).await {
            Ok(answer) => ahead.push(answer),
            Err(_) => break (ahead, asked),
        }
    }
}

async fn generate(router: &Router) -> StatusCode {
    generate_of(router, MODEL).await
}

async fn generate_of(router: &Router, model: &str) -> StatusCode {
    generate_by(router, None, model).await
}

async fn generate_as(router: &Router, caller: Option<&RouteRequestMeta>) -> StatusCode {
    generate_by(router, caller, MODEL).await
}

async fn generate_by(
    router: &Router,
    caller: Option<&RouteRequestMeta>,
    model: &str,
) -> StatusCode {
    let request: GenerateRequest =
        serde_json::from_value(serde_json::json!({ "text": "hello", "model": model }))
            .expect("a generate request");
    router
        .route_typed_request(None, caller, request, "/generate", model)
        .await
        .status()
}

async fn transcribe(router: &Router) -> StatusCode {
    transcribe_as(router, "test-tenant").await
}

async fn transcribe_as(router: &Router, tenant: &str) -> StatusCode {
    let body = TranscriptionRequest {
        model: MODEL.to_string(),
        ..Default::default()
    };
    let audio = AudioFile {
        bytes: Bytes::from_static(b"RIFF-clip"),
        file_name: "clip.wav".to_string(),
        content_type: Some("audio/wav".to_string()),
    };
    let tenant = TenantRequestMeta::new(TenantKey::new(tenant));
    router
        .route_audio_transcriptions(None, &tenant, &body, audio, MODEL)
        .await
        .status()
}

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
    let served = controller.serve(controller_shutdown(stopped));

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
        let under = app
            .policy_registry
            .controller()
            .expect("the registry's cell is set under an address");
        assert!(Arc::ptr_eq(under.objects.registry(), &app.worker_registry));
        assert!(app.worker_registry.get_all().is_empty());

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

        let followed = || {
            let workers = app.worker_registry.get_all();
            workers.len() == 1 && workers[0].url() == url && workers[0].is_healthy()
        };
        until("the worker the controller told", followed).await;

        let router = Router::new(&app).await.expect("the HTTP router");
        assert_eq!(generate(&router).await, StatusCode::OK);
        assert_eq!(sent.load(Ordering::SeqCst), 1);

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
        assert!(app.policy_registry.controller().is_none());
    }
}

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

#[tokio::test]
async fn a_start_that_skipped_validation_still_refuses_zmq_beside_a_controller() {
    let config = RouterConfig {
        grand_central: true,
        grand_central_address: Some("controller:30100".to_owned()),
        connection_mode: ConnectionMode::Zmq,
        ..RouterConfig::default()
    };
    let refused = AppContext::from_config(config, 60, None, None)
        .await
        .expect_err("ZMQ under a controller is refused before building clients");
    assert!(
        refused.starts_with("Grand Central: ")
            && refused.contains("ZMQ")
            && refused.contains("connection_mode = zmq"),
        "{refused}"
    );
}

#[tokio::test]
async fn a_start_that_skipped_validation_still_checks_the_controller_answer_wait() {
    for grand_central in [false, true] {
        let config = RouterConfig {
            grand_central,
            grand_central_address: grand_central.then(|| "controller:30100".to_owned()),
            grand_central_answer_wait_ms: 51,
            client_identity: Some(b"invalid PEM".to_vec()),
            ..RouterConfig::default()
        };
        let refused = AppContext::from_config(config, 60, None, None)
            .await
            .expect_err("the wait is checked before building clients");
        assert!(
            refused.contains("grand_central_answer_wait_ms"),
            "{refused}"
        );
        assert!(refused.contains("1 to 50"), "{refused}");
    }
}

#[test]
fn the_gateway_states_its_hosts_name_where_a_controller_takes_it() {
    // With the port's five digits and its dash the name is 253 bytes long.
    let longest = "n".repeat(247);
    for taken in ["smg-router-7c9f4", longest.as_str()] {
        let stated = gateway_name(Some(taken.to_owned()), 30000);
        assert_eq!(stated, format!("{taken}-30000"));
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
    let served = controller.serve(controller_shutdown(stopped));

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let longest = gateway_name(Some("n".repeat(247)), 30000);
        assert_eq!(longest.len(), 253);
        let settings = WorkerFollowerSettings::of(address.to_string(), None, longest);
        let registry = Arc::new(WorkerRegistry::new());
        let keeper = LinkKeeper::start(
            settings,
            Arc::new(MemoryStore::new()),
            Arc::new(Objects::new(registry)),
            || {},
        );
        until("the first list under the longest name", || {
            keeper.has_first_snapshot()
        })
        .await;
        keeper.stop().await;
        stop.send(()).expect("the controller still serves");
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("the controller stops clean");
}

pub(crate) const PUSHED: [&str; 2] = [
    "apiVersion: smg.policy/v1\nprofiles:\n  default:\n    filter: [healthy]\n    pick: random\n",
    "apiVersion: smg.policy/v1\nprofiles:\n  default:\n    filter: [healthy]\n    pick: round-robin\n",
];

fn in_force(app: &AppContext) -> (u64, impl PartialEq + std::fmt::Debug) {
    let engine = app
        .policy_registry
        .engine()
        .expect("the gateway's own engine");
    let spec = engine.spec();
    (spec.generation(), spec.digest())
}

fn spec_counted(app: &AppContext) -> (u64, u64, u64) {
    let engine = app
        .policy_registry
        .engine()
        .expect("the gateway's own engine");
    spec_counts(engine)
}

/// Whether `engine` has applied in full the spec that `is` names. An apply stores the document, its
/// number and its flags in separate steps and is counted last, so a request behind a wait on `spec()`
/// alone can meet the old document or the old flags. The count equals the generation only for an
/// engine whose first spec is generation 1 and whose applies add one each; else this never holds.
pub(crate) fn spec_applied(engine: &InProcess, is: impl FnOnce(&AppliedSpec) -> bool) -> bool {
    let spec = engine.spec();
    let (generation, counted, _) = spec_counts(engine);
    is(&spec) && generation == spec.generation() && counted == generation
}

fn spec_counts(engine: &InProcess) -> (u64, u64, u64) {
    let mut page = String::new();
    engine.render_series(&mut page);
    let read = |row: &str| {
        let shown = page
            .lines()
            .find_map(|line| line.strip_prefix(row)?.strip_prefix(' '));
        let shown = shown.unwrap_or_else(|| panic!("no row {row}: {page}"));
        shown.parse::<u64>().expect("a count")
    };
    (
        read("smg_policy_spec_generation"),
        read(r#"smg_policy_spec_apply_total{result="applied"}"#),
        read(r#"smg_policy_spec_apply_total{result="rejected"}"#),
    )
}

const BINDS_ANOTHER_MODEL: &str = "apiVersion: smg.policy/v1\nprofiles:\n  default:\n    filter: [healthy]\n    pick: random\nbindings:\n- match: {model: another-model}\n  profile: default\n";

const BINDS_THE_MODEL: &str = "apiVersion: smg.policy/v1\nprofiles:\n  default:\n    filter: [healthy]\n    pick: round-robin\nbindings:\n- match: {model: sample-model}\n  profile: default\n";

const READS_THE_TENANT_HEADER: &str = "apiVersion: smg.policy/v1\nview:\n  headers: [x-smg-tenant-id]\nprofiles:\n  default:\n    filter: [healthy]\n    pick: random\n";

async fn acks_the_controller_holds<T>(
    control: SocketAddr,
    what: &str,
    wanted: impl Fn(&[GatewayAckRow]) -> Option<T>,
) -> T {
    use smg_grand_central::service::proto::{
        grand_central_client::GrandCentralClient, GetPolicySpecRequest,
    };
    use tonic::{metadata::AsciiMetadataValue, Request};

    let mut client = GrandCentralClient::connect(format!("http://{control}"))
        .await
        .expect("the control listener accepts");
    let listed = async {
        loop {
            let mut read = Request::new(GetPolicySpecRequest::default());
            let operator = AsciiMetadataValue::from_static("operator");
            read.metadata_mut().insert("x-smg-principal", operator);
            let answer = client.get_policy_spec(read).await;
            let acks = answer.expect("the spec read call").into_inner().acks;
            match wanted(&acks) {
                Some(read) => break read,
                None => tokio::time::sleep(Duration::from_millis(20)).await,
            }
        }
    };
    tokio::time::timeout(WITHIN, listed)
        .await
        .unwrap_or_else(|_| panic!("timed out waiting for {what}"))
}

async fn refusal_the_controller_holds(control: SocketAddr) -> String {
    let refused = |acks: &[GatewayAckRow]| match acks {
        [row] if !row.accepted => Some(row.error.clone()),
        _ => None,
    };
    acks_the_controller_holds(control, "the gateway's refusal", refused).await
}

#[tokio::test]
async fn a_pushed_spec_takes_the_three_steps_a_labels_spec_takes() {
    use std::collections::BTreeMap;

    use openai_protocol::worker::RuntimeType;

    use crate::{
        config::types::PolicyConfig,
        routers::common::{
            placement::{select_single, PlacementInputs, Stated},
            snapshot::{test_support::grpc_worker, RoutingPool, WorkerRegistryExt},
        },
    };

    let config = RouterConfig {
        grand_central: true,
        grand_central_address: Some("127.0.0.1:1".to_owned()),
        policy: PolicyConfig::RoundRobin,
        ..RouterConfig::default()
    };
    let app = AppContext::from_config(config.clone(), 60, None, None)
        .await
        .expect("the gateway starts");
    let (policies, workers) = (&app.policy_registry, &app.worker_registry);
    let engine = policies.engine().expect("the gateway's own engine");
    let start = in_force(&app).0;
    policies.on_worker_added("another-model", Some("cache_aware"));
    assert_eq!(in_force(&app).0, start, "no label builds a spec here");

    let worker = grpc_worker("grpc://stays:9000", MODEL, RuntimeType::Vllm, &[]);
    workers.register(worker).expect("a worker");
    let pool = RoutingPool::GrpcPipelineRegular;
    let inputs = PlacementInputs::default();
    let placed = select_single(
        workers,
        policies,
        MODEL,
        pool,
        None,
        inputs,
        Stated::nothing,
    );
    assert!(placed.is_ok(), "a worker");
    let cell = || format!("{:?}", workers.get_routing_snapshot(MODEL).lent(pool).cell);
    assert!(cell().contains("values: 1,"), "{}", cell());
    let published = workers.get_routing_snapshot(MODEL);
    assert!(policies.lent_trees().is_none(), "the flags' spec");
    assert!(!policies.any_policy_needs_request_text(None));

    let stages = StageRegistry::builtin();
    let numbered = |policy: PolicyConfig, number: u64| {
        let settings = RouterConfig {
            policy,
            ..config.clone()
        };
        settings
            .hosted_policy_with_labels(&BTreeMap::new(), number, &stages)
            .expect("the settings' own spec")
    };
    let (document, spec) = numbered(PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 4096), start + 1);
    let put = policies.put_pushed(engine, workers, document, spec);
    assert!(put.is_ok(), "the engine's next number");
    assert_eq!(in_force(&app).0, start + 1);
    let trees = policies.lent_trees().expect("the pushed spec lent them");
    assert_eq!(trees.follows(), start + 1);
    let now = workers.get_routing_snapshot(MODEL);
    assert!(
        !Arc::ptr_eq(&published, &now),
        "the list is published again"
    );
    assert!(cell().contains("values: 0,"), "{}", cell());
    assert!(policies.any_policy_needs_request_text(None));

    let (document, stale) = numbered(PolicyConfig::RoundRobin, start);
    let refused = policies.put_pushed(engine, workers, document, stale);
    assert!(refused.is_err(), "a number under the standing one");
    assert_eq!(in_force(&app).0, start + 1);
    assert_eq!(trees.follows(), start + 1, "back under their document");
    assert!(policies.any_policy_needs_request_text(None));
}

#[tracing_test::traced_test]
#[tokio::test]
async fn a_pushed_spec_lets_go_of_the_trees_it_names_no_more_and_moves_their_page() {
    use std::collections::BTreeMap;

    use crate::config::types::PolicyConfig;

    let config = RouterConfig {
        grand_central: true,
        grand_central_address: Some("127.0.0.1:1".to_owned()),
        policy: PolicyConfig::RoundRobin,
        ..RouterConfig::default()
    };
    let app = AppContext::from_config(config.clone(), 60, None, None)
        .await
        .expect("the gateway starts");
    let (policies, workers) = (&app.policy_registry, &app.worker_registry);
    let engine = policies.engine().expect("the gateway's own engine");
    let start = in_force(&app).0;

    let cached = |max_tree_size: usize, page: usize| {
        let mut policy = PolicyConfig::cache_aware(0.5, 32, 1.1, 1, max_tree_size);
        if let PolicyConfig::CacheAware { block_size, .. } = &mut policy {
            *block_size = page;
        }
        policy
    };
    let stages = StageRegistry::builtin();
    let push = |number: u64, policy: PolicyConfig| {
        let settings = RouterConfig {
            policy,
            ..config.clone()
        };
        let (document, spec) = settings
            .hosted_policy_with_labels(&BTreeMap::new(), number, &stages)
            .expect("the settings' own spec");
        let put = policies.put_pushed(engine, workers, document, spec);
        assert!(put.is_ok(), "the engine's next number");
    };

    push(start + 1, cached(4096, 32));
    let trees = policies.lent_trees().expect("the pushed spec lent them");
    let first = trees.token_tree(MODEL);
    assert_eq!(first.page_size(), 32, "the first push's block size");
    push(start + 2, cached(8192, 32));
    push(start + 3, cached(4096, 32));
    let again = trees.token_tree(MODEL);
    assert!(
        !Arc::ptr_eq(&first, &again),
        "the store the second document named no more was let go"
    );
    assert_eq!(again.page_size(), 32, "the trees' own page");

    push(start + 4, PolicyConfig::RoundRobin);
    assert_eq!(engine.spec().block_size(), 16);
    assert!(trees.pages_by(16), "a push that reads none moves the page");

    push(start + 5, cached(4096, 32));
    let held = trees.token_tree(MODEL);
    let prompt: Vec<u32> = (0..64).collect();
    held.insert_tokens(&prompt, "http://holder:8000");
    assert_eq!((held.page_size(), held.total_token_size()), (32, 64));
    push(start + 6, cached(4096, 16));
    assert!(trees.pages_by(engine.spec().block_size()));
    let moved = trees.token_tree(MODEL);
    assert!(!Arc::ptr_eq(&held, &moved), "the store of the page before");
    assert_eq!((moved.page_size(), moved.total_token_size()), (16, 0));
    let said = "block size is not the one the lent trees were made with";
    assert!(!logs_contain(said), "no push is warned of its block size");
}

#[tokio::test]
async fn the_registry_stores_its_answers_ahead_of_a_pushed_specs_retirement() {
    use std::collections::BTreeMap;

    use crate::config::types::PolicyConfig;

    let config = RouterConfig {
        grand_central: true,
        grand_central_address: Some("127.0.0.1:1".to_owned()),
        policy: PolicyConfig::RoundRobin,
        ..RouterConfig::default()
    };
    let app = AppContext::from_config(config.clone(), 60, None, None)
        .await
        .expect("the gateway starts");
    let (policies, workers) = (&app.policy_registry, &app.worker_registry);
    let engine = policies.engine().expect("the gateway's own engine");
    let start = in_force(&app).0;

    let stages = StageRegistry::builtin();
    let sampling = |policy: PolicyConfig, number: u64, sample: u32| {
        let settings = RouterConfig {
            policy,
            ..config.clone()
        };
        let (mut document, _) = settings
            .hosted_policy_with_labels(&BTreeMap::new(), number, &stages)
            .expect("the settings' own spec");
        document.explain.sample = sample;
        let spec = settings
            .hosted_policy(&document, &stages)
            .expect("the spec with its sample");
        (document, spec)
    };

    let cached = PolicyConfig::cache_aware(0.5, 32, 1.1, 1, 4096);
    let (document, spec) = sampling(cached, start + 1, 0);
    let put = policies.put_pushed(engine, workers, document, spec);
    assert!(put.is_ok() && !engine.keeps_sample());
    assert!(policies.any_policy_needs_request_text(None));
    let trees = policies.lent_trees().expect("the pushed spec lent them");

    let (document, spec) = sampling(PolicyConfig::RoundRobin, start + 2, 1);
    let held = trees.hold_stores();
    let putting = {
        let (policies, workers) = (Arc::clone(policies), Arc::clone(workers));
        std::thread::spawn(move || policies.put_pushed(engine, &workers, document, spec))
    };
    until("the stored answer of the pushed spec", || {
        engine.keeps_sample() && !policies.any_policy_needs_request_text(None)
    })
    .await;
    assert!(!putting.is_finished(), "the retirement waits at the stores");
    drop(held);
    assert!(putting.join().expect("the put ends").is_ok());
}

#[tokio::test]
async fn a_decision_kept_behind_a_push_is_found_by_the_id_the_response_shows() {
    use std::collections::BTreeMap;

    use axum::{body::Body, http::Request};
    use openai_protocol::{model_card::ModelCard, worker::WorkerType};
    use smg_worker::test_support::no_health_check;
    use tower::ServiceExt;

    use crate::{
        config::types::PolicyConfig,
        middleware::AuthConfig,
        routers::{grpc::backend_client::BasicWorkerBuilder, RouterTrait},
        server::{build_app, health::ProbeState, AppState},
    };

    let config = RouterConfig {
        grand_central: true,
        grand_central_address: Some("127.0.0.1:1".to_owned()),
        policy: PolicyConfig::RoundRobin,
        ..RouterConfig::default()
    };
    let context = AppContext::from_config(config.clone(), 60, None, None)
        .await
        .expect("the gateway starts");
    let context = Arc::new(context);
    let (policies, workers) = (&context.policy_registry, &context.worker_registry);
    let engine = policies.engine().expect("the gateway's own engine");
    assert!(!engine.keeps_sample(), "the start's spec keeps no decision");

    let (url, sent) = counting_worker().await;
    let worker = BasicWorkerBuilder::new(url)
        .model(ModelCard::new(MODEL))
        .worker_type(WorkerType::Regular)
        .health_config(no_health_check())
        .build();
    workers.register(Arc::new(worker)).expect("a worker");

    let router: Arc<dyn RouterTrait> =
        Arc::new(Router::new(&context).await.expect("the HTTP router"));
    let state = Arc::new(AppState {
        router,
        probe_state: ProbeState::new(context.inflight_tracker.clone()),
        context: Arc::clone(&context),
        admission_queue: None,
        gateway: None,
        mesh_handler: None,
        mesh_adapters: None,
        secret_sources: Default::default(),
        secrets: None,
    });
    let (serving, admin) = (AuthConfig::new(None), AuthConfig::new(None));
    let (ids, size) = (vec!["x-request-id".to_owned()], config.max_payload_size);
    let app =
        build_app(state, serving, admin, None, size, ids, Vec::new()).expect("the application");

    let stages = StageRegistry::builtin();
    let start = in_force(&context).0;
    let push = |number: u64, sample: u32| {
        let (mut document, _) = config
            .hosted_policy_with_labels(&BTreeMap::new(), number, &stages)
            .expect("the settings' own spec");
        document.explain.sample = sample;
        let spec = config
            .hosted_policy(&document, &stages)
            .expect("the spec with its sample");
        let put = policies.put_pushed(engine, workers, document, spec);
        assert!(put.is_ok(), "the engine's next number");
        assert_eq!(engine.keeps_sample(), sample != 0);
    };
    let read = |id: &str| {
        let request = Request::get(format!("/policy/explain/{id}"))
            .body(Body::empty())
            .expect("a request");
        let app = app.clone();
        async move { app.oneshot(request).await.expect("an answer").status() }
    };

    push(start + 1, 1);
    let body = serde_json::json!({ "text": "hello", "model": MODEL }).to_string();
    let request = Request::post("/generate")
        .header(CONTENT_TYPE, "application/json")
        .body(Body::from(body))
        .expect("a request");
    let response = app.clone().oneshot(request).await.expect("an answer");
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(sent.load(Ordering::SeqCst), 1);
    let id = response.headers()["x-request-id"]
        .to_str()
        .expect("a visible id")
        .to_owned();
    assert_eq!(read(&id).await, StatusCode::OK, "kept under the id {id}");

    push(start + 2, 0);
    assert_eq!(read(&id).await, StatusCode::NOT_FOUND, "no sample is kept");
}

#[tokio::test]
async fn a_gateway_under_a_controller_comes_to_run_the_spec_its_controller_pushes() {
    let file = tempfile::NamedTempFile::new().expect("a spec file");
    std::fs::write(file.path(), PUSHED[0]).expect("the first spec is written");
    let mut controller = Controller::bind(controller_config())
        .await
        .expect("the controller binds");
    for listener in ["gateway", "control"] {
        controller
            .identity_as_told(listener)
            .expect("a listener of the configuration");
    }
    controller
        .spec_file(file.path())
        .await
        .expect("the controller takes the file's spec");
    let addresses = controller.addresses();
    let address = addresses
        .of(Scope::Gateway)
        .expect("the gateway scope is mounted");
    let control = addresses
        .of(Scope::Control)
        .expect("the control scope is mounted");
    let mut readiness = controller.readiness();
    let (store, holder) = (controller.store(), controller.workers());
    let (stop, stopped) = oneshot::channel::<()>();
    let served = controller.serve(controller_shutdown(stopped));

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let flags = RouterConfig {
            grand_central: true,
            ..RouterConfig::default()
        };
        let alone = AppContext::from_config(flags.clone(), 60, None, None)
            .await
            .expect("a gateway of its own flags starts");
        let (own_number, own) = in_force(&alone);
        assert!(!alone.policy_registry.runs_supplied_document());
        assert_eq!(spec_counted(&alone), (own_number, 1, 0));

        let config = RouterConfig {
            grand_central_address: Some(address.to_string()),
            ..flags
        };
        let app = AppContext::from_config(config, 60, None, None)
            .await
            .expect("the gateway starts");
        let app = Arc::new(app);
        assert!(app.policy_registry.runs_supplied_document());
        until("the controller's spec in force", || {
            in_force(&app).0 == own_number + 1
        })
        .await;
        let first = in_force(&app).1;
        assert_ne!(first, own);
        until("the first push counted", || {
            spec_counted(&app) == (own_number + 1, 2, 0)
        })
        .await;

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
        let followed = || {
            let workers = app.worker_registry.get_all();
            workers.len() == 1 && workers[0].url() == url && workers[0].is_healthy()
        };
        until("the worker the controller told", followed).await;
        let router = Router::new(&app).await.expect("the HTTP router");
        assert_eq!(generate(&router).await, StatusCode::OK);
        assert_eq!(sent.load(Ordering::SeqCst), 1);

        std::fs::write(file.path(), PUSHED[1]).expect("the next spec is written");
        until("the file's next spec in force", || {
            in_force(&app).0 == own_number + 2
        })
        .await;
        assert_ne!(in_force(&app).1, first);
        until("the second push counted", || {
            spec_counted(&app) == (own_number + 2, 3, 0)
        })
        .await;
        assert_eq!(generate(&router).await, StatusCode::OK);
        assert_eq!(sent.load(Ordering::SeqCst), 2);

        std::fs::write(file.path(), BINDS_ANOTHER_MODEL).expect("the third spec is written");
        let engine = app.policy_registry.engine().expect("the engine runs");
        until("the spec that binds another model", || {
            spec_applied(engine, |spec| spec.generation() == own_number + 3)
        })
        .await;
        assert_eq!(generate(&router).await, StatusCode::NOT_IMPLEMENTED);
        assert_eq!(sent.load(Ordering::SeqCst), 2);
        let standing = in_force(&app);

        std::fs::write(file.path(), READS_THE_TENANT_HEADER).expect("the fourth spec is written");
        let refusal = refusal_the_controller_holds(control).await;
        assert!(refusal.contains("x-smg-tenant-id"), "{refusal}");
        assert_eq!(in_force(&app), standing);
        assert_eq!(spec_counted(&app), (own_number + 3, 4, 1));

        std::fs::write(file.path(), PUSHED[0]).expect("the fifth spec is written");
        until("the spec behind the refused one", || {
            spec_applied(engine, |spec| spec.generation() == own_number + 4)
        })
        .await;
        assert_eq!(generate(&router).await, StatusCode::OK);
        assert_eq!(sent.load(Ordering::SeqCst), 3);
        until("the push behind the refused one counted", || {
            spec_counted(&app) == (own_number + 4, 5, 1)
        })
        .await;

        stop.send(()).expect("the controller still serves");
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("the controller stops clean");
}

fn matching_the_tenant(tenant: &str) -> String {
    format!(
        "apiVersion: smg.policy/v1\ntenants: {{ \"{tenant}\": {{}} }}\n\
         profiles:\n  default:\n    filter: [healthy]\n    pick: random\n\
         bindings:\n- match: {{tenant: \"{tenant}\"}}\n  profile: default\n\
         - match: {{model: \"*\"}}\n  profile: default\n"
    )
}

#[tokio::test]
async fn a_pushed_spec_that_matches_by_a_caller_meets_the_starts_check() {
    for own in [None, Some(StageRegistry::builtin())] {
        Box::pin(a_push_meets_the_starts_check(own, false)).await;
    }
    let judged = StageRegistry::builtin().judged_by(hosts_judge);
    Box::pin(a_push_meets_the_starts_check(Some(judged), true)).await;
}

fn hosts_judge(spec: &PolicySpec) -> Result<(), SpecError> {
    let held = |binding: &BindingSpec| binding.matcher.tenant.as_deref() == Some("auth:held");
    match spec.bindings.iter().position(held) {
        None => Ok(()),
        Some(index) => Err(SpecError::BadField {
            path: format!("bindings[{index}].match.tenant"),
            value: "auth:held".to_owned(),
            reason: "a tenant this host serves",
        }),
    }
}

async fn a_push_meets_the_starts_check(own: Option<StageRegistry>, judged: bool) {
    let file = tempfile::NamedTempFile::new().expect("a spec file");
    std::fs::write(file.path(), matching_the_tenant("auth:acme")).expect("the spec is written");
    let mut controller = Controller::bind(controller_config())
        .await
        .expect("the controller binds");
    for listener in ["gateway", "control"] {
        controller
            .identity_as_told(listener)
            .expect("a listener of the configuration");
    }
    controller
        .spec_file(file.path())
        .await
        .expect("the controller takes the file's spec");
    let addresses = controller.addresses();
    let address = addresses
        .of(Scope::Gateway)
        .expect("the gateway scope is mounted");
    let control = addresses
        .of(Scope::Control)
        .expect("the control scope is mounted");
    let mut readiness = controller.readiness();
    let (stop, stopped) = oneshot::channel::<()>();
    let served = controller.serve(controller_shutdown(stopped));

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let config = RouterConfig {
            grand_central: true,
            grand_central_address: Some(address.to_string()),
            ..RouterConfig::default()
        };
        let start = AppContext::from_config_with_extensions(config, 60, None, None, None, own);
        let app = Box::pin(start).await.expect("the gateway starts");
        // Wait for the acceptance ack so `engine.apply` and `read_spec_again`
        // have finished; `put_pushed` updates `callers` ahead of `engine.apply`.
        let accepted = |acks: &[GatewayAckRow]| match acks {
            [row] if row.accepted => Some(()),
            _ => None,
        };
        acks_the_controller_holds(control, "the spec that matches by a tenant", accepted).await;
        let meta = RouteRequestMeta::new(TenantKey::new("auth:acme"));
        let stated = app
            .policy_registry
            .callers()
            .states(Stated::nothing(), Some(&meta))
            .tenant;
        assert_eq!(stated, fingerprint(b"auth:acme"));
        let standing = in_force(&app);

        std::fs::write(file.path(), matching_the_tenant("header:acme"))
            .expect("the next spec is written");
        let refusal = refusal_the_controller_holds(control).await;
        assert_eq!(
            refusal,
            "bindings[0].match.tenant = header:acme is not a key any request resolves to while tenant_resolution.trust_tenant_header is off: trust the header, or name an `auth:` key, an `ip:` key or `anonymous`"
        );
        assert_eq!(in_force(&app), standing);

        if judged {
            std::fs::write(file.path(), matching_the_tenant("auth:held"))
                .expect("the spec the host refuses is written");
            let hosts = |acks: &[GatewayAckRow]| match acks {
                [row] if !row.accepted && row.error.contains("auth:held") => {
                    Some(row.error.clone())
                }
                _ => None,
            };
            let refusal = acks_the_controller_holds(control, "the host's refusal", hosts).await;
            assert_eq!(
                refusal,
                "bindings[0].match.tenant = auth:held is not a tenant this host serves"
            );
            assert_eq!(in_force(&app), standing);
        }

        stop.send(()).expect("the controller still serves");
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("the controller stops clean");
}

#[tokio::test]
async fn a_gateway_that_leaves_its_controller_ends_its_session_there() {
    let file = tempfile::NamedTempFile::new().expect("a spec file");
    std::fs::write(file.path(), PUSHED[0]).expect("the spec is written");
    let mut controller = Controller::bind(controller_config())
        .await
        .expect("the controller binds");
    for listener in ["gateway", "control"] {
        controller
            .identity_as_told(listener)
            .expect("a listener of the configuration");
    }
    controller
        .spec_file(file.path())
        .await
        .expect("the controller takes the file's spec");
    let addresses = controller.addresses();
    let address = addresses
        .of(Scope::Gateway)
        .expect("the gateway scope is mounted");
    let control = addresses
        .of(Scope::Control)
        .expect("the control scope is mounted");
    let mut readiness = controller.readiness();
    let (stop, stopped) = oneshot::channel::<()>();
    let served = controller.serve(controller_shutdown(stopped));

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

        let standing = |acks: &[GatewayAckRow]| (acks.len() == 1).then_some(());
        acks_the_controller_holds(control, "the gateway's answer", standing).await;

        let leave = || tokio::time::timeout(WITHIN, crate::server::leave_the_controller(&app));
        assert!(app.policy_registry.controller().is_some());
        leave().await.expect("the leave ends");
        assert!(app.policy_registry.controller().is_none());
        let gone = |acks: &[GatewayAckRow]| acks.is_empty().then_some(());
        acks_the_controller_holds(control, "the session's end", gone).await;
        assert!(app.follows_controller(), "the context still stands");
        leave().await.expect("a second leave finds nothing to end");

        stop.send(()).expect("the controller still serves");
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("the controller stops clean");
}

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
    let served = controller.serve(controller_shutdown(stopped));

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
            let stated = (url == minted_for.0).then_some(minted_for.1);
            assert_eq!(followed.kv_engine_id().as_deref(), stated, "{url}");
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

const PAIRED: &str = "paired-model";

fn spec_of(pairing: Option<&str>, pair_sheds: Option<bool>, single_sheds: Option<bool>) -> String {
    let plans = pairing.map_or_else(String::new, |word| {
        format!("plans:\n  pd-pair: {{ pairing: {word} }}\n")
    });
    let block = |sheds: Option<bool>| {
        sheds.map_or_else(String::new, |sheds| {
            format!("    overload: {{ shed_when_all_vetoed: {sheds} }}\n")
        })
    };
    format!(
        "apiVersion: smg.policy/v1\nprofiles:\n  default:\n    filter: [healthy, not-overloaded]\
         \n    pick: random\n{plans}bindings:\n  - match: {{ model: \"*\" }}\n    plan: pd-pair\
         \n    profile: {{ prefill: default, decode: default }}\n\
         {}  - match: {{ model: \"*\" }}\n    profile: default\n{}",
        block(pair_sheds),
        block(single_sheds),
    )
}

fn tell(
    store: &MemoryStore,
    holder: &Objects<worker_host::Members>,
    url: &str,
    role: Role,
    model: &str,
) {
    tell_over(store, holder, url, role, model, WireModes::default());
}

pub(crate) fn tell_over(
    store: &MemoryStore,
    holder: &Objects<worker_host::Members>,
    url: &str,
    role: Role,
    model: &str,
    wire_modes: WireModes,
) {
    tell_reached(
        store,
        holder,
        url,
        role,
        model,
        (wire_modes, Reachability::Any),
    );
}

fn tell_reached(
    store: &MemoryStore,
    holder: &Objects<worker_host::Members>,
    url: &str,
    role: Role,
    model: &str,
    stated: (WireModes, Reachability),
) {
    tell_life(store, holder, url, role, model, stated, 1);
}

fn tell_life(
    store: &MemoryStore,
    holder: &Objects<worker_host::Members>,
    url: &str,
    role: Role,
    model: &str,
    (wire_modes, reachable_from): (WireModes, Reachability),
    life: u64,
) {
    let stated = WorkerFacts {
        key: url.to_owned(),
        engine: url.to_owned(),
        incarnation: life,
        role,
        models: vec![model.to_owned()],
        dp_size: 1,
        wire_modes,
        reachable_from,
        health: HealthPolicy {
            probes: false,
            ..HealthPolicy::default()
        },
        ..WorkerFacts::default()
    };
    let id = holder
        .upsert(store, stated, Registrant::Control)
        .expect("the controller's store takes the row")
        .id();
    let revision = holder.read_row(id).expect("the row stands").revision;
    holder.connect_row(store, id, revision);
}

pub(crate) fn proven_from_its_first_lead(controller: &Controller) {
    let (store, holder) = (controller.store(), controller.workers());
    let another = Reachability::Gateway(GatewayId(u64::MAX));
    let reached = (WireModes::default(), another);
    let url = "http://of-another-gateway.invalid:1";
    tell_reached(&store, &holder, url, Role::Single, "another-model", reached);
}

fn words(app: &AppContext) -> (bool, PdPairingMode) {
    (
        app.worker_registry.overload_shed_enabled(),
        app.policy_registry.pd_pairing_mode(),
    )
}

fn pairs(app: &AppContext) -> bool {
    let snapshot = app
        .worker_registry
        .model_routing_snapshot(PAIRED)
        .expect("the paired model's workers");
    let classes = snapshot.pd_pairs(PdWire::Http, app.policy_registry.pd_pairing_mode());
    let placed = select_pair(
        &app.worker_registry,
        &app.policy_registry,
        PAIRED,
        &classes,
        None,
        None,
        PlacementInputs::default(),
        Stated::nothing,
        None,
    );
    match placed {
        Ok(_) => true,
        Err(refused) => {
            let no_class = matches!(refused.verdict, PlacementFailure::NoCompatiblePair { .. });
            assert!(no_class, "{:?}", refused.verdict);
            false
        }
    }
}

#[tokio::test]
async fn a_pushed_spec_turns_the_shed_word_and_the_pairing_a_start_read() {
    let file = tempfile::NamedTempFile::new().expect("a spec file");
    std::fs::write(file.path(), spec_of(Some("lenient"), None, None))
        .expect("the first spec is written");
    let mut controller = Controller::bind(controller_config())
        .await
        .expect("the controller binds");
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
        .expect("the gateway scope is mounted");
    let mut readiness = controller.readiness();
    let (store, holder) = (controller.store(), controller.workers());
    let (stop, stopped) = oneshot::channel::<()>();
    let served = controller.serve(controller_shutdown(stopped));

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let config = RouterConfig {
            grand_central: true,
            grand_central_address: Some(address.to_string()),
            worker_overload_shed: true,
            pd_pairing_mode: PdPairingMode::Strict,
            ..RouterConfig::default()
        };
        let start = PolicyRegistry::of_config(&config);
        assert_eq!(start.pd_pairing_mode(), PdPairingMode::Strict);
        let app = AppContext::from_config(config, 60, None, None)
            .await
            .expect("the gateway starts");
        let app = Arc::new(app);

        let (url, sent) = counting_worker().await;
        tell(&store, &holder, &url, Role::Single, MODEL);
        tell(&store, &holder, "http://127.0.0.1:1", Role::Prefill, PAIRED);
        tell(&store, &holder, "http://127.0.0.1:2", Role::Decode, PAIRED);
        until("the three workers the controller told", || {
            let workers = app.worker_registry.get_all();
            workers.len() == 3 && workers.iter().all(|worker| worker.is_healthy())
        })
        .await;
        let over = || {
            let workers = app.worker_registry.get_all();
            let single = workers.iter().find(|worker| worker.url() == url);
            let single = single.expect("the worker for single requests");
            app.worker_registry.set_worker_overloaded(single, true);
        };
        let router = Router::new(&app).await.expect("the HTTP router");

        let local_generate =
            || placement::controller_answers_within(Duration::ZERO, generate(&router));

        until("the first spec's two words", || {
            words(&app) == (false, PdPairingMode::Lenient)
        })
        .await;
        over();
        assert_eq!(local_generate().await, StatusCode::OK);
        assert_eq!(sent.load(Ordering::SeqCst), 1);
        assert!(pairs(&app));

        std::fs::write(file.path(), spec_of(Some("strict"), Some(true), Some(true)))
            .expect("the next spec is written");
        until("the next spec's two words", || {
            words(&app) == (true, PdPairingMode::Strict)
        })
        .await;
        over();
        assert_eq!(local_generate().await, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(sent.load(Ordering::SeqCst), 1);
        assert!(!pairs(&app));

        std::fs::write(file.path(), spec_of(None, Some(true), None))
            .expect("the last spec is written");
        until("the last spec's two words", || {
            words(&app) == (false, PdPairingMode::Lenient)
        })
        .await;
        over();
        assert_eq!(local_generate().await, StatusCode::OK);
        assert_eq!(sent.load(Ordering::SeqCst), 2);
        assert!(pairs(&app));

        stop.send(()).expect("the controller still serves");
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("the controller stops clean");
}

pub(crate) async fn gateway_following(address: SocketAddr, url: &str) -> Arc<AppContext> {
    let config = RouterConfig {
        grand_central_answer_wait_ms: ANSWER_WAIT_MS,
        ..RouterConfig::default()
    };
    gateway_of(config, address, url).await
}

pub(crate) async fn gateway_of(
    settings: RouterConfig,
    address: SocketAddr,
    url: &str,
) -> Arc<AppContext> {
    let config = RouterConfig {
        grand_central: true,
        grand_central_address: Some(address.to_string()),
        ..settings
    };
    let app = AppContext::from_config(config, 60, None, None)
        .await
        .expect("the gateway starts");
    let app = Arc::new(app);
    let followed = || {
        let workers = app.worker_registry.get_all();
        workers.len() == 1 && workers[0].url() == url && workers[0].is_healthy()
    };
    until("the worker the controller told", followed).await;
    until("the session with the controller", || link(&app).stands()).await;
    app
}

pub(crate) fn link(app: &AppContext) -> Link {
    let under = app.policy_registry.controller();
    under.expect("the registry's cell is set").link.clone()
}

struct Placing {
    by_controller: bool,
    tells_end: bool,
    url: String,
}

async fn placing(app: &AppContext) -> Placing {
    let placing = placing_stating(app, Stated::nothing()).await;
    placing.expect("a worker for the model")
}

async fn placing_stating(app: &AppContext, stated: Stated) -> Option<Placing> {
    let (placed, by_controller) = placed_stating(app, stated, None).await?;
    Some(Placing {
        by_controller,
        tells_end: placed.tells_end(),
        url: placed.worker().url().to_owned(),
    })
}

async fn placed_stating(
    app: &AppContext,
    stated: Stated,
    headers: Option<&HeaderMap>,
) -> Option<(placement::Placed, bool)> {
    let (workers, policies) = (&app.worker_registry, &app.policy_registry);
    let pool = RoutingPool::HttpRegular;
    let inputs = PlacementInputs {
        headers,
        ..PlacementInputs::default()
    };
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let placed = match placement::OwnPlacer(policies.engine()).decider(policies) {
        placement::Decider::Here(own) => metrics::with_local_recorder(&recorder, || {
            own.select_single(workers, policies, MODEL, pool, None, inputs, move || stated)
        }),
        placement::Decider::Controller(asking) => {
            let ask = asking.ask(workers, MODEL, pool, None, &inputs, stated);
            let answer = Some(ask.await);
            let snapshot = workers.get_routing_snapshot(MODEL);
            let stated = move || stated;
            let place = || {
                asking.placer().select_single_of(
                    workers, policies, MODEL, &snapshot, pool, None, inputs, stated, answer,
                )
            };
            metrics::with_local_recorder(&recorder, place)
        }
    };
    let placed = placed.ok()?;
    let counted = recorder.handle().render();
    let mut selections = counted
        .lines()
        .filter(|line| line.starts_with("smg_worker_selection_total{"));
    let by_controller = selections.any(|line| line.contains("policy=\"controller\""));
    Some((placed, by_controller))
}

async fn the_controller_places(app: &AppContext) {
    let asked = async {
        loop {
            let pick = placing_stating(app, Stated::nothing()).await;
            if pick.is_some_and(|pick| pick.by_controller) {
                return;
            }
            tokio::task::yield_now().await;
        }
    };
    tokio::time::timeout(WITHIN, asked)
        .await
        .expect("the controller places a request");
}

pub(crate) fn placed_without_controller(app: &AppContext, labels: &[&str]) -> u64 {
    let mut page = String::new();
    let engine = app.policy_registry.engine().expect("the gateway's engine");
    engine.render_series(&mut page);
    counted_in(&page, "smg_policy_placed_without_controller_total{", labels)
}

pub(crate) async fn send_with_controller<T>(
    app: &AppContext,
    send: impl std::future::Future<Output = T>,
) -> T {
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let _recording = metrics::set_default_local_recorder(&recorder);
    // The blocking task prevents automatic clock advances and bounds the loopback I/O.
    let (done, waiting) = mpsc::channel::<()>();
    let deadline = tokio::task::spawn_blocking(move || waiting.recv_timeout(WITHIN));
    tokio::time::pause();
    let mut send = std::pin::pin!(send);
    assert!(futures::poll!(send.as_mut()).is_pending());
    tokio::time::advance(Duration::from_millis(10)).await;
    let answer = tokio::select! {
        answer = send => answer,
        _ = deadline => panic!("the controller and worker did not answer"),
    };
    tokio::time::resume();
    drop(done);
    assert!(counted_for_the_controller(&recorder.handle()) > 0);
    assert_eq!(placed_without_controller(app, &[]), 0);
    answer
}

pub(crate) async fn after_answer_wait<F: std::future::Future>(ms: u64, ask: F) -> F::Output {
    use tokio::time;

    let tick = Duration::from_millis(1);
    let wait = Duration::from_millis(ms);
    // The spec reader blocks automatic advances. Tokio rounds deadlines up to the next tick.
    time::pause();
    let mut ask = std::pin::pin!(time::timeout(wait + tick, ask));
    assert!(futures::poll!(ask.as_mut()).is_pending(), "no reply yet");
    if wait > tick {
        let early = time::timeout(wait - 2 * tick, ask.as_mut());
        time::advance(wait - tick).await;
        assert!(early.await.is_err(), "placement finished before {ms} ms");
    }
    time::advance(3 * tick).await;
    let placed = ask.await;
    time::resume();
    placed.expect("placement finishes when the wait expires")
}

#[tokio::test]
async fn a_gateway_under_a_controller_asks_it_for_a_single_requests_worker() {
    let file = tempfile::NamedTempFile::new().expect("a spec file");
    std::fs::write(file.path(), PUSHED[1]).expect("the spec is written");
    let mut controller = Controller::bind(controller_config())
        .await
        .expect("the controller binds");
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
        .expect("the gateway scope is mounted");
    let mut readiness = controller.readiness();
    let (store, holder) = (controller.store(), controller.workers());
    let (stop, stopped) = oneshot::channel::<()>();
    let served = controller.serve(controller_shutdown(stopped));

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let (url, sent) = counting_worker().await;
        tell(&store, &holder, &url, Role::Single, MODEL);
        let app = gateway_following(address, &url).await;
        let router = front_door(&app, app.router_config.max_payload_size).await;
        let send = || generate_at_the_front_door(&router, None);

        the_controller_places(&app).await;
        assert_eq!(placed_without_controller(&app, &[]), 0, "no send yet");
        assert_eq!(send_with_controller(&app, send()).await, StatusCode::OK);
        assert_eq!(sent.load(Ordering::SeqCst), 1);

        stop.send(()).expect("the controller still serves");
        until("the session's end", || !link(&app).stands()).await;
        let decided = placing(&app).await;
        assert!(!decided.by_controller && !decided.tells_end);
        assert_eq!(send().await, StatusCode::OK);
        assert_eq!(sent.load(Ordering::SeqCst), 2);
        assert_eq!(placed_without_controller(&app, &[]), 1);
        assert_eq!(
            placed_without_controller(&app, &["reason=\"no-session\""]),
            1
        );
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("the controller stops clean");
}

fn controller_gauges(app: &AppContext) -> [Option<f64>; 2] {
    let engine = app.policy_registry.engine().expect("the gateway's engine");
    let mut page = String::new();
    engine.render_series(&mut page);
    let families = [
        "smg_policy_without_controller_seconds",
        "smg_policy_worker_list_age_seconds",
    ];
    families.map(|family| {
        let row = page
            .lines()
            .find_map(|line| line.strip_prefix(family)?.strip_prefix(' '));
        row.map(|seconds| seconds.parse().expect("a gauge's seconds"))
    })
}

#[tokio::test]
async fn a_gateway_tells_how_long_it_has_had_no_controller_and_how_old_its_list_is() {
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
    let served = controller.serve(controller_shutdown(stopped));

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let since = |from: Instant| from.elapsed().as_secs_f64();
        tell(&store, &holder, "http://127.0.0.1:1", Role::Single, MODEL);
        let app = gateway_following(address, "http://127.0.0.1:1").await;
        let followed = || {
            let [alone, age] = controller_gauges(&app);
            alone == Some(0.0) && age.is_some()
        };
        until("a session that stands and a first list", followed).await;

        tokio::time::sleep(Duration::from_millis(200)).await;
        let told = Instant::now();
        tell(&store, &holder, "http://127.0.0.1:2", Role::Single, MODEL);
        let written = || {
            let [_, age] = controller_gauges(&app);
            age.is_some_and(|age| age <= since(told))
        };
        until("the list's age behind a change", written).await;
        assert_eq!(controller_gauges(&app)[0], Some(0.0), "the session stands");

        let stopping = Instant::now();
        stop.send(()).expect("the controller still serves");
        let counted = || controller_gauges(&app)[0].is_some_and(|alone| alone > 0.0);
        until("the seconds with no controller", counted).await;
        let [alone, age] = controller_gauges(&app);
        let (alone, age) = (alone.expect("under a controller"), age.expect("a list"));
        assert!(alone <= since(stopping), "{alone} from the session's end");
        tokio::time::sleep(Duration::from_millis(50)).await;
        let [later, older] = controller_gauges(&app);
        assert!(
            later.is_some_and(|later| later >= alone + 0.04),
            "{later:?}"
        );
        assert!(older.is_some_and(|older| older >= age + 0.04), "{older:?}");
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("the controller stops clean");
}

#[tokio::test]
async fn a_gateway_that_never_reached_its_controller_counts_from_its_start() {
    let config = RouterConfig {
        grand_central: true,
        ..RouterConfig::default()
    };
    let alone = AppContext::from_config(config, 60, None, None)
        .await
        .expect("the gateway starts");
    assert_eq!(controller_gauges(&alone), [None, None]);

    let starting = Instant::now();
    let app = strict_under_an_absent_controller(false).await;
    tokio::time::sleep(Duration::from_millis(50)).await;
    let [seconds, age] = controller_gauges(&app);
    let since = starting.elapsed().as_secs_f64();
    let from_its_start = |seconds: f64| (0.04..=since).contains(&seconds);
    assert!(seconds.is_some_and(from_its_start), "{seconds:?}");
    assert_eq!(age, None, "no list was written");
}

/// The folder stands in memory where the host has a place for one (`/dev/shm`), where a sync waits
/// on nothing, so a busy filesystem's sync does not delay the lease renew.
pub(crate) fn lease_dir() -> tempfile::TempDir {
    tempfile::tempdir_in("/dev/shm")
        .or_else(|_| tempfile::tempdir())
        .expect("a temp dir")
}

pub(crate) async fn replica_over(lease: &Path, spec: &Path) -> Controller {
    let mut config = controller_config();
    config.election.lease = LeasePlace::File(lease.to_owned());
    let mut controller = Controller::bind(config)
        .await
        .expect("the controller binds");
    for listener in ["gateway", "control"] {
        controller
            .identity_as_told(listener)
            .expect("a listener of the configuration");
    }
    controller
        .spec_file(spec)
        .await
        .expect("the controller takes the file's spec");
    controller
}

#[expect(
    clippy::disallowed_methods,
    reason = "test stub server lives for the duration of the test process"
)]
pub(crate) async fn front_address(first: SocketAddr) -> (SocketAddr, watch::Sender<SocketAddr>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a loopback port");
    let address = listener.local_addr().expect("the port's address");
    let (behind, named) = watch::channel(first);
    tokio::spawn(async move {
        while let Ok((mut taken, _)) = listener.accept().await {
            let replica = *named.borrow();
            tokio::spawn(async move {
                if let Ok(mut dialed) = tokio::net::TcpStream::connect(replica).await {
                    let _ = tokio::io::copy_bidirectional(&mut taken, &mut dialed).await;
                }
            });
        }
    });
    (address, behind)
}

#[expect(
    clippy::disallowed_methods,
    reason = "test stub server lives for the duration of the test process"
)]
async fn holding_worker() -> (String, Arc<AtomicUsize>, Arc<Notify>) {
    let (taken, let_go) = (Arc::new(AtomicUsize::new(0)), Arc::new(Notify::new()));
    let (seen, gate) = (Arc::clone(&taken), Arc::clone(&let_go));
    let answer = move || {
        let (seen, gate) = (Arc::clone(&seen), Arc::clone(&gate));
        async move {
            seen.fetch_add(1, Ordering::SeqCst);
            gate.notified().await;
            ([(CONTENT_TYPE, "application/json")], r#"{"text":"ok"}"#)
        }
    };
    let answers = axum::Router::new().route("/generate", axum::routing::post(answer));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a loopback port");
    let address = listener.local_addr().expect("the port's address");
    tokio::spawn(async move {
        axum::serve(listener, answers)
            .await
            .expect("the stub serves");
    });
    (format!("http://{address}"), taken, let_go)
}

pub(crate) async fn leases_the_controller_holds<T>(
    control: SocketAddr,
    what: &str,
    wanted: impl Fn(&[LeaseRow]) -> Option<T>,
) -> T {
    use smg_grand_central::service::proto::{
        grand_central_client::GrandCentralClient, snapshot_request::Slice, SnapshotRequest,
    };
    use tonic::{metadata::AsciiMetadataValue, Request};

    let mut client = GrandCentralClient::connect(format!("http://{control}"))
        .await
        .expect("the control listener accepts");
    let listed = async {
        loop {
            let mut read = Request::new({
                let mut snapshot_request = SnapshotRequest::default();
                snapshot_request.slices = vec![Slice::Leases.into()];
                snapshot_request
            });
            let operator = AsciiMetadataValue::from_static("operator");
            read.metadata_mut().insert("x-smg-principal", operator);
            let answer = client.get_snapshot(read).await;
            let leases = answer.expect("the snapshot call").into_inner().leases;
            match wanted(&leases) {
                Some(read) => break read,
                None => tokio::time::sleep(Duration::from_millis(20)).await,
            }
        }
    };
    tokio::time::timeout(WITHIN, listed)
        .await
        .unwrap_or_else(|_| panic!("timed out waiting for {what}"))
}

pub(crate) fn dispatched_whole(sides: usize) -> impl Fn(&[LeaseRow]) -> Option<u64> {
    move |rows| {
        let id = rows.first()?.lease.as_ref()?.id;
        let of_it = |row: &LeaseRow| {
            let lease = row.lease.as_ref();
            row.dispatched && lease.is_some_and(|lease| lease.id == id)
        };
        (rows.len() == sides && rows.iter().all(of_it)).then_some(id)
    }
}

#[tokio::test]
async fn a_new_leader_holds_the_lease_of_a_request_that_runs() {
    let dir = lease_dir();
    let (lease, spec) = (dir.path().join("lease"), dir.path().join("policy.yaml"));
    std::fs::write(&spec, PUSHED[1]).expect("the spec is written");
    let first = replica_over(&lease, &spec).await;
    let addresses = first.addresses();
    let address = addresses
        .of(Scope::Gateway)
        .expect("the gateway scope is mounted");
    let control = addresses
        .of(Scope::Control)
        .expect("the control scope is mounted");
    let mut readiness = first.readiness();
    let (store, holder) = (first.store(), first.workers());
    let (stop, stopped) = oneshot::channel::<()>();
    let served = first.serve(controller_shutdown(stopped));

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let (url, taken, let_go) = holding_worker().await;
        tell(&store, &holder, &url, Role::Single, MODEL);
        let (front, behind) = front_address(address).await;
        let app = gateway_following(front, &url).await;
        let router = Router::new(&app).await.expect("the HTTP router");
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let _recording = metrics::set_default_local_recorder(&recorder);
        let series = recorder.handle();

        let began = Instant::now();
        let mut sent = 0;
        let running = loop {
            assert!(began.elapsed() < WITHIN, "the controller places a request");
            let placed = counted_for_the_controller(&series);
            let mut request = Box::pin(generate(&router));
            let at_its_worker = until("the request at its worker", || {
                taken.load(Ordering::SeqCst) > sent
            });
            let Either::Right(_) = select(request.as_mut(), Box::pin(at_its_worker)).await else {
                panic!("the worker holds its answer");
            };
            sent += 1;
            if counted_for_the_controller(&series) > placed {
                break request;
            }
            let_go.notify_one();
            assert_eq!(request.await, StatusCode::OK);
        };
        let one = |rows: &[LeaseRow]| match rows {
            [row] if row.dispatched => Some(row.clone()),
            _ => None,
        };
        let held = leases_the_controller_holds(control, "the request's lease", one).await;
        let led = link(&app).term_floor();

        stop.send(()).expect("the first controller still serves");
        until("the session's end", || !link(&app).stands()).await;

        let second = replica_over(&lease, &spec).await;
        let addresses = second.addresses();
        let address = addresses
            .of(Scope::Gateway)
            .expect("the gateway scope is mounted");
        let control = addresses
            .of(Scope::Control)
            .expect("the control scope is mounted");
        let mut readiness = second.readiness();
        let (store, holder) = (second.store(), second.workers());
        let (stop, stopped) = oneshot::channel::<()>();
        let served = second.serve(controller_shutdown(stopped));
        let under_it = async {
            let leads = tokio::time::timeout(WITHIN, readiness.wait_for(State::Leader)).await;
            assert_eq!(leads, Ok(Some(State::Leader)), "it takes the lease");
            tell(&store, &holder, &url, Role::Single, MODEL);
            behind.send_replace(address);
            until("the session with the new leader", || link(&app).stands()).await;
            let link = link(&app);
            assert!(link.term_floor() > led, "a take above term {led}");
            assert_eq!(link.welcome().leases_restored, 1);

            let kept = leases_the_controller_holds(control, "the restored lease", one).await;
            let of = |row: &LeaseRow| {
                let id = row.lease.as_ref().map(|lease| lease.id);
                let request = row.request_id.clone();
                (id, request, row.worker_id, row.gateway_id.clone())
            };
            assert_eq!(of(&kept), of(&held));

            let_go.notify_one();
            assert_eq!(running.await, StatusCode::OK);
            let none = |rows: &[LeaseRow]| rows.is_empty().then_some(());
            leases_the_controller_holds(control, "the lease's end", none).await;
            stop.send(()).expect("the second controller still serves");
        };
        let (served, ()) = tokio::join!(served, under_it);
        served.expect("the second controller stops clean");
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("the first controller stops clean");
}

#[tokio::test]
async fn a_request_in_flight_keeps_its_count_through_a_controller_that_starts_anew() {
    let dir = lease_dir();
    let (lease, spec) = (dir.path().join("lease"), dir.path().join("policy.yaml"));
    std::fs::write(&spec, PUSHED[1]).expect("the spec is written");
    let first = replica_over(&lease, &spec).await;
    let addresses = first.addresses();
    let address = addresses
        .of(Scope::Gateway)
        .expect("the gateway scope is mounted");
    let mut readiness = first.readiness();
    let (store, holder) = (first.store(), first.workers());
    let (stop, stopped) = oneshot::channel::<()>();
    let served = first.serve(controller_shutdown(stopped));

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let (url, taken, let_go) = holding_worker().await;
        tell(&store, &holder, &url, Role::Single, MODEL);
        let (front, behind) = front_address(address).await;
        let app = gateway_following(front, &url).await;
        let router = Router::new(&app).await.expect("the HTTP router");
        let standing = || {
            let followed = app.worker_registry.get_by_url(&url);
            followed.expect("the followed worker")
        };

        let mut running = Box::pin(generate(&router));
        let at_its_worker = until("the request at its worker", || {
            taken.load(Ordering::SeqCst) == 1
        });
        let Either::Right(_) = select(running.as_mut(), Box::pin(at_its_worker)).await else {
            panic!("the worker holds its answer");
        };
        let before = standing();
        assert_eq!(before.load(), 1, "the request the guard counts");

        stop.send(()).expect("the first controller still serves");
        until("the session's end", || !link(&app).stands()).await;

        let second = replica_over(&lease, &spec).await;
        let addresses = second.addresses();
        let address = addresses
            .of(Scope::Gateway)
            .expect("the gateway scope is mounted");
        let mut readiness = second.readiness();
        let (store, holder) = (second.store(), second.workers());
        let (stop, stopped) = oneshot::channel::<()>();
        let served = second.serve(controller_shutdown(stopped));
        let under_it = async {
            let leads = tokio::time::timeout(WITHIN, readiness.wait_for(State::Leader)).await;
            assert_eq!(leads, Ok(Some(State::Leader)), "it takes the lease");
            let stated = (WireModes::default(), Reachability::Any);
            tell_life(&store, &holder, &url, Role::Single, MODEL, stated, 2);
            behind.send_replace(address);
            until("the session with the new run", || link(&app).stands()).await;

            let laid = || !Arc::ptr_eq(&standing(), &before);
            until("the new run's row of the worker", laid).await;
            let after = standing();
            assert_eq!(after.load(), 1, "the request in flight");

            let_go.notify_one();
            assert_eq!(running.await, StatusCode::OK);
            until("the request's end on its worker", || after.load() == 0).await;
            assert_eq!(before.load(), 0, "the object that left reads none");
            stop.send(()).expect("the second controller still serves");
        };
        let (served, ()) = tokio::join!(served, under_it);
        served.expect("the second controller stops clean");
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("the first controller stops clean");
}

#[derive(Clone, Default)]
struct Stamped(Arc<std::sync::Mutex<Vec<(Instant, String)>>>);

impl Stamped {
    fn line(&self, from: Instant, says: impl Fn(&str) -> bool) -> Option<(Instant, String)> {
        let lines = self.0.lock().expect("the lines");
        let held = |(at, line): &&(Instant, String)| *at >= from && says(line);
        lines.iter().find(held).cloned()
    }

    fn at(&self, words: &str, from: Instant) -> Option<Instant> {
        self.line(from, |line| line.contains(words))
            .map(|(at, _)| at)
    }

    fn last(&self, words: &str, from: Instant, to: Instant) -> Option<Instant> {
        let lines = self.0.lock().expect("the lines");
        let held =
            |(at, line): &&(Instant, String)| *at >= from && *at < to && line.contains(words);
        lines.iter().rev().find(held).map(|(at, _)| *at)
    }
}

impl std::io::Write for Stamped {
    fn write(&mut self, line: &[u8]) -> std::io::Result<usize> {
        let text = String::from_utf8_lossy(line).into_owned();
        let mut lines = self.0.lock().expect("the lines");
        lines.push((Instant::now(), text));
        Ok(line.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for Stamped {
    type Writer = Self;

    fn make_writer(&'a self) -> Self::Writer {
        self.clone()
    }
}

fn excused(case: &str, why: &str) {
    use std::io::Write as _;

    // Not the print macros: the harness captures those.
    drop(writeln!(
        std::io::stderr(),
        "{case}: a bound is not asserted in this run: {why}"
    ));
}

const HEARD: &str = "Lost the controller's worker watch position";

const RETRYING: &str = "Retrying the controller's worker watch";

const NOT_LED: [&str; 2] = ["does not lead", "no longer leads"];

#[tokio::test]
async fn a_gateway_reads_a_restarted_controllers_list_at_once_behind_its_word() {
    use tracing_subscriber::{filter::LevelFilter, Layer};

    use crate::observability::logging::test_support::test_subscriber;

    const CASE: &str = "a gateway reads a restarted controller's list at once behind its word";
    // Under the keeper's 5 s retry cap (`MAX_RETRY`), so a gateway that sleeps its wait fails.
    const AT_ONCE: Duration = Duration::from_millis(2500);
    let lines = Stamped::default();
    let _subscriber = test_subscriber(
        tracing_subscriber::fmt::layer()
            .with_ansi(false)
            .with_writer(lines.clone())
            .with_filter(LevelFilter::INFO),
    );
    let began = Instant::now();

    let dir = lease_dir();
    let (lease, spec) = (dir.path().join("lease"), dir.path().join("policy.yaml"));
    std::fs::write(&spec, PUSHED[1]).expect("the spec is written");
    let first = replica_over(&lease, &spec).await;
    let addresses = first.addresses();
    let address = addresses
        .of(Scope::Gateway)
        .expect("the gateway scope is mounted");
    let mut readiness = first.readiness();
    let (store, holder) = (first.store(), first.workers());
    let (stop, stopped) = oneshot::channel::<()>();
    let served = first.serve(controller_shutdown(stopped));

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let (url, _) = counting_worker().await;
        tell(&store, &holder, &url, Role::Single, MODEL);
        let (front, behind) = front_address(address).await;
        let app = gateway_following(front, &url).await;
        the_controller_places(&app).await;
        let led = link(&app).term_floor();

        stop.send(()).expect("the first run still serves");
        until("the session's end", || !link(&app).stands()).await;

        let second = replica_over(&lease, &spec).await;
        let addresses = second.addresses();
        let address = addresses
            .of(Scope::Gateway)
            .expect("the gateway scope is mounted");
        let mut readiness = second.readiness();
        let (store, holder) = (second.store(), second.workers());
        let (stop, stopped) = oneshot::channel::<()>();
        let served = second.serve(controller_shutdown(stopped));
        let under_it = async {
            let leads = tokio::time::timeout(WITHIN, readiness.wait_for(State::Leader)).await;
            assert_eq!(leads, Ok(Some(State::Leader)), "it takes the lease");
            let waits = || lines.at("delay=4s", began).is_some();
            let four = tokio::time::timeout(Duration::from_secs(32) + WITHIN, async {
                while !waits() {
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
            });
            four.await
                .expect("the keeper's wait of four seconds, behind its dials each second");
            behind.send_replace(address);
            until("the session with the new run", || link(&app).stands()).await;
            assert!(link(&app).term_floor() > led, "a take above term {led}");

            let stood = Instant::now();
            tell(&store, &holder, &url, Role::Single, MODEL);
            let word = || lines.at("a held watch is told to start again", stood);
            let said = || word().is_some();
            until("the new run's word that its list is proven", said).await;
            let told = word().expect("the word's line");
            let hears = || lines.at(HEARD, told);
            until("the keeper's line that it heard the word", || {
                hears().is_some()
            })
            .await;
            let heard = hears().expect("the keeper's line");
            let answer = || lines.at("watch opened", heard);
            until("the watch the gateway opens behind the word", || {
                answer().is_some()
            })
            .await;
            let answered = answer().expect("the open's line").duration_since(heard);
            let opened = lines.at("watch opened", told).expect("the open's line");
            let span = opened.duration_since(told);
            let refusal = |line: &str| {
                line.contains(RETRYING) && NOT_LED.iter().any(|words| line.contains(words))
            };
            let held = lines.last("watch opened", stood, told).unwrap_or(stood);
            let refused = lines.line(held, refusal).filter(|(at, _)| *at <= opened);
            match refused {
                Some((_, line)) if span >= AT_ONCE => excused(
                    CASE,
                    &format!(
                        "the new run opened a watch {span:?} behind its word, behind the keeper's wait: it did not lead when the gateway's watch came ({}); the gateway opened its watch {answered:?} behind the word it heard",
                        line.trim()
                    ),
                ),
                _ => assert!(
                    span < AT_ONCE,
                    "the watch opens again at once behind the word: {span:?}"
                ),
            }
            assert!(
                answered < AT_ONCE,
                "the gateway opens its watch again at once behind the word it heard: {answered:?}"
            );
            the_controller_places(&app).await;
            stop.send(()).expect("the second run still serves");
        };
        let (served, ()) = tokio::join!(served, under_it);
        served.expect("the second run stops clean");
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("the first run stops clean");
}

#[tokio::test]
async fn a_request_that_names_an_alias_finds_its_followed_worker() {
    const ALIAS: &str = "sample-alias";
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
    let served = controller.serve(controller_shutdown(stopped));

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let (url, sent) = counting_worker().await;
        tell(&store, &holder, &url, Role::Single, MODEL);
        let settings = RouterConfig {
            model_aliases: HashMap::from([(ALIAS.to_owned(), MODEL.to_owned())]),
            ..RouterConfig::default()
        };
        let app = gateway_of(settings, address, &url).await;
        let router = Router::new(&app).await.expect("the HTTP router");

        assert_eq!(generate_of(&router, ALIAS).await, StatusCode::OK);
        assert_eq!(sent.load(Ordering::SeqCst), 1);
        let named = app.worker_registry.resolve_model_alias(ALIAS);
        assert_eq!(named.as_deref(), Some(MODEL), "the followed card's alias");
        assert_eq!(generate(&router).await, StatusCode::OK);
        assert_eq!(sent.load(Ordering::SeqCst), 2);
        let unknown = generate_of(&router, "no-alias-of-it").await;
        assert_eq!(unknown, StatusCode::NOT_FOUND);
        assert_eq!(sent.load(Ordering::SeqCst), 2);
        stop.send(()).expect("the controller still serves");
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("the controller stops clean");
}

fn hold_here(app: &AppContext, url: &str) {
    let builder = BasicWorkerBuilder::new(url)
        .model(ModelCard::new(MODEL))
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Http)
        .health_config(no_health_check());
    let worker: Arc<dyn Worker> = Arc::new(builder.build());
    worker.set_status(WorkerStatus::Ready);
    app.worker_registry
        .register(worker)
        .expect("the gateway's registry takes the worker");
}

async fn the_controllers_worker_leads(kind: Sent, pushed: &str) {
    let file = tempfile::NamedTempFile::new().expect("a spec file");
    std::fs::write(file.path(), pushed).expect("the spec is written");
    let mut controller = Controller::bind(controller_config())
        .await
        .expect("the controller binds");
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
        .expect("the gateway scope is mounted");
    let mut readiness = controller.readiness();
    let (store, holder) = (controller.store(), controller.workers());
    let (stop, stopped) = oneshot::channel::<()>();
    let served = controller.serve(controller_shutdown(stopped));

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let flags = RouterConfig {
            grand_central: true,
            ..RouterConfig::default()
        };
        let alone = AppContext::from_config(flags, 60, None, None)
            .await
            .expect("a gateway of its own flags starts");
        let own_number = in_force(&alone).0;

        let (told_url, told) = counting_worker().await;
        tell(&store, &holder, &told_url, Role::Single, MODEL);
        let mut settings = RouterConfig {
            grand_central_answer_wait_ms: ANSWER_WAIT_MS,
            ..RouterConfig::default()
        };
        if !matches!(kind, Sent::HeldTranscription) {
            // No body is kept for a retry, so a request with a length
            // streams, and a transcription is sent in its one attempt.
            settings.max_buffered_request_bytes = 0;
        }
        let app = gateway_of(settings, address, &told_url).await;
        let engine = app.policy_registry.engine().expect("the engine runs");
        until("the controller's spec in force", || {
            spec_applied(engine, |spec| spec.generation() == own_number + 1)
        })
        .await;
        let (own_url, own) = counting_worker().await;
        hold_here(&app, &own_url);
        let router = Router::new(&app).await.expect("the HTTP router");
        let sent = || (told.load(Ordering::SeqCst), own.load(Ordering::SeqCst));

        let lead = async {
            loop {
                assert_eq!(kind.through(&router).await, StatusCode::OK);
                let (at_told, at_own) = sent();
                if at_told >= at_own + 6 {
                    break (at_told, at_own);
                }
            }
        };
        let (at_told, at_own) = tokio::time::timeout(WITHIN, lead)
            .await
            .unwrap_or_else(|_| panic!("the controller's worker never led by six: {:?}", sent()));
        let local = placed_without_controller(&app, &[]);

        stop.send(()).expect("the controller still serves");
        until("the session's end", || !link(&app).stands()).await;
        for _ in 0..4 {
            assert_eq!(kind.through(&router).await, StatusCode::OK);
        }
        assert_eq!(sent(), (at_told + 2, at_own + 2));
        assert_eq!(placed_without_controller(&app, &[]), local + 4);
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("the controller stops clean");
}

#[derive(Clone, Copy)]
enum Sent {
    Named,
    Unnamed,
    Streamed,
    Transcription,
    HeldTranscription,
}

impl Sent {
    async fn through(self, router: &Router) -> StatusCode {
        match self {
            Self::Named => generate(router).await,
            Self::Transcription | Self::HeldTranscription => transcribe(router).await,
            Self::Unnamed => {
                let request: GenerateRequest =
                    serde_json::from_value(serde_json::json!({ "text": "hello" }))
                        .expect("a generate request");
                let model = UNKNOWN_MODEL_ID;
                let route = router.route_typed_request(None, None, request, "/generate", model);
                route.await.status()
            }
            Self::Streamed => {
                let body = r#"{"text":"hello"}"#;
                let request = Request::builder()
                    .method(Method::POST)
                    .uri("/generate")
                    .header(CONTENT_TYPE, "application/json")
                    .header(CONTENT_LENGTH, body.len())
                    .body(Body::from(body))
                    .expect("a request");
                let streamed = router.route_streaming_request(request, "/generate", false);
                let status = streamed.await.map(|response| response.status());
                status
                    .unwrap_or_else(|_| panic!("the router handed back a request it should stream"))
            }
        }
    }
}

#[tokio::test]
async fn the_router_sends_its_requests_where_the_controller_decides() {
    Box::pin(the_controllers_worker_leads(Sent::Named, PUSHED[1])).await;
}

#[tokio::test]
async fn a_request_that_names_no_model_goes_where_the_controller_decides() {
    Box::pin(the_controllers_worker_leads(Sent::Unnamed, PUSHED[1])).await;
}

#[tokio::test]
async fn a_request_the_router_streams_through_goes_where_the_controller_decides() {
    Box::pin(the_controllers_worker_leads(Sent::Streamed, PUSHED[1])).await;
}

#[tokio::test]
async fn a_streamed_request_is_asked_under_the_one_model_its_fleet_serves() {
    Box::pin(the_controllers_worker_leads(
        Sent::Streamed,
        BINDS_THE_MODEL,
    ))
    .await;
}

#[tokio::test]
async fn a_request_that_names_no_model_is_asked_under_the_one_model_its_fleet_serves() {
    Box::pin(the_controllers_worker_leads(Sent::Unnamed, BINDS_THE_MODEL)).await;
}

#[tokio::test]
async fn a_transcription_goes_where_the_controller_decides() {
    Box::pin(the_controllers_worker_leads(Sent::Transcription, PUSHED[1])).await;
}

#[tokio::test]
async fn a_transcription_whose_audio_is_held_goes_where_the_controller_decides() {
    Box::pin(the_controllers_worker_leads(
        Sent::HeldTranscription,
        PUSHED[1],
    ))
    .await;
}

pub(crate) async fn gateway_no_controller_answers(
    settings: RouterConfig,
    spec: PolicySpec,
) -> Arc<AppContext> {
    let config = RouterConfig {
        grand_central: true,
        grand_central_address: Some("127.0.0.1:1".to_owned()),
        ..settings.clone()
    };
    let app = AppContext::from_config(config, 60, None, None).await;
    let app = Arc::new(app.expect("the gateway starts"));
    put_as_pushed(&app, &settings, spec);
    app
}

fn put_as_pushed(app: &AppContext, settings: &RouterConfig, mut spec: PolicySpec) {
    let (policies, workers) = (&app.policy_registry, &app.worker_registry);
    let engine = policies.engine().expect("the gateway's own engine");
    spec.generation = in_force(app).0 + 1;
    let checked = settings.hosted_policy(&spec, &settings.stage_table(None));
    let checked = checked.expect("a gateway under no controller takes the spec");
    let put = policies.put_pushed(engine, workers, spec, checked);
    assert!(put.is_ok(), "the engine's next number");
}

async fn a_request_no_controller_answers_waits_its_whole_wait(kind: Sent) {
    let settings = RouterConfig {
        max_buffered_request_bytes: 0,
        ..RouterConfig::default()
    };
    let spec = holding_spec_by(true, 300, false);
    let app = gateway_no_controller_answers(settings, spec).await;
    let (url, sent) = counting_worker().await;
    hold_here(&app, &url);
    let router = Router::new(&app).await.expect("the HTTP router");
    let asked = Instant::now();
    let answered = kind.through(&router).await;
    assert_eq!(answered, StatusCode::TOO_MANY_REQUESTS);
    let waited = asked.elapsed();
    assert!(waited >= Duration::from_millis(300), "{waited:?}");
    let reached = sent.load(Ordering::SeqCst);
    assert_eq!(reached, 0, "a held request is sent nowhere");
}

#[tokio::test]
async fn a_typed_request_no_controller_answers_waits_its_whole_wait() {
    let kind = Sent::Named;
    Box::pin(a_request_no_controller_answers_waits_its_whole_wait(kind)).await;
}

#[tokio::test]
async fn a_streamed_request_no_controller_answers_waits_its_whole_wait() {
    let kind = Sent::Streamed;
    Box::pin(a_request_no_controller_answers_waits_its_whole_wait(kind)).await;
}

#[tokio::test]
async fn a_transcription_no_controller_answers_waits_its_whole_wait() {
    let kind = Sent::Transcription;
    Box::pin(a_request_no_controller_answers_waits_its_whole_wait(kind)).await;
}

#[tokio::test]
async fn a_request_no_controller_answers_waits_though_its_line_has_room() {
    let spec = holding_spec(300, false);
    let app = gateway_no_controller_answers(RouterConfig::default(), spec).await;
    let (url, sent) = counting_worker().await;
    hold_here(&app, &url);
    let router = Router::new(&app).await.expect("the HTTP router");
    let asked = Instant::now();
    let answered = generate(&router).await;
    assert_eq!(answered, StatusCode::TOO_MANY_REQUESTS);
    let waited = asked.elapsed();
    assert!(waited >= Duration::from_millis(300), "{waited:?}");
    let reached = sent.load(Ordering::SeqCst);
    assert_eq!(reached, 0, "a held request is sent nowhere");
}

#[tokio::test]
async fn a_request_no_controller_answers_waits_its_bands_own_wait() {
    let spec = banded_spec(serde_json::json!({ "timeout_ms": 300 }));
    let app = gateway_no_controller_answers(RouterConfig::default(), spec).await;
    let (url, sent) = counting_worker().await;
    hold_here(&app, &url);
    let router = Router::new(&app).await.expect("the HTTP router");
    let asked = Instant::now();
    let refusal = generate_asking(&router, "bulk").await;
    let waited = asked.elapsed();
    let limit = StatusCode::TOO_MANY_REQUESTS;
    let late = (limit, placement::HOLD_TIMEOUT_CODE, Some("3"));
    assert_eq!(placement::hold::read(&refusal), late);
    let at_its_time = (Duration::from_millis(300)..WITHIN).contains(&waited);
    assert!(at_its_time, "the band's own wait: {waited:?}");
    let other = tokio::time::timeout(Duration::from_secs(1), generate(&router)).await;
    assert!(other.is_err(), "the band zero waits on");
    let reached = sent.load(Ordering::SeqCst);
    assert_eq!(reached, 0, "a held request is sent nowhere");
}

#[tokio::test]
async fn a_request_no_controller_answers_is_refused_at_its_bands_own_cap() {
    let spec = banded_spec(serde_json::json!({ "size": 1 }));
    let app = gateway_no_controller_answers(RouterConfig::default(), spec).await;
    let (url, sent) = counting_worker().await;
    hold_here(&app, &url);
    let router = Router::new(&app).await.expect("the HTTP router");
    let mut first = Box::pin(generate_asking(&router, "bulk"));
    let waits = tokio::time::timeout(HELD, &mut first).await;
    assert!(waits.is_err(), "the band's first request is held");
    let next = tokio::time::timeout(WITHIN, generate_asking(&router, "bulk")).await;
    let refusal = next.expect("the band's next request is answered");
    let limit = StatusCode::TOO_MANY_REQUESTS;
    let full = (limit, placement::HOLD_FULL_CODE, Some("3"));
    assert_eq!(placement::hold::read(&refusal), full);
    let other = tokio::time::timeout(HELD, generate(&router)).await;
    assert!(other.is_err(), "a band of another queue takes a ticket");
    let reached = sent.load(Ordering::SeqCst);
    assert_eq!(reached, 0, "a held request is sent nowhere");
}

#[tokio::test]
async fn a_request_no_controller_answers_is_cut_to_its_tenants_highest_band() {
    let spec = tenant_bound_spec(300, FLEET_TENANT, false);
    let app = gateway_no_controller_answers(RouterConfig::default(), spec).await;
    let (url, sent) = counting_worker().await;
    hold_here(&app, &url);
    let router = Router::new(&app).await.expect("the HTTP router");
    let asked = Instant::now();
    let refusal = generate_asking(&router, "interactive").await;
    let waited = asked.elapsed();
    let limit = StatusCode::TOO_MANY_REQUESTS;
    let late = (limit, placement::HOLD_TIMEOUT_CODE, Some("3"));
    assert_eq!(placement::hold::read(&refusal), late);
    assert!(waited >= Duration::from_millis(300), "{waited:?}");
    let reached = sent.load(Ordering::SeqCst);
    assert_eq!(reached, 0, "a held request is sent nowhere");
    let other = generate_asking_as(&router, "auth:other", "interactive").await;
    assert_eq!(other.status(), StatusCode::OK);
    let reached = sent.load(Ordering::SeqCst);
    assert_eq!(reached, 1, "the worker answers the other tenant's request");
}

#[tokio::test]
async fn a_request_its_controller_holds_waits_its_bands_own_wait() {
    let spec = banded_spec(serde_json::json!({ "timeout_ms": 1_000 }));
    let pushed = spec.digest().expect("the spec's digest");
    let written = serde_json::to_vec(&spec).expect("the spec's text");
    let apart = Apart::serving(written).await;
    let (url, sent) = counting_worker().await;
    tell(&apart.store, &apart.holder, &url, Role::Single, MODEL);
    let app = gateway_of(RouterConfig::default(), apart.address, &url).await;
    let engine = app.policy_registry.engine().expect("the engine runs");
    let taken = || spec_applied(engine, |spec| spec.digest() == Some(pushed));
    until("the controller's spec in force", taken).await;
    let router = Router::new(&app).await.expect("the HTTP router");
    let ahead = kept_by_the_controller(&app).await;
    let through = || {
        let asked = Instant::now();
        let answered = generate_asking(&router, "bulk");
        Box::pin(async move { (answered.await, asked.elapsed()) })
    };
    let (_, held) = until_one_waits(through).await;
    let answered = tokio::time::timeout(WITHIN, held).await;
    let (refusal, waited) = answered.expect("the band's wait ends");
    let limit = StatusCode::TOO_MANY_REQUESTS;
    let late = (limit, placement::HOLD_TIMEOUT_CODE, Some("3"));
    assert_eq!(placement::hold::read(&refusal), late);
    let at_its_time = (Duration::from_secs(1)..WITHIN).contains(&waited);
    assert!(at_its_time, "the band's own wait: {waited:?}");
    let reached = sent.load(Ordering::SeqCst);
    assert_eq!(reached, 0, "a held request is sent nowhere");
    drop(ahead);
    apart.stopped().await;
}

#[tokio::test]
async fn a_request_its_controller_holds_is_cut_to_its_tenants_highest_band() {
    let spec = tenant_bound_spec(1_000, FLEET_TENANT, false);
    let pushed = spec.digest().expect("the spec's digest");
    let written = serde_json::to_vec(&spec).expect("the spec's text");
    let apart = Apart::serving(written).await;
    let (url, sent) = counting_worker().await;
    tell(&apart.store, &apart.holder, &url, Role::Single, MODEL);
    let app = gateway_of(RouterConfig::default(), apart.address, &url).await;
    let engine = app.policy_registry.engine().expect("the engine runs");
    let taken = || spec_applied(engine, |spec| spec.digest() == Some(pushed));
    until("the controller's spec in force", taken).await;
    let router = Router::new(&app).await.expect("the HTTP router");
    let ahead = kept_by_the_controller(&app).await;
    let through = || {
        let asked = Instant::now();
        let answered = generate_asking(&router, "interactive");
        Box::pin(async move { (answered.await, asked.elapsed()) })
    };
    let (_, held) = until_one_waits(through).await;
    let answered = tokio::time::timeout(WITHIN, held).await;
    let (refusal, waited) = answered.expect("the request's wait ends");
    let limit = StatusCode::TOO_MANY_REQUESTS;
    let late = (limit, placement::HOLD_TIMEOUT_CODE, Some("3"));
    assert_eq!(placement::hold::read(&refusal), late);
    let at_its_time = (Duration::from_secs(1)..WITHIN).contains(&waited);
    assert!(at_its_time, "the request's wait: {waited:?}");
    let reached = sent.load(Ordering::SeqCst);
    assert_eq!(reached, 0, "a held request is sent nowhere");
    drop(ahead);
    apart.stopped().await;
}

#[tokio::test]
async fn a_hold_made_ahead_of_a_push_that_holds_keeps_the_requests_ticket() {
    let plain = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}},
        "bindings":[{"match":{"model":"*"},"profile":"p"}]}"#;
    let plain: PolicySpec = serde_json::from_str(plain).expect("a policy spec");
    let settings = RouterConfig::default();
    let app = gateway_no_controller_answers(settings.clone(), plain).await;
    let (url, _sent) = counting_worker().await;
    hold_here(&app, &url);
    let (workers, policies) = (&app.worker_registry, &app.policy_registry);
    let hold = placement::RequestHold::default();
    put_as_pushed(&app, &settings, holding_spec(60_000, false));
    let headers = headers_of(&[(PRIORITY_HEADER, "interactive")]);
    let ahead = placed_stating(&app, Stated::nothing(), Some(&headers)).await;
    let (_ahead, by_controller) = ahead.expect("the load limit has room");
    assert!(!by_controller, "nobody answers the ask");
    let placer = placement::OwnPlacer(policies.engine());
    let placement::Decider::Controller(asking) = placer.decider(policies) else {
        panic!("a gateway under a controller's address asks it");
    };
    let (pool, stated) = (RoutingPool::HttpRegular, Stated::nothing());
    let inputs = PlacementInputs {
        hold: Some(&hold),
        ..PlacementInputs::default()
    };
    let ask = asking.ask(workers, MODEL, pool, None, &inputs, stated);
    let answer = Some(ask.await);
    let snapshot = workers.get_routing_snapshot(MODEL);
    let again = move || stated;
    let held = asking.placer().select_single_of(
        workers, policies, MODEL, &snapshot, pool, None, inputs, again, answer,
    );
    assert!(held.is_err(), "the pushed spec holds the request");
    let waits = placement::turn(hold, policies);
    assert!(waits.is_some(), "the hold keeps the ticket");
}

pub(crate) async fn kept_by_the_controller(app: &AppContext) -> placement::Placed {
    kept_with_headers(app, None).await
}

async fn kept_with_headers(app: &AppContext, headers: Option<&HeaderMap>) -> placement::Placed {
    let asked = async {
        loop {
            if let Some((placed, true)) = placed_stating(app, Stated::nothing(), headers).await {
                break placed;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    };
    tokio::time::timeout(WITHIN, asked)
        .await
        .unwrap_or_else(|_| panic!("timed out waiting for a placement of the controller's"))
}

fn bound_by_a_header_key(spec: PolicySpec) -> PolicySpec {
    let mut text = serde_json::to_value(spec).expect("the spec's text");
    text["tenants"]["header:team-a"] = serde_json::json!({});
    let bindings = text["bindings"].as_array_mut();
    let bindings = bindings.expect("the spec's bindings");
    let mut first = bindings[0].clone();
    first["match"]["tenant"] = "header:team-a".into();
    bindings.insert(0, first);
    serde_json::from_value(text).expect("a policy spec")
}

async fn a_request_its_controller_holds_waits_for_its_turn(kind: Sent, takes: bool) {
    let spec = holding_spec(60_000, false);
    let spec = if takes {
        spec
    } else {
        bound_by_a_header_key(spec)
    };
    let pushed = spec.digest().expect("the spec's digest");
    let file = tempfile::NamedTempFile::new().expect("a spec file");
    let written = serde_json::to_vec(&spec).expect("the spec's text");
    std::fs::write(file.path(), written).expect("the spec is written");
    let mut controller = Controller::bind(controller_config())
        .await
        .expect("the controller binds");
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
        .expect("the gateway scope is mounted");
    let mut readiness = controller.readiness();
    let (store, holder) = (controller.store(), controller.workers());
    let (stop, stopped) = oneshot::channel::<()>();
    let served = controller.serve(controller_shutdown(stopped));

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let (url, sent) = counting_worker().await;
        tell(&store, &holder, &url, Role::Single, MODEL);
        let settings = RouterConfig {
            max_buffered_request_bytes: 0,
            grand_central_answer_wait_ms: ANSWER_WAIT_MS,
            ..RouterConfig::default()
        };
        let app = gateway_of(settings, address, &url).await;
        let engine = app.policy_registry.engine().expect("the engine runs");
        if takes {
            let taken = || spec_applied(engine, |spec| spec.digest() == Some(pushed));
            until("the controller's spec in force", taken).await;
        } else {
            let refused = || spec_counts(engine).2 > 0;
            until("the controller's spec refused", refused).await;
        }
        let router = Router::new(&app).await.expect("the HTTP router");
        let ahead = kept_by_the_controller(&app).await;
        let through = || {
            Box::pin(async {
                match kind {
                    Sent::Streamed => {
                        let streamed = streamed_as(&router, "test-tenant").await;
                        streamed.unwrap_or(StatusCode::TOO_MANY_REQUESTS)
                    }
                    kind => kind.through(&router).await,
                }
            })
        };
        let (_, held) = until_one_waits(through).await;
        let before = sent.load(Ordering::SeqCst);
        drop(ahead);
        let answered = tokio::time::timeout(WITHIN, held).await;
        let answered = answered.expect("the controller tells the turn");
        assert_eq!(answered, StatusCode::OK);
        let at_its_turn = sent.load(Ordering::SeqCst) - before;
        assert_eq!(at_its_turn, 1, "the worker is sent the request at its turn");
        let stands = engine.spec().digest() == Some(pushed);
        assert_eq!(stands, takes, "the spec in force at the gateway");
        if takes {
            assert_eq!(placed_without_controller(&app, &[]), 0);
        }
        stop.send(()).expect("the controller still serves");
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("the controller stops clean");
}

#[tokio::test]
async fn a_typed_request_its_controller_holds_waits_for_its_turn() {
    Box::pin(a_request_its_controller_holds_waits_for_its_turn(
        Sent::Named,
        true,
    ))
    .await;
}

#[tokio::test]
async fn a_streamed_request_its_controller_holds_waits_for_its_turn() {
    Box::pin(a_request_its_controller_holds_waits_for_its_turn(
        Sent::Streamed,
        true,
    ))
    .await;
}

#[tokio::test]
async fn a_transcription_its_controller_holds_waits_for_its_turn() {
    Box::pin(a_request_its_controller_holds_waits_for_its_turn(
        Sent::Transcription,
        true,
    ))
    .await;
}

#[tokio::test]
async fn a_request_its_controller_holds_waits_where_this_gateways_spec_holds_nothing() {
    Box::pin(a_request_its_controller_holds_waits_for_its_turn(
        Sent::Named,
        false,
    ))
    .await;
}

fn holding_spec_at_a_quarter_share() -> PolicySpec {
    let mut text = serde_json::to_value(holding_spec(60_000, false)).expect("the spec's text");
    let batch = &mut text["admissions"]["batch"];
    batch["load_limits"]["single"][0]["limit"] = 2.into();
    batch["share"] = 0.25.into();
    serde_json::from_value(text).expect("a policy spec")
}

#[tokio::test]
async fn a_controller_fills_a_lines_whole_room_at_a_share_under_one() {
    let spec = holding_spec_at_a_quarter_share();
    let pushed = spec.digest().expect("the spec's digest");
    let file = tempfile::NamedTempFile::new().expect("a spec file");
    let written = serde_json::to_vec(&spec).expect("the spec's text");
    std::fs::write(file.path(), written).expect("the spec is written");
    let mut controller = Controller::bind(controller_config())
        .await
        .expect("the controller binds");
    for listener in ["gateway", "control"] {
        controller
            .identity_as_told(listener)
            .expect("a listener of the configuration");
    }
    controller
        .spec_file(file.path())
        .await
        .expect("the controller takes the file's spec");
    let addresses = controller.addresses();
    let address = addresses
        .of(Scope::Gateway)
        .expect("the gateway scope is mounted");
    let control = addresses
        .of(Scope::Control)
        .expect("the control scope is mounted");
    let mut readiness = controller.readiness();
    let (store, holder) = (controller.store(), controller.workers());
    let (stop, stopped) = oneshot::channel::<()>();
    let served = controller.serve(controller_shutdown(stopped));

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let (url, sent) = counting_worker().await;
        tell(&store, &holder, &url, Role::Single, MODEL);
        let app = gateway_following(address, &url).await;
        let engine = app.policy_registry.engine().expect("the engine runs");
        let taken = || spec_applied(engine, |spec| spec.digest() == Some(pushed));
        until("the controller's spec in force", taken).await;
        let router = Router::new(&app).await.expect("the HTTP router");
        let first = kept_by_the_controller(&app).await;
        let second = kept_by_the_controller(&app).await;
        // A kept lease ends at its dispatch deadline, so both must stand at once.
        let both = |rows: &[LeaseRow]| (rows.len() >= 2).then_some(());
        leases_the_controller_holds(control, "two leases at once", both).await;
        let through = || Box::pin(generate(&router));
        let (_, held) = until_one_waits(through).await;
        let before = sent.load(Ordering::SeqCst);
        drop(first);
        let answered = tokio::time::timeout(WITHIN, held).await;
        let answered = answered.expect("the controller tells the turn");
        assert_eq!(answered, StatusCode::OK);
        let at_its_turn = sent.load(Ordering::SeqCst) - before;
        assert_eq!(at_its_turn, 1, "the worker is sent the request at its turn");
        drop(second);
        stop.send(()).expect("the controller still serves");
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("the controller stops clean");
}

fn reserving_spec() -> PolicySpec {
    let mut text = serde_json::to_value(holding_spec(60_000, false)).expect("the spec's text");
    let batch = &mut text["admissions"]["batch"];
    batch["load_limits"]["single"][0]["limit"] = 2.into();
    let under = serde_json::json!({
        "priority": -1,
        "size": 1,
        "timeout_ms": 60_000,
        "limit_percent": 50,
    });
    let own = serde_json::json!({
        "priority": 0,
        "size": 1,
        "timeout_ms": 60_000,
    });
    batch["scheduler"]["size"] = 1.into();
    batch["scheduler"]["queues"] = serde_json::json!([under, own]);
    serde_json::from_value(text).expect("a spec with a reserve")
}

#[tokio::test]
async fn a_controller_keeps_a_bands_reserve_from_the_bands_under_it() {
    let spec = reserving_spec();
    let pushed = spec.digest().expect("the spec's digest");
    let written = serde_json::to_vec(&spec).expect("the spec's text");
    let apart = Apart::serving(written).await;
    let (url, sent) = counting_worker().await;
    tell(&apart.store, &apart.holder, &url, Role::Single, MODEL);
    let app = gateway_of(RouterConfig::default(), apart.address, &url).await;
    let engine = app.policy_registry.engine().expect("the engine runs");
    let taken = || spec_applied(engine, |spec| spec.digest() == Some(pushed));
    until("the controller's spec in force", taken).await;
    let router = Router::new(&app).await.expect("the HTTP router");
    let headers = headers_of(&[(PRIORITY_HEADER, "bulk")]);
    let ahead = kept_with_headers(&app, Some(&headers)).await;
    let through = || Box::pin(async { generate_asking(&router, "bulk").await.status() });
    let (_, held) = until_one_waits(through).await;
    let reserved = tokio::time::timeout(WITHIN, generate(&router)).await;
    assert_eq!(reserved.ok(), Some(StatusCode::OK), "the reserve's send");
    let before = sent.load(Ordering::SeqCst);
    drop(ahead);
    let answered = tokio::time::timeout(WITHIN, held).await;
    let answered = answered.expect("the held request's turn comes");
    assert_eq!(answered, StatusCode::OK);
    let at_its_turn = sent.load(Ordering::SeqCst) - before;
    assert_eq!(at_its_turn, 1, "the worker is sent the request at its turn");
    apart.stopped().await;
}

fn fleet_spec() -> PolicySpec {
    let mut text = serde_json::to_value(holding_spec(2_000, false)).expect("the spec's text");
    let size = &mut text["admissions"]["batch"]["scheduler"]["queues"][0]["size"];
    assert_eq!(*size, 1, "the queue the helper writes");
    *size = 512.into();
    serde_json::from_value(text).expect("a policy spec")
}

const FLEET_TENANT: &str = "auth:fleet";

async fn generate_asking_as(router: &Router, tenant: &str, class: &'static str) -> Response {
    let mut headers = HeaderMap::new();
    let class = HeaderValue::from_static(class);
    headers.insert(PRIORITY_HEADER, class);
    let caller = RouteRequestMeta::new(TenantKey::new(tenant));
    let request: GenerateRequest =
        serde_json::from_value(serde_json::json!({ "text": "hello", "model": MODEL }))
            .expect("a generate request");
    router
        .route_typed_request(Some(&headers), Some(&caller), request, "/generate", MODEL)
        .await
}

async fn generate_asking(router: &Router, class: &'static str) -> Response {
    generate_asking_as(router, FLEET_TENANT, class).await
}

async fn generate_in_a_higher_band(router: &Router) -> StatusCode {
    generate_asking(router, "interactive").await.status()
}

#[tokio::test]
async fn a_fleets_queue_over_each_gateways_bound_holds_no_request_of_a_higher_band() {
    let spec = fleet_spec();
    let pushed = spec.digest().expect("the spec's digest");
    let file = tempfile::NamedTempFile::new().expect("a spec file");
    let written = serde_json::to_vec(&spec).expect("the spec's text");
    std::fs::write(file.path(), written).expect("the spec is written");
    let mut controller = Controller::bind(controller_config())
        .await
        .expect("the controller binds");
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
        .expect("the gateway scope is mounted");
    let mut readiness = controller.readiness();
    let (store, holder) = (controller.store(), controller.workers());
    let (stop, stopped) = oneshot::channel::<()>();
    let served = controller.serve(controller_shutdown(stopped));

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let (url, _) = counting_worker().await;
        tell(&store, &holder, &url, Role::Single, MODEL);
        let mut fleet = Vec::new();
        for _ in 0..4 {
            let settings = RouterConfig {
                // Port 0 gives each its own name; two under one name end each other's session.
                port: 0,
                max_concurrent_requests: 256,
                ..RouterConfig::default()
            };
            fleet.push(gateway_of(settings, address, &url).await);
        }
        let all_took = || {
            fleet.iter().all(|app| {
                let engine = app.policy_registry.engine().expect("the engine runs");
                spec_applied(engine, |spec| spec.digest() == Some(pushed))
            })
        };
        let took = tokio::time::timeout(WITHIN, async {
            while !all_took() {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        });
        let took = took.await.is_ok();
        let ahead = kept_by_the_controller(&fleet[0]).await;
        let mut answered = Vec::new();
        for app in &fleet {
            let router = Router::new(app).await.expect("the HTTP router");
            for _ in 0..8 {
                let status = generate_in_a_higher_band(&router).await;
                answered.push(status);
                if status != StatusCode::OK {
                    break;
                }
            }
        }
        drop(ahead);
        let held = answered.iter().filter(|&&status| status != StatusCode::OK);
        assert_eq!(held.count(), 0, "held in the band 100: {answered:?}");
        assert!(took, "each gateway takes the fleet's spec");
        stop.send(()).expect("the controller still serves");
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("the controller stops clean");
}

#[expect(
    clippy::disallowed_methods,
    reason = "test stub server lives for the duration of the test process"
)]
pub(crate) async fn front_that_ends(behind: SocketAddr) -> (SocketAddr, watch::Sender<bool>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a loopback port");
    let address = listener.local_addr().expect("the port's address");
    let (end, ended) = watch::channel(false);
    tokio::spawn(async move {
        while let Ok((mut taken, _)) = listener.accept().await {
            let mut ended = ended.clone();
            tokio::spawn(async move {
                if *ended.borrow() {
                    return;
                }
                let Ok(mut dialed) = tokio::net::TcpStream::connect(behind).await else {
                    return;
                };
                let carried = tokio::io::copy_bidirectional(&mut taken, &mut dialed);
                let gone = ended.wait_for(|ended| *ended);
                select(Box::pin(gone), Box::pin(carried)).await;
            });
        }
    });
    (address, end)
}

pub(crate) async fn keeper_under(address: SocketAddr, name: String) -> LinkKeeper {
    let under_its_name = WorkerFollowerSettings::of(address.to_string(), None, name);
    let registry = Arc::new(WorkerRegistry::new());
    let again = LinkKeeper::start(
        under_its_name,
        Arc::new(MemoryStore::new()),
        Arc::new(Objects::new(registry)),
        || {},
    );
    until("the session under the name", || again.link().stands()).await;
    assert_eq!(again.link().welcome().leases_restored, 0);
    again
}

#[tokio::test]
async fn a_gateway_that_starts_again_gives_a_load_limit_back_the_send_it_left() {
    let spec = holding_spec(60_000, false);
    let pushed = spec.digest().expect("the spec's digest");
    let file = tempfile::NamedTempFile::new().expect("a spec file");
    let written = serde_json::to_vec(&spec).expect("the spec's text");
    std::fs::write(file.path(), written).expect("the spec is written");
    let mut controller = Controller::bind(controller_config())
        .await
        .expect("the controller binds");
    for listener in ["gateway", "control"] {
        controller
            .identity_as_told(listener)
            .expect("a listener of the configuration");
    }
    controller
        .spec_file(file.path())
        .await
        .expect("the controller takes the file's spec");
    let addresses = controller.addresses();
    let address = addresses
        .of(Scope::Gateway)
        .expect("the gateway scope is mounted");
    let control = addresses
        .of(Scope::Control)
        .expect("the control scope is mounted");
    let mut readiness = controller.readiness();
    let (store, holder) = (controller.store(), controller.workers());
    let (stop, stopped) = oneshot::channel::<()>();
    let served = controller.serve(controller_shutdown(stopped));

    let gateways = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let (url, taken, let_go) = holding_worker().await;
        tell(&store, &holder, &url, Role::Single, MODEL);
        let took = |app: &AppContext| {
            let engine = app.policy_registry.engine().expect("the engine runs");
            spec_applied(engine, |spec| spec.digest() == Some(pushed))
        };
        let at_the_worker = || taken.load(Ordering::SeqCst);
        let dispatched = dispatched_whole(1);

        let (front, end) = front_that_ends(address).await;
        let before = gateway_following(front, &url).await;
        until("the spec at the first gateway", || took(&before)).await;
        let name = before.stated_name.clone().expect("the name it stated");
        let router = Router::new(&before).await.expect("the HTTP router");
        let mut running = Box::pin(generate(&router));
        let sent = until("the request at its worker", || at_the_worker() == 1);
        let Either::Right(_) = select(running.as_mut(), Box::pin(sent)).await else {
            panic!("the worker holds its answer");
        };
        let left = leases_the_controller_holds(control, "the running lease", &dispatched).await;

        let settings = RouterConfig {
            // Port 0 gives this gateway a name of its own, apart from the first one's.
            port: 0,
            ..RouterConfig::default()
        };
        let other = gateway_of(settings, address, &url).await;
        until("the spec at the second gateway", || took(&other)).await;
        let asked = Router::new(&other).await.expect("the HTTP router");
        let through = || Box::pin(generate(&asked));
        let (ahead, mut held) = until_one_waits(through).await;
        assert!(
            ahead.is_empty(),
            "no request passes the load limit: {ahead:?}"
        );
        assert_eq!(at_the_worker(), 1, "the worker is sent nothing more");

        end.send_replace(true);
        let again = keeper_under(address, name).await;

        let passed = until("the request that waited, at its worker", || {
            at_the_worker() == 2
        });
        let Either::Right(_) = select(held.as_mut(), Box::pin(passed)).await else {
            panic!("the worker holds this answer too");
        };
        let later = leases_the_controller_holds(control, "the later lease", &dispatched).await;
        assert_ne!(later, left, "the lease of the process before is gone");

        let_go.notify_one();
        let_go.notify_one();
        let both = async { (running.await, held.await) };
        let answered = tokio::time::timeout(WITHIN, both).await;
        let answered = answered.expect("the worker's two answers");
        assert_eq!(answered, (StatusCode::OK, StatusCode::OK));
        again.stop().await;
        stop.send(()).expect("the controller still serves");
    };
    let (served, ()) = tokio::join!(served, gateways);
    served.expect("the controller stops clean");
}

async fn front_door(context: &Arc<AppContext>, size: usize) -> axum::Router {
    use crate::{
        middleware::AuthConfig,
        server::{build_app, health::ProbeState, AppState},
    };

    let router: Arc<dyn RouterTrait> =
        Arc::new(Router::new(context).await.expect("the HTTP router"));
    let state = Arc::new(AppState {
        router,
        probe_state: ProbeState::new(context.inflight_tracker.clone()),
        context: Arc::clone(context),
        admission_queue: None,
        gateway: None,
        mesh_handler: None,
        mesh_adapters: None,
        secret_sources: Default::default(),
        secrets: None,
    });
    let (serving, admin) = (AuthConfig::new(None), AuthConfig::new(None));
    let ids = vec!["x-request-id".to_owned()];
    build_app(state, serving, admin, None, size, ids, Vec::new()).expect("the application")
}

async fn generate_at_the_front_door(app: &axum::Router, class: Option<&'static str>) -> StatusCode {
    use tower::ServiceExt;

    let body = serde_json::json!({ "text": "hello", "model": MODEL }).to_string();
    let mut request = Request::post("/generate").header(CONTENT_TYPE, "application/json");
    if let Some(class) = class {
        request = request.header(PRIORITY_HEADER, class);
    }
    let request = request.body(Body::from(body)).expect("a request");
    let answered = app.clone().oneshot(request).await;
    answered.expect("an answer").status()
}

#[tokio::test]
async fn a_held_request_leaves_the_front_door_a_place_for_a_higher_band() {
    let spec = holding_spec(60_000, false);
    let file = tempfile::NamedTempFile::new().expect("a spec file");
    let written = serde_json::to_vec(&spec).expect("the spec's text");
    std::fs::write(file.path(), written).expect("the spec is written");
    let mut controller = Controller::bind(controller_config())
        .await
        .expect("the controller binds");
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
        .expect("the gateway scope is mounted");
    let mut readiness = controller.readiness();
    let (store, holder) = (controller.store(), controller.workers());
    let (stop, stopped) = oneshot::channel::<()>();
    let served = controller.serve(controller_shutdown(stopped));

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let (url, _) = counting_worker().await;
        tell(&store, &holder, &url, Role::Single, MODEL);
        let settings = RouterConfig {
            max_concurrent_requests: 2,
            ..RouterConfig::default()
        };
        let size = settings.max_payload_size;
        let context = gateway_of(settings, address, &url).await;
        let app = front_door(&context, size).await;
        let through = |class| Box::pin(generate_at_the_front_door(&app, class));
        let ahead = kept_by_the_controller(&context).await;
        let began = Instant::now();
        let held = loop {
            assert!(began.elapsed() < WITHIN, "band zero is held or refused");
            let mut asked = through(None);
            match tokio::time::timeout(HELD, &mut asked).await {
                Ok(StatusCode::OK) => {}
                Ok(_) => break None,
                Err(_) => break Some(asked),
            }
        };
        assert!(held.is_some(), "band zero waits: the gateway keeps one");
        let higher = tokio::time::timeout(WITHIN, through(Some("interactive"))).await;
        let higher = higher.expect("the front door answers the band 100");
        assert_eq!(higher, StatusCode::OK, "the band 100 reaches its route");
        drop(held);
        drop(ahead);
        stop.send(()).expect("the controller still serves");
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("the controller stops clean");
}

pub(crate) struct Apart {
    pub(crate) address: SocketAddr,
    pub(crate) store: Arc<MemoryStore>,
    pub(crate) holder: Arc<Objects<worker_host::Members>>,
    its_thread: tokio::runtime::Handle,
    stop: oneshot::Sender<()>,
    serving: std::thread::JoinHandle<()>,
    _spec: tempfile::NamedTempFile,
}

impl Apart {
    pub(crate) async fn serving(written: Vec<u8>) -> Self {
        Self::serving_behind(written, |_| {}).await
    }

    pub(crate) async fn serving_proven(written: Vec<u8>) -> Self {
        Self::serving_behind(written, proven_from_its_first_lead).await
    }

    async fn serving_behind(written: Vec<u8>, ahead: fn(&Controller)) -> Self {
        let spec = tempfile::NamedTempFile::new().expect("a spec file");
        std::fs::write(spec.path(), written).expect("the spec is written");
        let path = spec.path().to_owned();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("the controller's runtime");
        let its_thread = runtime.handle().clone();
        let (bound, told) = oneshot::channel();
        let (stop, stopped) = oneshot::channel::<()>();
        let serving = std::thread::spawn(move || {
            runtime.block_on(async {
                let mut controller = Controller::bind(controller_config())
                    .await
                    .expect("the controller binds");
                ahead(&controller);
                controller
                    .identity_as_told("gateway")
                    .expect("a listener of the configuration");
                controller
                    .spec_file(path)
                    .await
                    .expect("the controller takes the file's spec");
                let address = controller
                    .addresses()
                    .of(Scope::Gateway)
                    .expect("the gateway scope is mounted");
                let parts = (
                    address,
                    controller.readiness(),
                    controller.store(),
                    controller.workers(),
                );
                assert!(
                    bound.send(parts).is_ok(),
                    "the case waits for the controller"
                );
                let served = controller.serve(controller_shutdown(stopped));
                served.await.expect("the controller stops clean");
            });
        });
        let (address, mut readiness, store, holder) = told.await.expect("the controller is bound");
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        Self {
            address,
            store,
            holder,
            its_thread,
            stop,
            serving,
            _spec: spec,
        }
    }

    pub(crate) async fn held(&self) -> mpsc::Sender<()> {
        hold_controller(&self.its_thread).await
    }

    pub(crate) async fn stopped(self) {
        let Self { stop, serving, .. } = self;
        stop.send(()).expect("the controller still serves");
        let joined = tokio::task::spawn_blocking(move || serving.join());
        let ended = joined.await.expect("the join is waited for");
        ended.expect("the controller's thread ends");
    }
}

pub(crate) async fn hold_controller(runtime: &tokio::runtime::Handle) -> mpsc::Sender<()> {
    let (held, holding) = oneshot::channel();
    let (release, released) = mpsc::channel();
    drop(runtime.spawn(async move {
        if held.send(()).is_ok() {
            let _ = released.recv_timeout(WITHIN);
        }
    }));
    tokio::time::timeout(WITHIN, holding)
        .await
        .expect("the controller starts the hold")
        .expect("the controller's thread is held");
    release
}

#[tokio::test]
async fn a_controller_that_answers_nothing_holds_no_request_past_the_gateways_room() {
    let mut text = serde_json::to_value(holding_spec(60_000, false)).expect("the spec's text");
    text["admissions"]["batch"]["scheduler"]["queues"][0]["size"] = 8.into();
    let spec: PolicySpec = serde_json::from_value(text).expect("a spec of eight tickets");
    let pushed = spec.digest().expect("the spec's digest");
    let written = serde_json::to_vec(&spec).expect("the spec's text");
    let apart = Apart::serving(written).await;
    let (url, sent) = counting_worker().await;
    tell(&apart.store, &apart.holder, &url, Role::Single, MODEL);
    let settings = RouterConfig {
        max_concurrent_requests: 2,
        ..RouterConfig::default()
    };
    let size = settings.max_payload_size;
    let context = gateway_of(settings, apart.address, &url).await;
    let engine = context.policy_registry.engine().expect("the engine runs");
    let taken = || spec_applied(engine, |spec| spec.digest() == Some(pushed));
    until("the controller's spec in force", taken).await;
    let app = front_door(&context, size).await;
    let let_go = apart.held().await;

    let mut first = Box::pin(generate_at_the_front_door(&app, None));
    let past_its_pause = Duration::from_millis(1_300);
    let waits = tokio::time::timeout(past_its_pause, &mut first).await;
    assert!(waits.is_err(), "the first request is held");
    let next = tokio::time::timeout(HELD, generate_at_the_front_door(&app, None)).await;
    let full = Some(StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(next.ok(), full, "the first request keeps the one place");
    assert!(futures::poll!(first.as_mut()).is_pending());
    let higher = generate_at_the_front_door(&app, Some("interactive"));
    let higher = tokio::time::timeout(WITHIN, higher).await;
    let higher = higher.expect("the front door answers the band 100");
    assert_eq!(higher, StatusCode::OK, "the band 100 reaches its route");
    assert_eq!(sent.load(Ordering::SeqCst), 1);
    drop(first);
    let_go.send(()).expect("the controller's thread waits");
    apart.stopped().await;
}

#[tokio::test]
async fn a_gateway_with_default_concurrency_bypasses_outer_gate_and_hold_room_when_controller_pushes_scheduler(
) {
    let spec = holding_spec(60_000, false);
    let holding_digest = spec.digest().expect("holding digest");
    let apart = Apart::serving(serde_json::to_vec(&spec).expect("holding json")).await;
    let (url, _) = counting_worker().await;
    tell(&apart.store, &apart.holder, &url, Role::Single, MODEL);

    let settings = RouterConfig::default();
    let size = settings.max_payload_size;
    let context = gateway_of(settings, apart.address, &url).await;
    let engine = context.policy_registry.engine().expect("the engine runs");
    until("the controller's holding spec in force", || {
        spec_applied(engine, |spec| spec.digest() == Some(holding_digest))
    })
    .await;

    let bucket = context.rate_limiter.as_ref().expect("rate limiter");
    until("outer gate bypassed after scheduler pushed", || {
        bucket.is_fully_bypassed()
    })
    .await;
    assert!(
        context
            .policy_registry
            .wait_place()
            .expect("wait_place succeeds")
            .is_none(),
        "hold_room must be bypassed while the outer gate is bypassed"
    );
    let drained = bucket.available_tokens();
    assert!(bucket.try_acquire(drained).is_ok());
    let app = front_door(&context, size).await;
    let status = tokio::time::timeout(
        WITHIN,
        generate_at_the_front_door(&app, Some("interactive")),
    )
    .await
    .expect("interactive request passes bypassed outer gate");
    assert_eq!(status, StatusCode::OK);
    bucket.return_tokens_sync(drained);

    let mut plain = spec;
    plain.generation = 2;
    plain
        .admissions
        .get_mut("batch")
        .expect("batch admission")
        .scheduler = None;
    let plain_digest = plain.digest().expect("plain digest");
    let staged = apart._spec.path().with_extension("staged");
    std::fs::write(&staged, serde_json::to_vec(&plain).expect("plain json"))
        .expect("write plain spec");
    std::fs::rename(&staged, apart._spec.path()).expect("swap plain spec");
    until("the controller's non-holding spec in force", || {
        spec_applied(engine, |spec| spec.digest() == Some(plain_digest))
    })
    .await;
    until("outer gate restored after scheduler removed", || {
        !bucket.is_bypassed()
    })
    .await;
    assert!(
        context
            .policy_registry
            .wait_place()
            .expect("wait_place succeeds")
            .is_some(),
        "hold_room must resume once the outer gate is restored"
    );

    apart.stopped().await;
}

#[tokio::test]
async fn a_streamed_request_that_waited_is_answered_where_it_misses() {
    let spec = holding_spec(60_000, false);
    let pushed = spec.digest().expect("the spec's digest");
    let written = serde_json::to_vec(&spec).expect("the spec's text");
    let apart = Apart::serving_proven(written).await;
    let (store, holder) = (&apart.store, &apart.holder);
    let (url, sent) = counting_worker().await;
    tell(store, holder, &url, Role::Single, MODEL);
    let settings = RouterConfig {
        max_buffered_request_bytes: 0,
        ..RouterConfig::default()
    };
    let app = gateway_of(settings, apart.address, &url).await;
    let engine = app.policy_registry.engine().expect("the engine runs");
    let taken = || spec_applied(engine, |spec| spec.digest() == Some(pushed));
    until("the controller's spec in force", taken).await;
    let router = Router::new(&app).await.expect("the HTTP router");
    let ahead = kept_by_the_controller(&app).await;
    let through = || Box::pin(streamed_answer_as(&router, "test-tenant"));
    let (_, held) = until_one_waits(through).await;

    let row = holder.read_row_under(&url).expect("the worker's row");
    let removed = holder.remove(store, row.id, row.revision);
    removed.expect("the controller's store takes the removal");
    let gone = || app.worker_registry.get_all().is_empty();
    until("the removal the controller told", gone).await;
    let at_its_turn = tokio::time::timeout(WITHIN, held).await;
    let answered = at_its_turn.expect("the turn of a pool left with no worker");
    let refusal = answered.map_err(|_| "handed back for the buffered route");
    let refusal = refusal.expect("the route answers the miss itself");
    assert_eq!(refusal.status(), StatusCode::NOT_FOUND);
    let words = json_of(refusal).await;
    let named = format!("No worker available for model '{MODEL}'");
    assert_eq!(words["error"]["message"], named);
    let reached = sent.load(Ordering::SeqCst);
    assert_eq!(reached, 0, "a request that waited is sent nowhere");
    drop(ahead);
    apart.stopped().await;
}

const HOLDS_BY_A_REPORT: &str = r#"{"apiVersion":"smg.policy/v1","generation":1,
    "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}},
    "admissions":{"batch":{
        "load_limits":{"single":[{"limit":4,"metrics":[{"name":"load.queued"},{"name":"sent.requests"}]}]},
        "scheduler":{"retry_after_s":{"min":3,"max":3},
            "queues":[{"priority":0,"size":1,"timeout_ms":300}]}}},
    "bindings":[{"match":{"model":"*"},"profile":"p","admission":"batch"}]}"#;

#[tokio::test]
async fn a_held_request_no_controller_answers_waits_its_whole_wait() {
    let file = tempfile::NamedTempFile::new().expect("a spec file");
    std::fs::write(file.path(), HOLDS_BY_A_REPORT).expect("the spec is written");
    let mut controller = Controller::bind(controller_config())
        .await
        .expect("the controller binds");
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
        .expect("the gateway scope is mounted");
    let mut readiness = controller.readiness();
    let (store, holder) = (controller.store(), controller.workers());
    let (stop, stopped) = oneshot::channel::<()>();
    let served = controller.serve(controller_shutdown(stopped));

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let (url, sent) = counting_worker().await;
        tell(&store, &holder, &url, Role::Single, MODEL);
        let app = gateway_following(address, &url).await;
        let spec: PolicySpec = serde_json::from_str(HOLDS_BY_A_REPORT).expect("a policy spec");
        let pushed = spec.digest().expect("the spec's digest");
        let engine = app.policy_registry.engine().expect("the engine runs");
        let taken = || spec_applied(engine, |spec| spec.digest() == Some(pushed));
        until("the controller's spec in force", taken).await;
        let router = Router::new(&app).await.expect("the HTTP router");
        stop.send(()).expect("the controller still serves");
        until("the session's end", || !link(&app).stands()).await;
        let asked = Instant::now();
        assert_eq!(generate(&router).await, StatusCode::TOO_MANY_REQUESTS);
        let waited = asked.elapsed();
        assert!(waited >= Duration::from_millis(300), "{waited:?}");
        let reached = sent.load(Ordering::SeqCst);
        assert_eq!(reached, 0, "a held request is sent nowhere");
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("the controller stops clean");
}

#[tokio::test]
async fn a_controllers_shed_is_the_requests_answer() {
    let file = tempfile::NamedTempFile::new().expect("a spec file");
    std::fs::write(file.path(), PUSHED[1]).expect("the spec is written");
    let mut controller = Controller::bind(controller_config())
        .await
        .expect("the controller binds");
    proven_from_its_first_lead(&controller);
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
        .expect("the gateway scope is mounted");
    let mut readiness = controller.readiness();
    let (stop, stopped) = oneshot::channel::<()>();
    let served = controller.serve(controller_shutdown(stopped));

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
        let app = Arc::new(app);
        until("the session with the controller", || link(&app).stands()).await;
        let (own_url, own) = counting_worker().await;
        hold_here(&app, &own_url);
        let router = Router::new(&app).await.expect("the HTTP router");

        let mut served_here = 0;
        let shed = async {
            loop {
                match generate(&router).await {
                    StatusCode::SERVICE_UNAVAILABLE => break,
                    StatusCode::OK => served_here += 1,
                    other => {
                        panic!("neither the controller's shed nor the worker's answer: {other}")
                    }
                }
            }
        };
        tokio::time::timeout(WITHIN, shed)
            .await
            .unwrap_or_else(|_| panic!("timed out waiting for the controller's shed"));
        assert_eq!(own.load(Ordering::SeqCst), served_here);

        stop.send(()).expect("the controller still serves");
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("the controller stops clean");
}

const READS_THE_NAMED_WORKER: &str = "apiVersion: smg.policy/v1\nview:\n  routing_key:\n    sources:\n    - header: x-smg-routing-key\n    - header: x-smg-target-worker\n      target: true\nprofiles:\n  default:\n    filter: [healthy]\n    score: [consistent-hash]\n    pick: best\nbindings:\n- match: {model: \"*\"}\n  profile: default\n";

#[tokio::test]
async fn a_request_whose_named_worker_cannot_take_it_is_answered_as_in_process() {
    let file = tempfile::NamedTempFile::new().expect("a spec file");
    std::fs::write(file.path(), READS_THE_NAMED_WORKER).expect("the spec is written");
    let mut controller = Controller::bind(controller_config())
        .await
        .expect("the controller binds");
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
        .expect("the gateway scope is mounted");
    let mut readiness = controller.readiness();
    let (store, holder) = (controller.store(), controller.workers());
    let (stop, stopped) = oneshot::channel::<()>();
    let served = controller.serve(controller_shutdown(stopped));

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let flags = RouterConfig {
            grand_central: true,
            ..RouterConfig::default()
        };
        let alone = AppContext::from_config(flags, 60, None, None)
            .await
            .expect("a gateway of its own flags starts");
        let own_number = in_force(&alone).0;

        let (told_url, told) = counting_worker().await;
        tell(&store, &holder, &told_url, Role::Single, MODEL);
        let app = gateway_following(address, &told_url).await;
        let engine = app.policy_registry.engine().expect("the engine runs");
        until("the controller's spec in force", || {
            spec_applied(engine, |spec| spec.generation() == own_number + 1)
        })
        .await;
        let (own_url, own) = counting_worker().await;
        hold_here(&app, &own_url);
        let router = Router::new(&app).await.expect("the HTTP router");

        let named = |number: &'static str| {
            let router = &router;
            async move {
                let mut headers = HeaderMap::new();
                headers.insert("x-smg-target-worker", HeaderValue::from_static(number));
                let request: GenerateRequest =
                    serde_json::from_value(serde_json::json!({ "text": "hello", "model": MODEL }))
                        .expect("a generate request");
                let route =
                    router.route_typed_request(Some(&headers), None, request, "/generate", MODEL);
                let response = route.await;
                let reason = placement::refusal_reason(&response).map(str::to_owned);
                (response.status(), reason)
            }
        };

        let mut served_here = 0;
        let refused = async {
            loop {
                match named("1").await {
                    (StatusCode::OK, _) => served_here += 1,
                    refused => break refused,
                }
            }
        };
        let by_controller = tokio::time::timeout(WITHIN, refused)
            .await
            .unwrap_or_else(|_| panic!("timed out waiting for the controller's refusal"));
        let sent = told.load(Ordering::SeqCst) + own.load(Ordering::SeqCst);
        assert_eq!(sent, served_here);

        stop.send(()).expect("the controller still serves");
        until("the session's end", || !link(&app).stands()).await;
        let in_process = named("2").await;
        let shed = "Grand Central shed the request under target-worker";
        let refusal = (StatusCode::SERVICE_UNAVAILABLE, Some(shed.to_owned()));
        assert_eq!(in_process, refusal);
        assert_eq!(by_controller, in_process);
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("the controller stops clean");
}

const KEYS_BY_BINDING: &str = "apiVersion: smg.policy/v1\nview:\n  headers: [x-talk, x-chat]\n  routing_key:\n    sources:\n      - header: x-talk\n      - header: x-chat\nprofiles:\n  default:\n    filter: [healthy]\n    pick: round-robin\nsessions:\n  long: {inflight_cap: 65535}\nbindings:\n- match: {prompt_tokens: {min: 8}}\n  profile: default\n  sessions: long\n- profile: default\n";

struct Watched<'a> {
    router: &'a Router,
    sent: [&'a AtomicUsize; 2],
    series: metrics_exporter_prometheus::PrometheusHandle,
}

fn counted_for_the_controller(series: &metrics_exporter_prometheus::PrometheusHandle) -> u64 {
    let counted = series.render();
    let rows = counted.lines().filter(|line| {
        line.starts_with("smg_worker_selection_total{") && line.contains("policy=\"controller\"")
    });
    rows.filter_map(|row| row.rsplit(' ').next()?.parse::<u64>().ok())
        .sum()
}

impl Watched<'_> {
    fn by_controller(&self) -> u64 {
        counted_for_the_controller(&self.series)
    }

    async fn one(&self, text: &str, headers: &HeaderMap) -> (usize, bool) {
        let counts = || self.sent.map(|sent| sent.load(Ordering::SeqCst));
        let (before, placed) = (counts(), self.by_controller());
        let request: GenerateRequest =
            serde_json::from_value(serde_json::json!({ "text": text, "model": MODEL }))
                .expect("a generate request");
        let route =
            self.router
                .route_typed_request(Some(headers), None, request, "/generate", MODEL);
        assert_eq!(route.await.status(), StatusCode::OK);
        let after = counts();
        let took = usize::from(after[1] > before[1]);
        assert_eq!(after[took], before[took] + 1, "one worker took it");
        assert_eq!(after[1 - took], before[1 - took], "and the other none");
        (took, self.by_controller() > placed)
    }

    async fn placed_by_the_controller(
        &self,
        wanted: usize,
        text: &str,
        headers: &HeaderMap,
    ) -> Vec<usize> {
        let mut took = Vec::new();
        let asked = async {
            while took.len() < wanted {
                if let (worker, true) = self.one(text, headers).await {
                    took.push(worker);
                }
            }
        };
        tokio::time::timeout(WITHIN, asked)
            .await
            .unwrap_or_else(|_| {
                panic!("timed out waiting for {wanted} placements of the controller's")
            });
        took
    }
}

fn headers_of(stated: &[(&'static str, &'static str)]) -> HeaderMap {
    let mut headers = HeaderMap::new();
    for (name, value) in stated {
        headers.insert(*name, HeaderValue::from_static(value));
    }
    headers
}

#[tokio::test]
async fn a_session_keeps_its_worker_under_a_rule_beside_a_match_on_the_request() {
    let file = tempfile::NamedTempFile::new().expect("a spec file");
    std::fs::write(file.path(), KEYS_BY_BINDING).expect("the spec is written");
    let mut controller = Controller::bind(controller_config())
        .await
        .expect("the controller binds");
    controller
        .identity_as_told("gateway")
        .expect("a listener of the configuration");
    controller
        .spec_file(file.path())
        .await
        .expect("the controller takes a rule beside a match");
    let address = controller
        .addresses()
        .of(Scope::Gateway)
        .expect("the gateway scope is mounted");
    let mut readiness = controller.readiness();
    let (store, holder) = (controller.store(), controller.workers());
    let (stop, stopped) = oneshot::channel::<()>();
    let served = controller.serve(controller_shutdown(stopped));

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let flags = RouterConfig {
            grand_central: true,
            ..RouterConfig::default()
        };
        let alone = AppContext::from_config(flags, 60, None, None)
            .await
            .expect("a gateway of its own flags starts");
        let own_number = in_force(&alone).0;

        let (one_url, one) = counting_worker().await;
        tell(&store, &holder, &one_url, Role::Single, MODEL);
        let app = gateway_following(address, &one_url).await;
        let (two_url, two) = counting_worker().await;
        tell(&store, &holder, &two_url, Role::Single, MODEL);
        until("the second worker the controller told", || {
            let workers = app.worker_registry.get_all();
            workers.len() == 2 && workers.iter().all(|worker| worker.is_healthy())
        })
        .await;
        let engine = app.policy_registry.engine().expect("the engine runs");
        until("the controller's spec in force", || {
            spec_applied(engine, |spec| spec.generation() == own_number + 1)
        })
        .await;
        let router = Router::new(&app).await.expect("the HTTP router");
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let _recording = metrics::set_default_local_recorder(&recorder);
        let watched = Watched {
            router: &router,
            sent: [&one, &two],
            series: recorder.handle(),
        };

        let session = headers_of(&[("x-talk", "s-1")]);
        let fallback = headers_of(&[("x-chat", "s-1")]);
        // A prompt of text alone is sized by its bytes over four.
        let (long, short) = ("a prompt of some length ".repeat(8), "hello");

        let of_long = watched.placed_by_the_controller(6, &long, &session).await;
        let pinned = of_long[0];
        assert_eq!(of_long, [pinned; 6], "the session's long prompts");
        let of_fallback = watched.placed_by_the_controller(4, &long, &fallback).await;
        assert_eq!(
            of_fallback, [pinned; 4],
            "keyed by fallback routing_key source"
        );

        let elsewhere = async { while watched.one(short, &session).await != (1 - pinned, true) {} };
        tokio::time::timeout(WITHIN, elsewhere)
            .await
            .unwrap_or_else(|_| {
                panic!("no short request without a rule left the session's worker")
            });
        let behind = watched.placed_by_the_controller(1, &long, &session).await;
        assert_eq!(behind, [pinned], "the pin stands behind them");

        stop.send(()).expect("the controller still serves");
        until("the session's end", || !link(&app).stands()).await;
        let placed = watched.by_controller();
        let mut here = Vec::new();
        for headers in [&session, &fallback] {
            for _ in 0..4 {
                here.push(watched.one(&long, headers).await.0);
            }
        }
        assert_eq!(here, [here[0]; 8], "the gateway's own pin");
        assert_eq!(watched.by_controller(), placed, "nobody was asked");
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("the controller stops clean");
}

const KEYED_BY_THE_RING: &str = "apiVersion: smg.policy/v1\nview:\n  routing_key: {sources: [{header: x-smg-routing-key}]}\nprofiles:\n  default:\n    filter: [healthy]\n    score: [consistent-hash]\n    pick: best\nbindings:\n- match: {model: sample-model}\n  profile: default\n";

#[tokio::test]
async fn a_routing_key_has_one_worker_under_a_controller_and_in_the_gateways_own_process() {
    let file = tempfile::NamedTempFile::new().expect("a spec file");
    std::fs::write(file.path(), KEYED_BY_THE_RING).expect("the spec is written");
    let mut controller = Controller::bind(controller_config())
        .await
        .expect("the controller binds");
    controller
        .identity_as_told("gateway")
        .expect("a listener of the configuration");
    controller
        .spec_file(file.path())
        .await
        .expect("the controller takes a spec that places by the ring");
    let address = controller
        .addresses()
        .of(Scope::Gateway)
        .expect("the gateway scope is mounted");
    let mut readiness = controller.readiness();
    let (store, holder) = (controller.store(), controller.workers());
    let (stop, stopped) = oneshot::channel::<()>();
    let served = controller.serve(controller_shutdown(stopped));

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let flags = RouterConfig {
            grand_central: true,
            ..RouterConfig::default()
        };
        let alone = AppContext::from_config(flags, 60, None, None)
            .await
            .expect("a gateway of its own flags starts");
        let own_number = in_force(&alone).0;

        let (one_url, one) = counting_worker().await;
        tell(&store, &holder, &one_url, Role::Single, MODEL);
        let app = gateway_following(address, &one_url).await;
        let (two_url, two) = counting_worker().await;
        tell(&store, &holder, &two_url, Role::Single, MODEL);
        until("the second worker the controller told", || {
            let workers = app.worker_registry.get_all();
            workers.len() == 2 && workers.iter().all(|worker| worker.is_healthy())
        })
        .await;
        let engine = app.policy_registry.engine().expect("the engine runs");
        until("the controller's spec in force", || {
            spec_applied(engine, |spec| spec.generation() == own_number + 1)
        })
        .await;
        until("the gateway's ring of the two workers", || {
            app.policy_registry
                .hash_rings_are_current(&app.worker_registry)
        })
        .await;
        let router = Router::new(&app).await.expect("the HTTP router");
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let _recording = metrics::set_default_local_recorder(&recorder);
        let watched = Watched {
            router: &router,
            sent: [&one, &two],
            series: recorder.handle(),
        };
        let keyed = |key: &str| {
            let mut headers = HeaderMap::new();
            let value = HeaderValue::from_str(key).expect("a header's value");
            headers.insert("x-smg-routing-key", value);
            headers
        };

        let mut placed = Vec::new();
        for n in 0..32 {
            let key = format!("conversation-{n}");
            let took = watched
                .placed_by_the_controller(1, "hello", &keyed(&key))
                .await;
            placed.push((key, took[0]));
            let reached = |worker| placed.iter().any(|(_, took)| *took == worker);
            if placed.len() >= 8 && reached(0) && reached(1) {
                break;
            }
        }
        let reached = |worker| placed.iter().any(|(_, took)| *took == worker);
        assert!(reached(0) && reached(1), "the ring gives each worker a key");

        stop.send(()).expect("the controller still serves");
        until("the session's end", || !link(&app).stands()).await;
        let asked = watched.by_controller();
        for (key, took) in &placed {
            let here = watched.one("hello", &keyed(key)).await.0;
            assert_eq!(here, *took, "{key}");
        }
        assert_eq!(watched.by_controller(), asked, "nobody was asked");
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("the controller stops clean");
}

#[tokio::test]
async fn a_request_waits_the_wait_for_a_controller_that_hangs_and_is_decided_here() {
    Box::pin(check_late_http_answer(RouterConfig::default(), 5)).await;
}

#[tokio::test]
async fn a_late_controller_answer_counts_once_when_the_gateway_sends_the_request() {
    let config = RouterConfig {
        grand_central_answer_wait_ms: 37,
        ..RouterConfig::default()
    };
    Box::pin(check_late_http_answer(config, 37)).await;
}

async fn check_late_http_answer(config: RouterConfig, wait_ms: u64) {
    let served = Apart::serving(PUSHED[1].as_bytes().to_vec()).await;
    let (url, sent) = counting_worker().await;
    tell(&served.store, &served.holder, &url, Role::Single, MODEL);
    let app = gateway_of(config, served.address, &url).await;
    let router = Router::new(&app).await.expect("the HTTP router");
    the_controller_places(&app).await;

    let let_go = served.held().await;
    assert!(link(&app).stands());
    let decided = after_answer_wait(wait_ms, placing(&app)).await;
    assert!(!decided.by_controller);
    assert!(decided.tells_end);
    assert_eq!(placed_without_controller(&app, &[]), 0, "no send yet");
    let sent_request = tokio::time::timeout(WITHIN, generate(&router)).await;
    assert_eq!(sent_request.expect("the worker answers"), StatusCode::OK);
    assert_eq!(sent.load(Ordering::SeqCst), 1);
    assert_eq!(placed_without_controller(&app, &["reason=\"late\""]), 1);

    let status = after_answer_wait(wait_ms, async {
        let mut transcription = Box::pin(transcribe(&router));
        assert!(futures::poll!(transcription.as_mut()).is_pending());
        let left = app.worker_registry.remove_by_url(&url);
        assert!(left.is_some(), "the worker stood in the registry");
        transcription.await
    })
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(sent.load(Ordering::SeqCst), 1);
    let_go.send(()).expect("the controller's thread waits");
    served.stopped().await;
    assert_eq!(placed_without_controller(&app, &[]), 1);
}

fn pairing_by(pairing: PdPairingMode, many_routers: bool) -> RouterConfig {
    use crate::config::types::PolicyConfig;

    RouterConfig {
        grand_central: true,
        policy: PolicyConfig::RoundRobin,
        enable_igw: many_routers,
        pd_pairing_mode: pairing,
        ..RouterConfig::default()
    }
}

async fn strict_under_an_absent_controller(many_routers: bool) -> AppContext {
    let config = RouterConfig {
        grand_central_address: Some("127.0.0.1:1".to_owned()),
        ..pairing_by(PdPairingMode::Strict, many_routers)
    };
    AppContext::from_config(config, 60, None, None)
        .await
        .expect("the gateway starts")
}

fn push_a_spec_that_pairs_by(app: &AppContext, pairing: PdPairingMode) {
    use std::collections::BTreeMap;

    let settings = pairing_by(pairing, true);
    let stages = StageRegistry::builtin();
    let (document, _) = settings
        .hosted_policy_with_labels(&BTreeMap::new(), in_force(app).0 + 1, &stages)
        .expect("the settings' own spec");
    let spec = settings
        .hosted_policy(&document, &stages)
        .expect("the checked spec");
    let (policies, workers) = (&app.policy_registry, &app.worker_registry);
    let engine = policies.engine().expect("the gateway's own engine");
    let put = policies.put_pushed(engine, workers, document, spec);
    assert!(put.is_ok(), "the engine's next number");
}

#[tokio::test]
async fn under_an_address_the_starts_pairing_word_stands_until_the_first_push() {
    use smg_grand_central::document::Pairing;

    let app = strict_under_an_absent_controller(true).await;
    let policies = &app.policy_registry;
    let engine = policies.engine().expect("the gateway's own engine");
    assert_eq!(engine.pairing(), Pairing::Strict, "the start's spec");
    assert_eq!(policies.pd_pairing_mode(), PdPairingMode::Strict);

    push_a_spec_that_pairs_by(&app, PdPairingMode::Lenient);
    assert_eq!(engine.pairing(), Pairing::Lenient);
    assert_eq!(policies.pd_pairing_mode(), PdPairingMode::Lenient);
}

#[tokio::test]
async fn a_start_that_plans_no_pair_says_the_plans_default_until_the_first_push() {
    let app = strict_under_an_absent_controller(false).await;
    let policies = &app.policy_registry;
    assert_eq!(policies.pd_pairing_mode(), PdPairingMode::Lenient);

    push_a_spec_that_pairs_by(&app, PdPairingMode::Strict);
    assert_eq!(policies.pd_pairing_mode(), PdPairingMode::Strict);
}

#[expect(
    clippy::disallowed_methods,
    reason = "test stub server lives for the duration of the test process"
)]
async fn silent_worker() -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a loopback port");
    let address = listener.local_addr().expect("the port's address");
    tokio::spawn(async move {
        let mut held = Vec::new();
        while let Ok((connection, _)) = listener.accept().await {
            held.push(connection);
        }
    });
    format!("http://{address}")
}

#[test]
fn the_followers_client_settings_hold_no_client_certificate() {
    let config = RouterConfig {
        client_identity: Some(b"a certificate and its key".to_vec()),
        ca_certificates: vec![b"a private CA".to_vec()],
        upstream_http2: true,
        request_timeout_secs: 21,
        upstream_pool_idle_timeout_secs: 22,
        ..RouterConfig::default()
    };
    let own = config.worker_http_client_settings();
    let followed = config.followed_worker_http_client_settings();
    assert!(own.client_identity.is_some());
    assert_eq!(followed.client_identity, None);
    assert_eq!(followed.ca_certificates, own.ca_certificates);
    assert!(followed.upstream_http2);
    assert_eq!(followed.request_timeout_secs, 21);
    assert_eq!(followed.pool_idle_timeout_secs, 22);
}

#[expect(
    clippy::disallowed_methods,
    reason = "test stub server lives for the duration of the test process"
)]
async fn version_worker() -> (String, mpsc::Receiver<Version>) {
    let (seen, versions) = mpsc::channel();
    let answer = move |request: Request<Body>| {
        let _ = seen.send(request.version());
        async { ([(CONTENT_TYPE, "application/json")], r#"{"text":"ok"}"#) }
    };
    let answers = axum::Router::new().route("/generate", axum::routing::post(answer));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a loopback port");
    let address = listener.local_addr().expect("the port's address");
    tokio::spawn(async move {
        axum::serve(listener, answers)
            .await
            .expect("the stub serves");
    });
    (format!("http://{address}"), versions)
}

#[tokio::test]
async fn a_followed_worker_whose_row_states_http2_is_dialed_so_under_the_switch_alone() {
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
    let served = controller.serve(controller_shutdown(stopped));

    let gateways = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let (url, versions) = version_worker().await;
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
            http_version: HttpVersion::Http2,
            ..WorkerFacts::default()
        };
        let id = holder
            .upsert(&store, stated, Registrant::Control)
            .expect("the controller's store takes the row")
            .id();
        let revision = holder.read_row(id).expect("the row stands").revision;
        holder.connect_row(&store, id, revision);

        for (switch, read) in [(false, Version::HTTP_11), (true, Version::HTTP_2)] {
            let settings = RouterConfig {
                upstream_http2: switch,
                // A port of its own gives each gateway its own name at the controller.
                port: RouterConfig::default().port + u16::from(switch),
                ..RouterConfig::default()
            };
            let app = gateway_of(settings, address, &url).await;
            let object = &app.worker_registry.get_all()[0];
            assert_eq!(object.http2(), switch, "the gateway's own object");
            let router = Router::new(&app).await.expect("the HTTP router");
            assert_eq!(generate(&router).await, StatusCode::OK);
            assert_eq!(versions.try_recv(), Ok(read), "what the worker read");
        }

        stop.send(()).expect("the controller still serves");
    };
    let (served, ()) = tokio::join!(served, gateways);
    served.expect("the controller stops clean");
}

#[tokio::test]
async fn a_followed_uppercase_https_row_skips_http2_prior_knowledge_and_patch_preserves_http2() {
    use smg_grand_central::store::WorkerPatch;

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
    let served = controller.serve(controller_shutdown(stopped));

    let run = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let (url, versions) = version_worker().await;
        let tls_url = "HTTPS://tls-upper:8000";
        for (key, model) in [(url.as_str(), MODEL), (tls_url, "tls-model")] {
            let stated = WorkerFacts {
                key: key.to_owned(),
                engine: key.to_owned(),
                incarnation: 1,
                role: Role::Single,
                models: vec![model.to_owned()],
                dp_size: 1,
                health: HealthPolicy {
                    probes: false,
                    ..HealthPolicy::default()
                },
                http_version: HttpVersion::Http2,
                ..WorkerFacts::default()
            };
            let id = holder
                .upsert(&store, stated, Registrant::Control)
                .expect("the controller's store takes the row")
                .id();
            let revision = holder.read_row(id).expect("the row stands").revision;
            holder.connect_row(&store, id, revision);
        }

        let config = RouterConfig {
            grand_central: true,
            grand_central_address: Some(address.to_string()),
            upstream_http2: true,
            port: RouterConfig::default().port + 7,
            ..RouterConfig::default()
        };
        let app = Arc::new(
            AppContext::from_config(config, 60, None, None)
                .await
                .expect("the gateway starts"),
        );
        until("both rows followed", || {
            app.worker_registry
                .get_by_url(&url)
                .is_some_and(|w| w.is_healthy())
                && app
                    .worker_registry
                    .get_by_url(tls_url)
                    .is_some_and(|w| w.is_healthy())
        })
        .await;
        until("session with controller", || link(&app).stands()).await;

        let tls_obj = app
            .worker_registry
            .get_by_url(tls_url)
            .expect("uppercase https worker");
        assert!(
            !tls_obj.http2(),
            "uppercase HTTPS must negotiate via ALPN, not prior knowledge"
        );

        let clear_row = holder.read_row_under(&url).expect("clear row");
        let patch = WorkerPatch {
            labels: Some([("tier".to_owned(), "gold".to_owned())].into()),
            ..WorkerPatch::default()
        };
        holder
            .patch(&store, clear_row.id, patch, clear_row.revision)
            .expect("patch accepted");
        until("patched label reflected", || {
            app.worker_registry.get_by_url(&url).is_some_and(|w| {
                w.metadata().spec.labels.get("tier").map(String::as_str) == Some("gold")
            })
        })
        .await;
        let clear_obj = app.worker_registry.get_by_url(&url).expect("clear worker");
        assert!(clear_obj.http2(), "in-place relabel keeps http2");
        let router = Router::new(&app).await.expect("the HTTP router");
        assert_eq!(generate(&router).await, StatusCode::OK);
        assert_eq!(versions.try_recv(), Ok(Version::HTTP_2));

        stop.send(()).expect("the controller still serves");
    };
    let (served, ()) = tokio::join!(served, run);
    served.expect("the controller stops clean");
}

#[tokio::test]
async fn a_followed_worker_that_never_answers_ends_its_request_in_504() {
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
    let served = controller.serve(controller_shutdown(stopped));

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let url = silent_worker().await;
        tell(&store, &holder, &url, Role::Single, MODEL);
        let settings = RouterConfig {
            request_timeout_secs: 1,
            api_key: Some("the-gateways-key".to_owned()),
            ..RouterConfig::default()
        };
        let app = gateway_of(settings, address, &url).await;
        let followed = app.worker_registry.get_all();
        assert!(followed[0].api_key().is_none());
        let router = Router::new(&app).await.expect("the HTTP router");

        let began = Instant::now();
        let bound = Duration::from_secs(5);
        let answer = tokio::time::timeout(bound, generate(&router)).await;
        assert_eq!(
            answer.ok(),
            Some(StatusCode::GATEWAY_TIMEOUT),
            "the request ends inside {bound:?}"
        );
        assert!(began.elapsed() >= Duration::from_secs(1));
        stop.send(()).expect("the controller still serves");
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("the controller stops clean");
}

async fn followed_breaker(settings: RouterConfig) -> (WorkerBreaker, Option<u32>) {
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
    let served = controller.serve(controller_shutdown(stopped));

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let (url, _) = counting_worker().await;
        tell(&store, &holder, &url, Role::Single, MODEL);
        let app = gateway_of(settings, address, &url).await;
        let followed = app.worker_registry.get_all().swap_remove(0);
        let object = followed.as_any().downcast_ref::<BasicWorker>();
        let breaker = object.expect("a holder's object").circuit_breaker_config();
        let closed = || followed.circuit_breaker_state() == CircuitState::Closed;
        let mut failures = 0;
        while closed() && failures < 12 {
            followed.record_outcome(502);
            failures += 1;
        }
        let opened = (!closed()).then_some(failures);
        stop.send(()).expect("the controller still serves");
        (breaker, opened)
    };
    let (served, read) = tokio::join!(served, gateway);
    served.expect("the controller stops clean");
    read
}

async fn opens_as_a_registered_workers(settings: RouterConfig) -> Option<u32> {
    let registration = settings.registration_settings();
    let (_, registered) = resolve_resilience(
        &registration.retry,
        &registration.circuit_breaker,
        registration.retries_enabled,
        registration.circuit_breaker_enabled,
        &ResilienceUpdate::default(),
    );
    let (followed, opened) = Box::pin(followed_breaker(settings)).await;
    assert_eq!(followed, registered, "a registered worker's settings");
    opened
}

#[tokio::test]
async fn a_followed_workers_breaker_takes_the_gateways_default_with_no_flag() {
    let opened = Box::pin(opens_as_a_registered_workers(RouterConfig::default())).await;
    assert_eq!(opened, Some(10));
}

#[tokio::test]
async fn a_followed_workers_breaker_takes_the_gateways_stated_settings() {
    let mut stated = RouterConfig::default();
    stated.circuit_breaker.failure_threshold = 2;
    stated.circuit_breaker.success_threshold = 1;
    stated.circuit_breaker.timeout_duration_secs = 7;
    stated.circuit_breaker.window_duration_secs = 9;
    let opened = Box::pin(opens_as_a_registered_workers(stated)).await;
    assert_eq!(opened, Some(2));
}

#[tokio::test]
async fn the_gateways_off_switch_reaches_a_followed_workers_breaker() {
    let off = RouterConfig {
        disable_circuit_breaker: true,
        ..RouterConfig::default()
    };
    let opened = Box::pin(opens_as_a_registered_workers(off)).await;
    assert_eq!(opened, None);
}

pub(crate) fn binding_the_tenant_alone(tenant: &str) -> String {
    format!(
        "apiVersion: smg.policy/v1\ntenants: {{ \"{tenant}\": {{}} }}\n\
         profiles:\n  default:\n    filter: [healthy]\n    pick: random\n\
         bindings:\n- match: {{tenant: \"{tenant}\"}}\n  profile: default\n"
    )
}

async fn streamed_answer_as(router: &Router, tenant: &str) -> Result<Response, Request<Body>> {
    let body = r#"{"text":"hello"}"#;
    let mut request = Request::builder()
        .method(Method::POST)
        .uri("/generate")
        .header(CONTENT_TYPE, "application/json")
        .header(CONTENT_LENGTH, body.len())
        .body(Body::from(body))
        .expect("a request");
    let meta = RouteRequestMeta::new(TenantKey::new(tenant));
    request.extensions_mut().insert(meta);
    let streamed = router.route_streaming_request(request, "/generate", false);
    streamed.await
}

async fn streamed_as(router: &Router, tenant: &str) -> Result<StatusCode, Request<Body>> {
    let streamed = streamed_answer_as(router, tenant);
    streamed.await.map(|response| response.status())
}

async fn an_asked_request_states_its_caller(answered: bool) {
    let file = tempfile::NamedTempFile::new().expect("a spec file");
    std::fs::write(file.path(), binding_the_tenant_alone("auth:acme"))
        .expect("the spec is written");
    let mut controller = Controller::bind(controller_config())
        .await
        .expect("the controller binds");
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
        .expect("the gateway scope is mounted");
    let mut readiness = controller.readiness();
    let (store, holder) = (controller.store(), controller.workers());
    let (stop, stopped) = oneshot::channel::<()>();
    let mut stop = Some(stop);
    let served = controller.serve(controller_shutdown(stopped));

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let (url, sent) = counting_worker().await;
        tell(&store, &holder, &url, Role::Single, MODEL);
        let settings = RouterConfig {
            max_buffered_request_bytes: 0,
            ..RouterConfig::default()
        };
        let app = gateway_of(settings, address, &url).await;
        let router = Router::new(&app).await.expect("the HTTP router");
        let acme = RouteRequestMeta::new(TenantKey::new("auth:acme"));
        let other = RouteRequestMeta::new(TenantKey::new("auth:other"));
        let states = |caller: &RouteRequestMeta| {
            let callers = app.policy_registry.callers();
            callers.states(Stated::nothing(), Some(caller))
        };
        let engine = app.policy_registry.engine().expect("the engine runs");
        let pushed = store.with_snapshot(|world| world.spec().digest());
        until("the spec that binds the tenant", || {
            states(&acme).tenant != 0 && spec_applied(engine, |spec| spec.digest() == pushed)
        })
        .await;

        if answered {
            let theirs = async {
                loop {
                    let placing = placing_stating(&app, states(&acme)).await;
                    if placing.is_some_and(|placing| placing.by_controller) {
                        break;
                    }
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
            };
            tokio::time::timeout(WITHIN, theirs)
                .await
                .unwrap_or_else(|_| panic!("the controller never placed the tenant's request"));
            assert!(placing_stating(&app, states(&other)).await.is_none());
        } else if let Some(stop) = stop.take() {
            stop.send(()).expect("the controller still serves");
            until("the session's end", || !link(&app).stands()).await;
        }
        assert!(placing_stating(&app, states(&acme)).await.is_some());
        assert!(placing_stating(&app, states(&other)).await.is_none());

        assert_eq!(generate_as(&router, Some(&acme)).await, StatusCode::OK);
        for unbound in [Some(&other), None] {
            let status = generate_as(&router, unbound).await;
            assert_eq!(status, StatusCode::NOT_IMPLEMENTED);
        }
        assert_eq!(
            streamed_as(&router, "auth:acme").await.ok(),
            Some(StatusCode::OK)
        );
        assert!(streamed_as(&router, "auth:other").await.is_err());
        assert_eq!(transcribe_as(&router, "auth:acme").await, StatusCode::OK);
        let unbound = transcribe_as(&router, "auth:other").await;
        assert_eq!(unbound, StatusCode::NOT_IMPLEMENTED);
        assert_eq!(sent.load(Ordering::SeqCst), 3);

        if let Some(stop) = stop.take() {
            stop.send(()).expect("the controller still serves");
        }
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("the controller stops clean");
}

#[tokio::test]
async fn a_request_asked_of_a_controller_is_taken_by_the_binding_its_caller_names() {
    Box::pin(an_asked_request_states_its_caller(true)).await;
}

#[tokio::test]
async fn a_request_decided_behind_no_answer_is_taken_by_the_binding_its_caller_names() {
    Box::pin(an_asked_request_states_its_caller(false)).await;
}

async fn vetoes_the_controller_holds(control: SocketAddr) -> u32 {
    use smg_grand_central::service::proto::{
        grand_central_client::GrandCentralClient, snapshot_request::Slice, SnapshotRequest,
    };
    use tonic::{metadata::AsciiMetadataValue, Request};

    let mut client = GrandCentralClient::connect(format!("http://{control}"))
        .await
        .expect("the control listener accepts");
    let mut read = Request::new({
        let mut snapshot_request = SnapshotRequest::default();
        snapshot_request.slices = vec![Slice::Health.into()];
        snapshot_request
    });
    let operator = AsciiMetadataValue::from_static("operator");
    read.metadata_mut().insert("x-smg-principal", operator);
    let snapshot = client.get_snapshot(read).await;
    let rows = snapshot.expect("the snapshot call").into_inner().health;
    rows.iter().map(|row| row.vetoing_gateways).sum()
}

async fn workers_the_controller_names(app: &AppContext, count: usize) -> Vec<String> {
    let mut named = Vec::new();
    let asked = async {
        while named.len() < count {
            let placed = placing(app).await;
            if placed.by_controller {
                named.push(placed.url);
            }
        }
    };
    tokio::time::timeout(WITHIN, asked)
        .await
        .unwrap_or_else(|_| panic!("timed out waiting for the controller's placements"));
    named
}

async fn the_controller_names(app: &AppContext, url: &str) {
    let asked = async { while workers_the_controller_names(app, 1).await[0] != url {} };
    tokio::time::timeout(WITHIN, asked)
        .await
        .unwrap_or_else(|_| panic!("timed out waiting for an answer that names {url}"));
}

const WINDOW: Duration = Duration::from_secs(60);

fn fails_until_its_breaker_opens(object: &Arc<dyn Worker>) {
    for _ in 0..64 {
        if !object.circuit_breaker_can_execute() {
            break;
        }
        object.record_circuit_breaker_outcome(false);
    }
    assert!(!object.circuit_breaker_can_execute(), "the breaker is open");
}

#[tokio::test]
async fn a_gateway_says_its_breakers_veto_and_is_answered_that_worker_no_more() {
    let file = tempfile::NamedTempFile::new().expect("a spec file");
    std::fs::write(file.path(), PUSHED[1]).expect("the spec is written");
    let mut controller = Controller::bind(controller_config())
        .await
        .expect("the controller binds");
    for listener in ["gateway", "control"] {
        controller
            .identity_as_told(listener)
            .expect("a listener of the configuration");
    }
    controller
        .spec_file(file.path())
        .await
        .expect("the controller takes the file's spec");
    let addresses = controller.addresses();
    let address = addresses
        .of(Scope::Gateway)
        .expect("the gateway scope is mounted");
    let control = addresses
        .of(Scope::Control)
        .expect("the control scope is mounted");
    let mut readiness = controller.readiness();
    let (store, holder) = (controller.store(), controller.workers());
    let (stop, stopped) = oneshot::channel::<()>();
    let served = controller.serve(controller_shutdown(stopped));

    let gateways = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let (refused, _) = counting_worker().await;
        tell(&store, &holder, &refused, Role::Single, MODEL);
        let app = gateway_following(address, &refused).await;
        let (other, _) = counting_worker().await;
        tell(&store, &holder, &other, Role::Single, MODEL);
        let config = RouterConfig {
            grand_central: true,
            grand_central_address: Some(address.to_string()),
            // Another port, so another name at the controller than the first gateway's.
            port: RouterConfig::default().port + 1,
            ..RouterConfig::default()
        };
        let elsewhere = AppContext::from_config(config, 60, None, None)
            .await
            .expect("a second gateway starts");
        for gateway in [&*app, &elsewhere] {
            let follows_both = || {
                let workers = gateway.worker_registry.get_all();
                workers.len() == 2 && workers.iter().all(|worker| worker.is_healthy())
            };
            until("the two workers the controller told", follows_both).await;
            the_controller_places(gateway).await;
        }

        let workers = app.worker_registry.get_all();
        let object = workers.iter().find(|worker| worker.url() == refused);
        let object = object.expect("the gateway's own object of the worker");
        let basic = object.as_any().downcast_ref::<BasicWorker>();
        let basic = basic.expect("a followed object is the worker crate's own");
        let settings = WorkerBreaker {
            timeout_duration: WINDOW,
            ..basic.circuit_breaker_config()
        };
        let breaker = CircuitBreaker::with_config_and_label(settings, refused.clone());
        basic.circuit_breaker.store(Arc::new(breaker));
        let opened = Instant::now();
        fails_until_its_breaker_opens(object);

        let said = async {
            while vetoes_the_controller_holds(control).await == 0 {
                let placed = placing(&app).await;
                assert_eq!(placed.url, other, "the breaker refuses the worker");
            }
        };
        tokio::time::timeout(WINDOW / 2, said)
            .await
            .unwrap_or_else(|_| panic!("timed out waiting for the gateway's veto"));

        object.reset_circuit_breaker();
        let here = workers_the_controller_names(&app, 6).await;
        the_controller_names(&elsewhere, &refused).await;
        let standing = vetoes_the_controller_holds(control).await;
        assert_eq!(standing, 1, "the counts were read inside the window");
        assert!(here.iter().all(|url| *url == other), "{here:?}");

        let row = holder.read_row_under(&refused).expect("the row stands");
        let again = holder.patch(
            &store,
            row.id,
            smg_grand_central::store::WorkerPatch::default(),
            row.revision,
        );
        again.expect("the controller's store takes the row");
        let lifted = async {
            while vetoes_the_controller_holds(control).await != 0 {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        };
        tokio::time::timeout(WITHIN, lifted)
            .await
            .unwrap_or_else(|_| panic!("timed out waiting for the gateway's lift"));
        assert!(opened.elapsed() < WINDOW / 2, "far inside the window");
        the_controller_names(&app, &refused).await;

        stop.send(()).expect("the controller still serves");
    };
    let (served, ()) = tokio::join!(served, gateways);
    served.expect("the controller stops clean");
}

#[tokio::test]
async fn a_gateway_says_no_veto_of_the_one_worker_of_its_model() {
    let file = tempfile::NamedTempFile::new().expect("a spec file");
    std::fs::write(file.path(), PUSHED[1]).expect("the spec is written");
    let mut controller = Controller::bind(controller_config())
        .await
        .expect("the controller binds");
    for listener in ["gateway", "control"] {
        controller
            .identity_as_told(listener)
            .expect("a listener of the configuration");
    }
    controller
        .spec_file(file.path())
        .await
        .expect("the controller takes the file's spec");
    let addresses = controller.addresses();
    let address = addresses
        .of(Scope::Gateway)
        .expect("the gateway scope is mounted");
    let control = addresses
        .of(Scope::Control)
        .expect("the control scope is mounted");
    let mut readiness = controller.readiness();
    let (store, holder) = (controller.store(), controller.workers());
    let (stop, stopped) = oneshot::channel::<()>();
    let served = controller.serve(controller_shutdown(stopped));

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let (alone, _) = counting_worker().await;
        tell(&store, &holder, &alone, Role::Single, MODEL);
        let app = gateway_following(address, &alone).await;
        the_controller_places(&app).await;

        let workers = app.worker_registry.get_all();
        let object = &workers[0];
        let basic = object.as_any().downcast_ref::<BasicWorker>();
        let basic = basic.expect("a followed object is the worker crate's own");
        let window = basic.circuit_breaker_config().timeout_duration;
        let opened = Instant::now();
        fails_until_its_breaker_opens(object);

        for _ in 0..16 {
            let refused = placing_stating(&app, Stated::nothing()).await;
            assert!(refused.is_none(), "the breaker refuses the one worker");
        }
        let said = vetoes_the_controller_holds(control).await;
        assert_eq!(said, 0, "a veto would leave the gateway no worker");

        let registry = &app.worker_registry;
        let id = registry.get_id_by_url(&alone).expect("the worker's id");
        let away = registry.transition_status(&id, WorkerStatus::NotReady);
        away.expect("the worker stands, and its status turns away");
        // The follower's copy of the row may have made it Ready first: the result goes unchecked.
        let _ = registry.transition_status(&id, WorkerStatus::Ready);
        let on_trial = || object.circuit_breaker_state() == CircuitState::HalfOpen;
        until("the breaker on trial", on_trial).await;

        the_controller_names(&app, &alone).await;
        assert!(opened.elapsed() < window, "inside the breaker's window");
        assert_eq!(vetoes_the_controller_holds(control).await, 0);

        stop.send(()).expect("the controller still serves");
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("the controller stops clean");
}

#[tokio::test]
async fn a_gateway_holds_no_object_of_another_gateways_worker_and_says_no_veto_of_its_own() {
    let file = tempfile::NamedTempFile::new().expect("a spec file");
    std::fs::write(file.path(), PUSHED[1]).expect("the spec is written");
    let mut controller = Controller::bind(controller_config())
        .await
        .expect("the controller binds");
    for listener in ["gateway", "control"] {
        controller
            .identity_as_told(listener)
            .expect("a listener of the configuration");
    }
    controller
        .spec_file(file.path())
        .await
        .expect("the controller takes the file's spec");
    let addresses = controller.addresses();
    let address = addresses
        .of(Scope::Gateway)
        .expect("the gateway scope is mounted");
    let control = addresses
        .of(Scope::Control)
        .expect("the control scope is mounted");
    let mut readiness = controller.readiness();
    let (store, holder) = (controller.store(), controller.workers());
    let (stop, stopped) = oneshot::channel::<()>();
    let served = controller.serve(controller_shutdown(stopped));

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let (dialed, _) = counting_worker().await;
        let (theirs, _) = counting_worker().await;
        tell(&store, &holder, &dialed, Role::Single, MODEL);
        let app = gateway_following(address, &dialed).await;
        let another = Reachability::Gateway(GatewayId(u64::MAX));
        let reached = (WireModes::default(), another);
        tell_reached(&store, &holder, &theirs, Role::Single, MODEL, reached);
        let registry = &app.worker_registry;
        let kept = || registry.get_id_by_url_or_reservation(&theirs).is_some();
        until("both rows followed", kept).await;
        assert_eq!(registry.get_all().len(), 1, "no object of another's worker");
        the_controller_places(&app).await;

        let workers = registry.get_all();
        let dials = |worker: &&Arc<dyn Worker>| worker.url() == dialed;
        let object = workers.iter().find(dials).expect("the dialed worker");
        let basic = object.as_any().downcast_ref::<BasicWorker>();
        let basic = basic.expect("a followed object is the worker crate's own");
        let window = basic.circuit_breaker_config().timeout_duration;
        let opened = Instant::now();
        fails_until_its_breaker_opens(object);

        for _ in 0..16 {
            let _ = placing_stating(&app, Stated::nothing()).await;
        }
        let said = vetoes_the_controller_holds(control).await;
        assert_eq!(said, 0, "a veto would leave the gateway no worker");

        let id = registry.get_id_by_url(&dialed).expect("the worker's id");
        let away = registry.transition_status(&id, WorkerStatus::NotReady);
        away.expect("the worker stands, and its status turns away");
        // The follower's copy of the row may have made it Ready first: the result goes unchecked.
        let _ = registry.transition_status(&id, WorkerStatus::Ready);
        let on_trial = || object.circuit_breaker_state() == CircuitState::HalfOpen;
        until("the breaker on trial", on_trial).await;

        the_controller_names(&app, &dialed).await;
        assert!(opened.elapsed() < window, "inside the breaker's window");
        assert_eq!(vetoes_the_controller_holds(control).await, 0);

        stop.send(()).expect("the controller still serves");
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("the controller stops clean");
}

pub(crate) fn limited_to(unit: &str, amount: u32) -> PolicySpec {
    limited_by("admission", unit, amount)
}

fn limited_by(by: &str, unit: &str, amount: u32) -> PolicySpec {
    let document = PolicySpec::preset("round_robin").expect("a stock preset");
    let limits = serde_json::json!([{ "by": by, unit: amount, "mode": "enforce" }]);
    placement::hold::limited_spec(document, limits)
}

pub(crate) fn counted_here(app: &AppContext, result: &str) -> Option<u64> {
    let mut page = String::new();
    let engine = app.policy_registry.engine();
    let engine = engine.expect("the gateway's own engine");
    engine.render_series(&mut page);
    limit_rows(&page, result)
}

fn limit_rows(page: &str, result: &str) -> Option<u64> {
    let row = format!(
        r#"smg_policy_admission_rate_limit_requests_total{{admission="batch",rate_limit="0",result="{result}""#
    );
    let count = |line: &str| -> u64 {
        let (_, count) = line.rsplit_once(' ').expect("a row's count");
        count.parse().expect("a count")
    };
    let mut rows = page
        .lines()
        .filter(|line| line.starts_with(&row))
        .peekable();
    rows.peek()?;
    Some(rows.map(count).sum())
}

pub(crate) async fn limit_counted(admin: SocketAddr, result: &str) -> u64 {
    use crate::server::http_client_builder;

    let client = http_client_builder().no_proxy().build();
    let page = client
        .expect("a client")
        .get(format!("http://{admin}/metrics"));
    let page = page.send().await.expect("the admin listener answers");
    let page = page.text().await.expect("the page's text");
    limit_rows(&page, result).unwrap_or(0)
}

pub(crate) async fn assert_controller_grants(
    app: &AppContext,
    admin: SocketAddr,
    expected: u32,
    sent: u64,
    by_controller: u64,
) {
    let grants = limit_counted(admin, "passed").await;
    assert_eq!(grants, u64::from(expected));
    assert_eq!(sent, by_controller + placed_without_controller(app, &[]));
    // A grant can arrive after the gateway has already refused the request.
    let refused = counted_here(app, "refused").unwrap_or_default();
    assert!(
        (by_controller..=sent + refused).contains(&grants),
        "{grants} granted, {by_controller} placed by the controller, {sent} sent, {refused} refused locally"
    );
}

pub(crate) type Refusal = (StatusCode, String, Option<String>);

async fn generate_read_as(
    router: &Router,
    caller: Option<&RouteRequestMeta>,
) -> (Refusal, Option<String>) {
    use crate::routers::error::extract_error_code_from_response;

    let request: GenerateRequest =
        serde_json::from_value(serde_json::json!({ "text": "hello", "model": MODEL }))
            .expect("a generate request");
    let route = router.route_typed_request(None, caller, request, "/generate", MODEL);
    let answer = route.await;
    let code = extract_error_code_from_response(&answer).to_owned();
    let hint = answer.headers().get(http::header::RETRY_AFTER);
    let hint = hint.map(|sent| sent.to_str().expect("a number").to_owned());
    let refusal = (answer.status(), code, hint);
    let body = axum::body::to_bytes(answer.into_body(), usize::MAX).await;
    let body = serde_json::from_slice::<serde_json::Value>(&body.expect("the answer's body"));
    let said = body.ok().and_then(|body| {
        let message = body["error"]["message"].as_str();
        message.map(str::to_owned)
    });
    (refusal, said)
}

async fn generated_until_refused(
    router: &Router,
    app: &AppContext,
    caller: Option<&RouteRequestMeta>,
) -> ((Refusal, Option<String>), Asked) {
    let (mut answered, mut passed_over): (u64, u32) = (0, 0);
    let asked = async {
        loop {
            let refused_here = counted_here(app, "refused");
            match generate_read_as(router, caller).await {
                ((StatusCode::OK, ..), _) => answered += 1,
                _ if counted_here(app, "refused") != refused_here => {
                    passed_over += 1;
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
                refusal => break refusal,
            }
        }
    };
    let refusal = tokio::time::timeout(WITHIN, asked).await;
    let refusal = refusal.unwrap_or_else(|_| {
        panic!(
            "timed out waiting for the limit's refusal: {answered} answered, \
             {passed_over} refused here"
        )
    });
    let asked = answered + u64::from(passed_over);
    (refusal, Asked { answered, asked })
}

struct Asked {
    answered: u64,
    asked: u64,
}

pub(crate) fn limits_refusal((status, code, hint): Refusal) {
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(code, placement::POLICY_RATE_LIMIT_CODE);
    let secs = hint.expect("a hint").parse::<u16>();
    let secs = secs.expect("whole seconds");
    assert!((1..=60).contains(&secs), "{secs}");
}

pub(crate) const SIDES: [&str; 2] = ["prefill", "decode"];

pub(crate) fn shadowed_pair(epd: bool, canary: Option<serde_json::Value>) -> serde_json::Value {
    let in_turn = || serde_json::json!({ "filter": ["healthy"], "pick": "round-robin" });
    let on_each_side = |profile: &str| serde_json::json!({ "prefill": profile, "decode": profile });
    let mut profiles = serde_json::json!({ "live": in_turn(), "twin": in_turn() });
    let mut binding = serde_json::json!({
        "match": { "model": "*" },
        "plan": if epd { "epd" } else { "pd-pair" },
        "profile": on_each_side("live"),
        "compare": on_each_side("twin"),
    });
    if epd {
        binding["profile"]["encode"] = "live".into();
    }
    if let Some(rule) = canary {
        profiles["next"] = in_turn();
        binding["canary"] = rule;
        binding["canary"]["profile"] = on_each_side("next");
    }
    serde_json::json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": profiles,
        "bindings": [binding],
    })
}

pub(crate) fn counted_in(page: &str, family: &str, labels: &[&str]) -> u64 {
    let held = |row: &&str| labels.iter().all(|label| row.contains(*label));
    let rows = page
        .lines()
        .filter(|row| row.starts_with(family))
        .filter(held);
    let count = |row: &str| -> u64 {
        let count = row.rsplit(' ').next().and_then(|count| count.parse().ok());
        count.expect("a series row ends in its count")
    };
    rows.map(count).sum()
}

pub(crate) fn shadows_in(page: &str, kind: Option<&str>) -> u64 {
    side_shadows_in(page, "single", kind)
}

pub(crate) fn side_shadows_in(page: &str, side: &str, kind: Option<&str>) -> u64 {
    let side = format!(r#"side="{side}""#);
    let kind = kind.map(|kind| format!(r#"kind="{kind}""#));
    let mut labels = vec![r#"binding="0""#, side.as_str()];
    labels.extend(kind.as_deref());
    counted_in(page, "smg_policy_compare_decisions_total{", &labels)
}

pub(crate) fn each_side_is_shadowed(page: &str, least: u64, asked: u64) {
    for side in SIDES {
        let all = side_shadows_in(page, side, None);
        assert!(
            (least..=asked).contains(&all),
            "one {side} shadow for each pair its controller decides: {all} of {asked} asked"
        );
        let apart = ["other-target", "other-outcome"];
        let apart = apart.map(|kind| side_shadows_in(page, side, Some(kind)));
        assert_eq!(
            apart,
            [0, 0],
            "the {side} twin picks its live side's worker"
        );
    }
}

async fn controller_limiting(
    spec: &PolicySpec,
) -> (Controller, [SocketAddr; 2], tempfile::NamedTempFile) {
    let written = serde_json::to_vec(spec).expect("the spec's text");
    let file = tempfile::NamedTempFile::new().expect("a spec file");
    std::fs::write(file.path(), written).expect("the spec is written");
    let mut controller = Controller::bind(controller_config())
        .await
        .expect("the controller binds");
    controller
        .identity_as_told("gateway")
        .expect("a listener of the configuration");
    controller
        .spec_file(file.path())
        .await
        .expect("the controller takes a limit in enforce");
    let addresses = controller.addresses();
    let gateway = addresses.of(Scope::Gateway);
    let gateway = gateway.expect("the gateway scope is mounted");
    (controller, [gateway, addresses.admin], file)
}

async fn gateway_under_the_limit(address: SocketAddr, url: &str) -> (Arc<AppContext>, Router) {
    let flags = RouterConfig {
        grand_central: true,
        ..RouterConfig::default()
    };
    let alone = Box::pin(AppContext::from_config(flags, 60, None, None))
        .await
        .expect("a gateway of its own flags starts");
    let own_number = in_force(&alone).0;
    let app = Box::pin(gateway_following(address, url)).await;
    let engine = app.policy_registry.engine().expect("the engine runs");
    until("the controller's spec in force", || {
        spec_applied(engine, |spec| spec.generation() == own_number + 1)
    })
    .await;
    let router = Router::new(&app).await.expect("the HTTP router");
    (app, router)
}

#[tokio::test]
async fn a_request_over_a_limit_its_controller_counts_is_answered_429_with_the_hint() {
    const BUDGET: u32 = 3;
    let spec = limited_to("requests_per_minute", BUDGET);
    let (controller, [address, admin], _file) = controller_limiting(&spec).await;
    let mut readiness = controller.readiness();
    let (store, holder) = (controller.store(), controller.workers());
    let (stop, stopped) = oneshot::channel::<()>();
    let served = controller.serve(controller_shutdown(stopped));

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let (url, sent) = counting_worker().await;
        tell(&store, &holder, &url, Role::Single, MODEL);
        let (app, router) = gateway_under_the_limit(address, &url).await;
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let _recording = metrics::set_default_local_recorder(&recorder);
        let series = recorder.handle();

        let ((refusal, _), Asked { answered, .. }) =
            generated_until_refused(&router, &app, None).await;
        limits_refusal(refusal);

        let by_controller = counted_for_the_controller(&series);
        assert_controller_grants(&app, admin, BUDGET, answered, by_controller).await;
        let reached = u64::try_from(sent.load(Ordering::SeqCst)).ok();
        assert_eq!(reached, Some(answered), "a refused request is sent nowhere");

        stop.send(()).expect("the controller still serves");
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("the controller stops clean");
}

#[tokio::test]
async fn a_refusal_of_a_limit_its_controller_counts_says_the_amount_with_no_room() {
    let spec = limited_to("requests_per_minute", 1);
    let (controller, [address, _], _file) = controller_limiting(&spec).await;
    let mut readiness = controller.readiness();
    let (store, holder) = (controller.store(), controller.workers());
    let (stop, stopped) = oneshot::channel::<()>();
    let served = controller.serve(controller_shutdown(stopped));

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let (url, _) = counting_worker().await;
        tell(&store, &holder, &url, Role::Single, MODEL);
        let (app, router) = gateway_under_the_limit(address, &url).await;

        let ((refusal, said), _) = generated_until_refused(&router, &app, None).await;
        limits_refusal(refusal);
        let named = "A rate limit of the policy spec in force refused this request: \
                     no room in its requests";
        assert_eq!(said.as_deref(), Some(named));

        stop.send(()).expect("the controller still serves");
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("the controller stops clean");
}

#[tokio::test]
async fn a_limit_by_tenant_its_controller_counts_refuses_the_tenant_over_it_alone() {
    const BUDGET: u32 = 3;
    let spec = limited_by("tenant", "requests_per_minute", BUDGET);
    let (controller, [address, admin], _file) = controller_limiting(&spec).await;
    let mut readiness = controller.readiness();
    let (store, holder) = (controller.store(), controller.workers());
    let (stop, stopped) = oneshot::channel::<()>();
    let served = controller.serve(controller_shutdown(stopped));

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let (url, sent) = counting_worker().await;
        tell(&store, &holder, &url, Role::Single, MODEL);
        let (app, router) = gateway_under_the_limit(address, &url).await;
        let acme = RouteRequestMeta::new(TenantKey::new("auth:acme"));
        let other = RouteRequestMeta::new(TenantKey::new("auth:other"));
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let _recording = metrics::set_default_local_recorder(&recorder);
        let series = recorder.handle();

        let ((refusal, _), Asked { answered, asked }) =
            generated_until_refused(&router, &app, Some(&acme)).await;
        limits_refusal(refusal);
        assert!(
            asked >= u64::from(BUDGET),
            "the controller passed the tenant's budget: {asked} asked, {answered} answered"
        );
        let by_controller = counted_for_the_controller(&series);
        assert_controller_grants(&app, admin, BUDGET, answered, by_controller).await;
        let reached = u64::try_from(sent.load(Ordering::SeqCst)).ok();
        assert_eq!(reached, Some(answered), "a refused request is sent nowhere");
        assert_ne!(
            limit_counted(admin, "refused").await,
            0,
            "the controller refused"
        );

        assert_eq!(generate_as(&router, Some(&other)).await, StatusCode::OK);
        assert_eq!(limit_counted(admin, "passed").await, u64::from(BUDGET) + 1);
        assert_eq!(limit_counted(admin, "no-tenant").await, 0, "a tenant each");
        assert_eq!(generate_as(&router, None).await, StatusCode::OK);
        assert_eq!(counted_for_the_controller(&series), by_controller + 2);
        assert_eq!(
            limit_counted(admin, "no-tenant").await,
            1,
            "one request stated no tenant"
        );

        stop.send(()).expect("the controller still serves");
    };
    // Hold each ask for the controller's answer so a busy runner never drops one as late.
    let gateway = placement::controller_answers_within(WITHIN, Box::pin(gateway));
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("the controller stops clean");
}
